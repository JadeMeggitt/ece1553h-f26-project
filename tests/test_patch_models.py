"""patch_models: shapes and the evaluation (fast), and an end-to-end run on F30-S1 (slow).

    pytest tests/test_patch_models.py                    # fast tests
    RUN_F30=1 pytest tests/test_patch_models.py -s       # + F30-S1: stage, load, train briefly, reload a
                                                         #   checkpoint, evaluate, live loop (needs
                                                         #   train_data/sub-F30_ses-CPFE-F30-S1 and its .npy)
"""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import patch_models as pm  # noqa: E402

SESSION = "sub-F30_ses-CPFE-F30-S1"
MOVIE = ROOT / "data" / "dandi_002047" / "frames" / f"{SESSION}.npy"


def test_model_shapes():
    cnn, gru = pm.PatchCNN(), pm.PatchGRU()
    assert cnn.features[0].in_channels == pm.T + 2 and gru.encoder[0].in_channels == 3
    assert cnn(torch.zeros(5, pm.T, pm.K, pm.K), torch.zeros(5, 2, pm.K, pm.K)).shape == (5,)
    y, h = gru(torch.zeros(5, 7, pm.K, pm.K), torch.zeros(5, 2, pm.K, pm.K))
    assert y.shape == (5, 7) and h.shape == (1, 5, 64)


def test_evaluate_recovers_known_delays():
    """A small synthetic session whose high-pass readout is C delayed by 3 frames and whose
    DeCalciOn is C advanced by 2: evaluate finds +3 and -2 frames (in ms), r = 1 at the best
    shift, and reports MSE (against Y) for the models only."""
    rng = np.random.default_rng(0)
    N, F, n_cal, fps = 6, 900, 200, 29.78
    spikes = (rng.random((N, F)) < 0.02) * rng.uniform(1, 3, (N, F))
    kernel = np.exp(-np.arange(60) / 20.0)
    C = np.stack([np.convolve(sp, kernel)[:F] for sp in spikes]).astype(np.float32)
    s = SimpleNamespace(
        name="synthetic", N=N, F=F, n_cal=n_cal, fps=fps, C=C, Y=C / np.percentile(C, 99, axis=1, keepdims=True),
        patches=rng.integers(0, 256, (N, F, pm.K, pm.K), dtype=np.uint8),
        mu=np.full(N, 128, np.float32), sd=np.full(N, 70, np.float32),
        fp=rng.random((N, 2, pm.K, pm.K)).astype(np.float32), dark=np.zeros(F, bool),
        hp_readout=np.roll(C, 3, axis=1), decalcion=np.roll(C, -2, axis=1))
    torch.manual_seed(0)
    res, traces = pm.evaluate(s, {"CNN": pm.PatchCNN(), "GRU": pm.PatchGRU()})
    rows = res["methods"]
    assert set(rows) == {"CNN", "GRU", "ROI average", "ROI minus ring", "DeCalciOn", "high-pass readout"}
    assert rows["high-pass readout"]["delay_ms_median"] == round(3 * 1e3 / fps, 1)
    assert rows["DeCalciOn"]["delay_ms_median"] == round(-2 * 1e3 / fps, 1)
    assert rows["high-pass readout"]["delay_ms_p25_p75"] == [round(3 * 1e3 / fps, 1)] * 2
    assert rows["high-pass readout"]["median_r"] < 1                     # zero shift is not the best one
    rc = pm.lag_corr(traces["high-pass readout"], C, n_cal, 15)
    assert np.allclose(rc[:, 15 + 3], 1)
    for name, row in rows.items():
        assert ("mse" in row) == (name in ("CNN", "GRU"))
        assert set(row) >= {"median_r", "r_p25_p75", "delay_ms_median", "delay_ms_p25_p75", "delay_at_edge"}
    mse = np.mean((traces["CNN"][:, n_cal:].astype(np.float64) - s.Y[:, n_cal:]) ** 2)
    assert rows["CNN"]["mse"] == round(float(mse), 5)


@pytest.mark.skipif(os.environ.get("RUN_F30") != "1" or not (ROOT / "train_data" / SESSION / "summary.json").exists(),
                    reason="set RUN_F30=1 (needs train_data/sub-F30_ses-CPFE-F30-S1)")
def test_f30_s1_end_to_end(tmp_path):
    # staging: Drive -> local disk, never read from the source afterwards
    local = pm.stage_sessions(ROOT / "train_data", tmp_path / "content", [SESSION])[0]
    with pytest.raises(OSError):
        pm.stage_sessions(ROOT / "train_data", tmp_path / "content2", [SESSION], margin_gb=1e6)
    s = pm.SessionData(local)
    assert s.N == 140 and s.F == 8934 and s.dark_thr >= 0

    # loader: normalised windows, no dark frames inside
    x, fp, y = pm.Sampler([s], pm.T, seed=1).batch(64)
    assert x.shape == (64, pm.T, pm.K, pm.K) and fp.shape == (64, 2, pm.K, pm.K) and y.shape == (64, pm.T)
    cal = np.asarray(s.patches[:, :s.n_cal], np.float32)
    z = (cal - s.mu[:, None, None, None]) / s.sd[:, None, None, None]
    print(f"calibration patches after normalisation: mean {z.mean():.3f}, sd {z.std():.3f}")
    assert abs(z.mean()) < 0.05 and abs(z.std() - 1) < 0.1

    # short training runs with checkpoints; reload without retraining gives the same outputs
    split = {"train": ["F30"], "validation": ["F30"], "test": ["F30"]}
    models = {}
    for kind, steps in (("cnn", 300), ("gru", 150)):
        cfg = pm.TrainConfig(model=kind, steps=steps, batch=64, gru_batch=8, val_cells=16, val_frames=600,
                             val_every=50, ckpt_every_s=20)
        ck = tmp_path / "ckpt" / kind
        model, hist = pm.train(cfg, [s], [s], ck, split, device="cpu")
        assert (ck / "last.pt").exists() and (ck / "best.pt").exists() and len(hist) == steps // 50
        print(kind, [(h["step"], round(h["train_loss"], 4), round(h["val_median_r"], 3)) for h in hist])
        assert hist[-1]["train_loss"] < hist[0]["train_loss"]
        reloaded, info = pm.load_checkpoint(ck / "last.pt")
        assert info["settings"]["T"] == pm.T and info["settings"]["input_channels"] == (pm.T + 2 if kind == "cnn" else 3)
        a = pm.predict_session(model, s, np.arange(8), s.n_cal, s.n_cal + 200)
        b = pm.predict_session(reloaded, s, np.arange(8), s.n_cal, s.n_cal + 200)
        assert np.allclose(a, b, atol=1e-5)
        models[kind.upper()] = reloaded

    # evaluation: every method on the same cells, frames after calibration
    cells = np.arange(0, s.N, 4)
    res, traces = pm.evaluate(s, models, cells=cells)
    for name, row in res["methods"].items():
        print(f"  {name:<18} {row}")
    assert set(res["methods"]) == {"CNN", "GRU", "ROI average", "ROI minus ring", "DeCalciOn", "high-pass readout"}
    assert res["methods"]["high-pass readout"]["median_r"] > 0.8
    assert all(("mse" in row) == (name in models) for name, row in res["methods"].items())

    # live loop on the raw movie: same outputs as the offline path from stored patches
    if MOVIE.exists():
        table, outs = pm.live_loop(MOVIE, s, models, frames=1300)
        for name in ("CNN", "GRU"):
            off = pm.predict_session(models[name], s, np.arange(s.N), 0, 1300)
            r = pm.corr_rows(outs[name][:, s.n_cal:1300], off[:, s.n_cal:1300])
            print(f"  live vs offline {name}: median r {np.nanmedian(r):.5f}, max |diff| "
                  f"{np.abs(outs[name][:, s.n_cal:1300] - off[:, s.n_cal:1300]).max():.2e}")
            assert np.nanmedian(r) > 0.999
