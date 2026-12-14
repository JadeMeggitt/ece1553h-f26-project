"""Time the live loop on a raw decoded movie, on CPU, for every model:

    python -m experiments.live_timing --session sub-F20_ses-CPFE-F20-S1 --movie data/dandi_002047/frames/sub-F20_ses-CPFE-F20-S1.npy

Per frame: registration and patch cutting (shared by every method), the high-pass readout (filtering the frame, and the
fused sparse matrix of patch_models.highpass_readout_matrix), the other three readouts (ROI average, ROI minus ring,
DeCalciOn, as in patch_models.live_loop), and each model's step. Each method's total is registration plus the readouts it
needs plus its own step. The cleaners and the hybrid z-score their live readouts with the readouts' own mean and sd over
the calibration frames (causal), then warm their memory up on the last 64 calibration frames. Their live outputs are
compared with the offline predictions. Writes experiments/results/live_<session>_t<threads>.json. Run it on an otherwise
idle machine.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import patch_models as pm
from causal_registration import cut_patches, highpass

from .data import add_readouts
from .train import load_run, predict

EXP = Path(__file__).resolve().parent
WARM = 64                                                 # calibration frames that warm the cleaners and the hybrid up


def row(x):
    return {"median": round(float(np.median(x)), 3), "p99": round(float(np.percentile(x, 99)), 3), "max": round(float(np.max(x)), 3)}


def median_r(a, b, sel):
    return round(float(np.nanmedian([np.corrcoef(u[sel], v[sel])[0, 1] for u, v in zip(a, b)])), 4)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True)
    ap.add_argument("--movie", type=Path, required=True, help="the session's decoded movie, (F, H, W) uint8 .npy")
    ap.add_argument("--data", type=Path, default=EXP.parent / "train_data")
    ap.add_argument("--frames", type=int, default=2000, help="frames timed after the calibration period")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cleaner", default="cleaner_128_s0")
    ap.add_argument("--cleaner-4", default="cleaner_all_s0")
    ap.add_argument("--hybrid", default="hybrid_s0")
    ap.add_argument("--gru", default="gru_128_s0")
    ap.add_argument("--cnn", default="cnn_s0")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cv2.setNumThreads(a.threads)
    perf, g, K = time.perf_counter, 4, pm.K

    s = pm.SessionData(a.data / a.session)
    s.folder = a.data / a.session
    add_readouts(s)                                       # the offline readouts, for the comparison at the end
    movie = np.load(a.movie, mmap_mode="r")
    F = min(len(movie), s.F, s.n_cal + a.frames)
    own = s.fp[:, 0]
    W = pm.highpass_readout_matrix(s, g)
    w_own = own / own.sum((1, 2), keepdims=True)
    m_dec = (own > 0.3).astype(np.float32)
    m_dec /= m_dec.sum((1, 2), keepdims=True)
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19))
    c, half, ring = K // 2, 3, 4
    ring_mask = np.ones((K, K), bool)
    ring_mask[ring:-ring, ring:-ring] = False

    load = lambda n: load_run(EXP / "checkpoints" / f"{n}.pt")  # noqa: E731
    (cl1, cfg1), (cl4, cfg4), (hyb, cfgh) = load(a.cleaner), load(a.cleaner_4), load(a.hybrid)
    assert cfg1["readouts"] == ["hp"] and cfg4["readouts"] == cfgh["readouts"] == ["roi", "ring", "decalcion", "hp"]
    patch = {"patch GRU": load(a.gru)[0].net, "patch CNN": load(a.cnn)[0].net}
    shared = pm.OnlineExtractor(patch["patch GRU"], s, "cpu")
    ext = {n: pm.OnlineExtractor(m, s, "cpu") for n, m in patch.items()}
    mu, sd = torch.from_numpy(s.mu)[:, None, None], torch.from_numpy(s.sd)[:, None, None]
    fp = torch.from_numpy(s.fp)

    names = ["register + cut", "hp readout, frame filter", "hp readout, fused", "ROI readouts", "DeCalciOn readout",
             "trace cleaner step", "trace cleaner, 4 readouts step", "hybrid step", "patch GRU step", "patch CNN step"]
    ms = {k: [] for k in names}
    hp_frame, roi, rng_, dec, hp = (np.zeros((s.N, F), np.float32) for _ in range(5))
    live = {k: np.zeros((s.N, F), np.float32) for k in ("cleaner", "cleaner_4", "hybrid")}
    buf = np.zeros((WARM, s.N, K, K), np.float32)          # the last WARM patches, for the hybrid's warm-up
    dark = np.zeros(F, bool)
    h1 = h4 = hh = m4 = sd4 = None
    for t in range(F):
        frame = np.asarray(movie[t])
        if frame.mean() < s.dark_thr:
            dark[t] = True
            continue
        tm = {}
        t0 = perf()
        rf, p = shared.patches(frame)
        tm["register + cut"] = perf() - t0
        t0 = perf()
        hp_frame[:, t] = (cut_patches(highpass(rf, g), s.centres, K) * w_own).sum((1, 2))
        tm["hp readout, frame filter"] = perf() - t0
        t0 = perf()
        hp[:, t] = W @ np.ascontiguousarray(rf, np.float32).ravel()
        tm["hp readout, fused"] = perf() - t0
        t0 = perf()
        roi[:, t] = p[:, c - half:c + half + 1, c - half:c + half + 1].mean((1, 2))
        rng_[:, t] = roi[:, t] - p[:, ring_mask].mean(1)
        tm["ROI readouts"] = perf() - t0
        t0 = perf()
        sm = cv2.blur(rf, (3, 3))
        dec[:, t] = (cut_patches(sm - cv2.morphologyEx(sm, cv2.MORPH_OPEN, ker), s.centres, K) * m_dec).sum((1, 2))
        tm["DeCalciOn readout"] = perf() - t0
        for n, e in ext.items():                          # the patch models run on every frame (history and state)
            t0 = perf()
            e.step(frame, cut=(rf, p))
            tm[f"{n} step"] = perf() - t0
        if t == s.n_cal:                                  # calibration ends: z-score statistics, then warm the memories up
            cal = ~dark[:t]
            raw4 = np.stack([roi[:, :t], rng_[:, :t], dec[:, :t], hp[:, :t]])[:, :, cal]
            m4, sd4 = raw4.mean(2, keepdims=True), raw4.std(2, keepdims=True) + 1e-6
            z4 = (np.stack([roi, rng_, dec, hp])[:, :, t - WARM:t] - m4) / sd4
            tr4 = torch.from_numpy(np.ascontiguousarray(np.transpose(z4, (1, 2, 0)), np.float32))
            _, h1 = cl1(None, None, tr4[:, :, 3:], None)
            _, h4 = cl4(None, None, tr4, None)
            x = (torch.from_numpy(buf[np.arange(t - WARM, t) % WARM]).permute(1, 0, 2, 3) - mu[:, None]) / sd[:, None]
            _, hh = hyb(x, fp, tr4, None)
        buf[t % WARM] = p                                 # after the warm-up, which reads the frames before this one
        if t < s.n_cal:
            continue
        t0 = perf()
        x1 = torch.from_numpy(((hp[:, t:t + 1] - m4[3]) / sd4[3]).astype(np.float32))[:, :, None]
        y, h1 = cl1(None, None, x1, h1)
        live["cleaner"][:, t] = y[:, 0].numpy()
        tm["trace cleaner step"] = perf() - t0
        t0 = perf()
        z = (np.stack([roi[:, t], rng_[:, t], dec[:, t], hp[:, t]])[:, :, None] - m4) / sd4
        tr = torch.from_numpy(np.ascontiguousarray(np.transpose(z, (1, 2, 0)), np.float32))
        y, h4 = cl4(None, None, tr, h4)
        live["cleaner_4"][:, t] = y[:, 0].numpy()
        tm["trace cleaner, 4 readouts step"] = perf() - t0
        t0 = perf()
        z = (np.stack([roi[:, t], rng_[:, t], dec[:, t], hp[:, t]])[:, :, None] - m4) / sd4
        tr = torch.from_numpy(np.ascontiguousarray(np.transpose(z, (1, 2, 0)), np.float32))
        x = (torch.from_numpy(p) - mu)[:, None] / sd[:, None]
        y, hh = hyb(x, fp, tr, hh)
        live["hybrid"][:, t] = y[:, 0].numpy()
        tm["hybrid step"] = perf() - t0
        for k, v in tm.items():
            ms[k].append(v)

    own_ms = {k: 1e3 * np.array(v) for k, v in ms.items()}
    reg, four = own_ms["register + cut"], own_ms["hp readout, fused"] + own_ms["ROI readouts"] + own_ms["DeCalciOn readout"]
    pipelines = {"registration + cut only": reg,
                 "high-pass readout, frame filter": reg + own_ms["hp readout, frame filter"],
                 "high-pass readout, fused": reg + own_ms["hp readout, fused"],
                 "all four readouts": reg + four,
                 "trace cleaner": reg + own_ms["hp readout, fused"] + own_ms["trace cleaner step"],
                 "trace cleaner, 4 readouts": reg + four + own_ms["trace cleaner, 4 readouts step"],
                 "patch GRU": reg + own_ms["patch GRU step"],
                 "hybrid": reg + four + own_ms["hybrid step"],
                 "patch CNN": reg + own_ms["patch CNN step"]}
    ok = ~dark
    same = [np.corrcoef(u[ok], v[ok])[0, 1] for u, v in zip(hp_frame, hp)]
    diff = np.abs(hp_frame[:, ok] - hp[:, ok]).max(1) / (hp_frame[:, ok].std(1) + 1e-9)
    sel = (np.arange(F) >= s.n_cal) & ok
    cells = np.arange(s.N)
    out = {"session": a.session, "neurons": s.N, "frames_timed": len(reg), "threads": a.threads,
           "cpu": Path("/proc/cpuinfo").read_text().split("model name")[1].split(":")[1].split("\n")[0].strip(),
           "budget_ms": round(1000 / s.fps, 2),
           "models": {"trace cleaner": a.cleaner, "trace cleaner, 4 readouts": a.cleaner_4, "hybrid": a.hybrid,
                      "patch GRU": a.gru, "patch CNN": a.cnn},
           "own_ms": {k: row(v) for k, v in own_ms.items()}, "pipeline_ms": {k: row(v) for k, v in pipelines.items()},
           "fused_vs_frame_filter_readout": {"min_r": round(float(np.min(same)), 6), "max_abs_diff_over_sd": round(float(diff.max()), 6)},
           "live_vs_offline_median_r": {
               "trace cleaner": median_r(live["cleaner"], predict(cl1, cfg1, s, cells, 0, F), sel),
               "trace cleaner, 4 readouts": median_r(live["cleaner_4"], predict(cl4, cfg4, s, cells, 0, F), sel),
               "hybrid": median_r(live["hybrid"], predict(hyb, cfgh, s, cells, 0, F), sel)}}
    f = EXP / "results" / f"live_{a.session}_t{a.threads}.json"
    f.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v["median"] for k, v in out["pipeline_ms"].items()}, indent=1))
    print(json.dumps(out["live_vs_offline_median_r"], indent=1))
    print(f"wrote {f}")


if __name__ == "__main__":
    main()
