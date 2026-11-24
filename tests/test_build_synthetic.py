"""End-to-end checks of make_training_data.build on synthetic sessions with known answers.

The movie has rigid motion, neuropil that fluctuates in time and varies in space, sensor noise and a
round lens; the "published" footprints sit at a known offset from the cells.

  clean           C row j = frame j: must pass, recover the offset (sub-pixel), centre the patches, and
                  leave the 3 dark leading frames out of the calibration statistics
  last frame      C has no row for the video's last frame: must pass with that frame dropped
  dropped frame   one frame missing from C mid-session, C one row short (so the last video frame is
                  dropped too) or the same length: rejected by the per-chunk frame-match check
  two short       C two rows short: rejected by the row-count check before any processing
  dark start      frame_match_check alone: traces 0 on 4 dark leading frames fail chunk 0 unless the
                  dark frames and the settling after them are left out

    pytest tests/                                   # from the project root
    python tests/test_build_synthetic.py [out_dir]  # the clean case, keeps the files
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import make_training_data as mtd  # noqa: E402

H = W = 256
F, N_CAL, N = 1500, 300, 40
STARTS = [0, 500, 1000]        # three video chunks
D_PUB = (-2, 3)                # published footprint = true cell position + D_PUB
DROP_AT = 700                  # frame missing from C in the dropped-frame cases (middle of chunk 1)
N_BLANK = 3                    # leading all-zero frames, as in 38 of the 50 CPFE sessions


def make_movie(out):
    """Write the synthetic movie; return the true traces, footprints and shifts."""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:H, :W]
    lens = (yy - 128) ** 2 + (xx - 128) ** 2 < 120 ** 2
    pos = []
    while len(pos) < N:
        p = rng.uniform(48, 208, 2)
        if np.hypot(*(p - 128)) < 75 and all(np.hypot(*(p - q)) > 9 for q in pos):
            pos.append(p)
    A = np.stack([np.exp(-((yy - p[0]) ** 2 + (xx - p[1]) ** 2) / (2 * 3.0 ** 2)) for p in pos]).astype(np.float32)
    spikes = rng.random((N, F)) < 0.01
    c = np.zeros((N, F), np.float32)
    for t in range(F):
        c[:, t] = (c[:, t - 1] * 0.95 if t else 0) + spikes[:, t] * rng.uniform(0.5, 1.5, N)
    bg = 60 + 30 * np.exp(-((yy - 100) ** 2 + (xx - 150) ** 2) / (2 * 60 ** 2))
    vessels = 8 * np.sin(yy / 7.0) * np.cos(xx / 11.0)                      # static texture
    shifts = np.clip(np.cumsum(rng.normal(0, 0.4, (F, 2)), 0) * 0.3, -4, 4).astype(np.float32)
    neuropil = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 12)
    neuropil = 25 * neuropil / neuropil.std()
    npl_t = np.convolve(rng.normal(0, 1, F + 60), np.ones(60) / 60 ** 0.5, "same")[30:30 + F]
    movie = np.lib.format.open_memmap(out / "synth.npy", mode="w+", dtype=np.uint8, shape=(F, H, W))
    for t in range(F):
        content = bg + vessels + (1 + 0.15 * npl_t[t]) * neuropil.clip(0) + 15 * np.tensordot(c[:, t], A, 1)
        dy, dx = shifts[t]
        moved = cv2.warpAffine(content.astype(np.float32), np.float32([[1, 0, dx], [0, 1, dy]]), (W, H),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        movie[t] = np.clip((moved + rng.normal(0, 8, (H, W))) * lens, 0, 255).astype(np.uint8)
    movie[:N_BLANK] = 0                                  # real sessions often start with black frames (LED off)
    movie.flush()
    del movie
    return c, A, shifts


def session(out, c, A, shifts, C):
    A_pub = np.stack([np.roll(a, D_PUB, axis=(0, 1)) for a in A])
    A_pub /= np.sqrt((A_pub ** 2).sum((1, 2), keepdims=True))
    Asp = sparse.csr_matrix(np.where(A_pub > 1e-3 * A_pub.max((1, 2), keepdims=True), A_pub, 0).reshape(N, -1))
    events = (np.diff(C, axis=1, prepend=0) > 0.2).astype(np.float32)      # onsets: C jumps at each spike
    return mtd.Session(name="synth", mouse="synth", source="minisim", movie_path=out / "synth.npy", footprints=Asp,
                       C=C, nwb_ids=np.arange(N, dtype=np.int32), timestamps=np.arange(F) / 29.78, fps=29.78,
                       events=events, has_events=np.ones(N, bool),
                       chunk_starts=STARTS, true_shifts=shifts, meta={"genotype": "x", "drug_group": "y"})


@pytest.fixture(scope="module")
def movie(tmp_path_factory):
    out = tmp_path_factory.mktemp("synth")
    return out, *make_movie(out)


def check_clean(out, c, A, shifts):
    summ = mtd.build(session(out, c, A, shifts, c.copy()), out, mtd.Config(n_cal=N_CAL))
    lab = np.load(out / "synth" / "labels.npz")
    pt = np.load(out / "synth" / "patches.npy", mmap_mode="r")
    truth = np.array(summ["minisim"]["expected_offset"]) - np.array(D_PUB)   # reference position - D_PUB
    err = np.abs(np.array(summ["offset"]) - truth)
    print(f"offset {summ['offset']} truth {truth.round(3).tolist()} error {err.round(3).tolist()}; "
          f"trace grid {summ['offset_trace_grid']}; baselines {summ['baseline_median_r_with_C']}")
    assert (err < 0.25).all(), "offset not recovered"
    assert summ["offset_trace_grid"]["agree"], "trace grid disagrees with the image offset"
    assert all(ch["pass"] for ch in summ["frame_match"])
    assert summ["minisim"]["shift_rms_err_after_cal"][0] < 0.2 and summ["minisim"]["shift_rms_err_after_cal"][1] < 0.2
    assert pt.shape == (N, F, 25, 25) and pt.dtype == np.uint8
    assert lab["C"].shape == lab["hp_readout"].shape == lab["decalcion"].shape == (N, F)
    assert not {"valid", "frame_index", "lags"} & set(lab.files)
    assert lab["dark_frames"].tolist() == list(range(N_BLANK)) and summ["cells_kept"] == N
    assert summ["calibration_frames_used"] == N_CAL - N_BLANK and not summ["dropped_last_raw_frame"]
    st = summ["minisim_fit_stats"]
    print("stats:", {k: st[k] for k in ("noise", "cells", "events", "kinetics")})
    true_tau = -1 / np.log(0.95) / 29.78                                     # C decays x0.95 per frame: 0.65 s
    assert abs(st["noise"]["px_sd_median"] - 8) < 1.0                       # sensor noise sd 8 (rounded to uint8)
    assert st["cells"]["n_accepted"] == N and abs(st["kinetics"]["decay_tau_s"] - true_tau) < 0.15
    assert 0.25 < st["events"]["per_min_p25_p50_p75"][1] / (0.01 * 29.78 * 60) < 1.5   # spikes at 1% of frames
    # mu / sd come from the non-dark calibration frames only
    pt0 = np.asarray(pt[:, N_BLANK:N_CAL], np.float64)
    assert np.allclose(lab["mu"], pt0.mean((1, 2, 3)), rtol=1e-5)
    pk = np.array([np.unravel_index(np.argmax(f), f.shape) for f in lab["footprints"][:, 0]])
    assert (np.abs(pk.mean(0) - 12) < 0.6).all(), "footprint patches not centred"
    assert summ["baseline_median_r_with_C"]["decalcion"] > 0.7
    assert summ["baseline_median_r_with_C"]["hp_readout"] > 0.7
    return summ


def test_clean_session_passes(movie):
    check_clean(*movie)


def test_missing_last_frame_passes(movie):
    out, c, A, shifts = movie
    summ = mtd.build(session(out, c, A, shifts, c[:, :-1].copy()), out / "last", mtd.Config(n_cal=N_CAL))
    assert summ["dropped_last_raw_frame"] and summ["frames"] == F - 1
    assert all(ch["pass"] for ch in summ["frame_match"])
    assert np.load(out / "last" / "synth" / "patches.npy", mmap_mode="r").shape[1] == F - 1


def test_dropped_frame_short_C_is_rejected(movie):
    out, c, A, shifts = movie
    C = np.delete(c, DROP_AT, axis=1)                       # F - 1 rows: the last video frame gets dropped too
    with pytest.raises(mtd.SessionRejected, match="lag 0") as err:
        mtd.build(session(out, c, A, shifts, C), out / "short", mtd.Config(n_cal=N_CAL))
    chunks = err.value.details["chunks"]
    assert chunks[0]["pass"] and not chunks[1]["pass"] and not chunks[2]["pass"]
    assert not (out / "short" / "synth").exists()


def test_two_rows_short_is_rejected(movie):
    out, c, A, shifts = movie
    with pytest.raises(mtd.SessionRejected, match="rows"):
        mtd.build(session(out, c, A, shifts, c[:, :-2].copy()), out / "two", mtd.Config(n_cal=N_CAL))
    assert not (out / "two" / "synth").exists()


def test_dropped_frame_same_length_is_rejected(movie):
    out, c, A, shifts = movie
    C = np.concatenate([np.delete(c, DROP_AT, axis=1), c[:, -1:]], axis=1)   # F rows, shifted by 1 after DROP_AT
    with pytest.raises(mtd.SessionRejected, match="lag 0") as err:
        mtd.build(session(out, c, A, shifts, C), out / "shifted", mtd.Config(n_cal=N_CAL))
    chunks = err.value.details["chunks"]
    print("frame-match per chunk:", [(ch["chunk"], ch["pass"], ch["lag0_wins"]) for ch in chunks])
    assert chunks[0]["pass"] and not chunks[1]["pass"] and not chunks[2]["pass"]
    assert not (out / "shifted" / "synth").exists()


def test_frame_match_leaves_out_dark_start():
    """As in F06-S3, F12-S1 and F01-S3: our traces are 0 on the 4 dark leading frames and jump when
    the LED comes on. That one jump dominates chunk 0's correlations at every lag, so chunk 0 fails
    unless the dark frames (and the settling after them) are left out; the other chunks pass either way."""
    rng = np.random.default_rng(1)
    n, f, starts, dark = 60, 3000, [0, 1000, 2000], [0, 1, 2, 3]
    spikes = (rng.random((n, f)) < 0.01) * rng.uniform(1, 3, (n, f))
    C = np.stack([np.convolve(s, np.exp(-np.arange(90) / 30))[:f] for s in spikes]) + 0.02 * rng.normal(size=(n, f))
    x = 20 * C + rng.normal(0, 10, (n, f)) + 30000       # median lag-0 r about 0.3 per chunk, as in the real sessions
    x[:, dark] = 0                                       # the jump at frame 4 is far larger than any frame-to-frame change
    cfg = mtd.Config()
    ok, table = mtd.frame_match_check(C, x, starts, f, cfg)
    assert not ok and not table[0]["pass"] and table[1]["pass"] and table[2]["pass"]
    left_out = mtd.left_out_frames(dark, f, cfg.settle)
    assert left_out[:4 + cfg.settle].all() and not left_out[4 + cfg.settle:].any()
    ok, table = mtd.frame_match_check(C, x, starts, f, cfg, left_out)
    assert ok and all(min(ch["lag0_wins"].values()) > 0.95 for ch in table)
    assert table[0]["left_out"] > 0 and table[1]["left_out"] == table[2]["left_out"] == 0


if __name__ == "__main__":
    o = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "_synth_out"
    o.mkdir(parents=True, exist_ok=True)
    check_clean(o, *make_movie(o))
    print("CLEAN SESSION PASSED")
