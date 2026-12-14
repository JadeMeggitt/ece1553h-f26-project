"""Cut the small data sample that demo.ipynb runs on (no download needed):

    python -m experiments.demo_sample --data train_data        # writes experiments/demo/demo_sample.npz

8 neurons of one test session, chosen evenly across the test r of configs.DEMO_MODEL (5th to 95th percentile, so the sample
is neither the easiest nor the hardest neurons), over 3,400 frames: the last 200 calibration frames, which only warm
the models up, then 3,200 frames (107 s) that are scored. A shorter window gives noisy r, because some neurons barely
fire in it. The readouts are stored already z-scored with the full session's calibration statistics, exactly as the
models saw them.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import patch_models as pm

from . import configs
from .data import add_readouts

EXP = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=EXP.parent / "train_data")
    ap.add_argument("--session", default="sub-F20_ses-CPFE-F20-S1")
    ap.add_argument("--neurons", type=int, default=8)
    ap.add_argument("--warm", type=int, default=200)
    ap.add_argument("--scored", type=int, default=3200)
    a = ap.parse_args()
    s = pm.SessionData(a.data / a.session)
    s.folder = a.data / a.session
    add_readouts(s)
    r = np.array([np.nan if v is None else v for v in
                  json.loads((EXP / "results" / f"{configs.DEMO_MODEL}_s0.json").read_text())["test"]["cells"][a.session]])
    order = np.argsort(np.where(np.isnan(r), -1, r))
    cells = np.sort(order[np.round(np.linspace(0.05, 0.95, a.neurons) * (len(order) - 1)).astype(int)])
    t0, t1 = s.n_cal - a.warm, s.n_cal + a.scored
    out = EXP / "demo"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "demo_sample.npz", session=a.session, cells=cells, first_frame=t0, n_warm=a.warm, fps=s.fps,
                        patches=np.asarray(s.patches[cells, t0:t1]), fp=s.fp[cells], mu=s.mu[cells], sd=s.sd[cells],
                        C=s.C[cells, t0:t1].astype(np.float32), Y=s.Y[cells, t0:t1].astype(np.float32),
                        tr=s.tr[:, cells, t0:t1], dark=s.dark[t0:t1])
    print(f"wrote {out / 'demo_sample.npz'}: {len(cells)} neurons x {t1 - t0} frames, "
          f"{(out / 'demo_sample.npz').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
