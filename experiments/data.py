"""Data for the experiments: the converted sessions of patch_models.py, plus the real-time readouts as model inputs.

  add_readouts   s.tr (4, N, F): ROI average, ROI minus ring, DeCalciOn and the high-pass readout, each z-scored per
                 cell with its mean and sd over the non-dark calibration frames (so the inputs stay causal)
  load_sessions  converted sessions of some mice, with readouts
  Sampler        training batches like patch_models.Sampler, optionally with the readouts of the same windows
  BatchStream    endless batches from DataLoader worker processes, so batch gathering overlaps with the GPU step
"""
import os

import numpy as np
import torch

import patch_models as pm

READOUTS = ["roi", "ring", "decalcion", "hp"]
READOUT_NAMES = {"roi": "ROI average", "ring": "ROI minus ring", "decalcion": "DeCalciOn", "hp": "high-pass readout"}


def add_readouts(s):
    """Attach s.tr. ROI average and ROI minus ring are computed from the stored patches once and cached in the
    session folder (readouts.npz); DeCalciOn and the high-pass readout come from labels.npz."""
    f = s.folder / "readouts.npz"
    if f.exists():
        z = np.load(f)
        roi, ring = z["roi"], z["ring"]
    else:
        b = pm.baselines(s, np.arange(s.N))           # returns all four readouts; keep the two ROI ones, the other
                                                       # two are already stored in labels.npz
        roi, ring = b["ROI average"], b["ROI minus ring"]
        tmp = s.folder / f"readouts.{os.getpid()}.npz"
        np.savez(tmp, roi=roi, ring=ring)
        os.replace(tmp, f)
    raw = np.stack([roi, ring, s.decalcion.astype(np.float32), s.hp_readout.astype(np.float32)]).astype(np.float32)
    cal = np.zeros(s.F, bool)
    cal[:s.n_cal] = True
    cal &= ~s.dark
    m = raw[:, :, cal].mean(2, keepdims=True)
    sd = raw[:, :, cal].std(2, keepdims=True) + 1e-6
    s.tr = ((raw - m) / sd).astype(np.float32)
    return s


def load_sessions(root, mice):
    out = []
    for name in pm.sessions_for(root, mice):
        s = pm.SessionData(root / name)
        s.folder = root / name
        out.append(add_readouts(s))
    return out


class Sampler:
    """Random training windows over several sessions, weighted by cells x usable frames. Returns frames (or None),
    footprints (or None), readouts (B, length, n) for the indices in `readouts` (or None) and targets (B, length)."""

    def __init__(self, sessions, length, seed, frames=True, readouts=None):
        self.S, self.L, self.frames = sessions, length, frames
        self.tri = None if readouts is None else np.asarray(readouts)
        self.ends = [s.ok_ends(length) for s in sessions]
        w = np.array([s.N * len(e) for s, e in zip(sessions, self.ends)], float)
        self.p = w / w.sum()
        self.rng = np.random.default_rng(seed)

    def batch(self, size):
        which = self.rng.choice(len(self.S), size, p=self.p)
        X, FP, TR, Y = [], [], [], [] # patches, footprints, readouts, targets
        for i in np.unique(which):
            s, m = self.S[i], int((which == i).sum())
            n = self.rng.integers(0, s.N, m)
            t = self.ends[i][self.rng.integers(0, len(self.ends[i]), m)]
            idx = t[:, None] - np.arange(self.L - 1, -1, -1)
            if self.frames:
                x, fp = s.windows(n, t, self.L)
                X.append(x)
                FP.append(fp)
            if self.tri is not None:
                TR.append(np.transpose(s.tr[self.tri[:, None, None], n[None, :, None], idx[None]], (1, 2, 0)))
            Y.append(s.Y[n[:, None], idx])
        cat = lambda a: torch.from_numpy(np.concatenate(a).astype(np.float32)) if a else None  # noqa: E731
        return cat(X), cat(FP), cat(TR), cat(Y)


class BatchStream(torch.utils.data.IterableDataset):
    """Endless batches of one Sampler per DataLoader worker (worker w uses seed * 1000 + w)."""

    def __init__(self, sessions, length, seed, frames, readouts, batch):
        self.args = (sessions, length, frames, readouts)
        self.seed, self.batch = seed, batch

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        S, L, frames, readouts = self.args
        smp = Sampler(S, L, seed=self.seed * 1000 + wid, frames=frames, readouts=readouts)
        while True:
            yield smp.batch(self.batch)
