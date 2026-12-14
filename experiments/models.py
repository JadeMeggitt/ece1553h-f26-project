"""The models, behind one interface: model(frames, footprints, readouts, state) -> (output, state).

  CNN           the patch CNN of patch_models.py (PatchCNN, unchanged): a window of the last T frames in, one value out
  GRU           the patch GRU of patch_models.py (PatchGRU, unchanged): one frame at a time, with a running memory
  TraceCleaner  a GRU on the neuron's readouts (one number each per frame), no pixels
  Hybrid        the patch GRU's per-frame encoder with the readouts appended to its output, then a GRU
  build(cfg)    the model of a run config (experiments/configs.py); KIND says how predict() feeds it

The attribute names match the trained checkpoints in experiments/checkpoints, so they load with load_state_dict.
"""
import torch
import torch.nn as nn

import patch_models as pm

from .data import READOUTS

K = pm.K
# how predict() feeds each architecture: a window of frames per output, frames one at a time with a carried state,
# or the readouts only (no frames)
KIND = {"cnn": "window", "gru": "state", "hybrid": "state", "cleaner": "readouts"}


def encoder(in_ch, width, out):
    """PatchGRU's per-frame encoder for any number of input channels."""
    return nn.Sequential(nn.Conv2d(in_ch, width, 3, padding=1), nn.ReLU(), nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
                         nn.AdaptiveAvgPool2d(5), nn.Flatten(), nn.Linear(width * 25, out), nn.ReLU())


class CNN(nn.Module):
    """patch_models.PatchCNN: a window of T frames in, the value at the window's last frame out."""

    def __init__(self, t=pm.T, width=32):
        super().__init__()
        self.net = pm.PatchCNN(t=t, width=width)

    def forward(self, x=None, fp=None, tr=None, h=None):
        return self.net(x, fp), None


class GRU(nn.Module):
    """patch_models.PatchGRU."""

    def __init__(self, width=16, hidden=64):
        super().__init__()
        self.net = pm.PatchGRU(width=width, hidden=hidden)

    def forward(self, x=None, fp=None, tr=None, h=None):
        return self.net(x, fp, h)


class TraceCleaner(nn.Module):
    """The trace cleaner: only the neuron's z-scored readouts (no pixels), one frame at a time, through a GRU."""

    def __init__(self, n_in, hidden=64):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_in, 32), nn.ReLU())
        self.gru = nn.GRU(32, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x=None, fp=None, tr=None, h=None):
        out, h = self.gru(self.inp(tr), h)
        return self.head(out).squeeze(-1), h


class Hybrid(nn.Module):
    """The patch GRU's per-frame encoder on (frame, own footprint, neighbours' footprints), with the neuron's readouts
    appended to its frame summary, then a GRU."""

    def __init__(self, n_readouts, width=16, hidden=64):
        super().__init__()
        self.enc = encoder(3, width, hidden)
        self.core = nn.GRU(hidden + n_readouts, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x=None, fp=None, tr=None, h=None):
        b, L = x.shape[:2]
        z = torch.cat([x[:, :, None], fp[:, None].expand(b, L, 2, K, K)], 2)
        z = self.enc(z.reshape(b * L, 3, K, K)).reshape(b, L, -1)
        out, h = self.core(torch.cat([z, tr], -1), h)
        return self.head(out).squeeze(-1), h


def build(cfg):
    """The model of a run config."""
    a = cfg["arch"]
    if a == "cnn":
        return CNN(t=cfg.get("length", pm.T), width=cfg.get("width", 32))
    if a == "gru":
        return GRU(width=cfg.get("width", 16), hidden=cfg.get("hidden", 64))
    if a == "cleaner":
        return TraceCleaner(len(cfg["readouts"]), cfg.get("hidden", 64))
    if a == "hybrid":
        return Hybrid(len(cfg["readouts"]), cfg.get("width", 16), cfg.get("hidden", 64))
    raise ValueError(f"unknown arch {a!r}")


def readout_index(cfg):
    """Indices into s.tr of the readouts a run uses (None for the pixel-only models)."""
    if cfg["arch"] in ("cleaner", "hybrid"):
        return [READOUTS.index(t) for t in cfg["readouts"]]
    return None


def n_params(model):
    return sum(p.numel() for p in model.parameters())
