"""The models, behind one interface: model(frames, footprints, readouts, state) -> (output, state).

  CNN           the patch CNN of patch_models.py (PatchCNN, unchanged): a window of the last T frames in, one value out
  GRU           the patch GRU of patch_models.py (PatchGRU, unchanged): one frame at a time, with a running memory
  TraceCleaner  a GRU on the neuron's readouts (one number each per frame), no pixels
  Hybrid        the patch GRU's per-frame encoder with the readouts appended to its output, then a GRU
  Transformer   the patch GRU's per-frame encoder, then a causal Transformer over the encoded frames instead of a GRU
  build(cfg)    the model of a run config (experiments/configs.py); KIND says how predict() feeds it

The attribute names match the trained checkpoints in experiments/checkpoints, so they load with load_state_dict.
"""
import torch
import torch.nn as nn
import torch.nn.functional as Fn

import patch_models as pm

from .data import READOUTS

K = pm.K
# how predict() feeds each architecture: a window of frames per output, frames one at a time with a carried state,
# the readouts only (no frames), or a left context of frames (the Transformer: no state, a fixed receptive field)
KIND = {"cnn": "window", "gru": "state", "hybrid": "state", "cleaner": "readouts", "tfm": "ctx"}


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


class Block(nn.Module):
    """Pre-norm Transformer block: masked self-attention and an MLP, each with a residual connection."""

    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.h = heads

    def forward(self, y, mask):
        b, L, d = y.shape
        q, k, v = self.qkv(self.n1(y)).reshape(b, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = Fn.scaled_dot_product_attention(q, k, v, attn_mask=mask[None])
        y = y + self.o(a.transpose(1, 2).reshape(b, L, d))
        return y + self.mlp(self.n2(y))


class CausalTransformer(nn.Module):
    """Self-attention over the last ctx frames only (causal and banded), with a learned bias per head and distance."""

    def __init__(self, d_in, d, heads=4, layers=2, ctx=32):
        super().__init__()
        self.inp = nn.Linear(d_in, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.rel = nn.Parameter(torch.zeros(heads, ctx))
        self.norm = nn.LayerNorm(d)
        # each layer looks ctx - 1 frames back, and the layers stack: an output depends on the last rf frames
        self.ctx, self.rf = ctx, layers * (ctx - 1) + 1

    def mask(self, L, device):
        i = torch.arange(L, device=device)
        dist = i[:, None] - i[None, :]
        ok = (dist >= 0) & (dist < self.ctx)
        return self.rel[:, dist.clamp(0, self.ctx - 1)].masked_fill(~ok, float("-inf"))

    def forward(self, z):
        y = self.inp(z)
        m = self.mask(y.shape[1], y.device)
        for blk in self.blocks:
            y = blk(y, m)
        return self.norm(y)


class Transformer(nn.Module):
    """The patch GRU's per-frame encoder on (frame, own footprint, neighbours' footprints), then a causal Transformer
    over the encoded frames in place of the GRU. No carried state: each output depends on the last core.rf frames."""

    def __init__(self, width=16, hidden=64, heads=4, layers=2, ctx=32):
        super().__init__()
        self.enc = encoder(3, width, hidden)
        self.core = CausalTransformer(hidden, hidden, heads, layers, ctx)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x=None, fp=None, tr=None, h=None):
        b, L = x.shape[:2]
        z = torch.cat([x[:, :, None], fp[:, None].expand(b, L, 2, K, K)], 2)
        z = self.enc(z.reshape(b * L, 3, K, K)).reshape(b, L, -1)
        return self.head(self.core(z)).squeeze(-1), None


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
    if a == "tfm":
        return Transformer(cfg.get("width", 16), cfg.get("hidden", 64), cfg.get("heads", 4), cfg.get("layers", 2), cfg.get("ctx", 32))
    raise ValueError(f"unknown arch {a!r}")


def readout_index(cfg):
    """Indices into s.tr of the readouts a run uses (None for the pixel-only models)."""
    if cfg["arch"] in ("cleaner", "hybrid"):
        return [READOUTS.index(t) for t in cfg["readouts"]]
    return None


def n_params(model):
    return sum(p.numel() for p in model.parameters())
