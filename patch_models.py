"""Patch models for real-time neuron extraction (design in CLAUDE.md, "Models").

  data        load_split, sessions_for, stage_sessions (Drive -> local disk, with a free-space check),
              SessionData (memory-mapped patches + labels of one session), Sampler (training batches)
  models      PatchCNN (T frames + 2 footprint channels as input channels), PatchGRU (per-frame encoder
              on 3 channels: frame, own footprint, neighbours; a GRU over time)
  training    TrainConfig, train (validation score = median r on fixed validation cells; best.pt on
              improvement, last.pt every few minutes and at the end; resumes from last.pt),
              load_checkpoint
  evaluation  predict_session (offline, from stored patches), baselines (ROI average, ROI minus ring,
              DeCalciOn, high-pass readout), onset_latency (matched false-alarm rate), evaluate
  live        OnlineExtractor (raw frame -> CausalRegistrar with the session's saved reference ->
              patches -> model), live_loop (ms per frame for every method on one session)

All scores use frames after the calibration period only, and the same cells for every method.
"""
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from causal_registration import CausalRegistrar, cut_patches, highpass

T, K = 30, 25           # history (about 1 s at 29.78 fps) and patch size
CHANNELS = ["frame t-29 .. frame t, each (patch - mu) / sd", "own footprint (peak 1)", "neighbours' footprints (sum, same scale)"]
NORMALISATION = ("frame channels: (patch - mu) / sd per cell, mu and sd over the non-dark calibration frames; "
                 "footprint channels as stored (own at peak 1); target Y = C / p99 per cell")


# ============================================================================ data

def mouse_of(session):
    """'sub-F30_ses-CPFE-F30-S1' -> 'F30'; 'minisim_seed3' -> 'seed3'."""
    return session.removeprefix("sub-").split("_")[0] if session.startswith("sub-") else session.removeprefix("minisim_")


def load_split(train_root, fallback=None):
    """The split actually converted (train_root/_split.json, with replacements) or split.json."""
    p = Path(train_root) / "_split.json"
    if p.exists():
        return json.loads(p.read_text())["split"]
    return json.loads(Path(fallback or "split.json").read_text())["split"]


def sessions_for(root, mice):
    """Converted session folders (summary.json present) of the given mice, sorted."""
    return sorted(p.name for p in Path(root).iterdir() if (p / "summary.json").exists() and mouse_of(p.name) in set(mice))


def stage_sessions(src_root, dst_root, sessions, margin_gb=2.0, log=print):
    """Copy session folders from src_root (Drive) to dst_root (local disk) so training never reads
    from Drive. Checks free space first; files already there with the same size are skipped."""
    dst_root = Path(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)
    out = []
    for s in sessions:
        src, dst = Path(src_root) / s, dst_root / s
        files = [f for f in ("patches.npy", "labels.npz", "summary.json") if (src / f).exists()]
        todo = [f for f in files if not ((dst / f).exists() and (dst / f).stat().st_size == (src / f).stat().st_size)]
        need = sum((src / f).stat().st_size for f in todo)
        free = shutil.disk_usage(dst_root).free
        if need + margin_gb * 1e9 > free:
            raise OSError(f"{s}: needs {need / 1e9:.1f} GB (+{margin_gb} GB margin) but {free / 1e9:.1f} GB is free on {dst_root}")
        dst.mkdir(exist_ok=True)
        for f in todo:                                  # summary.json last, so a partial copy isn't 'done'
            shutil.copyfile(src / f, dst / (f + ".copying"))
            (dst / (f + ".copying")).replace(dst / f)
        if todo:
            log(f"  staged {s}: {need / 1e9:.2f} GB")
        out.append(dst)
    return out


class SessionData:
    """One converted session: memory-mapped patches (N, F, K, K) uint8 and its labels."""

    def __init__(self, folder):
        folder = Path(folder)
        self.name = folder.name
        lab = np.load(folder / "labels.npz")
        self.patches = np.load(folder / "patches.npy", mmap_mode="r")
        self.N, self.F = lab["Y"].shape
        self.mu = lab["mu"].astype(np.float32)
        self.sd = np.maximum(lab["sd"], 1e-3).astype(np.float32)
        self.fp = lab["footprints"].astype(np.float32)
        self.Y, self.C = lab["Y"], lab["C"]
        self.events, self.has_events = lab["events"], lab["has_events"].astype(bool)
        self.decalcion, self.hp_readout = lab["decalcion"], lab["hp_readout"]
        self.n_cal, self.fps = int(lab["n_cal"]), float(lab["fps"])
        self.timestamps = lab["timestamps"]
        self.reference, self.reg_mask, self.centres = lab["reference"], lab["reg_mask"], lab["centres"]
        self.dark = np.zeros(self.F, bool)
        if "dark_frames" in lab.files:
            self.dark[lab["dark_frames"]] = True
        fm = lab["frame_mean"] if "frame_mean" in lab.files else None
        self.dark_thr = 0.2 * float(np.median(fm[:self.n_cal][~self.dark[:self.n_cal]])) if fm is not None else 0.0
        self.source = str(lab["source"])

    def ok_ends(self, length):
        """End frames t whose window [t - length + 1, t] has no dark frame."""
        bad = np.convolve(self.dark.astype(int), np.ones(length, int))[:self.F] > 0
        ok = ~bad
        ok[:length - 1] = False
        return np.flatnonzero(ok)

    def windows(self, n, t, length):
        """Normalised frames (B, length, K, K) ending at t for cells n, plus their footprints (B, 2, K, K)."""
        idx = t[:, None] - np.arange(length - 1, -1, -1)
        x = self.patches[n[:, None], idx].astype(np.float32)
        x = (x - self.mu[n, None, None, None]) / self.sd[n, None, None, None]
        return x, self.fp[n]


class Sampler:
    """Random training batches over several sessions, weighted by cells x usable frames."""

    def __init__(self, sessions, length, seed=0):
        self.sessions, self.length = sessions, length
        self.ends = [s.ok_ends(length) for s in sessions]
        w = np.array([s.N * len(e) for s, e in zip(sessions, self.ends, strict=True)], float)
        self.p = w / w.sum()
        self.rng = np.random.default_rng(seed)

    def batch(self, size):
        which = self.rng.choice(len(self.sessions), size, p=self.p)
        xs, fps, ys = [], [], []
        for i in np.unique(which):
            s, m = self.sessions[i], int((which == i).sum())
            n = self.rng.integers(0, s.N, m)
            t = self.ends[i][self.rng.integers(0, len(self.ends[i]), m)]
            x, fp = s.windows(n, t, self.length)
            xs.append(x)
            fps.append(fp)
            ys.append(s.Y[n[:, None], t[:, None] - np.arange(self.length - 1, -1, -1)])
        return (torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(fps)),
                torch.from_numpy(np.concatenate(ys).astype(np.float32)))


# ============================================================================ models

class PatchCNN(nn.Module):
    """In: frames (B, T, K, K) and footprints (B, 2, K, K) -> T + 2 input channels. Out: (B,), activity now."""

    def __init__(self, t=T, width=32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(t + 2, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(5),                    # coarse layout: centre vs edges, any K
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(width * 25, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, frames, fp):
        return self.head(self.features(torch.cat([frames, fp], 1))).squeeze(-1)


class PatchGRU(nn.Module):
    """Per-frame encoder on 3 channels (frame, own, neighbours), then a GRU over time.
    In: frames (B, L, K, K), footprints (B, 2, K, K), optional state (1, B, hidden). Out: (B, L), state."""

    def __init__(self, width=16, hidden=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(5), nn.Flatten(),
            nn.Linear(width * 25, hidden), nn.ReLU(),
        )
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, frames, fp, h=None):
        b, length, k, _ = frames.shape
        x = torch.cat([frames.reshape(b, length, 1, k, k), fp[:, None].expand(b, length, 2, k, k)], 2)
        z = self.encoder(x.reshape(b * length, 3, k, k)).reshape(b, length, -1)
        out, h = self.gru(z, h)
        return self.head(out).squeeze(-1), h


# ============================================================================ training

@dataclass
class TrainConfig:
    model: str = "cnn"            # "cnn" or "gru"
    steps: int = 20000
    batch: int = 256              # CNN samples per step; the GRU uses gru_batch sequences
    gru_batch: int = 32
    seq_len: int = 60             # GRU training sequences
    warmup: int = 20              # GRU: frames that only warm up the state
    lr: float = 1e-3
    width: int = 32
    hidden: int = 64
    val_cells: int = 64           # validation: up to this many cells per validation session ...
    val_frames: int = 3000        # ... over this many frames after calibration
    val_every: int = 500          # steps between validation scores
    ckpt_every_s: float = 180.0   # seconds between last.pt saves
    seed: int = 0


def make_model(cfg):
    return PatchCNN(width=cfg.width) if cfg.model == "cnn" else PatchGRU(width=cfg.width // 2, hidden=cfg.hidden)


def settings_dict(cfg, split, train_names, val_names):
    return {"model": cfg.model, "T": T, "K": K, "channels": CHANNELS if cfg.model == "cnn" else CHANNELS[1:] + ["one frame at a time"],
            "input_channels": T + 2 if cfg.model == "cnn" else 3, "normalisation": NORMALISATION, "split": split,
            "train_sessions": train_names, "val_sessions": val_names, "config": asdict(cfg)}


def save_checkpoint(path, model, opt, step, settings, history, best):
    tmp = Path(str(path) + ".tmp")
    torch.save({"state_dict": model.state_dict(), "optimizer": opt.state_dict() if opt else None, "step": step,
                "settings": settings, "history": history, "best_val": best}, tmp)
    tmp.replace(path)


def load_checkpoint(path, device="cpu"):
    """Model (eval mode) and its saved settings, for evaluation without retraining."""
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = TrainConfig(**ck["settings"]["config"])
    model = make_model(cfg).to(device)
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck


def validation_set(sessions, cfg, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for s in sessions:
        cells = np.sort(rng.choice(s.N, min(cfg.val_cells, s.N), replace=False))
        out.append((s, cells, s.n_cal, min(s.n_cal + cfg.val_frames, s.F)))
    return out


def validate(model, vset, device):
    rs = []
    for s, cells, t0, t1 in vset:
        pred = predict_session(model, s, cells, t0, t1, device)
        rs.append(corr_rows(pred, s.Y[cells, t0:t1]))
    return float(np.nanmedian(np.concatenate(rs)))


def train(cfg, train_sessions, val_sessions, ckpt_dir, split, device=None, log=print):
    """Train one model. Saves ckpt_dir/last.pt every cfg.ckpt_every_s and at the end, and
    ckpt_dir/best.pt whenever the validation score improves; resumes from last.pt if present."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    model = make_model(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    settings = settings_dict(cfg, split, [s.name for s in train_sessions], [s.name for s in val_sessions])
    step, history, best = 0, [], -np.inf
    if (ckpt_dir / "last.pt").exists():
        ck = torch.load(ckpt_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optimizer"])
        step, history, best = ck["step"], ck["history"], ck["best_val"]
        log(f"resumed from step {step} (best validation r {best:.3f})")
    length = T if cfg.model == "cnn" else cfg.seq_len
    sampler = Sampler(train_sessions, length, seed=cfg.seed + step)
    vset = validation_set(val_sessions, cfg)
    t_last, t0, losses = time.time(), time.time(), []
    while step < cfg.steps:
        model.train()
        if cfg.model == "cnn":
            x, fp, y = sampler.batch(cfg.batch)
            loss = Fn.mse_loss(model(x.to(device), fp.to(device)), y[:, -1].to(device))
        else:
            x, fp, y = sampler.batch(cfg.gru_batch)
            pred, _ = model(x.to(device), fp.to(device))
            loss = Fn.mse_loss(pred[:, cfg.warmup:], y[:, cfg.warmup:].to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        losses.append(loss.item())
        if step % cfg.val_every == 0 or step == cfg.steps:
            model.eval()
            score = validate(model, vset, device)
            history.append({"step": step, "train_loss": float(np.mean(losses)), "val_median_r": score,
                            "minutes": round((time.time() - t0) / 60, 2)})
            losses = []
            log(f"  step {step}: train loss {history[-1]['train_loss']:.4f}, validation median r {score:.3f}")
            if score > best:
                best = score
                save_checkpoint(ckpt_dir / "best.pt", model, None, step, settings, history, best)
        if time.time() - t_last > cfg.ckpt_every_s or step == cfg.steps:
            save_checkpoint(ckpt_dir / "last.pt", model, opt, step, settings, history, best)
            t_last = time.time()
    return model.eval(), history


# ============================================================================ evaluation

def corr_rows(a, b):
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


@torch.no_grad()
def predict_session(model, s, cells, t0, t1, device="cpu", cell_block=32, block=128):
    """Model outputs (len(cells), t1 - t0) from the stored patches, frame by frame as the online
    extractor would produce them (the CNN sees frames t-T+1..t; the GRU runs from frame t0 - 60
    to warm up). Cells go cell_block at a time and frames block at a time, so memory stays at a few
    hundred MB. Dark frames give the previous output."""
    model.eval()
    cells = np.asarray(cells)
    out = np.zeros((len(cells), t1 - t0), np.float32)
    for c0 in range(0, len(cells), cell_block):
        cb = cells[c0:c0 + cell_block]
        fp = torch.from_numpy(s.fp[cb]).to(device)
        mu, sd = s.mu[cb, None, None, None], s.sd[cb, None, None, None]
        if isinstance(model, PatchCNN):
            lo = max(t0 - T + 1, 0)
            P = torch.from_numpy((s.patches[cb, lo:t1].astype(np.float32) - mu) / sd).to(device)
            for a in range(t0, t1, block):
                b = min(a + block, t1)
                ts_ok = np.maximum(np.arange(a, b), T - 1)          # the first T - 1 frames reuse the first full window
                idx = torch.from_numpy(ts_ok[:, None] - np.arange(T - 1, -1, -1) - lo).to(device)   # (nt, T)
                x = P[:, idx]                                                    # (n, nt, T, K, K)
                n, nt = x.shape[:2]
                y = model(x.reshape(n * nt, T, K, K), fp.repeat_interleave(nt, 0)).reshape(n, nt)
                out[c0:c0 + len(cb), a - t0:b - t0] = y.cpu().numpy()
        else:
            h, start = None, max(t0 - 60, 0)
            for a in range(start, t1, block):
                b = min(a + block, t1)
                x = torch.from_numpy((s.patches[cb, a:b].astype(np.float32) - mu) / sd).to(device)
                y, h = model(x, fp, h)
                y = y.cpu().numpy()
                lo = max(a, t0)
                if b > lo:
                    out[c0:c0 + len(cb), lo - t0:b - t0] = y[:, lo - a:]
    dark = s.dark[t0:t1]
    for j in np.flatnonzero(dark):                                              # hold the last output
        out[:, j] = out[:, j - 1] if j else 0
    return out


def baselines(s, cells, half=3, ring=4):
    """Non-learned real-time baselines for the given cells, (len(cells), F) each: ROI average (central
    7 x 7 pixels of the registered patch), ROI minus ring (minus the patch's outer 4-pixel ring),
    DeCalciOn and the high-pass readout (both computed during the conversion)."""
    c = K // 2
    ring_mask = np.ones((K, K), bool)
    ring_mask[ring:-ring, ring:-ring] = False
    roi, rr = np.zeros((len(cells), s.F), np.float32), np.zeros((len(cells), s.F), np.float32)
    for j, n in enumerate(cells):
        p = np.asarray(s.patches[n], np.float32)                                # (F, K, K)
        roi[j] = p[:, c - half:c + half + 1, c - half:c + half + 1].mean((1, 2))
        rr[j] = roi[j] - p[:, ring_mask].mean(1)
    return {"ROI average": roi, "ROI minus ring": rr, "DeCalciOn": s.decalcion[cells], "high-pass readout": s.hp_readout[cells]}


def reference_onsets(events, source, fps, gap_s=0.5):
    """Reference onsets per cell: DRIADA events (already onsets) for real data; for MiniSim, true
    spikes with no spike in the gap_s before (the start of each burst)."""
    out = []
    for e in events:
        on = np.flatnonzero(e > 0)
        if source == "minisim" and on.size:
            on = on[np.r_[True, np.diff(on) > gap_s * fps]]
        out.append(on)
    return out


def onset_latency(traces, onsets, s, t0, fa_per_min=1.0, early=3, late=30, refractory_s=0.5, rise_lag=5):
    """Onset latency at a matched false-alarm rate. The detector reads each trace's rise over the
    last rise_lag frames, x[t] - x[t - rise_lag] (causal; 0 reads the level instead), normalised
    with the calibration frames (median and MAD). A detection is an upward crossing of one global
    threshold (then refractory_s of silence), a reference onset is hit by the first detection from
    `early` frames before to `late` frames after it, and unmatched detections are false alarms.
    The threshold is the lowest whose pooled false-alarm rate is at most fa_per_min per
    cell-minute. Returns hit rate, latency (ms, from the timestamps) and threshold, on frames >= t0.
    A rise detector, because DRIADA marks about 6 onsets per cell-minute, many during ongoing
    transients, which a level threshold cannot separate (on F30-S1 even C itself hit 6% of them at
    0.5 false alarms per minute with a level threshold)."""
    traces = np.asarray(traces, np.float64)
    if rise_lag:
        r = np.zeros_like(traces)
        r[:, rise_lag:] = traces[:, rise_lag:] - traces[:, :-rise_lag]
        traces = r
    cal = slice(0, t0)
    z = []
    for x in traces:
        base = x[cal][~s.dark[cal]]
        med = np.median(base)
        mad = 1.4826 * np.median(np.abs(base - med)) + 1e-9
        z.append((x - med) / mad)
    z = np.asarray(z)
    minutes = (s.F - t0) / s.fps / 60 * len(traces)
    ref = int(round(refractory_s * s.fps))

    def detect(th):
        hits, lat, fa = 0, [], 0
        for zi, on in zip(z, onsets, strict=True):
            above = zi[t0:] > th
            cross = np.flatnonzero(above[1:] & ~above[:-1]) + 1 + t0
            det, last = [], -10 ** 9
            for d in cross:
                if d - last >= ref:
                    det.append(d)
                    last = d
            det = np.array(det, int)
            used = np.zeros(det.size, bool)
            for e in on[on >= t0]:
                m = np.flatnonzero(~used & (det >= e - early) & (det <= e + late))
                if m.size:
                    used[m[0]] = True
                    hits += 1
                    lat.append((s.timestamps[det[m[0]]] - s.timestamps[e]) * 1e3)
            fa += int((~used).sum())
        return hits, lat, fa

    n_ref = int(sum((on >= t0).sum() for on in onsets))
    lo, hi = 0.0, float(np.percentile(z[:, t0:], 99.9)) + 1
    for _ in range(40):                                  # bisection: FA rate falls as the threshold rises
        mid = (lo + hi) / 2
        if detect(mid)[2] / minutes > fa_per_min:
            lo = mid
        else:
            hi = mid
    hits, lat, fa = detect(hi)
    return {"threshold_z": round(hi, 3), "false_alarms_per_min": round(fa / minutes, 3), "reference_onsets": n_ref,
            "hit_rate": round(hits / max(n_ref, 1), 3),
            "latency_ms_median": round(float(np.median(lat)), 1) if lat else None,
            "latency_ms_p25_p75": [round(float(v), 1) for v in np.percentile(lat, [25, 75])] if lat else None}


def evaluate(s, models, device="cpu", fa_per_min=1.0, cells=None):
    """Every method on one session, frames after calibration only, the same cells for all:
    median r with C (and p25 / p75), onset latency at fa_per_min false alarms per cell-minute.
    'C (oracle)' runs the latency metric on the target itself: the ceiling for the hit rate."""
    cells = np.arange(s.N) if cells is None else np.asarray(cells)
    t0 = s.n_cal
    traces = {name: predict_session(m, s, cells, 0, s.F, device) for name, m in models.items()}
    traces.update(baselines(s, cells))
    traces["C (oracle)"] = s.C[cells].astype(np.float32)
    onsets = reference_onsets(s.events[cells], s.source, s.fps)
    with_events = np.flatnonzero(s.has_events[cells])
    rows = {}
    for name, x in traces.items():
        r = corr_rows(x[:, t0:], s.C[cells, t0:])
        lat = onset_latency(x[with_events], [onsets[i] for i in with_events], s, t0, fa_per_min)
        rows[name] = {"median_r": round(float(np.nanmedian(r)), 3),
                      "r_p25_p75": [round(float(v), 3) for v in np.nanpercentile(r, [25, 75])], **lat}
    return {"session": s.name, "cells": int(len(cells)), "frames_scored": int(s.F - t0), "methods": rows}, traces


# ============================================================================ live

class OnlineExtractor:
    """The live loop for one session: raw frame -> CausalRegistrar with the session's saved
    reference -> 25 x 25 patches (rounded to uint8, as in training) -> normalise -> model. Dark
    frames (below the session's threshold) are skipped and repeat the last output."""

    def __init__(self, model, s, device="cpu", max_shift=35):
        self.model, self.device = model.eval(), device
        self.reg = CausalRegistrar(s.reference.shape, mask=s.reg_mask, max_shift=max_shift).load_reference(s.reference)
        self.centres, self.dark_thr = s.centres, s.dark_thr
        self.mu = torch.from_numpy(s.mu)[:, None, None].to(device)
        self.sd = torch.from_numpy(s.sd)[:, None, None].to(device)
        self.fp = torch.from_numpy(s.fp).to(device)
        n = len(self.centres)
        self.history = torch.zeros(n, T, K, K, device=device) if isinstance(model, PatchCNN) else None
        self.h, self.last = None, torch.zeros(n, device=device)

    def patches(self, frame):
        rf, _ = self.reg.register(frame)
        return rf, np.clip(np.rint(cut_patches(rf, self.centres, K)), 0, 255).astype(np.float32)

    @torch.no_grad()
    def step(self, frame, cut=None):
        """One frame -> (N,) outputs. `cut` = (registered frame, patches) to share registration."""
        if frame.mean() < self.dark_thr:
            return self.last
        _, p = cut if cut is not None else self.patches(frame)
        p = (torch.from_numpy(p).to(self.device) - self.mu) / self.sd
        if self.history is not None:
            self.history = torch.roll(self.history, -1, dims=1)
            self.history[:, -1] = p
            self.last = self.model(self.history, self.fp)
        else:
            y, self.h = self.model(p[:, None], self.fp, self.h)
            self.last = y[:, 0]
        return self.last


def live_loop(movie_path, s, models, device="cpu", frames=None, decalcion_open=19, thr=0.3, g=4, log=print):
    """Run the full live loop on a session's raw movie (F, H, W) uint8 and time it. Registration and
    patch cutting are shared and timed once per frame; each method's own work is timed on top.
    Returns ms per frame (median, p99, max) per method, and the outputs for comparison with the
    offline predictions."""
    movie = np.load(movie_path, mmap_mode="r")
    F = min(len(movie), s.F) if frames is None else min(frames, s.F)
    ext = {name: OnlineExtractor(m, s, device) for name, m in models.items()}
    shared = OnlineExtractor(next(iter(models.values())), s, device) if models else None
    own = s.fp[:, 0]
    w_hp = own / own.sum((1, 2), keepdims=True)
    m_dec = (own > thr).astype(np.float32)
    m_dec /= m_dec.sum((1, 2), keepdims=True)
    c, half, ring = K // 2, 3, 4
    ring_mask = np.ones((K, K), bool)
    ring_mask[ring:-ring, ring:-ring] = False
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (decalcion_open, decalcion_open))
    names = ["register + cut", *models, "ROI average", "ROI minus ring", "DeCalciOn", "high-pass readout"]
    ms = {k: [] for k in names}
    outs = {k: np.zeros((s.N, F), np.float32) for k in names[1:]}
    for t in range(F):
        frame = np.asarray(movie[t])
        if frame.mean() < s.dark_thr:
            continue
        a = time.perf_counter()
        rf, p = shared.patches(frame)
        ms["register + cut"].append(time.perf_counter() - a)
        for name, e in ext.items():
            a = time.perf_counter()
            y = e.step(frame, cut=(rf, p))
            if device != "cpu":
                torch.cuda.synchronize()
            ms[name].append(time.perf_counter() - a)
            outs[name][:, t] = y.cpu().numpy()
        a = time.perf_counter()
        roi = p[:, c - half:c + half + 1, c - half:c + half + 1].mean((1, 2))
        ms["ROI average"].append(time.perf_counter() - a)
        outs["ROI average"][:, t] = roi
        a = time.perf_counter()
        outs["ROI minus ring"][:, t] = roi - p[:, ring_mask].mean(1)
        ms["ROI minus ring"].append(time.perf_counter() - a)
        a = time.perf_counter()
        sm = cv2.blur(rf, (3, 3))
        bg = sm - cv2.morphologyEx(sm, cv2.MORPH_OPEN, ker)
        outs["DeCalciOn"][:, t] = (cut_patches(bg, s.centres, K) * m_dec).sum((1, 2))
        ms["DeCalciOn"].append(time.perf_counter() - a)
        a = time.perf_counter()
        outs["high-pass readout"][:, t] = (cut_patches(highpass(rf, g), s.centres, K) * w_hp).sum((1, 2))
        ms["high-pass readout"].append(time.perf_counter() - a)
    reg = 1e3 * np.array(ms["register + cut"])
    table = {"register + cut": [round(float(v), 2) for v in (np.median(reg), np.percentile(reg, 99), reg.max())]}
    for k in names[1:]:
        tot = reg + 1e3 * np.array(ms[k])                       # the full loop for this method
        table[k] = [round(float(v), 2) for v in (np.median(tot), np.percentile(tot, 99), tot.max())]
    log(f"live loop over {F} frames ({s.N} cells), ms per frame [median, p99, max], registration included:")
    for k, v in table.items():
        log(f"  {k:<20} {v}")
    return table, outs
