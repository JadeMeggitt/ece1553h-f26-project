"""Training, prediction and scoring for the models in experiments/models.py.

  predict   outputs over a session, causal like the live loop
  score     the same scores as patch_models.evaluate: r with C, delay, MSE against Y, frames after calibration
  train     one run: Adam, MSE on Y, validation every 500 steps, the best checkpoint kept
  run_one   train and score one run, writing runs/<name>/best.pt and runs/<name>/results.json
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

import patch_models as pm

from .data import BatchStream
from .models import KIND, build, n_params, readout_index

K = pm.K


def log(msg, f=None):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if f is not None:
        with open(f, "a") as fh:
            fh.write(line + "\n")


# ============================================================================ prediction

@torch.no_grad()
def predict(model, cfg, s, cells, t0, t1, device="cpu", cell_block=32, block=256, window_block=128):
    """Outputs (len(cells), t1 - t0). The CNN sees the window of frames ending at each frame; the GRU, the cleaner and
    the hybrid carry their state, warmed up from t0 - 60; the Transformer gets its receptive field (core.rf frames) as
    left context. Dark frames repeat the previous output. Each call is padded to a fixed shape (cells repeated, frames
    repeated at the end), so the GPU library compiles each shape once. Smaller cell_block, block and window_block use less
    memory (the CNN holds cell_block x window_block windows at once)."""
    model.eval()
    kind, tri = KIND[cfg["arch"]], readout_index(cfg)
    cells = np.asarray(cells)
    out = np.zeros((len(cells), t1 - t0), np.float32)
    for c0 in range(0, len(cells), cell_block):
        cb0 = cells[c0:c0 + cell_block]
        nb = len(cb0)
        cb = np.concatenate([cb0, np.repeat(cb0[-1:], cell_block - nb)])
        fp = torch.from_numpy(s.fp[cb]).to(device)
        mu, sd = s.mu[cb, None, None, None], s.sd[cb, None, None, None]
        frames = lambda a, b: torch.from_numpy((s.patches[cb, a:b].astype(np.float32) - mu) / sd).to(device)  # noqa: E731
        if kind == "window":
            L = cfg["length"]
            lo = max(t0 - L + 1, 0)
            P = frames(lo, t1)
            wb = window_block
            for a in range(t0, t1, wb):
                b = min(a + wb, t1)
                te = np.minimum(np.maximum(np.arange(a, a + wb), L - 1), b - 1)   # each window's last frame
                idx = torch.from_numpy(te[:, None] - np.arange(L - 1, -1, -1) - lo).to(device)
                y, _ = model(P[:, idx].reshape(cell_block * wb, L, K, K), fp.repeat_interleave(wb, 0))
                out[c0:c0 + nb, a - t0:b - t0] = y.reshape(cell_block, wb)[:nb, :b - a].cpu().numpy()
            continue
        trc = None if tri is None else torch.from_numpy(np.ascontiguousarray(np.transpose(s.tr[:, cb][tri], (1, 2, 0)))).to(device)

        def padded(a, b, n):
            """Frames and readouts [a, b), padded at the end (last frame repeated) to n frames."""
            x = None if kind == "readouts" else frames(a, b)
            tr = None if trc is None else trc[:, a:b]
            if b - a < n:
                rep = n - (b - a)
                if x is not None:
                    x = torch.cat([x, x[:, -1:].expand(-1, rep, -1, -1)], 1)
                if tr is not None:
                    tr = torch.cat([tr, tr[:, -1:].expand(-1, rep, -1)], 1)
            return x, tr

        if kind == "ctx":
            ctx = model.core.rf - 1                     # frames before the first output of a block that it depends on
            for a in range(t0, t1, block):
                b = min(a + block, t1)
                a0 = max(a - ctx, 0)
                x, tr = padded(a0, b, block + (a - a0))
                if a - a0 < ctx:                         # session start: left-pad with the first frame (not scored)
                    rep = ctx - (a - a0)
                    x = torch.cat([x[:, :1].expand(-1, rep, -1, -1), x], 1)
                    tr = None if tr is None else torch.cat([tr[:, :1].expand(-1, rep, -1), tr], 1)
                y, _ = model(x, fp, tr)
                out[c0:c0 + nb, a - t0:b - t0] = y[:nb, ctx:ctx + (b - a)].cpu().numpy()
            continue
        h, a = None, max(t0 - 60, 0)
        while a < t1:
            b = min(a + block, t1)
            x, tr = padded(a, b, block)
            y, h = model(x, fp, tr, h)                  # padding only in the last block, so its state is never used again
            lo = max(a, t0)
            if b > lo:
                out[c0:c0 + nb, lo - t0:b - t0] = y[:nb, lo - a:b - a].cpu().numpy()
            a = b
    for j in np.flatnonzero(s.dark[t0:t1]):
        out[:, j] = out[:, j - 1] if j else 0
    return out


# ============================================================================ scoring

def score(s, x, max_lag=15, model=True):
    """One session's scores, as in patch_models.evaluate, and the per-cell r."""
    t0 = s.n_cal
    lags = np.arange(-max_lag, max_lag + 1)
    rc = pm.lag_corr(x, s.C, t0, max_lag)
    r = rc[:, max_lag]
    valid = ~np.isnan(rc).all(1)
    delay = lags[np.nanargmax(rc[valid], 1)]
    ms = delay * 1e3 / s.fps
    row = {"median_r": round(float(np.nanmedian(r)), 4), "r_p25_p75": [round(float(v), 4) for v in np.nanpercentile(r, [25, 75])],
           "delay_ms_median": round(float(np.median(ms)), 1), "delay_ms_p25_p75": [round(float(v), 1) for v in np.percentile(ms, [25, 75])],
           "delay_at_edge": round(float(np.mean(np.abs(delay) == max_lag)), 3)}
    if model:
        row["mse"] = round(float(np.mean((x[:, t0:].astype(np.float64) - s.Y[:, t0:]) ** 2)), 5)
    return row, r


def score_sessions(predict_fn, sessions, model=True):
    """Scores of every session, their per-cell r, and the median r pooled over all their cells."""
    rows, cells = {}, {}
    for s in sessions:
        rows[s.name], r = score(s, predict_fn(s), model=model)
        cells[s.name] = [None if np.isnan(v) else round(float(v), 4) for v in r]
    allr = np.array([v for c in cells.values() for v in c if v is not None])
    return rows, cells, round(float(np.median(allr)), 4)


def validate(model, cfg, vset, device):
    rs = [pm.corr_rows(predict(model, cfg, s, cells, t0, t1, device), s.Y[cells, t0:t1]) for s, cells, t0, t1 in vset]
    return float(np.nanmedian(np.concatenate(rs)))


# ============================================================================ training

def train(name, cfg, train_S, val_S, logf=None, device="cpu", workers=4):
    """Adam (learning rate 0.001 unless the config sets lr) on the MSE against Y: the CNN on its window's last frame, the
    other models on every clip frame after the warm-up; gradient-norm clipping if the config sets clip. Validation every
    500 steps on patch_models.validation_set; the best state is kept."""
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    model = build(cfg).to(device)
    kind = KIND[cfg["arch"]]
    opt = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 1e-3))
    warm = cfg.get("warmup", 0)
    frames = kind != "readouts"
    stream = BatchStream(train_S, cfg["length"], cfg["seed"], frames, readout_index(cfg), cfg["batch"])
    loader = torch.utils.data.DataLoader(stream, batch_size=None, num_workers=workers if frames else min(workers, 2),
                                         prefetch_factor=4 if workers else None, multiprocessing_context="fork" if workers else None)
    batches = iter(loader)
    vset = pm.validation_set(val_S, pm.TrainConfig())
    best, best_state, best_step, hist, losses, t0 = -1e9, None, 0, [], [], time.time()
    log(f"{name}: {n_params(model):,} weights, {cfg}", logf)
    for step in range(1, cfg["steps"] + 1):
        model.train()
        x, fp, tr, y = [None if v is None else v.to(device, non_blocking=True) for v in next(batches)]
        out, _ = model(x, fp, tr)
        loss = Fn.mse_loss(out, y[:, -1]) if kind == "window" else Fn.mse_loss(out[:, warm:], y[:, warm:])
        opt.zero_grad()
        loss.backward()
        if cfg.get("clip"):
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
        opt.step()
        losses.append(loss.item())
        if step % 500 == 0 or step == cfg["steps"]:
            sc = validate(model, cfg, vset, device)
            hist.append({"step": step, "train_loss": round(float(np.mean(losses)), 5), "val_median_r": round(sc, 4),
                         "minutes": round((time.time() - t0) / 60, 2)})
            log(f"  {name} step {step}: loss {hist[-1]['train_loss']:.4f}, validation r {sc:.3f} ({hist[-1]['minutes']} min)", logf)
            losses = []
            if sc > best:
                best, best_step = sc, step
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    del batches, loader                                  # stops the worker processes
    model.load_state_dict(best_state)
    return model, {"best_val_subset": round(best, 4), "best_step": best_step, "history": hist,
                   "train_minutes": round((time.time() - t0) / 60, 2), "weights": n_params(model)}


def run_one(name, cfg, sessions, runs_dir, device="cpu", workers=4):
    """Train one run on sessions["train"], keep the best checkpoint by validation, and score it on every other role in
    `sessions` (validation, test, extra). Skips runs that already have results."""
    rd = Path(runs_dir) / name
    rd.mkdir(parents=True, exist_ok=True)
    if (rd / "results.json").exists():
        log(f"{name}: done already")
        return json.loads((rd / "results.json").read_text())
    train_S = sessions["train"]
    model, info = train(name, cfg, train_S, sessions["validation"], rd / "log.txt", device, workers)
    info["train_sessions"], info["train_cells"] = len(train_S), int(sum(s.N for s in train_S))
    torch.save({"cfg": cfg, "state": model.state_dict(), **{k: v for k, v in info.items() if k != "history"}}, rd / "best.pt")
    res = {"name": name, "cfg": cfg, **info}
    res.update(evaluate_model(model, cfg, {k: v for k, v in sessions.items() if k != "train"}, device))
    (rd / "results.json").write_text(json.dumps(res))
    log(f"{name}: validation r {res.get('validation', {}).get('pooled_median_r', float('nan')):.3f} | "
        f"test r {res.get('test', {}).get('pooled_median_r', float('nan')):.3f} | {info['train_minutes']} min", rd / "log.txt")
    return res


def evaluate_model(model, cfg, sessions_by_role, device="cpu"):
    """{role: {"pooled_median_r", "sessions", "cells"}} for a trained model."""
    out = {}
    for role, S in sessions_by_role.items():
        rows, cells, pooled = score_sessions(lambda s: predict(model, cfg, s, np.arange(s.N), 0, s.F, device), S)
        out[role] = {"pooled_median_r": pooled, "sessions": rows, "cells": cells}
    return out


def load_run(path, device="cpu"):
    """A trained model and its config from a best.pt (runs/<name>/best.pt or experiments/checkpoints/<name>.pt)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    m = build(cfg).to(device)
    m.load_state_dict(ck["state"])
    return m.eval(), cfg
