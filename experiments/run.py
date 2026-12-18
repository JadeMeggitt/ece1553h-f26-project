"""Command line for the experiments. Run from the repository root:

    python -m experiments.run train cleaner_128 gru_s0 --device cuda   # train runs (a variant name trains all its seeds)
    python -m experiments.run evaluate cleaner hybrid --roles test     # score trained weights on some mice
    python -m experiments.run baselines                                # the four fixed readouts
    python -m experiments.run speed --device cpu --threads 8           # model-only time per frame (the main table's models)
    python -m experiments.run speed tfm --device cpu                   # the same for other variants, here the Transformer

Data: converted sessions (make_training_data.py) in --data (default train_data/), split by split.json; the extra
test mice are EXTRA_MICE, the first reserve of each group in split.json (F34 failed the frame-match check, so F38).
Training writes experiments/runs/<name>/ (weights, log; not committed); every score lands in
experiments/results/<name>.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import patch_models as pm

from . import configs
from .data import load_sessions
from .models import KIND, build, n_params
from .train import load_run, log, predict, run_one, score_sessions

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments"
RESULTS, CHECKPOINTS, RUNS_DIR = EXP / "results", EXP / "checkpoints", EXP / "runs"
EXTRA_MICE = ["F12", "F04", "F38", "F40"]


def sessions(data, roles):
    split = pm.load_split(data, REPO / "split.json")
    mice = {"train": split["train"], "validation": split["validation"], "test": split["test"], "extra": EXTRA_MICE}
    return {r: load_sessions(data, mice[r]) for r in roles}


def names_of(args):
    """Run names from the command line; a variant name stands for all its seeds."""
    out = []
    for a in args:
        out += [a] if a in configs.RUNS else configs.seeds_of(a)
    return out


def save_result(name, res):
    """Merge res into experiments/results/<name>.json (roles scored later are added to the earlier ones)."""
    RESULTS.mkdir(exist_ok=True)
    f = RESULTS / f"{name}.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    old.update(res)
    f.write_text(json.dumps(old))


def weights_path(name):
    for p in (RUNS_DIR / name / "best.pt", CHECKPOINTS / f"{name}.pt"):
        if p.exists():
            return p
    raise FileNotFoundError(f"no trained weights for {name} in {RUNS_DIR} or {CHECKPOINTS}")


def cmd_train(a):
    S = sessions(a.data, ("train", "validation", "test"))
    for name in names_of(a.names):
        try:
            res = run_one(name, configs.RUNS[name], S, RUNS_DIR, a.device, a.workers)
            save_result(name, res)
        except Exception as err:                     # keep going; the error is in the run's log
            log(f"{name}: FAILED {type(err).__name__}: {err}", RUNS_DIR / name / "log.txt")


def cmd_evaluate(a):
    S = sessions(a.data, a.roles.split(","))
    for name in names_of(a.names):
        try:
            model, cfg = load_run(weights_path(name), a.device)
        except FileNotFoundError as err:
            log(f"{name}: skipped ({err})")
            continue
        res = {"name": name, "cfg": cfg, "weights": n_params(model)}
        for role, ss in S.items():
            rows, cells, pooled = score_sessions(lambda s: predict(model, cfg, s, np.arange(s.N), 0, s.F, a.device), ss)
            res[role] = {"pooled_median_r": pooled, "sessions": rows, "cells": cells}
            log(f"{name} {role}: median r {pooled:.3f}")
        save_result(name, res)


def cmd_baselines(a):
    S = sessions(a.data, a.roles.split(","))
    out = json.loads((RESULTS / "baselines.json").read_text()) if (RESULTS / "baselines.json").exists() else {}
    for role, ss in S.items():
        traces = {s.name: pm.baselines(s, np.arange(s.N)) for s in ss}
        out[role] = {}
        for meth in next(iter(traces.values())):
            rows, cells, pooled = score_sessions(lambda s: traces[s.name][meth], ss, model=False)
            out[role][meth] = {"pooled_median_r": pooled, "sessions": rows, "cells": cells}
            log(f"{role} {meth}: median r {pooled:.3f}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "baselines.json").write_text(json.dumps(out))


@torch.no_grad()
def cmd_speed(a, n_cells=179, warm=20, rounds=300):
    """Model-only time of one live step for n_cells neurons (registration, patch cutting and the readouts not included).
    Each distinct network is built once; then every round times one step of each network in turn, so all of them see
    the same machine state. The median over the rounds is stored for every variant that uses the network (variants that
    differ only in training, such as gru and gru_128, share it). The variants are configs.MODELS unless others are named.
    The Transformer has no carried state, so its step runs on each neuron's last core.rf frames, recomputed every frame
    (no key/value caching)."""
    if a.device == "cpu":
        torch.set_num_threads(a.threads)
    dev = a.device
    out = json.loads((RESULTS / "speed.json").read_text()) if (RESULTS / "speed.json").exists() else {}
    nets, of_variant = {}, {}
    for v in list(dict.fromkeys(configs.variant(n) for n in a.names)) or configs.MODELS:
        cfg = configs.RUNS[f"{v}_s0"]
        kind, ntr = KIND[cfg["arch"]], len(cfg.get("readouts", []))
        sig = (cfg["arch"], cfg.get("width"), cfg.get("hidden"), ntr, cfg["length"] if kind == "window" else None)
        of_variant[v] = sig
        if sig in nets:
            continue
        model = build(cfg).to(dev).eval()
        fp = torch.randn(n_cells, 2, pm.K, pm.K, device=dev)
        state = {"h": None}                          # the network's carried memory between steps

        def step(model=model, fp=fp, kind=kind, ntr=ntr, L=cfg["length"], state=state):
            if kind == "window":
                return model(torch.randn(n_cells, L, pm.K, pm.K, device=dev), fp)
            if kind == "ctx":
                return model(torch.randn(n_cells, model.core.rf, pm.K, pm.K, device=dev), fp)
            x = None if kind == "readouts" else torch.randn(n_cells, 1, pm.K, pm.K, device=dev)
            tr = torch.randn(n_cells, 1, ntr, device=dev) if ntr else None
            y, state["h"] = model(x, fp, tr, state["h"])
            return y
        nets[sig] = (step, n_params(model), [])
    for r in range(warm + rounds):
        for step, _, times in nets.values():
            if dev == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            step()
            if dev == "cuda":
                torch.cuda.synchronize()
            if r >= warm:
                times.append((time.perf_counter() - t) * 1e3)
    for v, sig in of_variant.items():
        _, w, times = nets[sig]
        out.setdefault(v, {})[f"{dev}_ms"] = round(float(np.median(times)), 3)
        out[v]["weights"] = w
        log(f"{v}: {out[v]}")
    if dev == "cpu":
        cpu = Path("/proc/cpuinfo").read_text().split("model name")[1].split(":")[1].split("\n")[0].strip()
        out["_machines"] = dict(out.get("_machines", {}), cpu=f"{cpu.split(' with')[0]}, {a.threads} threads")
    else:
        out["_machines"] = dict(out.get("_machines", {}), cuda=torch.cuda.get_device_name())
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "speed.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "evaluate", "baselines", "speed"])
    ap.add_argument("names", nargs="*", help="run or variant names (train, evaluate, speed)")
    ap.add_argument("--data", type=Path, default=REPO / "train_data", help="folder of converted sessions")
    ap.add_argument("--roles", default="validation,test,extra", help="which mice to score: validation, test, extra")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=4, help="DataLoader worker processes for training")
    ap.add_argument("--threads", type=int, default=8, help="CPU threads (speed on CPU)")
    a = ap.parse_args()
    {"train": cmd_train, "evaluate": cmd_evaluate, "baselines": cmd_baselines, "speed": cmd_speed}[a.cmd](a)


if __name__ == "__main__":
    main()
