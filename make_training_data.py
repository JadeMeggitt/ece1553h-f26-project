"""DANDI:002047 and MiniSim sessions -> per-session training files for the patch models.

Everything the data side needs, in one module (see CLAUDE.md for the design and the decisions):

  DANDI access      configure, connect, cpfe_sessions, convert_session (download + decode the AVIs
                    to a (F, H, W) uint8 .npy), fetch_processed, movie_info, lens_masks
  conversion        read_dandi / read_minisim -> Session; build() -> train_data/<session>/
                    patches.npy, labels.npz, summary.json; build_and_copy() for Drive
  motion            stats, fit_overrides, plot_motion: registration shifts vs MiniSim's
                    realistic_motion()

build() streams frames from the .npy memmap a batch at a time (peak RAM about 2 GB) in two passes:
  A. register every frame causally (CausalRegistrar fitted on the first n_cal frames only), build
     the summary images, and collect footprint-weighted high-pass traces at every candidate offset
     on every offset_every-th frame (the trace-grid sanity check)
  B. with the offset fixed (footprint sum vs our PNR image, sub-pixel): re-apply the saved shifts,
     cut the 25 x 25 patches, compute the DeCalciOn and high-pass readout baselines, and the
     full-rate traces for the frame-match check

Published sample j is raw frame j. A session is used only if C has as many rows as the video has
frames and, in every video chunk, lag 0 clearly beats lags -2, -1, +1 and +2 (frame_match_check,
with the dark frames and the LED settling after them left out); otherwise build() raises
SessionRejected. Timestamps are only saved.

Command line (laptop paths; on Colab use /content/... for --work and --out):
    python make_training_data.py sessions --out cpfe_sessions.csv
    python make_training_data.py dandi --folder sub-F30/sub-F30_ses-CPFE-F30-S1_ophys --work data/dandi_002047 --out train_data
    python make_training_data.py minisim --sim-dir .../minisim/seed0 --movie .../frames/minisim_seed0.npy --seed 0 --out train_data
    python make_training_data.py motion train_data/sub-F30_ses-CPFE-F30-S1/labels.npz --out figures/F30_S1_shifts.png
"""
import argparse
import json
import posixpath
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy import ndimage, sparse

from causal_registration import CausalRegistrar, cut_patches, highpass

# ============================================================================ DANDI access

DANDISET_ID = "002047"
VERSION = "0.261106.0903"        # published version; "draft" for the live copy
WORK = Path("data/dandi_002047")
RAW_DIR = WORK / "raw"            # downloads, same folder layout as on DANDI
FRAMES_DIR = WORK / "frames"      # <session>.npy (frames, height, width) uint8 + <session>.json


def configure(work):
    """Set WORK, RAW_DIR and FRAMES_DIR, the defaults of every function that reads or writes files."""
    global WORK, RAW_DIR, FRAMES_DIR
    WORK = Path(work)
    RAW_DIR = WORK / "raw"
    FRAMES_DIR = WORK / "frames"
    return WORK, RAW_DIR, FRAMES_DIR


def session_name(folder):
    """'sub-F30/sub-F30_ses-CPFE-F30-S1_ophys' -> 'sub-F30_ses-CPFE-F30-S1'."""
    return folder.rsplit("/", 1)[-1].removesuffix("_ophys")


def connect(version=VERSION):
    """Open the dandiset. Falls back to the draft if the version can't be found."""
    from dandi.dandiapi import DandiAPIClient
    client = DandiAPIClient()
    try:
        return client.get_dandiset(DANDISET_ID, version, lazy=False)
    except Exception as err:
        print(f"Couldn't open version {version} ({err}); using the draft.")
        return client.get_dandiset(DANDISET_ID, "draft", lazy=False)


def file_index(path):
    """Chunk number from '..._external_file_12.avi' or '12.avi'."""
    m = re.search(r"(\d+)\.\w+$", str(path))
    return int(m.group(1)) if m else -1


def _download(asset, dest):
    dest = Path(dest)
    if not (dest.exists() and dest.stat().st_size == asset.size):
        dest.parent.mkdir(parents=True, exist_ok=True)
        asset.download(dest)
    return dest


def _s(x):
    return x.decode() if isinstance(x, bytes) else str(x)


def mean_rate(timestamps):
    """Frames per second as the mean over the whole recording, (n - 1) / (last - first). The
    timestamps are rounded to 1 ms, so the median step (34 ms, 29.41 fps) is biased; 29.78 fps."""
    ts = np.asarray(timestamps, np.float64)
    return float((ts.size - 1) / (ts[-1] - ts[0])) if ts.size > 1 else None


def movie_info(nwb_path):
    """The raw movie's external video files (playback order), frame count, mean frame rate,
    timestamps and the frame each file starts at."""
    with h5py.File(nwb_path, "r") as f:
        found = []
        f.visititems(lambda name, obj: found.append(name) if isinstance(obj, h5py.Group) and "external_file" in obj else None)
        if not found:
            raise ValueError(f"No series with external video files in {nwb_path}")
        kind = lambda name: _s(f[name].attrs.get("neurodata_type", ""))  # noqa: E731
        name = next((n for n in found if kind(n) == "OnePhotonSeries"), found[0])
        g = f[name]
        files = [_s(x) for x in g["external_file"][:]]
        start = g["external_file"].attrs.get("starting_frame")
        ts = g["timestamps"][:] if "timestamps" in g else None
        fps = mean_rate(ts) if ts is not None else None
        if fps is None and "starting_time" in g:
            fps = float(g["starting_time"].attrs["rate"])
        n_frames = len(ts) if ts is not None else (int(g["num_samples"][()]) if "num_samples" in g else None)
        return {"series": name, "files": files, "fps": fps, "n_frames": n_frames, "timestamps": ts,
                "starting_frame": None if start is None else [int(s) for s in np.atleast_1d(start)]}


def fetch_session(ds, folder, workers=8, raw_dir=None):
    """Download '<folder>.nwb' and its movie files into raw_dir. Returns (nwb_path, info, video_paths)."""
    raw_dir = Path(raw_dir or RAW_DIR)
    nwb_path = _download(ds.get_asset_by_path(f"{folder}.nwb"), raw_dir / f"{folder}.nwb")
    info = movie_info(nwb_path)
    subject = folder.rsplit("/", 1)[0]
    try:  # external file paths are stored relative to the NWB file
        assets = [ds.get_asset_by_path(posixpath.normpath(f"{subject}/{p}")) for p in info["files"]]
    except Exception:
        print("File names in the NWB don't match DANDI paths; using the folder listing instead.")
        assets = sorted(ds.get_assets_with_path_prefix(folder + "/"), key=lambda a: file_index(a.path))
    print(f"Downloading {len(assets)} video file(s), {sum(a.size for a in assets) / 1e6:,.0f} MB")
    with ThreadPoolExecutor(workers) as pool:
        paths = list(pool.map(lambda a: _download(a, raw_dir / a.path), assets))
    return nwb_path, info, paths


def _video_size(path):
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    cap.release()
    if not ok:
        raise IOError(f"Couldn't decode {path}")
    return frame.shape[:2], ("uncompressed" if fourcc == 0 else fourcc.to_bytes(4, "little").decode("latin-1"))


def _count_frames(path, exact=False):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if exact or n <= 0:
        n = 0
        while cap.grab():
            n += 1
    cap.release()
    return n


def avis_to_npy(video_paths, out_path, fps=None, meta=None, exact_count=False):
    """Decode video files in order into one (frames, height, width) uint8 .npy without holding it in
    RAM. The .json next to it records shape, fps and 'frames_per_file' (the chunk boundaries).
    OpenCV returns 8-bit grayscale as 3 identical channels; channel 0 is kept."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    (h, w), codec = _video_size(video_paths[0])
    total = sum(_count_frames(p, exact_count) for p in video_paths)
    free = shutil.disk_usage(out_path.parent).free
    if total * h * w > 0.95 * free:
        raise OSError(f"Needs {total * h * w / 1e9:.1f} GB but only {free / 1e9:.1f} GB is free")
    tmp = out_path.with_name(out_path.stem + ".partial.npy")
    movie = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(total, h, w))
    i, overflow, per_file = 0, False, []
    for p in video_paths:
        cap = cv2.VideoCapture(str(p))
        start = i
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i == total:
                overflow = True
                break
            movie[i] = frame[..., 0] if frame.ndim == 3 else frame
            i += 1
        cap.release()
        per_file.append(i - start)
        if overflow:
            break
    movie.flush()
    del movie
    if overflow:  # a header under-reported its frames: count exactly and start over
        tmp.unlink()
        return avis_to_npy(video_paths, out_path, fps, meta, exact_count=True)
    if i < total:  # headers over-reported: keep only the frames that decoded
        src = np.load(tmp, mmap_mode="r")
        dst = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.uint8, shape=(i, h, w))
        for s in range(0, i, 1000):
            dst[s:s + 1000] = src[s:s + 1000]
        dst.flush()
        del dst, src
        tmp.unlink()
    else:
        tmp.replace(out_path)
    info = {"shape": [i, h, w], "dtype": "uint8", "fps": fps, "codec": codec,
            "sources": [Path(p).name for p in video_paths], "frames_per_file": per_file, **(meta or {})}
    out_path.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(f"Saved {out_path} {tuple(info['shape'])}")
    return out_path


def convert_session(ds, folder, delete_videos=True, overwrite=False, raw_dir=None, frames_dir=None):
    """Download one session's movie and decode it to frames_dir/<session>.npy (skipped if done)."""
    frames_dir = Path(frames_dir or FRAMES_DIR)
    done = frames_dir / f"{session_name(folder)}.npy"
    if not overwrite and done.exists() and done.with_suffix(".json").exists():
        print(f"{session_name(folder)}: movie already decoded")
        return done
    _, info, paths = fetch_session(ds, folder, raw_dir=raw_dir)
    out = avis_to_npy(paths, done, fps=info["fps"],
                      meta={"session": session_name(folder), "dandiset": DANDISET_ID, "version": ds.version_id,
                            "nwb_series": info["series"], "starting_frame": info["starting_frame"]})
    if delete_videos:
        for p in paths:
            Path(p).unlink(missing_ok=True)
    return out


def fetch_processed(ds, folder, raw_dir=None):
    """Download the session's processed NWB (footprints, traces, events, images, pose)."""
    raw_dir = Path(raw_dir or RAW_DIR)
    for asset in ds.get_assets_with_path_prefix(folder.removesuffix("_ophys") + "_"):
        if asset.path.endswith(".nwb") and asset.path != f"{folder}.nwb":
            return _download(asset, raw_dir / asset.path)
    raise FileNotFoundError(f"No processed NWB file next to {folder}")


def lens_masks(frames, erode_px=20, clip_value=255, clip_frac=0.01):
    """From sample frames: (inside, mask, clipped), (H, W) bool. inside = the lens image (holes
    filled); mask = inside minus an erode_px rim; clipped = at clip_value in > clip_frac of frames."""
    frames = np.asarray(frames)
    inside = ndimage.binary_fill_holes(frames.max(axis=0) > 0)
    mask = ndimage.binary_erosion(inside, iterations=erode_px) if erode_px else inside.copy()
    clipped = (frames >= clip_value).mean(axis=0) > clip_frac
    return inside, mask, clipped


def cpfe_sessions(ds, paradigm="CPFE", with_metadata=True, workers=8):
    """One row per session of `paradigm` with a raw movie, sorted by mouse then session.

    Columns: mouse, session, folder, n_avi, movie_MB, processed_nwb; with with_metadata (both NWB
    files read remotely with remfile, only the bytes needed): genotype, drug_group, n_accepted,
    n_components, n_frames_C, n_frames_raw (raw OnePhotonSeries timestamps), rows_match, crop_udlr.
    """
    import pandas as pd
    movie = re.compile(rf"^(sub-[^/]+)/(\1_ses-{paradigm}-[^/]+)_ophys/[^/]+$")
    rows, processed, raw = {}, {}, {}
    for asset in ds.get_assets():
        m = movie.match(asset.path)
        if m:
            r = rows.setdefault(m.group(2), {"mouse": m.group(1).removeprefix("sub-"), "session": m.group(2),
                                             "folder": f"{m.group(1)}/{m.group(2)}_ophys", "n_avi": 0, "movie_MB": 0.0})
            r["n_avi"] += 1
            r["movie_MB"] += asset.size / 1e6
        elif asset.path.endswith("_ophys.nwb") and f"_ses-{paradigm}-" in asset.path:
            raw[asset.path.split("/")[-1].removesuffix("_ophys.nwb")] = asset
        elif asset.path.endswith(".nwb") and f"_ses-{paradigm}-" in asset.path:
            processed[asset.path.split("/")[-1].split("_behavior")[0].split("_image")[0]] = asset
    for s, r in rows.items():
        r["processed_nwb"] = processed[s].path if s in processed else ""
        r["movie_MB"] = round(r["movie_MB"], 1)

    def remote(asset):
        import remfile
        return h5py.File(remfile.File(asset.get_content_url(follow_redirects=1, strip_query=True)), "r")

    def meta(r):
        try:
            if r["session"] in raw:
                with remote(raw[r["session"]]) as f:
                    r["n_frames_raw"] = int(f["acquisition/OnePhotonSeries/timestamps"].shape[0])
            if r["session"] in processed:
                with remote(processed[r["session"]]) as f:
                    subj = f["general/subject"]
                    m = re.search(r"drug group:\s*([^;]+)", _s(subj["description"][()]) if "description" in subj else "")
                    ps = f["processing/ophys/ImageSegmentation/PlaneSegmentation"]
                    pp = f["processing/ophys/processing_parameters"]
                    crop = {_s(p): json.loads(_s(v)) for st, p, v in zip(pp["stage"][:], pp["parameter"][:], pp["value"][:])
                            if _s(st) == "crop"}
                    r.update(genotype=_s(subj["genotype"][()]) if "genotype" in subj else "",
                             drug_group=m.group(1).strip() if m else "", n_accepted=int(ps["accepted"][:].sum()),
                             n_components=int(ps["accepted"].shape[0]),
                             n_frames_C=int(f["processing/ophys/Fluorescence/C/data"].shape[0]),
                             crop_udlr=",".join(str(crop.get(k, "?")) for k in ("up", "down", "left", "right")))
            r["rows_match"] = bool(r.get("n_frames_C") is not None and r.get("n_frames_C") == r.get("n_frames_raw"))
        except Exception as err:                      # one unreadable file shouldn't stop the listing
            r["error"] = f"{type(err).__name__}: {err}"[:200]
        return r

    if with_metadata:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(meta, rows.values()))
    return pd.DataFrame(sorted(rows.values(), key=lambda r: (r["mouse"], r["session"])))


# ============================================================================ conversion

@dataclass
class Config:
    n_cal: int = 1000           # calibration frames: registration reference, mu / sd
    k: int = 25                 # patch size
    max_shift: int = 35         # registration search range, px (BEARMIND's NoRMCorre setting)
    search_px: int = 8          # trace grid: +- this many px around the prior (the crop)
    offset_agree_px: float = 1.0  # image offset vs trace grid: max gap per axis
    offset_every: int = 3       # trace grid uses every n-th frame (GCaMP6s is slow)
    image_g: int = 4            # high-pass sigma for the summary images and hp_readout (CNMF-E gSig)
    match_lags: tuple = (-2, -1, 1, 2)   # frame-match check: lags lag 0 must beat in every chunk
    match_win_frac: float = 0.8          # ... for at least this fraction of cells
    match_min_r0: float = 0.05           # ... with a median lag-0 correlation at least this
    settle: int = 30            # frame-match check and trace grid: also leave out this many frames after each dark frame
    decalcion_open: int = 19    # grey opening size for the DeCalciOn background
    decalcion_thr: float = 0.3  # DeCalciOn mask: footprint pixels above this fraction of the peak
    p99_min_frac: float = 1e-3  # drop cells whose C p99 is below this fraction of the median p99
    dark_frac: float = 0.2      # dark frame: mean below this fraction of the median calibration-frame mean
    batch: int = 100            # frames read per memmap access


@dataclass
class Session:
    """Everything build() needs, independent of the source.

    footprints: CSR (N, H*W) on the movie canvas with the prior offset already applied (DANDI: the
    crop, cropped (r, c) -> raw (r + UP, c + LEFT)); labels['offset'] = prior + measured residual.
    C, events: (N, rows); rows must equal the video's frame count.
    """
    name: str
    mouse: str
    source: str
    movie_path: Path
    footprints: sparse.csr_matrix
    C: np.ndarray
    nwb_ids: np.ndarray
    timestamps: np.ndarray
    fps: float
    chunk_starts: list
    prior: tuple = (0, 0)
    events: np.ndarray = None
    has_events: np.ndarray = None
    true_shifts: np.ndarray = None
    meta: dict = field(default_factory=dict)


class SessionRejected(Exception):
    """The session fails the frame-match check; .details says why."""

    def __init__(self, session, reason, details=None):
        super().__init__(f"{session}: {reason}")
        self.session, self.reason, self.details = session, reason, details or {}


class FrameSource:
    """Frames [start, stop) of a (F, H, W) .npy, read through a memmap that is reopened on every
    access, so pages already read leave the process's working set (Windows counts mapped pages)."""

    def __init__(self, path, start=0, stop=None):
        self.path = Path(path)
        mm = np.load(self.path, mmap_mode="r")
        self._full = mm.shape
        del mm
        self.start = start
        self.stop = self._full[0] if stop is None else min(stop, self._full[0])

    def __len__(self):
        return self.stop - self.start

    @property
    def shape(self):
        return (len(self),) + tuple(self._full[1:])

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            return self[idx:idx + 1][0]
        s, e, st = idx.indices(len(self))
        mm = np.load(self.path, mmap_mode="r")
        out = np.array(mm[self.start + s:self.start + e:st])
        del mm
        return out

    def batches(self, batch):
        for s in range(0, len(self), batch):
            yield s, self[s:s + batch]


class FrameSubset:
    """The frames of a FrameSource at the given (sorted) indices, sliceable like an array, so
    CausalRegistrar.fit can read a calibration set with the dark frames left out."""

    def __init__(self, src, idx):
        self.src, self.idx = src, np.asarray(idx)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, sl):
        ii = self.idx[sl]
        if ii.size == 0:
            return np.zeros((0,) + self.src.shape[1:], np.uint8)
        return self.src[int(ii.min()):int(ii.max()) + 1][ii - ii.min()]


def peak_ram():
    """Peak memory of this process so far, GB (Windows: also peak private bytes)."""
    import psutil
    mi = psutil.Process().memory_info()
    if hasattr(mi, "peak_wset"):
        return {"peak_working_set_GB": round(mi.peak_wset / 1e9, 2), "peak_private_GB": round(mi.peak_pagefile / 1e9, 2)}
    import resource
    return {"peak_rss_GB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)}


def rowwise_corr(a, b):
    """Pearson correlation of each row of a with the same row of b."""
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / (np.sqrt((a * a).sum(1) * (b * b).sum(1)) + 1e-12)


def shift_sparse_bilinear(A, shape, delta, pad=2):
    """Move every footprint in CSR (N, H*W) by a sub-pixel (dy, dx), positive = down/right, with
    bilinear interpolation, each inside its own bounding box; pixels leaving the canvas drop."""
    h, w = shape
    dy, dx = float(delta[0]), float(delta[1])
    iy, ix = int(np.floor(dy)), int(np.floor(dx))
    M = np.float32([[1, 0, dx - ix], [0, 1, dy - iy]])
    data, cols, indptr = [], [], [0]
    for i in range(A.shape[0]):
        rr, cc = np.divmod(A[i].indices, w)
        r0, c0 = rr.min() - pad, cc.min() - pad
        box = np.zeros((rr.max() - rr.min() + 1 + 2 * pad, cc.max() - cc.min() + 1 + 2 * pad), np.float32)
        box[rr - r0, cc - c0] = A[i].data
        moved = cv2.warpAffine(box, M, box.shape[::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        br, bc = np.nonzero(moved)
        r, c = br + r0 + iy, bc + c0 + ix
        ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        data.append(moved[br[ok], bc[ok]])
        cols.append(r[ok] * w + c[ok])
        indptr.append(indptr[-1] + int(ok.sum()))
    return sparse.csr_matrix((np.concatenate(data), np.concatenate(cols), indptr), shape=A.shape)


def centres_of_mass(A, shape):
    rr, cc = np.divmod(np.arange(shape[0] * shape[1]), shape[1])
    tot = np.asarray(A.sum(1)).ravel()
    return np.stack([A @ rr / tot, A @ cc / tot], 1)


def peak_normalise(A):
    return sparse.diags(1 / A.max(1).toarray().ravel()) @ A


def patch_from_canvas(canvas, centre, k):
    return np.pad(canvas, k // 2)[centre[0]:centre[0] + k, centre[1]:centre[1] + k]


def parabolic_peak(score, iy, ix):
    def vertex(a, b, c):
        d = a - 2 * b + c
        return 0.0 if d == 0 else 0.5 * (a - c) / d
    n = score.shape[0]
    dy = vertex(score[iy - 1, ix], score[iy, ix], score[iy + 1, ix]) if 0 < iy < n - 1 else 0.0
    dx = vertex(score[iy, ix - 1], score[iy, ix], score[iy, ix + 1]) if 0 < ix < n - 1 else 0.0
    return dy, dx


def image_offset(ours, theirs, mask, g, max_shift):
    """Where our image's content sits relative to theirs, (dy, dx), by the registration's own
    high-pass cross-correlation."""
    return CausalRegistrar(ours.shape, mask=mask, g=g, max_shift=max_shift).load_reference(theirs).shift(ours)


def left_out_frames(dark, n_frames, settle):
    """(n_frames,) bool: the dark frames and the `settle` frames after each one (the LED settling),
    left out of the frame-match check and the trace grid."""
    out = np.zeros(n_frames, bool)
    for t in dark:
        out[t:t + settle + 1] = True
    return out


def frame_match_check(C, x, chunk_starts, n_frames, cfg, left_out=None):
    """Published sample j must be raw frame j. In every video chunk, correlate frame-to-frame
    differences of C with those of our footprint-weighted traces x at lag 0 and at cfg.match_lags
    (the same samples for every lag); lag 0 must beat each other lag for at least cfg.match_win_frac
    of the cells, with a median lag-0 correlation of at least cfg.match_min_r0. Per-cell wins, not
    a fixed gap: MiniSim's smooth true C keeps r(+-1) close to r(0), CNMF-E's C does not.
    A difference is used only if none of the frames it reads, at any lag, is in left_out (dark
    frames and the LED settling after them: the jump as the light comes on would otherwise
    dominate the chunk's correlations). Returns (ok, per-chunk table)."""
    m = max(abs(L) for L in cfg.match_lags)
    lags = (0, *cfg.match_lags)
    left_out = np.zeros(n_frames, bool) if left_out is None else np.asarray(left_out, bool)
    bounds = list(chunk_starts) + [n_frames]
    table, ok = [], True
    for c in range(len(chunk_starts)):
        j = np.arange(bounds[c] + m + 1, bounds[c + 1] - m)          # C[j] - C[j - 1] vs x[j + L] - x[j + L - 1]
        n_all = j.size
        j = j[~np.any([left_out[j + L] | left_out[j + L - 1] for L in lags], axis=0)]
        if j.size < 29:
            continue
        dC = C[:, j] - C[:, j - 1]
        r = {L: rowwise_corr(dC, x[:, j + L] - x[:, j + L - 1]) for L in lags}
        win = {L: float(np.mean(r[0] > r[L])) for L in cfg.match_lags}
        passed = all(v >= cfg.match_win_frac for v in win.values()) and float(np.median(r[0])) >= cfg.match_min_r0
        ok &= passed
        table.append({"chunk": c, "frames": [int(bounds[c]), int(bounds[c + 1])], "pass": passed,
                      "median_r": {L: round(float(np.median(v)), 4) for L, v in r.items()},
                      "lag0_wins": {L: round(v, 3) for L, v in win.items()}, "left_out": int(n_all - j.size)})
    return ok, table


def read_dandi(folder, raw_dir=None, frames_dir=None):
    """A DANDI:002047 session: <folder>.nwb, the processed NWB next to it, and the decoded
    frames_dir/<session>.npy (convert_session). Accepted cells only."""
    raw_dir = Path(raw_dir or RAW_DIR)
    frames_dir = Path(frames_dir or FRAMES_DIR)
    session, subject = session_name(folder), folder.split("/")[0]
    raw_nwb = raw_dir / f"{folder}.nwb"
    proc = [p for p in (raw_dir / subject).glob(f"{session}_*.nwb") if p != raw_nwb]
    if len(proc) != 1:
        raise FileNotFoundError(f"Expected one processed NWB for {session} in {raw_dir / subject}, found {proc}")
    proc = proc[0]
    movie_path = frames_dir / f"{session}.npy"
    info = movie_info(raw_nwb)
    F, H, W = np.load(movie_path, mmap_mode="r").shape
    meta_json = movie_path.with_suffix(".json")
    per_file = json.loads(meta_json.read_text()).get("frames_per_file") if meta_json.exists() else None
    chunk_starts = info["starting_frame"] or ([0] + np.cumsum(per_file)[:-1].tolist() if per_file else [0])

    with h5py.File(proc, "r") as f:
        pp = f["processing/ophys/processing_parameters"]
        params = {(_s(st), _s(p)): json.loads(_s(v)) for st, p, v in zip(pp["stage"][:], pp["parameter"][:], pp["value"][:])}
        crop = {k: int(params.get(("crop", k), 0)) for k in ("up", "down", "left", "right")}
        ps = f["processing/ophys/ImageSegmentation/PlaneSegmentation"]
        rows = np.where(ps["accepted"][:])[0]
        ids = ps["id"][:][rows]
        im = ps["image_mask"]
        hc, wc = im.shape[1:]
        if (hc, wc) != (H - crop["up"] - crop["down"], W - crop["left"] - crop["right"]):
            raise ValueError(f"Footprints are {hc} x {wc}; frame {H} x {W} with crop {crop} doesn't match")
        data, cols, indptr = [], [], [0]
        for r in rows:                                   # one mask at a time: never the whole stack
            m = im[r]
            rr, cc = np.nonzero(m)
            data.append(m[rr, cc])
            cols.append((rr + crop["up"]) * W + cc + crop["left"])
            indptr.append(indptr[-1] + rr.size)
        A = sparse.csr_matrix((np.concatenate(data), np.concatenate(cols), indptr), shape=(rows.size, H * W))

        def series(name):
            g = f[f"processing/ophys/Fluorescence/{name}"]
            col_of = {int(r): j for j, r in enumerate(g["rois"][:])}
            have = np.array([int(r) in col_of for r in rows])
            d = g["data"][:]
            out = np.zeros((rows.size, d.shape[0]), np.float32)
            out[have] = d[:, [col_of[int(r)] for r in rows[have]]].T
            return out, have

        C, haveC = series("C")
        if not haveC.all():
            raise ValueError("Some accepted cells have no C column")
        events, has_events = series("events")
        subj = f["general/subject"]
        m = re.search(r"drug group:\s*([^;]+)", _s(subj["description"][()]) if "description" in subj else "")
        meta = {"genotype": _s(subj["genotype"][()]) if "genotype" in subj else "", "drug_group": m.group(1).strip() if m else "",
                "crop": crop, "processed_nwb": proc.name, "raw_nwb_frames": info["n_frames"]}
        mouse = _s(subj["subject_id"][()])
    return Session(name=session, mouse=mouse, source="dandi", movie_path=movie_path, footprints=A, C=C,
                   nwb_ids=ids, timestamps=info["timestamps"], fps=info["fps"],
                   chunk_starts=list(chunk_starts), prior=(crop["up"], crop["left"]), events=events,
                   has_events=has_events, meta=meta)


def read_minisim(sim_dir, movie_path, seed, chunk_frames=1000):
    """A MiniSim seed written by write_miniscope_daq and decoded with avis_to_npy. Cells: the
    detectable ones (gt.detectable) with a footprint in the FOV; C = gt.C, true_shifts = gt.shifts.
    The registered movie sits at the reference position, which the offset search should find."""
    from minisim import load_ground_truth
    sim_dir = Path(sim_dir)
    gt, _ = load_ground_truth(sim_dir / "ground_truth" / "ground_truth.zarr")
    F, H, W = np.load(movie_path, mmap_mode="r").shape
    det = np.where(np.asarray(gt.detectable))[0]
    A = _minisim_footprints(gt, det, (H, W))
    nonempty = np.diff(A.indptr) > 0
    det, A = det[nonempty], A[nonempty]
    mj = json.loads(Path(movie_path).with_suffix(".json").read_text())
    ts_file = sim_dir / "Miniscope" / "timeStamps.csv"
    if ts_file.exists():
        import pandas as pd
        t = pd.read_csv(ts_file).iloc[:, 1].to_numpy(np.float64) / 1000.0
        ts = t - t[0]
    else:
        ts = np.arange(F) / (mj.get("fps") or 29.78)
    per_file = mj.get("frames_per_file")
    starts = [0] + np.cumsum(per_file)[:-1].tolist() if per_file else list(range(0, F, chunk_frames))
    S_true = np.asarray(gt.S, np.float32)[det]          # true spikes: the events for the latency metric
    return Session(name=f"minisim_seed{seed}", mouse=f"seed{seed}", source="minisim", movie_path=Path(movie_path),
                   footprints=A, C=np.asarray(gt.C, np.float32)[det], nwb_ids=det.astype(np.int32), timestamps=ts,
                   fps=mean_rate(ts) or mj.get("fps") or 29.78, chunk_starts=starts,
                   events=S_true, has_events=np.ones(det.size, bool),
                   true_shifts=np.asarray(gt.shifts, np.float32),
                   meta={"genotype": "minisim", "drug_group": "none", "seed": seed, "raw_nwb_frames": len(ts),
                         "n_units": int(gt.n_units), "n_detectable": int(np.sum(gt.detectable)), "n_used": int(det.size)})


def _minisim_footprints(gt, cells, shape, min_frac=0.05):
    """CSR footprints from gt.observed_footprints() (sparse patches; the dense A_observed is never
    built). Pixels below min_frac of each peak are cut (the optical halo), rows L2-normalised like
    CaImAn's A."""
    stack = gt.observed_footprints()
    if tuple(stack.canvas_shape) != tuple(shape):
        raise ValueError(f"Ground-truth FOV {stack.canvas_shape} != movie {shape}")
    data, cols, indptr = [], [], [0]
    for i in cells:
        fp = stack[int(i)]
        y0, x0 = fp.offset
        p = np.asarray(fp.patch, np.float32)
        rr, cc = np.nonzero(p >= min_frac * p.max()) if p.size else (np.array([], int), np.array([], int))
        v = p[rr, cc]
        data.append(v / (np.sqrt((v ** 2).sum()) + 1e-12))
        cols.append((rr + y0) * shape[1] + cc + x0)
        indptr.append(indptr[-1] + rr.size)
    return sparse.csr_matrix((np.concatenate(data), np.concatenate(cols), indptr), shape=(len(cells), shape[0] * shape[1]))


def kinetics(C, events, fps, pre=15, post=150, quiet_after=90, quiet_before=30):
    """Event-triggered average of C around isolated event onsets (no other event within quiet_after
    frames after or quiet_before before), each cell's C scaled to (C - median) / (p99 - median).
    Rise = onset to peak; decay = exponential time constant fitted from the peak down to 20% of it.
    The same measurement on real data (DRIADA events) and MiniSim (true spikes) keeps them comparable."""
    segs = []
    for c, e in zip(C, events):
        on = np.flatnonzero(e > 0)
        scale = np.percentile(c, 99) - np.median(c)
        if on.size == 0 or scale <= 0:
            continue
        z = (c - np.median(c)) / scale
        for i, t in enumerate(on):
            if t < pre or t + post > len(c):
                continue
            if (i + 1 < on.size and on[i + 1] - t < quiet_after) or (i > 0 and t - on[i - 1] < quiet_before):
                continue
            segs.append(z[t - pre:t + post])
    if len(segs) < 10:
        return {"isolated_events": len(segs)}
    eta = np.mean(segs, 0)
    eta = eta - eta[:pre].mean()
    pk = int(np.argmax(eta))
    tail = eta[pk:]
    below = np.flatnonzero(tail < 0.2 * tail[0])
    end = int(below[0]) if below.size else tail.size
    tau = None
    if end >= 4:
        slope = np.polyfit(np.arange(end), np.log(np.maximum(tail[:end], 1e-6)), 1)[0]
        tau = float(-1 / slope / fps) if slope < 0 else None
    half = np.flatnonzero(tail < 0.5 * tail[0])
    return {"isolated_events": len(segs), "rise_s": round((pk - pre) / fps, 3),
            "decay_tau_s": None if tau is None else round(tau, 3),
            "half_decay_s": round(float(half[0]) / fps, 3) if half.size else None,
            "eta_peak_scaled": round(float(tail[0]), 3)}


def session_stats(shifts, fps, frame_mean, px_mean, px_noise_var, lens, clipped, n_accepted, n_kept, centres,
                  P_reg, C, events, has_events, n_frames, dark):
    """What the MiniSim fit needs from a session: frames and rate, motion, brightness and noise
    (photon-transfer fit: per-pixel frame-to-frame variance / 2 against the pixel mean, inside the
    lens), number and density of accepted cells, event rate, rise and decay times."""
    use = lens & ~clipped
    m, v = px_mean[use], px_noise_var[use]
    edges = np.quantile(m, np.linspace(0.02, 0.98, 26))
    which = np.digitize(m, edges)
    pts = [(np.median(m[which == b]), np.median(v[which == b])) for b in range(1, 26) if (which == b).sum() > 50]
    gain, read_var = np.polyfit(*np.array(pts).T, 1) if len(pts) >= 3 else (np.nan, np.nan)
    area_mm2 = float(lens.sum()) * (UM_PER_PX / 1000) ** 2
    fp_area = np.asarray((P_reg > 0.3).sum(1)).ravel()
    from scipy.spatial import cKDTree
    nn = cKDTree(centres).query(centres, k=2)[0][:, 1] if len(centres) > 1 else np.array([np.nan])
    minutes = n_frames / fps / 60
    rate = np.array([(e > 0).sum() / minutes for e, h in zip(events, has_events) if h]) if events is not None else np.zeros(0)
    third = len(frame_mean) // 3
    r3 = lambda x: round(float(x), 3)  # noqa: E731
    return {
        "frames": n_frames, "fps": r3(fps), "frame_size": list(lens.shape), "dark_frames": len(dark),
        "motion": {**stats(shifts, fps), "spectrum_major_axis": cum_power(major_axis(shifts), fps)},
        "brightness": {"lens_px_mean": r3(m.mean()), "lens_px_p1_p50_p99": [r3(x) for x in np.percentile(m, [1, 50, 99])],
                       "frame_mean_median": r3(np.median(frame_mean)),
                       "drift_last_over_first_third": r3(frame_mean[-third:].mean() / frame_mean[:third].mean()),
                       "lens_frac_of_frame": r3(lens.mean()), "clipped_frac_of_lens": r3(clipped[lens].mean())},
        "noise": {"px_sd_median": r3(np.sqrt(np.median(v))), "ptc_gain_var_per_mean": r3(gain),
                  "ptc_read_sd": r3(np.sqrt(max(read_var, 0))), "ptc_points": len(pts)},
        "cells": {"n_accepted": n_accepted, "n_kept": n_kept, "lens_area_mm2": r3(area_mm2),
                  "density_per_mm2": r3(n_accepted / area_mm2),
                  "footprint_area_px_median": r3(np.median(fp_area)),
                  "footprint_diameter_um_median": r3(2 * np.sqrt(np.median(fp_area) / np.pi) * UM_PER_PX),
                  "nn_distance_um_median": r3(np.median(nn) * UM_PER_PX)},
        "events": {"cells_with_events": int(rate.size),
                   "per_min_p25_p50_p75": [r3(x) for x in np.percentile(rate, [25, 50, 75])] if rate.size else None},
        "kinetics": kinetics(C, events, fps) if events is not None else None,
    }


def build(sess, out_root, cfg=None, log=print):
    """Convert one session into out_root/<session>/ (patches.npy, labels.npz, summary.json).
    Raises SessionRejected, writing nothing, if the session fails the frame-match check."""
    cfg = cfg or Config()
    t_start = time.time()
    F_video, H, W = FrameSource(sess.movie_path).shape
    N, S = sess.C.shape
    k, R, n_cal = cfg.k, cfg.search_px, cfg.n_cal
    log(f"{sess.name}: {F_video} frames {H}x{W}, {N} cells, C has {S} rows, fps {sess.fps:.3f}")
    raw_frames = sess.meta.get("raw_nwb_frames")
    if raw_frames is not None and raw_frames != F_video:
        raise SessionRejected(sess.name, f"decoded {F_video} frames but the raw NWB has {raw_frames}",
                              {"C_rows": S, "video_frames": F_video, "raw_nwb_frames": raw_frames})
    drop_last = F_video == S + 1          # [decided] the raw video's one extra frame is its last one: drop it
    if S != F_video and not drop_last:
        raise SessionRejected(sess.name, f"C has {S} rows, the video {F_video} frames",
                              {"C_rows": S, "video_frames": F_video, "raw_nwb_frames": raw_frames})
    F = S
    src = FrameSource(sess.movie_path, 0, F)
    if drop_last:
        log(f"  raw video has one frame more than C: dropping its last frame ({F_video - 1})")

    # --- dark frames: blank or dim (LED off or ramping up), below dark_frac of the median calibration
    # brightness. They keep the previous shift and are left out of the reference, the calibration
    # statistics (mu, sd), the lens masks and the summary images.
    cal = FrameSource(sess.movie_path, 0, min(n_cal, F))
    cal_bright = np.concatenate([fr.reshape(len(fr), -1).mean(1) for _, fr in cal.batches(cfg.batch)])
    dark_thr = cfg.dark_frac * float(np.median(cal_bright))
    cal_idx = np.where(cal_bright >= dark_thr)[0]

    # --- causal registration, fitted on the non-dark calibration frames only (the lens mask too)
    cal_ok = FrameSubset(cal, cal_idx)
    reg_mask = lens_masks(cal_ok[::10], erode_px=0)[0]
    reg = CausalRegistrar((H, W), mask=reg_mask, max_shift=cfg.max_shift).fit(cal_ok)
    log(f"  reference fitted on {cal_idx.size} of calibration frames 0..{cal.stop - 1} "
        f"({cal.stop - cal_idx.size} dark left out) ({time.time() - t_start:.0f} s)")

    # --- pass A: shifts, summary images, high-pass traces at every candidate offset (trace grid)
    A = sess.footprints
    templates = []
    for i in range(N):
        rr, cc = np.divmod(A[i].indices, W)
        r0, c0 = rr.min(), cc.min()
        t = np.zeros((rr.max() + 1 - r0, cc.max() + 1 - c0), np.float32)
        t[rr - r0, cc - c0] = A[i].data
        templates.append((r0, c0, t))
    t_off = np.arange(0, F, cfg.offset_every)
    G = 2 * R + 1
    X = np.zeros((N, G, G, t_off.size), np.float32)
    shifts = np.zeros((F, 2), np.float32)
    s1, s2 = np.zeros((H, W), np.float64), np.zeros((H, W), np.float64)
    smax = np.full((H, W), -np.inf, np.float32)
    samples, dark, j = [], [], 0
    next_sample = 0
    frame_mean = np.zeros(F, np.float32)
    px_sum = np.zeros((H, W), np.float64)              # per-pixel mean and frame-to-frame variance of the
    dd_sum = np.zeros((H, W), np.float64)              # raw movie: brightness and noise statistics
    n_px, n_dd, prev = 0, 0, None
    for s, frames in src.batches(cfg.batch):
        for b, f in enumerate(frames):
            t = s + b
            frame_mean[t] = f.mean()
            if frame_mean[t] < dark_thr:          # dark frame: keep the last shift, use it for nothing else
                dark.append(t)
                shifts[t] = shifts[t - 1] if t else 0
                prev = None
                if j < t_off.size and t == t_off[j]:
                    j += 1
                continue
            rf, shifts[t] = reg.register(f)
            fr = f.astype(np.float32)                 # brightness and noise from the raw frames: registering
            px_sum += fr                              # interpolates, which hides part of the sensor noise
            n_px += 1
            if prev is not None:
                dd_sum += (fr - prev) ** 2
                n_dd += 1
            prev = fr
            if t >= next_sample:
                samples.append(rf)
                next_sample = t + 200
            if j < t_off.size and t == t_off[j]:
                hp = highpass(rf, cfg.image_g)
                s1 += hp
                s2 += hp.astype(np.float64) ** 2
                np.maximum(smax, hp, out=smax)
                P = np.pad(hp, R, mode="edge")
                for i, (r0, c0, tm) in enumerate(templates):
                    X[i, :, :, j] = cv2.matchTemplate(P[r0:r0 + tm.shape[0] + 2 * R, c0:c0 + tm.shape[1] + 2 * R], tm, cv2.TM_CCORR)
                j += 1
        if s % 2000 == 0:
            log(f"  pass A: {s + len(frames)}/{F} frames ({time.time() - t_start:.0f} s)")
    if dark:
        log(f"  dark frames: {dark[:10]}{' ...' if len(dark) > 10 else ''} ({len(dark)})")
    n_img = t_off.size - len(set(dark) & set(t_off.tolist()))
    mean_hp = s1 / n_img
    pnr_img = ((smax - mean_hp) / (np.sqrt(np.maximum(s2 / n_img - mean_hp ** 2, 0)) + 1e-6)).astype(np.float32)
    samples = np.stack(samples)
    lens = ndimage.binary_fill_holes((samples > 0.5).mean(0) >= 0.9)      # lens interior, registered coords
    clipped = ndimage.binary_dilation((samples >= 254.5).mean(0) > 0.01)   # 1 px margin for interpolation
    del samples

    # dark frames and the LED settling after them: left out of the trace grid and the frame-match check
    left_out = left_out_frames(dark, F, cfg.settle)

    # --- trace grid (sanity check): median correlation of C with footprint-weighted traces of the
    # high-passed frames at every integer offset (raw frames are biased by uneven neuropil)
    use = ~left_out[t_off]
    Cs = sess.C[:, t_off[use]]
    Cc = Cs - Cs.mean(1, keepdims=True)
    Cn = np.sqrt((Cc ** 2).sum(1))
    r_cell = np.empty((N, G, G), np.float32)
    for i in range(N):
        x = X[i] if use.all() else X[i][..., use]        # no copy without dark frames: bit-identical to before
        x = x - x.mean(-1, keepdims=True)
        r_cell[i] = (x @ Cc[i]) / (np.sqrt((x ** 2).sum(-1)) * Cn[i] + 1e-12)
    del X
    score = np.median(r_cell, 0)
    iy, ix = np.unravel_index(np.argmax(score), score.shape)
    sub = parabolic_peak(score, iy, ix)
    offset_grid = (sess.prior[0] + int(iy - R), sess.prior[1] + int(ix - R))
    offset_grid_subpx = (offset_grid[0] + sub[0], offset_grid[1] + sub[1])

    # --- the offset: footprint sum vs our PNR image, sub-pixel; must agree with the trace grid
    P_norm = peak_normalise(A)
    fp_sum = np.asarray(P_norm.sum(0)).reshape(H, W).astype(np.float32)
    delta = np.array(image_offset(pnr_img, fp_sum, reg_mask, cfg.image_g, cfg.max_shift), np.float64)
    offset = (sess.prior[0] + delta[0], sess.prior[1] + delta[1])
    gap = np.abs(np.array(offset) - np.array(offset_grid_subpx))
    offset_agree = bool((gap <= cfg.offset_agree_px).all())

    def score_at(dy, dx):                                              # bilinear read of the median map
        return float(ndimage.map_coordinates(score, [[R + dy], [R + dx]], order=1, mode="nearest")[0])

    align_r = score_at(*delta)
    away5 = {f"{dy:+d},{dx:+d}": round(score_at(delta[0] + dy, delta[1] + dx), 4)
             if abs(delta[0] + dy) <= R and abs(delta[1] + dx) <= R else None for dy, dx in [(-5, 0), (5, 0), (0, -5), (0, 5)]}
    log(f"  offset {np.round(offset, 2).tolist()} (prior {sess.prior}); median trace r {align_r:.3f}, 5 px away {away5}")
    log(f"  trace grid: peak {offset_grid} (sub-px {np.round(offset_grid_subpx, 2).tolist()}); "
        f"gap {gap.round(2).tolist()} px -> {'agree' if offset_agree else 'DISAGREE'}")
    if not offset_agree:
        log(f"  WARNING: image offset and trace grid differ by more than {cfg.offset_agree_px} px; check this session")

    # --- footprints into our frame (bilinear, once); one rounded centre for every patch
    A_reg = shift_sparse_bilinear(A, (H, W), delta)
    P_reg = peak_normalise(A_reg)
    centres = np.rint(centres_of_mass(A_reg, (H, W))).astype(int)
    p99 = np.percentile(sess.C, 99, axis=1)
    half = k // 2
    reason = np.array([""] * N, dtype="<U16")
    for i, (r, c) in enumerate(centres):
        r0, r1, c0, c1 = r - half, r + half + 1, c - half, c + half + 1
        if r0 < 0 or c0 < 0 or r1 > H or c1 > W or not lens[r0:r1, c0:c1].all():
            reason[i] = "lens_edge"
        elif clipped[r0:r1, c0:c1].any():
            reason[i] = "clipped"
        elif p99[i] <= cfg.p99_min_frac * np.median(p99):
            reason[i] = "flat_C"
    keep = np.where(reason == "")[0]
    Nk = keep.size
    dropped = {kk: int(v) for kk, v in zip(*np.unique(reason[reason != ""], return_counts=True))}
    log(f"  cells: {Nk} kept, {N - Nk} dropped {dropped}")
    if Nk == 0:
        raise SessionRejected(sess.name, "no usable cells", {"dropped": dropped})

    # footprint channels: own (peak 1) and the sum of every other accepted cell, same scale
    S_canvas = np.asarray(P_reg.sum(0)).reshape(H, W).astype(np.float32)
    fp = np.zeros((Nk, 2, k, k), np.float32)
    for n, i in enumerate(keep):
        own = patch_from_canvas(P_reg[i].toarray().reshape(H, W), centres[i], k)
        fp[n, 0] = own
        fp[n, 1] = patch_from_canvas(S_canvas, centres[i], k) - own

    # DeCalciOn masks: footprint pixels above thr of the peak, averaged; hp readout: footprint weights
    Mb = (P_reg > cfg.decalcion_thr).astype(np.float32)
    M_keep = (sparse.diags(1 / np.maximum(np.asarray(Mb.sum(1)).ravel(), 1)) @ Mb)[keep].tocsr()
    A_keep = A_reg[keep].tocsr()
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.decalcion_open, cfg.decalcion_open))

    # --- pass B: patches, baselines, full-rate traces for the frame-match check
    out = Path(out_root) / sess.name
    out.mkdir(parents=True, exist_ok=True)
    patches_path, tmp_path = out / "patches.npy", out / "patches.partial.npy"
    np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.uint8, shape=(Nk, F, k, k)).flush()
    x_full = np.zeros((N, F), np.float32)
    dec = np.zeros((Nk, F), np.float32)
    hp_read = np.zeros((Nk, F), np.float32)
    psum, psq = np.zeros(Nk, np.float64), np.zeros(Nk, np.float64)
    ckeep = centres[keep]
    dark_set = set(dark)
    n_cal_ok = sum(1 for t in range(min(n_cal, F)) if t not in dark_set)
    for s, frames in src.batches(cfg.batch):
        buf = np.empty((Nk, len(frames), k, k), np.uint8)
        for b, f in enumerate(frames):
            t = s + b
            rf = CausalRegistrar.apply(f, *shifts[t])
            buf[:, b] = np.clip(np.rint(cut_patches(rf, ckeep, k)), 0, 255)
            x_full[:, t] = A_reg @ rf.ravel()
            sm = cv2.blur(rf, (3, 3))
            dec[:, t] = M_keep @ (sm - cv2.morphologyEx(sm, cv2.MORPH_OPEN, ker)).ravel()
            hp_read[:, t] = A_keep @ highpass(rf, cfg.image_g).ravel()
            if t < n_cal and t not in dark_set:        # calibration statistics: non-dark frames only
                p = buf[:, b].reshape(Nk, -1).astype(np.float64)
                psum += p.sum(1)
                psq += (p * p).sum(1)
        mm = np.load(tmp_path, mmap_mode="r+")
        mm[:, s:s + len(frames)] = buf
        mm.flush()
        del mm
        if s % 2000 == 0:
            log(f"  pass B: {s + len(frames)}/{F} frames ({time.time() - t_start:.0f} s)")

    match_ok, match_table = frame_match_check(sess.C, x_full, sess.chunk_starts, F, cfg, left_out)
    log(f"  frame-match check: {'pass' if match_ok else 'FAIL'}; lag-0 wins per chunk "
        f"{[min(r['lag0_wins'].values()) for r in match_table]}")
    if not match_ok:
        shutil.rmtree(out, ignore_errors=True)
        raise SessionRejected(sess.name, "lag 0 does not clearly beat lags -2..+2 in every chunk", {"chunks": match_table})
    tmp_path.replace(patches_path)
    npx = n_cal_ok * k * k
    mu = (psum / npx).astype(np.float32)
    sd = np.sqrt(np.maximum(psq / npx - (psum / npx) ** 2, 0)).astype(np.float32)

    C = sess.C[keep].astype(np.float32)
    p99k = np.percentile(C, 99, axis=1).astype(np.float32)
    events = sess.events[keep].astype(np.float32) if sess.events is not None else np.zeros((Nk, F), np.float32)
    has_events = sess.has_events[keep] if sess.has_events is not None else np.zeros(Nk, bool)
    labels = dict(
        centres=centres[keep].astype(np.int32), footprints=fp, C=C, Y=(C / p99k[:, None]).astype(np.float32),
        mu=mu, sd=sd, decalcion=dec, hp_readout=hp_read, shifts=shifts, reference=reg.reference.astype(np.float32),
        offset=np.array(offset, np.float32), align_r=np.float32(align_r), n_cal=np.int32(n_cal),
        fps=np.float64(sess.fps), session=sess.name, mouse=sess.mouse, source=sess.source,
        nwb_ids=sess.nwb_ids[keep].astype(np.int32), events=events, has_events=has_events,
        timestamps=np.asarray(sess.timestamps, np.float64)[:F], genotype=sess.meta.get("genotype", ""),
        drug_group=sess.meta.get("drug_group", ""), dark_frames=np.array(dark, np.int64), frame_mean=frame_mean,
        # audit
        p99=p99k, offset_prior=np.array(sess.prior, np.int32), offset_grid=np.array(offset_grid, np.int32),
        offset_grid_subpx=np.array(offset_grid_subpx, np.float32), offset_agree=np.bool_(offset_agree),
        offset_score=score.astype(np.float32), offset_r_cells=r_cell, reg_mask=reg_mask, lens=lens, clipped=clipped,
        pnr_image=pnr_img, dropped_ids=sess.nwb_ids[reason != ""].astype(np.int32), drop_reason=reason[reason != ""],
    )
    if sess.true_shifts is not None:
        labels["true_shifts"] = sess.true_shifts
    np.savez(out / "labels.npz", **labels)

    summary = {
        "session": sess.name, "mouse": sess.mouse, "source": sess.source, "frames": F, "fps_mean": sess.fps,
        "offset": [round(float(v), 3) for v in offset], "offset_prior": list(sess.prior), "align_r": round(align_r, 4),
        "r_5px_away": away5, "offset_trace_grid": {"peak": list(offset_grid), "subpx": [round(float(v), 2) for v in offset_grid_subpx],
                                                   "gap_to_offset_px": gap.round(3).tolist(), "agree": offset_agree},
        "frame_match": match_table, "cells_accepted": N, "cells_kept": int(Nk), "dropped": dropped,
        "dropped_last_raw_frame": drop_last, "dark_frames": dark, "calibration_frames_used": n_cal_ok,
        "minisim_fit_stats": session_stats(
            shifts=np.delete(shifts, dark, axis=0), fps=sess.fps, frame_mean=np.delete(frame_mean, dark),
            px_mean=px_sum / max(n_px, 1), px_noise_var=dd_sum / max(n_dd, 1) / 2, lens=lens, clipped=clipped,
            n_accepted=N, n_kept=int(Nk), centres=centres, P_reg=P_reg, C=sess.C, events=sess.events,
            has_events=sess.has_events, n_frames=F, dark=dark),
        "shift_range": {"dy": [float(shifts[:, 0].min()), float(shifts[:, 0].max())],
                        "dx": [float(shifts[:, 1].min()), float(shifts[:, 1].max())],
                        "at_max_shift": int((np.abs(shifts) >= cfg.max_shift - 1).any(1).sum())},
        "C_min": float(C.min()), "events_cells_with_column": int(has_events.sum()),
        "baseline_median_r_with_C": {nm: round(float(np.median(rowwise_corr(b, C))), 4)
                                     for nm, b in (("decalcion", dec), ("hp_readout", hp_read))},
        "files_MB": {"patches.npy": round(patches_path.stat().st_size / 1e6, 1),
                     "labels.npz": round((out / "labels.npz").stat().st_size / 1e6, 1)},
        "meta": sess.meta, "seconds": round(time.time() - t_start, 1), **peak_ram(),
    }
    if sess.true_shifts is not None:
        ts_ = sess.true_shifts[:F]
        ref_pos = (ts_ - shifts).mean(0)          # where the reference sits: true shift minus ours, averaged
        err = shifts - (ts_ - ref_pos)
        summary["minisim"] = {"expected_offset": [round(float(v), 3) for v in ref_pos],
                              "offset_error_px": [round(float(o - e), 3) for o, e in zip(offset, ref_pos)],
                              "shift_rms_err_after_cal": [round(float(v), 3) for v in np.sqrt((err[n_cal:] ** 2).mean(0))],
                              "shift_max_err_after_cal": [round(float(v), 3) for v in np.abs(err[n_cal:]).max(0)]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log(f"  wrote {out} in {summary['seconds']} s; {peak_ram()}")
    return summary


def is_done(final_root, session):
    """A session counts as converted once its summary.json is in final_root (copied last)."""
    return (Path(final_root) / session / "summary.json").exists()


def build_and_copy(sess, local_root, final_root, cfg=None, log=print):
    """build() on local disk, then copy the folder to final_root (e.g. Google Drive) with
    summary.json last, so an interrupted copy is never mistaken for a finished session."""
    summary = build(sess, local_root, cfg, log)
    src, dst = Path(local_root) / sess.name, Path(final_root) / sess.name
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("patches.npy", "labels.npz", "summary.json"):
        tmp = dst / (name + ".copying")
        shutil.copyfile(src / name, tmp)
        tmp.replace(dst / name)
    shutil.rmtree(src)
    log(f"  copied to {dst}")
    return summary


# ============================================================================ motion vs MiniSim

AXES = ("dy", "dx")
UM_PER_PX = 1.655   # Miniscope V4 at 600 x 600


def episodes(x, big, merge_gap):
    """Excursions of |x| beyond `big`, runs closer than merge_gap frames merged. Returns
    (start, end, peak, rise) per episode; rise = frames from the last |x| < big / 2 to the peak."""
    beyond = np.abs(x) > big
    edges = np.diff(np.r_[0, beyond.astype(int), 0])
    merged = []
    for s0, e0 in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
        if merged and s0 - merged[-1][1] < merge_gap:
            merged[-1][1] = e0
        else:
            merged.append([s0, e0])
    out = []
    for s0, e0 in merged:
        pk = s0 + int(np.argmax(np.abs(x[s0:e0])))
        pre = np.where(np.abs(x[:s0]) < big / 2)[0]
        out.append((s0, e0, pk, pk - (pre[-1] if pre.size else 0)))
    return out


def principal_axes(s):
    """RMS along the major / minor axis of the motion and the major axis's angle from +y toward +x
    (degrees, folded to [-90, 90)): the parameters of MiniSim's miniscope motion model."""
    d = s - np.median(s, 0)
    w, v = np.linalg.eigh(np.cov(d.T))
    ang = (np.degrees(np.arctan2(v[1, 1], v[0, 1])) + 90) % 180 - 90
    return {"rms_major_px": float(np.sqrt(w[1])), "rms_minor_px": float(np.sqrt(w[0])),
            "axis_ratio": float(np.sqrt(w[0] / w[1])), "axis_deg_from_y": float(ang)}


def stats(s, fps, big=2.0, spike=1.0):
    """Per axis (median removed): std, p99 |shift|, p99 frame-to-frame step, excursions beyond
    `big` px (merged within 0.5 s) and single-frame out-and-back spikes beyond `spike` px."""
    s = np.asarray(s, np.float64)
    d = s - np.median(s, 0)
    out = {"axes": principal_axes(s)}
    q = (lambda a_: [float(v) for v in np.percentile(a_, [10, 50, 90])] if a_.size else None)
    for a, name in enumerate(AXES):
        x = d[:, a]
        step = np.abs(np.diff(x))
        ep = episodes(x, big, merge_gap=int(round(0.5 * fps)))
        dur = np.array([e - s0 for s0, e, _, _ in ep]) if ep else np.zeros(0)
        mid = x[1:-1]
        amp = np.minimum(np.abs(mid - x[:-2]), np.abs(mid - x[2:]))
        spikes = ((mid - x[:-2]) * (mid - x[2:]) > 0) & (amp > spike)
        out[name] = {"std": float(x.std()), "p99_abs": float(np.percentile(np.abs(x), 99)), "max_abs": float(np.abs(x).max()),
                     "p99_step": float(np.percentile(step, 99)), "max_step": float(step.max()),
                     "episodes_per_min": len(ep) / (len(x) / fps / 60), "episode_frames_p10_50_90": q(dur),
                     "episode_rise_frames_p10_50_90": q(np.array([r for *_, r in ep])) if ep else None,
                     "episode_peak_px_p10_50_90": q(np.array([abs(x[p]) for _, _, p, _ in ep])) if ep else None,
                     "single_frame_spikes": int(spikes.sum()), "max_spike_px": float(amp[spikes].max()) if spikes.any() else 0.0}
    return out


def minisim_shifts(n_frames, fps, seeds, **overrides):
    """Rigid shifts from realistic_motion(**overrides), drawn without rendering a movie."""
    from minisim import presets
    from minisim.steps.motion import brain_motion_shifts
    scope = presets.miniscope_v4()
    scope = scope.model_copy(update={"image_sensor": scope.image_sensor.model_copy(update={"n_px_height": 600, "n_px_width": 600})})
    acq = presets.build_spec(scope, presets.ca1(), fps=fps, duration_s=n_frames / fps, seed=0).acquisition
    motion = presets.realistic_motion(nonrigid=False, **overrides)
    return [np.asarray(brain_motion_shifts(motion, acq, n_frames, np.random.default_rng(s)), np.float64) for s in seeds]


def suggest_overrides(real):
    """realistic_motion() overrides for the session's principal axes and burst peaks (p10..p90 of
    the major-axis excursion peaks, um)."""
    ax = real["axes"]
    pk = real["dy" if abs(ax["axis_deg_from_y"]) < 45 else "dx"]["episode_peak_px_p10_50_90"]
    o = {"motion_rms_um": round(ax["rms_major_px"] * UM_PER_PX, 3), "motion_axis_ratio": round(min(ax["axis_ratio"], 1.0), 3),
         "motion_axis_deg": round(ax["axis_deg_from_y"], 1)}
    if pk:
        o.update(burst_min_peak_um=round(pk[0] * UM_PER_PX, 2), burst_max_peak_um=round(pk[2] * UM_PER_PX, 2))
    return o


def fit_overrides(real, n_frames, fps, seeds=range(5)):
    """Small grid over the broadband RMS and the burst parameters, from the session's principal
    axes, matching major-axis std / p99 / frame-to-frame p99 / excursions per minute and minor-axis
    std (squared log ratios). Returns (overrides, loss)."""
    import itertools
    base = suggest_overrides(real)
    major, minor = ("dy", "dx") if abs(real["axes"]["axis_deg_from_y"]) < 45 else ("dx", "dy")
    target = {(major, "std"): real[major]["std"], (major, "p99_abs"): real[major]["p99_abs"],
              (major, "p99_step"): real[major]["p99_step"],
              (major, "episodes_per_min"): max(real[major]["episodes_per_min"], 0.1), (minor, "std"): real[minor]["std"]}
    best = None
    for rms_scale, rate, peak_scale, dur in itertools.product((0.45, 0.6, 0.75, 0.9, 1.0), (0.05, 0.1, 0.2, 0.3),
                                                             (1.0, 1.25), ((1.0, 3.0), (0.5, 2.0))):
        o = dict(base, motion_rms_um=round(base["motion_rms_um"] * rms_scale, 3), burst_rate_hz=rate,
                 burst_min_duration_s=dur[0], burst_max_duration_s=dur[1])
        if "burst_min_peak_um" in base:
            o.update(burst_min_peak_um=round(base["burst_min_peak_um"] * peak_scale, 2),
                     burst_max_peak_um=round(base["burst_max_peak_um"] * peak_scale, 2))
        st = [stats(s, fps) for s in minisim_shifts(n_frames, fps, seeds, **o)]
        loss = sum(np.log(max(np.median([x[a][kk] for x in st]), 1e-3) / v) ** 2 for (a, kk), v in target.items())
        if best is None or loss < best[0]:
            best = (loss, o)
    return best[1], round(float(best[0]), 4)


def cum_power(x, fps, cuts=(0.1, 0.5, 1, 2, 5)):
    """Fraction of the power below each cut frequency (the form MiniSim documents its spectrum in)."""
    x = x - x.mean()
    p = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / fps)
    c = np.cumsum(p[1:]) / p[1:].sum()
    return {f"<{cut} Hz": round(float(np.interp(cut, f[1:], c)), 3) for cut in cuts}


def major_axis(s):
    th = np.radians(principal_axes(s)["axis_deg_from_y"])
    d = s - np.median(s, 0)
    return d[:, 0] * np.cos(th) + d[:, 1] * np.sin(th)


def summarise(per_seed):
    keys = ("std", "p99_abs", "max_abs", "p99_step", "episodes_per_min", "single_frame_spikes")
    out = {ax: {kk: [round(float(f([p[ax][kk] for p in per_seed])), 3) for f in (np.median, np.min, np.max)] for kk in keys}
           for ax in AXES}
    out["axes"] = {kk: round(float(np.median([p["axes"][kk] for p in per_seed])), 3) for kk in per_seed[0]["axes"]}
    return out


def plot_motion(real, t, sim, tuned, t_sim, out, title, big=2.0):
    """Real shifts, MiniSim default and fitted (same length), and zooms on the two largest real
    excursions with one dot per frame."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    col = {"dy": "#2a78d6", "dx": "#eb6834"}            # reference palette slots 1 and 2 (validated pair)
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": ink2, "xtick.color": ink2, "ytick.color": ink2,
                         "axes.edgecolor": grid, "figure.facecolor": surface, "axes.facecolor": surface, "savefig.facecolor": surface})
    real, sim, tuned = (a - np.median(a, 0) for a in (real, sim, tuned))
    lim = np.ceil(max(np.abs(real).max(), np.abs(sim).max(), np.abs(tuned).max()) + 0.5)
    fig = plt.figure(figsize=(10, 9.4), constrained_layout=True)
    gs = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1, 1.1])
    ax_real = fig.add_subplot(gs[0, :])
    ax_sim = fig.add_subplot(gs[1, :], sharex=ax_real, sharey=ax_real)
    ax_tuned = fig.add_subplot(gs[2, :], sharex=ax_real, sharey=ax_real)
    zooms = [fig.add_subplot(gs[3, 0]), fig.add_subplot(gs[3, 1])]

    def style(ax):
        ax.axhline(big, color=ink2, lw=0.6, ls=(0, (3, 3)))
        ax.axhline(-big, color=ink2, lw=0.6, ls=(0, (3, 3)))
        ax.grid(axis="y", color=grid, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    def lines(ax, tt, s, title_, xlabel=False):
        ys = [s[-300:, a].mean() for a in range(2)]
        if abs(ys[0] - ys[1]) < 0.35 * lim:                 # keep the two end labels apart
            lo, hi = np.argsort(ys)
            mid = (ys[0] + ys[1]) / 2
            ys[lo], ys[hi] = mid - 0.175 * lim, mid + 0.175 * lim
        for a, name in enumerate(AXES):
            ax.plot(tt, s[:, a], color=col[name], lw=1.1, label=name, solid_capstyle="round")
            ax.text(tt[-1] + (tt[-1] - tt[0]) * 0.006, ys[a], name, color=ink2, va="center", fontsize=8)
        style(ax)
        ax.set_ylim(-lim, lim)
        ax.set_title(title_, loc="left", fontsize=10, color=ink)
        ax.set_ylabel("shift, px")
        if xlabel:
            ax.set_xlabel("time, s")

    lines(ax_real, t, real, f"{title}: registration shifts (median removed)")
    ax_real.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False, ncol=2, borderaxespad=0.2)
    lines(ax_sim, t_sim, sim, "MiniSim realistic_motion() defaults, seed 0, same length (true rigid shifts)")
    lines(ax_tuned, t_sim, tuned, "MiniSim realistic_motion() with the fitted overrides, seed 0", xlabel=True)
    picks = []
    for i in np.argsort(-np.abs(real).max(1)):
        if all(abs(i - jj) > 150 for jj in picks):
            picks.append(i)
        if len(picks) == 2:
            break
    for ax, i in zip(zooms, sorted(picks)):
        sl = slice(max(i - 60, 0), min(i + 61, len(real)))
        for a, name in enumerate(AXES):
            ax.plot(t[sl], real[sl, a], color=col[name], lw=1.1, marker="o", ms=3.2, mec=surface, mew=0.6, label=name)
        style(ax)
        ax.set_title(f"Zoom: frames {sl.start}-{sl.stop - 1} (one dot per frame)", loc="left", fontsize=10, color=ink)
        ax.set_xlabel("time, s")
        ax.set_ylabel("shift, px")
    zooms[0].legend(loc="best", frameon=False, ncol=2)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    return out


def motion_report(labels_path, out_png, seeds=20):
    """Session shifts vs MiniSim's realistic_motion(): statistics, spectra, fitted overrides, figure."""
    lab = np.load(labels_path)
    shifts, fps = lab["shifts"].astype(np.float64), float(lab["fps"])
    real = stats(shifts, fps)
    sims = minisim_shifts(len(shifts), fps, range(seeds))
    fitted, loss = fit_overrides(real, len(shifts), fps)
    tuned = minisim_shifts(len(shifts), fps, range(seeds), **fitted)
    plot_motion(shifts, np.arange(len(shifts)) / fps, sims[0], tuned[0], np.arange(len(sims[0])) / fps, out_png, str(lab["session"]))
    return {"session": str(lab["session"]), "real": real, "real_spectrum_major_axis": cum_power(major_axis(shifts), fps),
            "minisim_default": summarise([stats(s, fps) for s in sims]),
            "minisim_default_spectrum_major_axis": cum_power(major_axis(sims[0]), fps),
            "overrides_fitted": fitted, "fit_loss": loss, "minisim_fitted": summarise([stats(s, fps) for s in tuned]),
            "minisim_fitted_spectrum_major_axis": cum_power(major_axis(tuned[0]), fps), "figure": str(out_png)}


# ============================================================================ command line

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dandi", help="convert one DANDI session")
    d.add_argument("--folder", required=True, help="e.g. sub-F30/sub-F30_ses-CPFE-F30-S1_ophys")
    d.add_argument("--work", required=True, help="work dir holding raw/ and frames/")
    d.add_argument("--download", action="store_true", help="download and decode the session first if needed")
    m = sub.add_parser("minisim", help="convert one MiniSim seed")
    m.add_argument("--sim-dir", required=True)
    m.add_argument("--movie", required=True)
    m.add_argument("--seed", type=int, required=True)
    for p in (d, m):
        p.add_argument("--out", required=True, help="train_data root; files go to <out>/<session>/")
        p.add_argument("--n-cal", type=int, default=Config.n_cal)
    mo = sub.add_parser("motion", help="registration shifts vs MiniSim motion")
    mo.add_argument("labels")
    mo.add_argument("--out", required=True, help="figure path")
    mo.add_argument("--seeds", type=int, default=20)
    se = sub.add_parser("sessions", help="table of CPFE sessions (remote NWB metadata)")
    se.add_argument("--out", required=True, help="csv path")
    a = ap.parse_args()
    if a.cmd == "motion":
        print(json.dumps(motion_report(a.labels, a.out, a.seeds), indent=1))
        return
    if a.cmd == "sessions":
        table = cpfe_sessions(connect())
        table.to_csv(a.out, index=False)
        print(table.to_string())
        return
    if a.cmd == "dandi":
        configure(a.work)
        if a.download:
            ds = connect()
            convert_session(ds, a.folder)
            fetch_processed(ds, a.folder)
        sess = read_dandi(a.folder)
    else:
        sess = read_minisim(a.sim_dir, a.movie, a.seed)
    try:
        summary = build(sess, a.out, Config(n_cal=a.n_cal))
    except SessionRejected as err:
        print(f"REJECTED {err}\n{json.dumps(err.details, indent=1, default=str)}")
        raise SystemExit(2)
    print(json.dumps({kk: v for kk, v in summary.items() if kk != "frame_match"}, indent=2, default=str))


if __name__ == "__main__":
    main()
