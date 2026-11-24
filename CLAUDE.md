# ECE1553 project: real-time neuron extraction from one-photon miniscope video

A past-only network that reads each neuron's activity in real time from DANDI:002047 miniscope video, compared against non-learned real-time baselines, trained on real data (distilled from the authors' CNMF-E) and on fitted MiniSim simulations.

Labels: **[verified]** = checked on the files, in the source, or by running it. **[decided]** = a team decision. Everything else is the current design.

## Files

- `make_training_data.py`: everything on the data side. DANDI access (`configure`, `connect`, `cpfe_sessions`, `convert_session`, `fetch_processed`, `movie_info`, `lens_masks`), the conversion (`read_dandi` / `read_minisim` -> `Session`, `build`, `build_and_copy`, `is_done`, `SessionRejected`, `frame_match_check`) and the motion comparison (`stats`, `fit_overrides`, `motion_report`, `plot_motion`). Command line: `python make_training_data.py {sessions|dandi|minisim|motion} ...` (see its docstring).
- `causal_registration.py`: `CausalRegistrar` (causal rigid registration; `fit` on calibration frames, `load_reference` for the online extractor) and `cut_patches`. Shared by the conversion and the online extractor.
- `patch_model_demo.ipynb`: 1.0 setup (both parts); Part 1 converts sessions on a Colab CPU runtime (session table, the approved split mouse by mouse, MiniSim seeds); Part 2 trains and evaluates the models on a GPU runtime (staging, training with checkpoints, reload without retraining, test evaluation, timed live loop).
- `patch_models.py`: the models side (see "Models"). Tests: `tests/test_patch_models.py` (fast) and `RUN_F30=1 pytest tests/test_patch_models.py -s` (F30-S1 end to end).
- `tests/test_build_synthetic.py`: `pytest tests/` (about 75 s). A clean synthetic session (with dark leading frames) must pass, recover the offset, and keep dark frames out of the calibration statistics; C missing only the last frame passes; a frame dropped mid-session is rejected (C one row short or same length); C two rows short is rejected.
- `cpfe_sessions.csv`: the session table (`python make_training_data.py sessions --out cpfe_sessions.csv`).
- `split.json`: the approved split, groups and ordered reserves.
- `requirements.txt`; `figures/F30_S1_shifts.png`.
- Git: commit instead of keeping backup copies. `data/`, `train_data/`, `.venv/` are ignored.
- Laptop: `.venv` (Python 3.12 via uv; `python` on PATH is the Microsoft Store stub). 7.8 GB RAM.

## Dataset [verified]

- DANDI:002047, version `0.261106.0903`. Mouse dorsal CA1, UCLA Miniscope V4.4 through a GRIN lens, GCaMP6s, 47 mice. Read NWB files with h5py, not pynwb.
- Only the CPFE (fear paradigm) movies are raw: FFV1 lossless AVI, 600 x 600 px, 1,000 frames per AVI, about 8,934 frames (5 min) per session, about 1 GB to download, 3.2 GB as a uint8 `.npy`. The open-field movies are heavily compressed; don't use them.
- Frame rate: 29.78 fps = mean over the raw timestamps (rounded to 1 ms, 33/34 ms steps; the median step gives a wrong 29.41). Use frame index for alignment, models and delays (converted to ms with this frame rate).
- About 20% of each frame is black outside the round lens; a bright band toward the upper right can clip at 255.
- Each session: `sub-X/sub-X_ses-CPFE-X-Sn_ophys.nwb` (raw OnePhotonSeries; `external_file` lists the AVIs in `..._ophys/`, `starting_frame` gives the chunk starts; concatenate in that order) and `..._behavior+image+ophys.nwb` (processed).

### Processed NWB [verified on F30-S1; same layout in all 50 CPFE sessions]

Under `processing/ophys/`:
- `ImageSegmentation/PlaneSegmentation/image_mask` (n, 600, 600) float32, (row, column) order, each L2-normalised like CaImAn's A. `accepted` (bool, `ml_keep_probability >= 0.72`) marks the cells to use [decided: accepted cells only, for training, testing and every baseline]. `id` = row. Don't use `decision` or `PlaneSegmentationRegistration`.
- `Fluorescence/C` (frames, n): CNMF-E denoised C, used as is, negatives included. `Fluorescence/events` (frames, m) with `rois` (rows of PlaneSegmentation): DRIADA wavelet events, 0 except single frames at the start of a transient (value = amplitude, C peaks about 21 frames later). All three series share the raw timestamps.
- `processing_parameters` (stage, parameter, value-as-JSON): crop (`up`, `down`, `left`, `right`; 0 in every CPFE session), CNMF-E, NoRMCorre (rigid, max_shifts 35, gSig_filt 8) and curation settings.
- `Images/pnr_motion_corrected`: CaImAn PNR of the authors' motion-corrected movie, aligned with the footprints.
- `general/subject`: `genotype`, `description` ("drug group: ..."), `subject_id`.

## Turning a session into training data (`build`)

1. Decode the AVIs to a uint8 `.npy` (`convert_session`); frames stream from its memmap, peak RAM about 2 GB.
2. **Frame match [decided]**: published sample j is raw frame j. A session is used only if C has as many rows as the video has frames (and the raw NWB's timestamps), or one fewer (then the video's last frame is dropped), and, in every 1,000-frame chunk, lag 0 beats lags -2, -1, +1 and +2 on frame-to-frame differences of C vs our footprint-weighted traces for at least 80% of cells, with median lag-0 r >= 0.05. Otherwise `SessionRejected` is raised and nothing is written. Per-cell wins rather than a fixed gap, because MiniSim's smooth true C keeps r(+-1) close to r(0) (0.24 vs 0.28) while CNMF-E's C does not (F30: about 0.01 vs 0.21). No lag correction, frame-index map or valid mask.
   **[decided 2026-11-24] Dark start left out**: the dark frames and the 30 frames after each (`Config.settle`, LED settling) are left out of the check; a difference is used only if no frame it reads, at any lag, is left out. Otherwise the jump in our traces as the light comes on dominates chunk 0. Chunk 0's differences start at frame 3, so the jump at frame 4 reaches lags -2 to +1 but not +2, and lag +2 then beats lag 0 for about half the cells. [verified] F06-S3, F12-S1 and F01-S3 (4 dark frames each) failed chunk 0 only, with lag 0 winning against lag +2 for 0.56 / 0.64 / 0.53 of cells; with the dark frames left out they pass at 0.99 / 1.00 / 0.98. The light is fully on by the frame after the dark ones, and any settle from 0 to 90 frames gives the same verdict. F30-S3 (5 dark frames) passed before because its jump, at frame 5, lands in every lag's window, +2 included. Rebuilt with the fix, its `patches.npy` is byte-identical and `labels.npz` differs only in the trace-grid audit (`offset_score`, `offset_r_cells`, `offset_grid_subpx`, `align_r` 0.8672 -> 0.8678). A session without dark frames gets exactly the old result.
3. **Dark frames [decided]**: frames darker than 20% of the median calibration-frame brightness (the black frames at the start of 38 sessions and the dim frame while the LED comes on) keep the previous shift and are left out of the reference, the registrar's lens mask, `mu` / `sd`, the lens and clipping masks, the summary images and the brightness and noise statistics; with the 30 settling frames after them, also out of the frame-match check and the trace grid. Listed in `dark_frames`. The online extractor must skip them the same way.
4. **Causal registration**: `CausalRegistrar` fitted on the non-dark frames among 0 to 999 (lens mask from those frames only), applied to every frame; shifts (F, 2) and the reference are saved for the online extractor.
5. **Offset [decided]**: footprints are placed at the crop, then the sub-pixel offset comes from cross-correlating the published footprint sum with our high-pass (gSig 4) PNR image. Sanity check: the trace grid (median correlation of C with footprint-weighted traces of the high-passed frames, +-8 px around the crop, dark and settling frames left out) should agree within 1 px. A disagreement is logged as a warning and recorded (`offset_agree`); it does not reject the session. [verified] F01-S3 disagreed in the Colab batch and still disagrees with its dark frames left out, by (0.67, 1.01) px: its surface is flat near the peak (median r 0.916 at the image offset, 0.926 at the grid peak, 0.61 at 5 px away; 57 cells with scattered per-cell peaks), so the gap is noise, not a wrong offset. The footprint images are shifted by the offset once (bilinear); the frame patch and both footprint patches are cut at the same rounded centre.
6. **Cells**: centre = centre of mass of the shifted footprint. Dropped if the 25 x 25 patch leaves the lens interior (not the eroded mask), touches clipped pixels, or C's p99 is near zero.
7. **Baselines**, per registered frame (causal): DeCalciOn-style (3 x 3 mean, minus a 19 x 19 grey opening, averaged over footprint pixels above 30% of peak) and the high-pass readout (frame high-passed with gSig 4, weighted by the footprint).
8. **Write** `train_data/<session>/`:
   - `patches.npy` uint8 (N, F, 25, 25), registered. Read with `mmap_mode="r"`.
   - `labels.npz`: `centres` (N, 2), `footprints` (N, 2, 25, 25) float32 (own at peak 1, sum of the other accepted cells), `C` and `Y = C / p99` (N, F), `mu`, `sd` (N,) over the calibration frames, `decalcion`, `hp_readout` (N, F), `events` (N, F), `has_events`, `shifts` (F, 2), `reference` (600, 600), `offset` (2,), `align_r`, `n_cal`, `fps`, `timestamps`, `session`, `mouse`, `source`, `nwb_ids`, `genotype`, `drug_group`, `dark_frames`, `frame_mean` (F,); audit: `offset_grid`, `offset_grid_subpx`, `offset_agree`, `offset_score`, `offset_r_cells`, `p99`, `reg_mask`, `lens`, `clipped`, `pnr_image`, `dropped_ids`, `drop_reason`; MiniSim also `true_shifts`.
   - `summary.json`: offset and trace grid, frame-match table (with `left_out` per chunk), cells kept and dropped, `dropped_last_raw_frame`, dark frames, shift range, baseline correlations, file sizes, RAM, time; MiniSim: offset and registration error against the truth.
   - `summary.json["minisim_fit_stats"]` (`session_stats`): frames, rate, frame size; motion (`stats` plus the major-axis spectrum); brightness (lens pixel mean and percentiles, drift last vs first third, lens and clipped fractions; from raw frames); noise (median pixel sd from frame-to-frame differences of raw frames, photon-transfer fit of variance against mean); cells (accepted, kept, lens area, density per mm2, footprint size, nearest-neighbour distance); event rate per minute; kinetics (`kinetics`: rise and decay time constant from the event-triggered average of C around isolated onsets; DRIADA events for real data, true spikes for MiniSim). Synthetic test: noise 8.01 for a true 8, decay 0.57 s for a true 0.65 s.

### F30-S1 results [verified, laptop]

- Offset (1.39, -0.01) px; trace grid (1.50, -0.09), agree. Median trace r at the offset 0.868; 5 px away 0.50 / 0.55 (dy) and 0.68 / 0.70 (dx).
- Frame match passes in all 9 chunks. 140 of 141 accepted cells kept (id 354 dropped: clipped).
- Shifts dy -6.2 to +4.3 px, dx -1.6 to +2.6 px (max_shift 35 is ample).
- Baselines vs C, median r: high-pass readout 0.879, DeCalciOn 0.794.
- `patches.npy` 782 MB, `labels.npz` 31.5 MB; about 10 minutes on the laptop.
- MiniSim smoke test (45 s): offset error 0.10 px vs the true reference position, registration error 0.25 px RMS after calibration.

## Real data: sessions and split

- 50 CPFE sessions, 25 mice (S1 and S3 each), 6,329 accepted cells. Groups: 5xFAD + MK-801 (7 mice), 5xFAD + saline (4), wild type + MK-801 (9), wild type + saline (5).
- **Frame counts [verified, all 50 sessions, `cpfe_sessions.csv`]**: the raw video has exactly one more frame than C in 46 sessions (8,935 vs 8,934; 8,936 vs 8,935; F53-S3 7,993 vs 7,992). Equal only in F05-S1, F20-S1, F29-S1, F30-S1. No mouse has both sessions equal.
- **Where the extra frame is [verified on F30-S3]**: with raw frame 0 removed, lag -1 wins in all 9 chunks (median r about 0.25 vs <= 0.07 at other lags), i.e. C row j = raw frame j throughout and the extra raw frame is the last one; nothing is missing mid-session. Matches the NWB note that the authors' motion-corrected video "holds 1 extra frame at the end".
- **Blank frames [verified, first 1.5 MB of every session's first AVI]**: 38 of 50 sessions start with 2 to 5 all-zero frames, then one dim frame as the LED comes on. Not related to the extra frame (9 sessions with an extra frame have no blank start; F05-S1 has 3 blank frames and no extra). `build` handles them (previous shift kept, left out of the lens mask and images, listed in `blank_frames`).
- **[decided 2026-11-23] Session rule**: a session passes if C has as many rows as the raw video has frames, or exactly one fewer, in which case the raw video's last frame is dropped; the per-chunk frame-match check runs on every session. Both sessions of a mouse must pass.
- **[decided 2026-11-23] Split** (`split.json`; most accepted cells per group, F30 included): train F06, F14, F26, F28, F30; validation F05; test F20 (5xFAD + saline) and F36 (wild type + MK-801). A failing mouse is replaced by the next reserve of its group, in the same split: 5xFAD + MK-801: F12, F01; 5xFAD + saline: F04, F07; wild type + MK-801: F34, F38; wild type + saline: F40, F48. About 19 GB on Drive. The split actually used, with any replacements, is `train_data/_split.json` on Drive.

## Colab batch [decided]

- Part 1 of `patch_model_demo.ipynb` on a CPU runtime. Code from the GitHub repo: cell 1.0 clones https://github.com/JadeMeggitt/ece1553h-f26-project into `/content/ece1553h-f26-project` (`CODE`) or pulls `main` if it is there, then installs `requirements.txt`; the repo is private, so git asks for a read-only token through `getpass`, sent as an HTTP header and never saved. Drive stays mounted for data and checkpoints. Output uncompressed (`patches.npy`, `labels.npz` = an uncompressed zip of `.npy` arrays, `summary.json`) in `MyDrive/ml_project/train_data/`, shared with the team (57 GB free). Build on local disk, copy to Drive with `summary.json` last; skip sessions already on Drive.
- A session that fails a check is recorded in `train_data/_rejected.json`; its mouse is replaced by the next reserve of its group, recorded in `train_data/_split.json`. Drive usage is printed after every mouse.

## Models [decided; built in `patch_models.py` and Part 2 of the notebook]

- `patch_models.py`: `load_split` (Drive's `_split.json`, else `split.json`), `sessions_for`, `stage_sessions`, `SessionData`, `Sampler` (windows with no dark frame inside), `PatchCNN`, `PatchGRU`, `TrainConfig`, `train`, `load_checkpoint`, `predict_session`, `baselines`, `lag_corr`, `evaluate`, `OnlineExtractor`, `live_loop`.
- **[decided 2026-11-23] Event detection is out of scope.** No onset or event-detector metric (the rise detector and its matched-false-alarm latency were removed). The DRIADA events (`events`, `has_events` in `labels.npz`) are kept only to fit MiniSim's event rate (`session_stats` also uses them for the rise and decay estimate in `kinetics`).
- ROI baselines use the central 7 x 7 pixels and the outer 4-pixel ring of the registered patch.

- One example = one neuron: its last T = 30 frames (about 1 s at 29.78 fps) of the 25 x 25 patch, plus two footprint channels (own, neighbours). Input `(patch - mu) / sd`; target `Y = C / p99`; MSE.
- PatchCNN: T + 2 input channels. PatchGRU: per-frame encoder with 3 channels (frame, own, neighbours) and a hidden state, trained on 60-frame sequences.
- Loader reads the per-session files by mouse split. Training copies each session from Drive to `/content` first (after checking free space) and never reads from Drive directly.
- Online extractor: `CausalRegistrar.load_reference(labels['reference'])`, then register, cut, normalise and run the model frame by frame.
- **[decided 2026-11-23] Evaluation**, frames after calibration only, same cells for every method, three scores: (1) correlation with C for every method (median, p25 / p75 over cells), plus MSE against `Y = C / p99` (the training target) for the CNN and GRU; (2) delay: per cell, the shift d in -15 to +15 frames that maximises r of x[t + d] with C[t] (positive = the method lags C), in ms (d / fps), median and p25 / p75 over cells, plus the fraction of cells at the edge of the search; (3) ms per frame for the full live loop on one test session (`live_loop`). Baselines: ROI average, ROI minus ring, DeCalciOn, high-pass readout. OnACID-E left out for now.
- Checkpoints to Drive every few minutes and at the end with the settings (T, patch size, channels, normalisation, train / validation / test mice); keep the best by validation score; a cell reloads a checkpoint for evaluation without retraining.

## MiniSim

```python
from minisim import presets, CellActivity, write_miniscope_daq, load_ground_truth
scope = presets.miniscope_v4()
scope = scope.model_copy(update={"image_sensor": scope.image_sensor.model_copy(update={"n_px_height": 600, "n_px_width": 600})})
spec = presets.build_spec(scope, presets.ca1(), fps=29.78, duration_s=..., seed=SEED,
                          activity=CellActivity(tau_decay_s=2.0), extra_steps=[presets.realistic_motion(**overrides)])
write_miniscope_daq(spec, out_dir, chunk_frames=50, write_npz=False, overwrite=True)
```

- V4 at 600 x 600: 1.655 um per pixel. Writes `Miniscope/N.avi` (1,000 frames each), `timeStamps.csv`, `ground_truth/ground_truth.zarr`. Labels: `gt.detectable` cells (training set and neighbour channel), footprints from `gt.observed_footprints()` (sparse; never build the dense `A_observed`), cut at 5% of peak and L2-normalised; target `gt.C`; `gt.shifts` saved as `true_shifts` (positive = content moves down/right, the `CausalRegistrar` convention).
- Ground-truth footprints sit at zero shift; the registered movie sits at the reference position, so the offset search must find the mean of (true shift - our shift).
- **Motion vs F30-S1** [verified, `motion_report`]: F30 moves mostly along dy (major axis 7.7 deg from +y, RMS 1.43 / 0.41 px, ratio 0.29); `realistic_motion()` defaults to 61 deg (mostly dx), ratio 0.67. Large excursions are multi-frame bursts (median 18 frames, rise 12 frames), mostly toward +dy; slow wander carries 50% of the power below 0.1 Hz. Fitted overrides: `motion_rms_um=1.778, motion_axis_ratio=0.289, motion_axis_deg=7.7, burst_rate_hz=0.2, burst_min_duration_s=0.5, burst_max_duration_s=2.0, burst_min_peak_um=3.63, burst_max_peak_um=7.75` (matches dy p99, step p99, excursion rate, dx std; dy std 1.24 vs 1.42; slow wander and one-sided bursts not reproduced).
- **[decided] After the batch**: fit MiniSim to the real data (frame size, frame rate, 8,934 frames, motion, brightness and noise, number and density of labelled cells, event rate, decay time) and show the comparison table; make 6 seeds through the same conversion: 4 for training fitted to the training mice, 2 for testing, each fitted to one test mouse.

## Colab and Drive

- Free T4 runtime: about 12 GB RAM. Stream from memmaps; never load a whole movie as float32. `/content` is wiped when the runtime ends.
- Drive gets slow with more than about 10,000 items in a folder.

## Sources

- DANDI:002047 https://dandiarchive.org/dandiset/002047 ; BEARMIND https://github.com/iabs-neuro/bearmind ; DRIADA https://arxiv.org/pdf/2607.00851 ; MiniSim https://minisim.readthedocs.io/ ; CaImAn https://github.com/flatironinstitute/CaImAn
