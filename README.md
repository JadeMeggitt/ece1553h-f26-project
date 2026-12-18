# Real-time neuron activity from one-photon miniscope video

Closed-loop experiments need each neuron's activity while the video is being recorded: at 29.78 frames per second, within
33.6 ms of each frame. The standard extraction method (CNMF-E) works offline on the whole recording. This repository
estimates every neuron's activity **causally** (from the current and past frames only) on real mouse CA1 data,
DANDI:002047, with the dataset's own CNMF-E trace C as the target. It contains the data pipeline, four fixed real-time
readouts, and four small networks: a patch CNN and a patch GRU that read the pixels around each neuron, a trace cleaner
that reads only the readouts, and a hybrid that reads both, plus a causal Transformer as an additional experiment.

## Results

Median correlation r with CNMF-E's C over all neurons of a set, on the frames after the 1,000-frame calibration period.
Each model was trained 3 times; its test r is the mean ± sd over the 3 runs. Test: mice F20 and F36 (629 neurons). Extra
mice: F04, F12, F38 and F40 (1,005 neurons). Every run's scores are in `experiments/results/`: per session, and per neuron
for the validation and test mice.

| Method | Input | Frames per training example | Test r | Extra mice r | Weights |
|---|---|---|---|---|---|
| ROI average (no learning) | fixed formula | – | 0.509 | 0.481 | 0 |
| ROI minus ring (no learning) | fixed formula | – | 0.791 | 0.830 | 0 |
| DeCalciOn (no learning) | fixed formula | – | 0.765 | 0.793 | 0 |
| High-pass readout (no learning) | fixed formula | – | 0.838 | 0.862 | 0 |
| Patch CNN | pixels | 30-frame window | 0.771 ± 0.011 | 0.795 | 69,825 |
| Patch GRU | pixels | 60-frame clips | 0.821 ± 0.014 | 0.835 | 53,457 |
| Trace cleaner | high-pass readout | 60-frame clips | 0.846 ± 0.007 | 0.851 | 18,945 |
| Trace cleaner, 4 readouts | all 4 readouts | 60-frame clips | 0.853 ± 0.007 | 0.864 | 19,041 |
| Hybrid: patch GRU + 4 readouts | pixels + all 4 readouts | 60-frame clips | 0.854 ± 0.004 | 0.864 | 54,225 |
| Patch GRU | pixels | 128-frame clips | 0.839 ± 0.012 | 0.860 | 53,457 |
| Trace cleaner | high-pass readout | 128-frame clips | 0.863 ± 0.009 | 0.876 | 18,945 |

Live, on the raw video of a test session (F20-S1, 179 neurons, AMD Ryzen 9 5900HX, 4 threads; registration and the
readouts included), the trace cleaner takes 7.0 ms per frame, the four-readout cleaner 8.5 ms, the patch GRU 12.6 ms, the
hybrid 14.2 ms and the patch CNN 38.0 ms, against the 33.6 ms budget. The live outputs match the offline ones (median r
0.999 or higher). Details: `experiments/results/live_*.json`.

## Models

All models read one neuron at a time, with the same weights for every neuron, and output its activity at every frame on the
scale of the training target `Y = C / p99`. Inputs are normalised with each neuron's statistics over the calibration
period.

| Model | Input per frame | Design |
|---|---|---|
| Patch CNN | the last 30 frames of the neuron's 25 × 25 patch plus its own and its neighbours' footprints (32 channels) | two 3 × 3 convolutions, average-pool to 5 × 5, two linear layers; the window is recomputed every frame |
| Patch GRU | the patch and the two footprints (3 × 25 × 25) | a per-frame convolutional encoder (a 64-number summary of the frame), then a GRU with a 64-number memory |
| Trace cleaner | the neuron's z-scored readout(s): the high-pass readout, or all four | a linear layer to 32, then a GRU with a 64-number memory; no pixels |
| Hybrid | the patch GRU's input plus the four z-scored readouts | the patch GRU's encoder, its summary joined with the readouts, then a GRU |

The four fixed readouts are computed live from the registered frame: ROI average (the central 7 × 7 pixels), ROI minus
ring (minus the patch's outer 4-pixel ring), DeCalciOn (a 3 × 3 blur minus a 19 × 19 grey opening, averaged over the
footprint) and the high-pass readout (the frame high-pass filtered and summed under the footprint).

## Additional experiment: causal Transformer

The patch GRU with its GRU replaced by a causal Transformer (`tfm` in `experiments/configs.py`, `Transformer` in
`experiments/models.py`): the same per-frame encoder (a 64-number summary of each frame), then two pre-norm Transformer
blocks (4 heads, MLP width 256) with causal self-attention limited to the last 32 frames per block and a learned bias per
head and distance; stacked, the two blocks see the last 63 frames. It is trained like the patch GRU, but on 90-frame clips
(warm-up 32) with Adam at a learning rate of 0.0005 and gradient-norm clipping at 1.0. Its scores and weights are in
`experiments/results/tfm_s*.json` and `experiments/checkpoints/tfm_s*.pt`.

| Method | Input | Frames per training example | Test r | Extra mice r | Weights |
|---|---|---|---|---|---|
| Causal Transformer | pixels | 90-frame clips | 0.818 ± 0.007 | 0.831 | 132,881 |

It has no carried state, so each live step recomputes the whole 63-frame window (no key/value caching). It is therefore not
in `experiments/results/speed.json`; `python -m experiments.run speed tfm` times it.

## Repository

| Path | What it is |
|---|---|
| `make_training_data.py` | Data: DANDI download, causal registration, footprint placement, the frame-match check, and per-session training files (`train_data/<session>/`: patches, labels, readouts). Design decisions: `CLAUDE.md`, the project's design record. |
| `causal_registration.py` | Causal rigid registration and patch cutting, shared by the conversion and the live loop. |
| `patch_models.py` | The patch CNN and GRU, training, evaluation (r with C, delay, MSE), the fixed readouts, and the live loop. |
| `patch_model_demo.ipynb` | Colab notebook: Part 1 converts sessions, Part 2 trains and evaluates the patch CNN and GRU. |
| `experiments/` | The trace cleaner, the hybrid and the causal Transformer, the settings, scores and weights of every trained run, and the live-loop timing (see below). |
| `demo.ipynb` | Sample input → output: every model of the results table on a small sample of a test session (8 neurons, 114 s), on a laptop CPU in about a minute. |
| `tests/` | `test_patch_models.py` (models and scoring) and `test_build_synthetic.py` (data side). |
| `split.json`, `cpfe_sessions.csv` | The train / validation / test split by mouse, with reserves; the session table. |

### `experiments/`

| File | What it does |
|---|---|
| `configs.py` | Every trained run with its exact settings (names like `cleaner_128_s1` = model + seed). |
| `models.py` | The networks behind one interface (patch CNN, patch GRU, trace cleaner, hybrid, causal Transformer); `build(cfg)`. |
| `data.py` | The four readouts as model inputs (z-scored with calibration statistics) and the training sampler. |
| `train.py` | Causal prediction, scoring and the training loop. |
| `run.py` | Command line: `train`, `evaluate`, `baselines`, `speed`. |
| `live_timing.py` | The live loop on a raw decoded movie for the models of the results table, including the fused high-pass readout. |
| `demo_sample.py` | Cuts the sample that `demo.ipynb` uses. |
| `results/` | Every run's scores (per session and per neuron), the readouts' scores, and the timing. |
| `checkpoints/` | Trained weights of every model, 3 runs each (5.0 MB). |

## Setup

Python 3.12. A GPU helps for training the patch models, but nothing requires one.

```bash
pip install -r requirements.txt
```

`requirements.txt` installs OpenCV on Windows and macOS only, because Colab already has it. On Linux outside Colab, also run
`pip install opencv-python-headless`.

## Data

The real data is DANDI:002047 (CPFE sessions). Convert a session into training files (about 1 GB download, 5 minutes):

```bash
python make_training_data.py dandi --folder sub-F30/sub-F30_ses-CPFE-F30-S1_ophys --work data/dandi_002047 --download --out train_data
```

or run Part 1 of `patch_model_demo.ipynb` on Colab for the whole split. `split.json` lists the mice: training F06, F14,
F26, F28, F30; validation F05; test F20, F36. The extra test mice (F04, F12, F38, F40) are the first reserve of each
group in `split.json` (F34 failed the frame-match check, so F38 replaced it).

## Reproducing the results

With the converted sessions in `train_data/`:

```bash
python -m experiments.run evaluate cnn gru cleaner cleaner_all hybrid gru_128 cleaner_128 --roles test,extra   # re-score the committed weights
python -m experiments.run train cleaner_128 --device cuda      # retrain a model (all its runs), or one run: cleaner_128_s1
python -m experiments.run baselines                            # the four fixed readouts
python -m experiments.run evaluate tfm --roles test,extra      # the causal Transformer (additional experiment)
python -m experiments.run train tfm --device cuda              # retrain it (3 runs)
python -m experiments.run speed --device cpu --threads 8       # model-only time per frame
python -m experiments.live_timing --session sub-F20_ses-CPFE-F20-S1 --movie data/dandi_002047/frames/sub-F20_ses-CPFE-F20-S1.npy
python -m experiments.demo_sample --data train_data            # the demo's data sample
```

Training writes `experiments/runs/<name>/` (weights and log, not committed) and the scores to `experiments/results/`.
The patch CNN and GRU with their original settings can also be trained in Part 2 of `patch_model_demo.ipynb`.

## Demo

Open `demo.ipynb` from the repository root (in Jupyter: `pip install notebook`, then `jupyter notebook demo.ipynb`; or on
Colab) and run all cells. It loads `experiments/demo/demo_sample.npz` (8 neurons × 3,400 frames of a test session), runs
every model of the results table on it on the CPU, plots the outputs against C, and times one live step of each network;
it takes about a minute. The notebook is saved with its outputs, so they can also be read without running it.

## Tests

```bash
pytest tests/                       # about 75 s; RUN_F30=1 adds an end-to-end run on F30-S1 (needs its data)
```
