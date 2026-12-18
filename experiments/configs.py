"""Every trained run, with its exact settings. Names end in _s<seed>; a "variant" is the name without the seed.
The names match experiments/results/<name>.json and experiments/checkpoints/<name>.pt.

The models:
  cnn, gru                  the patch CNN (30-frame window) and patch GRU (60-frame clips) of patch_models.py, with their
                            original training settings
  cleaner                   a GRU on the high-pass readout instead of the pixels, trained like the patch GRU
  cleaner_all, hybrid       the cleaner and the hybrid (the patch GRU plus the readouts) on all four readouts
  gru_128, cleaner_128      the patch GRU and the cleaner trained on 128-frame clips instead of 60
  tfm                       an additional experiment, outside the main table (ADDITIONAL): the patch GRU's encoder with a causal
                            Transformer in place of the GRU, trained on 90-frame clips

Keys: arch (models.KIND), readouts (the inputs of the cleaner and the hybrid, from data.READOUTS), width / hidden (model
size), heads / layers / ctx (the Transformer: attention heads, blocks, frames each block looks back), length (training
clip; for the CNN, its window of frames), warmup (clip frames that only warm up the memory and get no loss), steps, batch,
lr (learning rate, 0.001 if absent), clip (gradient-norm clipping, none if absent), seed.
"""
ALL4 = ["roi", "ring", "decalcion", "hp"]
RUNS = {}


def add(name, **cfg):
    RUNS[name] = cfg


for sd in (0, 1, 2):
    add(f"cnn_s{sd}", arch="cnn", width=32, length=30, steps=20000, batch=256, seed=sd)
    add(f"gru_s{sd}", arch="gru", width=16, hidden=64, length=60, warmup=20, steps=10000, batch=32, seed=sd)
    add(f"cleaner_s{sd}", arch="cleaner", readouts=["hp"], hidden=64, length=60, warmup=20, steps=10000, batch=32, seed=sd)
    add(f"cleaner_all_s{sd}", arch="cleaner", readouts=ALL4, hidden=64, length=60, warmup=20, steps=10000, batch=32, seed=sd)
    add(f"hybrid_s{sd}", arch="hybrid", readouts=ALL4, width=16, hidden=64, length=60, warmup=20, steps=10000, batch=32, seed=sd)
    add(f"gru_128_s{sd}", arch="gru", width=16, hidden=64, length=128, warmup=32, steps=10000, batch=32, seed=sd)
    add(f"cleaner_128_s{sd}", arch="cleaner", readouts=["hp"], hidden=64, length=128, warmup=32, steps=10000, batch=32, seed=sd)
    add(f"tfm_s{sd}", arch="tfm", width=16, hidden=64, heads=4, layers=2, ctx=32, length=90, warmup=32, steps=10000, batch=32,
        clip=1.0, lr=5e-4, seed=sd)

MODELS = ["cnn", "gru", "cleaner", "cleaner_all", "hybrid", "gru_128", "cleaner_128"]
NAMES = {"cnn": "Patch CNN (30-frame window)", "gru": "Patch GRU (60-frame clips)", "cleaner": "Trace cleaner (60-frame clips)",
         "cleaner_all": "Trace cleaner, 4 readouts (60-frame clips)", "hybrid": "Hybrid: patch GRU + 4 readouts (60-frame clips)",
         "gru_128": "Patch GRU (128-frame clips)", "cleaner_128": "Trace cleaner (128-frame clips)",
         "tfm": "Causal Transformer (90-frame clips)"}
ADDITIONAL = ["tfm"]                     # trained and scored like the models above, kept out of the main results table
DEMO_MODEL = "cleaner_128"               # its test scores pick the demo sample's neurons


def variant(name):
    return name.rsplit("_s", 1)[0]


def seeds_of(v):
    """The run names of a variant, e.g. 'gru' -> ['gru_s0', 'gru_s1', 'gru_s2']."""
    return sorted(n for n in RUNS if variant(n) == v)
