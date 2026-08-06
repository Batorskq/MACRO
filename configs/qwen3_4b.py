"""MACRO on Qwen3-4B (13 benchmarks, top-5 Viterbi final set)."""

from configs._macro import *  # noqa: F401,F403

CONFIG_ID = "macro_qwen3_4b"
MODEL = "Qwen/Qwen3-4B"

# Roughly half the 1.7B batch sizes: 4B activations do not fit the 1.7B settings
# on a 44GB A40. Pass --batch_size to override; the runner halves automatically
# on out-of-memory.
BATCH_SIZES = {**BATCH_SIZES, **{k: 64 for k in BATCH_SIZES}}
BATCH_SIZES.update({"medqa": 32, "mmlu_pro": 32, "openbookqa": 128, "sciq": 128})
