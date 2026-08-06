"""MACRO on Qwen3-8B (13 benchmarks, top-5 Viterbi final set)."""

from configs._macro import *  # noqa: F401,F403

CONFIG_ID = "macro_qwen3_8b"
MODEL = "Qwen/Qwen3-8B"

BATCH_SIZES = {**BATCH_SIZES, **{k: 32 for k in BATCH_SIZES}}
BATCH_SIZES.update({"openbookqa": 64, "sciq": 64})
