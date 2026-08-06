"""MACRO on Qwen3-14B loaded in 4-bit NF4.

Deeper model, so the route-length cap grows with the layer count, and the final
candidate set is baseline-anchored: the standard route is the selection floor and
the other four candidates are the highest-probability nonstandard neighbours.
"""

from configs._macro import *  # noqa: F401,F403

CONFIG_ID = "macro_qwen3_14b_4bit"
MODEL = "Qwen/Qwen3-14B"

BATCH_SIZES = {**BATCH_SIZES, **{k: 64 for k in BATCH_SIZES}}

CONFIG = dict(CONFIG)
CONFIG.update({
    "max_sequence_len": 52,
    "num_val_samples": 200,
    "quantization": "4bit",
    "final_anchor_baseline": True,
})
