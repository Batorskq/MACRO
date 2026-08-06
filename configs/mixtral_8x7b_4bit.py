"""MACRO on Mixtral-8x7B-Instruct-v0.1 loaded in 4-bit NF4 (baseline-anchored)."""

from configs._macro import *  # noqa: F401,F403

CONFIG_ID = "macro_mixtral_8x7b_4bit"
MODEL = "mistralai/Mixtral-8x7B-Instruct-v0.1"

BATCH_SIZES = {**BATCH_SIZES, **{k: 64 for k in BATCH_SIZES}}

CONFIG = dict(CONFIG)
CONFIG.update({
    "max_sequence_len": 44,
    "num_val_samples": 200,
    "quantization": "4bit",
    "final_anchor_baseline": True,
})
