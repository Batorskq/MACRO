"""MACRO on DeepSeek-R1-Distill-Llama-8B (baseline-anchored, bf16)."""

from configs._macro import *  # noqa: F401,F403

CONFIG_ID = "macro_deepseek_r1_llama_8b"
MODEL = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"

BATCH_SIZES = {**BATCH_SIZES, **{k: 64 for k in BATCH_SIZES}}

CONFIG = dict(CONFIG)
CONFIG.update({
    "max_sequence_len": 44,
    "num_val_samples": 200,
    "final_anchor_baseline": True,
})
