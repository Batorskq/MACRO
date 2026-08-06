"""GPQA loader, prompt formatter, and scorer.

Uses the `Idavidrein/gpqa` dataset (gated — requires `huggingface-cli login`).
Each question is presented as a 4-way MCQ; the gold answer is the letter A-D.
"""

import random
import re
from typing import List, Optional, Tuple

from datasets import load_dataset


SYSTEM_PROMPT = (
    "Answer the multiple-choice question.\n"
    "Think step by step, then state the final answer.\n"
    'End with a single final line of the form "Final answer: C" '
    "(one letter: A, B, C, or D)."
)
USER_SUFFIX = ""  # GPQA prompt is self-contained; no Qwen `/think` switch needed.

LETTERS = ["A", "B", "C", "D"]


def load_gpqa(
    split: str = "train",
    num_samples: Optional[int] = None,
    seed: int = 42,
    config: str = "gpqa_main",
) -> Tuple[List[str], List[str]]:
    """Returns (formatted_questions, gold_letters)."""
    ds = load_dataset("Idavidrein/gpqa", config, split=split)
    rng = random.Random(seed)
    if num_samples is not None and num_samples < len(ds):
        indices = rng.sample(range(len(ds)), num_samples)
        ds = ds.select(indices)

    questions: List[str] = []
    golds: List[str] = []
    for i, ex in enumerate(ds):
        # Deterministic per-example shuffle so the same seed gives the same option order.
        local_rng = random.Random(seed * 1000003 + i)
        options = [
            ex["Correct Answer"].strip(),
            ex["Incorrect Answer 1"].strip(),
            ex["Incorrect Answer 2"].strip(),
            ex["Incorrect Answer 3"].strip(),
        ]
        order = list(range(4))
        local_rng.shuffle(order)
        shuffled = [options[k] for k in order]
        gold_letter = LETTERS[order.index(0)]

        body_lines = [ex["Question"].strip(), ""]
        for letter, opt in zip(LETTERS, shuffled):
            body_lines.append(f"{letter}. {opt}")
        questions.append("\n".join(body_lines))
        golds.append(gold_letter)
    return questions, golds


_LETTER_PATTERNS = [
    r"Final answer:\s*\(?([A-D])\)?\b",
    r"answer is\s*\(?([A-D])\)?\b",
    r"\\boxed\{\s*([A-D])\s*\}",
    r"^\s*\(?([A-D])\)?\s*$",
]


def extract_pred_letter(pred_text: str) -> str:
    for pattern in _LETTER_PATTERNS:
        m = re.search(pattern, pred_text, re.IGNORECASE | re.MULTILINE)
        if m:
            return m.group(1).upper()
    # Fallback: last standalone A-D in the text.
    matches = re.findall(r"\b([A-D])\b", pred_text)
    return matches[-1].upper() if matches else ""


def score_answer(pred_text: str, gold_letter: str) -> float:
    pred = extract_pred_letter(pred_text)
    if not pred:
        return 0.0
    return 1.0 if pred == gold_letter.strip().upper() else 0.0


def score_batch(preds: List[str], golds: List[str]) -> List[float]:
    return [score_answer(p, g) for p, g in zip(preds, golds)]
