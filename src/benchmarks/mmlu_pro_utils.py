"""MMLU-Pro loader, prompt formatter, and scorer.

Uses `TIGER-Lab/MMLU-Pro`. Options vary per-question (typically up to 10),
labelled A..J. Gold answer is the letter.
"""

import random
import re
import string
from typing import List, Optional, Tuple

from datasets import load_dataset


SYSTEM_PROMPT = (
    "Answer the multiple-choice question.\n"
    "Think step by step, then state the final answer.\n"
    'End with a single final line of the form "Final answer: C" '
    "(one letter for the correct option)."
)
USER_SUFFIX = ""

LETTERS = list(string.ascii_uppercase)  # A..Z, MMLU-Pro uses up to J


def load_mmlu_pro(
    split: str = "test",
    num_samples: Optional[int] = None,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """Returns (formatted_questions, gold_letters)."""
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split=split)
    rng = random.Random(seed)
    if num_samples is not None and num_samples < len(ds):
        indices = rng.sample(range(len(ds)), num_samples)
        ds = ds.select(indices)

    questions: List[str] = []
    golds: List[str] = []
    for ex in ds:
        options = ex["options"]
        body_lines = [ex["question"].strip(), ""]
        for letter, opt in zip(LETTERS, options):
            body_lines.append(f"{letter}. {opt}")
        questions.append("\n".join(body_lines))
        # `answer` is the gold letter (e.g. "C"); `answer_index` is the int index.
        golds.append(str(ex["answer"]).strip().upper())
    return questions, golds


_LETTER_PATTERNS = [
    r"Final answer:\s*\(?([A-J])\)?\b",
    r"answer is\s*\(?([A-J])\)?\b",
    r"\\boxed\{\s*([A-J])\s*\}",
    r"^\s*\(?([A-J])\)?\s*$",
]


def extract_pred_letter(pred_text: str) -> str:
    for pattern in _LETTER_PATTERNS:
        m = re.search(pattern, pred_text, re.IGNORECASE | re.MULTILINE)
        if m:
            return m.group(1).upper()
    matches = re.findall(r"\b([A-J])\b", pred_text)
    return matches[-1].upper() if matches else ""


def score_answer(pred_text: str, gold_letter: str) -> float:
    pred = extract_pred_letter(pred_text)
    if not pred:
        return 0.0
    return 1.0 if pred == gold_letter.strip().upper() else 0.0


def score_batch(preds: List[str], golds: List[str]) -> List[float]:
    return [score_answer(p, g) for p, g in zip(preds, golds)]
