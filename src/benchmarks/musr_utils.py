"""MuSR loader, prompt formatter, and scorer.

Supports the TAUR-Lab/MuSR dataset's named splits such as `murder_mysteries`.
Each example is formatted as a multiple-choice question with lettered options.
"""

import ast
import random
import re
import string
from typing import List, Optional, Tuple

from datasets import load_dataset


SYSTEM_PROMPT = (
    "You are a careful reasoning assistant.\n"
    "Answer the multiple-choice question step by step.\n"
    "The very last line of your response must be exactly:\n\n"
    "Final answer: <LETTER>\n\n"
    "Here <LETTER> must be the single option letter, such as A or B.\n"
    "Do not repeat the option text after the letter.\n"
    "Do not put anything after the final answer line."
)
USER_SUFFIX = "\n/think"

LETTERS = list(string.ascii_uppercase)


def _normalize_choices(raw_choices) -> List[str]:
    if isinstance(raw_choices, list):
        return [str(choice).strip() for choice in raw_choices]
    if isinstance(raw_choices, str):
        parsed = ast.literal_eval(raw_choices)
        if isinstance(parsed, list):
            return [str(choice).strip() for choice in parsed]
    raise ValueError(f"Unsupported MuSR choices format: {type(raw_choices).__name__}")


def _format_examples(ds) -> Tuple[List[str], List[str]]:
    questions: List[str] = []
    golds: List[str] = []
    for ex in ds:
        choices = _normalize_choices(ex["choices"])
        body_lines = [ex["narrative"].strip(), "", ex["question"].strip(), ""]
        for letter, opt in zip(LETTERS, choices):
            body_lines.append(f"{letter}. {opt}")
        questions.append("\n".join(body_lines))
        golds.append(LETTERS[int(ex["answer_index"])])
    return questions, golds


def load_musr(
    split: str = "murder_mysteries",
    num_samples: Optional[int] = None,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    ds = load_dataset("TAUR-Lab/MuSR", split=split)
    if num_samples is not None and num_samples < len(ds):
        rng = random.Random(seed)
        indices = rng.sample(range(len(ds)), num_samples)
        ds = ds.select(indices)
    return _format_examples(ds)


def load_musr_train_val_test(
    split: str = "murder_mysteries",
    num_train_samples: Optional[int] = None,
    num_val_samples: Optional[int] = None,
    num_test_samples: Optional[int] = None,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str]]:
    ds = load_dataset("TAUR-Lab/MuSR", split=split)
    total = len(ds)
    requested_train = total if num_train_samples is None else num_train_samples
    requested_val = 0 if num_val_samples is None else num_val_samples

    if requested_train < 0 or requested_val < 0:
        raise ValueError("num_train_samples and num_val_samples must be >= 0")

    if num_test_samples is None:
        requested_test = total - requested_train - requested_val
    else:
        requested_test = num_test_samples

    if requested_test < 0:
        raise ValueError(
            f"Requested train+val size {requested_train + requested_val} exceeds "
            f"available MuSR '{split}' examples ({total}), leaving no disjoint test set."
        )
    if requested_test < 0 or requested_train + requested_val + requested_test > total:
        raise ValueError(
            f"Requested train+val+test size {requested_train + requested_val + requested_test} "
            f"exceeds available MuSR '{split}' examples ({total})."
        )

    rng = random.Random(seed)
    indices = list(range(total))
    rng.shuffle(indices)

    train_indices = indices[:requested_train]
    val_indices = indices[requested_train:requested_train + requested_val]
    test_start = requested_train + requested_val
    test_indices = indices[test_start:test_start + requested_test]

    train_q, train_a = _format_examples(ds.select(train_indices))
    val_q, val_a = _format_examples(ds.select(val_indices))
    test_q, test_a = _format_examples(ds.select(test_indices))
    return train_q, train_a, val_q, val_a, test_q, test_a


_LETTER_PATTERNS = [
    r"Final answer:\s*\(?([A-Z])\)?\b",
    r"answer is\s*\(?([A-Z])\)?\b",
    r"\\boxed\{\s*([A-Z])\s*\}",
    r"^\s*\(?([A-Z])\)?\s*$",
]


def extract_pred_answer(pred_text: str) -> str:
    for pattern in _LETTER_PATTERNS:
        m = re.search(pattern, pred_text, re.IGNORECASE | re.MULTILINE)
        if m:
            return m.group(1).upper()
    matches = re.findall(r"\b([A-Z])\b", pred_text)
    return matches[-1].upper() if matches else ""


def extract_gold_answer(gold_letter: str) -> str:
    return str(gold_letter).strip().upper()


def score_answer(pred_text: str, gold_letter: str) -> float:
    pred = extract_pred_answer(pred_text)
    gold = extract_gold_answer(gold_letter)
    if not pred or not gold:
        return 0.0
    return 1.0 if pred == gold else 0.0


def score_batch(preds: List[str], golds: List[str]) -> List[float]:
    return [score_answer(p, g) for p, g in zip(preds, golds)]
