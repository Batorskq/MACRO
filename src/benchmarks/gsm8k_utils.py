import re
import random
from typing import List, Optional, Tuple
from datasets import load_dataset

NUMBER_RE = r"-?(?:\d[\d,]*)(?:\.\d+)?"

SYSTEM_PROMPT = (
    "Solve the following grade-school math problem.\n"
    "Think step by step, then give the result.\n"
    'End with a single final line of the form "Final answer: 42" '
    "(the number only)."
)
USER_SUFFIX = ""


def _load_gsm8k_dataset(split: str):
    errors = []
    for dataset_id in ("openai/gsm8k", "gsm8k"):
        try:
            return load_dataset(dataset_id, "main", split=split)
        except Exception as exc:  # noqa: BLE001 - keep fallback details.
            errors.append(f"{dataset_id}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Unable to load GSM8K.\n" + "\n".join(errors))


def load_gsm8k(
    split: str = "train",
    num_samples: Optional[int] = None,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    ds = _load_gsm8k_dataset(split)
    if num_samples is not None and num_samples < len(ds):
        rng = random.Random(seed)
        indices = rng.sample(range(len(ds)), num_samples)
        ds = ds.select(indices)
    questions = [ex["question"] for ex in ds]
    answers = [ex["answer"] for ex in ds]
    return questions, answers


def load_gsm8k_train_val(
    num_train_samples: Optional[int] = None,
    num_val_samples: Optional[int] = None,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str], List[str]]:
    ds = _load_gsm8k_dataset("train")
    total = len(ds)
    requested_train = total if num_train_samples is None else num_train_samples
    requested_val = 0 if num_val_samples is None else num_val_samples
    if requested_train < 0 or requested_val < 0:
        raise ValueError("num_train_samples and num_val_samples must be >= 0")
    if requested_train + requested_val > total:
        raise ValueError(
            f"Requested train+val size {requested_train + requested_val} exceeds "
            f"available GSM8K train examples ({total})."
        )

    rng = random.Random(seed)
    indices = list(range(total))
    rng.shuffle(indices)
    train_indices = indices[:requested_train]
    val_indices = indices[requested_train:requested_train + requested_val]

    train_ds = ds.select(train_indices)
    val_ds = ds.select(val_indices)
    train_q = [ex["question"] for ex in train_ds]
    train_a = [ex["answer"] for ex in train_ds]
    val_q = [ex["question"] for ex in val_ds]
    val_a = [ex["answer"] for ex in val_ds]
    return train_q, train_a, val_q, val_a


def extract_gold_answer(answer_text: str) -> str:
    m = re.search(rf"####\s*({NUMBER_RE})", answer_text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(NUMBER_RE, answer_text)
    return nums[-1].replace(",", "") if nums else ""


def extract_pred_answer(pred_text: str) -> str:
    patterns = [
        rf"####\s*({NUMBER_RE})",
        rf"\\boxed\{{\s*({NUMBER_RE})\s*\}}",
        rf"Final answer:\s*({NUMBER_RE})\b",
        rf"(?:answer is|the answer is|=|\$)\s*({NUMBER_RE})\b",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, pred_text, re.IGNORECASE)
        if matches:
            return matches[-1].replace(",", "").strip()

    nums = re.findall(NUMBER_RE, pred_text)
    return nums[-1].replace(",", "") if nums else ""


def score_answer(pred_text: str, gold_text: str) -> float:
    pred = extract_pred_answer(pred_text)
    gold = extract_gold_answer(gold_text)
    if not pred or not gold:
        return 0.0
    try:
        return 1.0 if abs(float(pred) - float(gold)) < 1e-6 else 0.0
    except ValueError:
        return 1.0 if pred.strip() == gold.strip() else 0.0


def score_batch(preds: List[str], golds: List[str]) -> List[float]:
    return [score_answer(p, g) for p, g in zip(preds, golds)]
