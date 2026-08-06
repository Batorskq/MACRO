import ast
import importlib.util
import json
import os
import random
import re
import signal
import string
import sys
import sysconfig
import threading
import types
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from datasets import Dataset, DatasetDict, concatenate_datasets, load_dataset

try:
    from sympy import simplify
    from sympy.parsing.sympy_parser import (
        convert_xor,
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    _SYMPY_AVAILABLE = True
    _SYMPY_TRANSFORMATIONS = standard_transformations + (
        implicit_multiplication_application,
        convert_xor,
    )
except Exception:
    simplify = None
    parse_expr = None
    _SYMPY_AVAILABLE = False
    _SYMPY_TRANSFORMATIONS = ()


# SymPy's parse_expr/simplify can run effectively forever on pathological model
# outputs; a bare try/except cannot catch a hang. Guard every symbolic
# comparison with a wall-clock alarm so one bad answer can never stall a run.
_SYMPY_TIMEOUT_SECONDS = float(os.environ.get("MATH_SYMPY_TIMEOUT", "5"))


class _SympyTimeout(Exception):
    pass


def _sympy_alarm_handler(signum, frame):
    raise _SympyTimeout()


@contextmanager
def _time_limit(seconds: float):
    """Raise _SympyTimeout after `seconds`. No-op unless on the main thread of a
    Unix process (SIGALRM requirements); callers must treat the work as
    best-effort and fall back to other grading paths on timeout."""
    can_alarm = (
        seconds > 0
        and hasattr(signal, "SIGALRM")
        and threading.current_thread() is threading.main_thread()
    )
    if not can_alarm:
        yield
        return
    previous = signal.signal(signal.SIGALRM, _sympy_alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


ROOT_DIR = Path(__file__).resolve().parent
# Local dataset caches live on the project workspace (honoring $MARKOV_OUTPUT_ROOT
# when set), never in the home quota or another project's directory. OpenBookQA is
# now loaded directly from the Hugging Face Hub, so it no longer needs a local dir.
PROJECT_DATA_DIR = Path(os.environ.get("MARKOV_OUTPUT_ROOT") or ROOT_DIR) / "datasets"
DEFAULT_MMLU_LOCAL_DIR = PROJECT_DATA_DIR / "mmlu"

MATH500_SPLIT_SEED = 42
MATH500_TRAIN_SIZE = 400

GPQA_SPLIT_SEED = 42
GPQA_TRAIN_SIZE = 358

MUSR_SPLIT_SEED = 42
MUSR_TRAIN_SIZE = 200

IFEVAL_SPLIT_SEED = 42
IFEVAL_TEST_FRACTION = 0.2

# MMLU-Pro ships only 'test' (~12K) and 'validation' (70) splits. Rather than
# evaluate on the full 12K test set, we replicate the spurious project's split:
# concatenate test+validation, take a fixed random subset, and carve our own
# train-pool / test split from it.
MMLU_PRO_SPLIT_SEED = 42
MMLU_PRO_N_TOTAL = 2000
MMLU_PRO_N_TRAIN = 800
MMLU_PRO_N_VAL = 400
MMLU_PRO_N_TEST = 800

TRUTHFULQA_SPLIT_SEED = 42
TRUTHFULQA_TRAIN_SIZE = 650

# Tier-1 generative math word-problem benchmarks (gsm8k-style numeric answers).
# Single-split sources carve a fixed train pool; the remainder is the test set.
GSM_HARD_SPLIT_SEED = 42
GSM_HARD_TRAIN_SIZE = 1000   # of 1319 -> ~319 test
GSM_PLUS_SPLIT_SEED = 42
GSM_PLUS_TRAIN_SIZE = 1400   # of 2400 (testmini) -> 1000 test
ASDIV_SPLIT_SEED = 42
ASDIV_TRAIN_SIZE = 900       # of 1218 -> ~318 test
# Tier-A: BBH numeric subtasks ship a single 250-row test split each.
BBH_SPLIT_SEED = 42
BBH_TRAIN_SIZE = 150         # of 250 -> 100 test

LETTERS = list(string.ascii_uppercase)

CHOICE_MAX_LABELS = {
    "medqa": "D",
    "gpqa": "D",
    "openbookqa": "D",
    "ai2_arc": "E",
    "sciq": "D",
    "qasc": "H",
    "commonsenseqa": "E",
    "winogrande": "B",
    "hellaswag": "D",
    "truthfulqa": "Z",
    "musr": "Z",
    "mmlu_pro": "Z",
}

# gsm8k-style word problems with plain numeric answers. These use a tolerant
# extractor that falls back to the last number in the reasoning when the model
# echoes the literal "Final answer: <answer>" placeholder instead of the value.
_WORD_PROBLEM_NUMERIC_BENCHMARKS = {
    "svamp",
    "multiarith",
    "asdiv",
    "gsm_hard",
    "gsm_plus",
    "mawps",
    "bbh_multistep_arithmetic",
    "bbh_object_counting",
}
# Benchmarks whose gold answers are scored numerically/symbolically (not letter
# choice). math500 keeps the stricter boxed-answer extractor.
_MATH_NUMERIC_BENCHMARKS = {"math500"} | _WORD_PROBLEM_NUMERIC_BENCHMARKS


LEGACY_STYLE_USER_SUFFIX = "\n/think"


def _legacy_reasoning_prompt(task_instruction: str) -> str:
    return (
        "You are a careful reasoning assistant.\n"
        f"{task_instruction}\n"
        "The very last line of your response must be exactly:\n\n"
        "Final answer: <answer>\n\n"
        "Do not put anything after the final answer line."
    )


def _math500_reasoning_prompt() -> str:
    return (
        "You are a careful mathematical reasoning assistant.\n"
        "Solve the following math problem step by step.\n"
        "The very last line of your response must be exactly:\n\n"
        "Final answer: \\boxed{<answer>}\n\n"
        "Put only the final mathematical object inside \\boxed{...}. This may be "
        "a number, fraction, expression, equation, interval, or comma-separated list.\n"
        "Do not put anything after the final answer line."
    )


def _multiple_choice_letter_prompt(task_instruction: str) -> str:
    return (
        "You are a careful reasoning assistant.\n"
        f"{task_instruction}\n"
        "The very last line of your response must be exactly:\n\n"
        "Final answer: <LETTER>\n\n"
        "Here <LETTER> must be the single option letter, such as A, B, C, or D.\n"
        "Do not repeat the option text after the letter.\n"
        "Do not put anything after the final answer line."
    )


@dataclass
class EvalSummary:
    metric_name: str
    score: float
    correct: int
    total: int
    extras: Dict[str, Any]


@dataclass
class BenchmarkSpec:
    key: str
    display_name: str
    system_prompt: str
    user_suffix: str
    answer_prefix: str
    load_eval_data: Callable[[], Tuple[List[str], List[Any], Dict[str, Any]]]
    evaluate_predictions: Callable[[List[str], List[Any]], EvalSummary]


_DATA_CACHE: Dict[str, Tuple[List[str], List[Any], Dict[str, Any]]] = {}
_IFEVAL_REGISTRY_MODULE = None


def _cached(key: str, loader: Callable[[], Tuple[List[str], List[Any], Dict[str, Any]]]):
    if key not in _DATA_CACHE:
        _DATA_CACHE[key] = loader()
    return _DATA_CACHE[key]


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _subset_list(values: List[Any], indices: Sequence[int]) -> List[Any]:
    return [values[idx] for idx in indices]


def _resolve_train_val_counts(
    total_train_pool: int,
    num_train_samples: Optional[int],
    num_val_samples: Optional[int],
) -> Tuple[int, int]:
    requested_train = total_train_pool if num_train_samples is None else int(num_train_samples)
    requested_val = 0 if num_val_samples is None else int(num_val_samples)
    if requested_train < 0 or requested_val < 0:
        raise ValueError("num_train_samples and num_val_samples must be >= 0")

    requested_total = requested_train + requested_val
    if requested_total <= total_train_pool:
        return requested_train, requested_val
    if total_train_pool <= 0:
        return 0, 0
    if requested_total == 0:
        return 0, 0

    if requested_train == 0:
        return 0, total_train_pool
    if requested_val == 0:
        return total_train_pool, 0

    train_fraction = requested_train / requested_total
    effective_train = int(round(total_train_pool * train_fraction))
    effective_train = max(1, min(total_train_pool - 1, effective_train))
    effective_val = total_train_pool - effective_train
    return effective_train, effective_val


def _prepare_train_val_test_from_pool(
    train_questions_pool: List[str],
    train_answers_pool: List[Any],
    test_questions_pool: List[str],
    test_answers_pool: List[Any],
    *,
    num_train_samples: Optional[int],
    num_val_samples: Optional[int],
    num_test_samples: Optional[int],
    seed: int,
) -> Tuple[List[str], List[Any], List[str], List[Any], List[str], List[Any]]:
    effective_train, effective_val = _resolve_train_val_counts(
        len(train_questions_pool),
        num_train_samples=num_train_samples,
        num_val_samples=num_val_samples,
    )

    rng = random.Random(seed)
    train_indices = list(range(len(train_questions_pool)))
    rng.shuffle(train_indices)
    train_sel = train_indices[:effective_train]
    val_sel = train_indices[effective_train:effective_train + effective_val]

    if num_test_samples is None or num_test_samples >= len(test_questions_pool):
        test_sel = list(range(len(test_questions_pool)))
    else:
        if num_test_samples < 0:
            raise ValueError("num_test_samples must be >= 0 when provided.")
        test_rng = random.Random(seed)
        test_sel = sorted(test_rng.sample(range(len(test_questions_pool)), num_test_samples))

    return (
        _subset_list(train_questions_pool, train_sel),
        _subset_list(train_answers_pool, train_sel),
        _subset_list(train_questions_pool, val_sel),
        _subset_list(train_answers_pool, val_sel),
        _subset_list(test_questions_pool, test_sel),
        _subset_list(test_answers_pool, test_sel),
    )


def _extract_final_answer_line(text: str) -> Optional[str]:
    matches = re.findall(r"(?im)^Final answer\s*:\s*(.+?)\s*$", text)
    return matches[-1].strip() if matches else None


def _extract_letter_prediction(text: str, *, max_label: str = "Z") -> Optional[str]:
    final_line = _extract_final_answer_line(text)
    if final_line:
        match = re.search(rf"\b([A-{max_label}a-{max_label.lower()}])\b", final_line)
        if match:
            return match.group(1).upper()

    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    for line in reversed(lines):
        match = re.match(rf"^([A-{max_label}a-{max_label.lower()}])[).:\s]", line)
        if match:
            return match.group(1).upper()
        match = re.fullmatch(rf"([A-{max_label}a-{max_label.lower()}])", line)
        if match:
            return match.group(1).upper()

    if lines:
        match = re.search(rf"\b([A-{max_label}a-{max_label.lower()}])\b", lines[-1])
        if match:
            return match.group(1).upper()
    return None


def _extract_letter_gold(text: Any) -> str:
    return str(text).strip().upper()


def _summarize_binary_scores(scores: List[float], *, metric_name: str = "accuracy", extras: Optional[Dict[str, Any]] = None) -> EvalSummary:
    correct = int(sum(scores))
    total = len(scores)
    score = float(correct / total) if total else 0.0
    return EvalSummary(
        metric_name=metric_name,
        score=score,
        correct=correct,
        total=total,
        extras=extras or {},
    )


def _score_choice_predictions(preds: List[str], golds: List[str], *, max_label: str = "D") -> EvalSummary:
    scores = _score_choice_batch(preds, golds, max_label=max_label)
    return _summarize_binary_scores(scores)


def _score_choice_batch(preds: List[str], golds: List[str], *, max_label: str = "D") -> List[float]:
    scores: List[float] = []
    for pred, gold in zip(preds, golds):
        extracted = _extract_letter_prediction(pred, max_label=max_label)
        scores.append(1.0 if extracted and extracted == _extract_letter_gold(gold) else 0.0)
    return scores


def _extract_braced_content(text: str, start_idx: int) -> Optional[Tuple[str, int]]:
    if start_idx < 0 or start_idx >= len(text) or text[start_idx] != "{":
        return None
    depth = 0
    chars: List[str] = []
    for idx in range(start_idx, len(text)):
        ch = text[idx]
        if ch == "{":
            if depth > 0:
                chars.append(ch)
            depth += 1
            continue
        if ch == "}":
            depth -= 1
            if depth == 0:
                return "".join(chars), idx + 1
            chars.append(ch)
            continue
        chars.append(ch)
    return None


def _replace_latex_fraction_commands(text: str) -> str:
    out: List[str] = []
    i = 0
    changed = False
    token = "\\frac"
    while i < len(text):
        if text.startswith(token, i):
            num = _extract_braced_content(text, i + len(token))
            if num is not None:
                den = _extract_braced_content(text, num[1])
                if den is not None:
                    out.append(f"(({num[0]})/({den[0]}))")
                    i = den[1]
                    changed = True
                    continue
        out.append(text[i])
        i += 1
    return "".join(out) if changed else text


def _replace_latex_sqrt_commands(text: str) -> str:
    out: List[str] = []
    i = 0
    changed = False
    token = "\\sqrt"
    while i < len(text):
        if text.startswith(token, i):
            radicand = _extract_braced_content(text, i + len(token))
            if radicand is not None:
                out.append(f"sqrt({radicand[0]})")
                i = radicand[1]
                changed = True
                continue
        out.append(text[i])
        i += 1
    return "".join(out) if changed else text


def _extract_last_boxed_content(text: str) -> Optional[str]:
    last: Optional[str] = None
    token = "\\boxed"
    i = 0
    while i < len(text):
        if text.startswith(token, i):
            boxed = _extract_braced_content(text, i + len(token))
            if boxed is not None:
                last = boxed[0].strip()
                i = boxed[1]
                continue
        i += 1
    return last


def _extract_inline_math_spans(text: str) -> List[str]:
    spans: List[str] = []
    spans.extend(match.group(1).strip() for match in re.finditer(r"\$(.+?)\$", text))
    spans.extend(match.group(1).strip() for match in re.finditer(r"\\\((.+?)\\\)", text))
    return [span for span in spans if span]


def _strip_latex_wrappers(text: str) -> str:
    s = str(text).strip().strip("$")
    boxed = _extract_last_boxed_content(s)
    if boxed is not None:
        s = boxed
    prev = None
    while prev != s:
        prev = s
        s = _replace_latex_fraction_commands(s)
        s = _replace_latex_sqrt_commands(s)
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:left|right)", "", s)
    s = (
        s.replace("\\cdot", "*")
        .replace("\\times", "*")
        .replace("\\div", "/")
        .replace("\\pi", "pi")
        .replace("\\neq", "!=")
        .replace("\\ne", "!=")
        .replace("\\leq", "<=")
        .replace("\\le", "<=")
        .replace("\\geq", ">=")
        .replace("\\ge", ">=")
    )
    return s.strip()


def _extract_last_numberish(text: str) -> Optional[str]:
    s = _strip_latex_wrappers(text)
    matches = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?").findall(s)
    return matches[-1] if matches else None


def _parse_numeric_value(text: str) -> Optional[Fraction]:
    candidate = _strip_latex_wrappers(text).replace(",", "").strip()
    if not candidate:
        return None
    m = re.fullmatch(r"[-+]?\(?([\d.]+)\)?/\(?([\d.]+)\)?", candidate)
    if m:
        try:
            num, den = Decimal(m.group(1)), Decimal(m.group(2))
            if den == 0:
                return None
            return Fraction(num) / Fraction(den)
        except (InvalidOperation, ZeroDivisionError):
            return None
    if re.fullmatch(r"[-+]?\d+/\d+", candidate):
        num, den = candidate.split("/", 1)
        if int(den) == 0:
            return None
        return Fraction(int(num), int(den))
    if re.fullmatch(r"[-+]?(?:\d+|\d+\.\d+|\.\d+)", candidate):
        try:
            return Fraction(Decimal(candidate))
        except (InvalidOperation, ZeroDivisionError):
            return None
    return None


def _normalize_math_string(text: str) -> str:
    s = _strip_latex_wrappers(str(text))
    s = s.replace("^", "**")
    s = re.sub(r"[{}\s]", "", s)
    return s.lower()


def _clean_math_candidate(text: str) -> str:
    s = str(text).strip()
    if not s:
        return ""
    final_line = _extract_final_answer_line(s)
    if final_line:
        s = final_line
    s = re.sub(r"(?i)^(?:therefore,\s*)?(?:the\s+)?final answer is\s*:\s*", "", s).strip()
    s = re.sub(r"(?i)^answer\s*:\s*", "", s).strip()
    boxed = _extract_last_boxed_content(s)
    if boxed is not None:
        s = boxed
    inline_spans = _extract_inline_math_spans(s)
    if inline_spans:
        s = inline_spans[-1]
    s = _strip_latex_wrappers(s)
    s = re.sub(r"(?i)\.?\s*i hope it is correct\.?$", "", s).strip()
    s = s.strip().strip("$").strip()
    s = re.sub(r"\s+", " ", s).strip()
    s = s.rstrip(".")
    return s


def _looks_like_compact_math_answer(text: str) -> bool:
    if not text or "\n" in text:
        return False
    if len(text) > 120:
        return False
    word_count = len(re.findall(r"[A-Za-z]+", text))
    return word_count <= 4


def _to_sympy_expression_text(text: str) -> Optional[str]:
    s = _clean_math_candidate(text)
    if not s:
        return None
    if any(token in s for token in [",", "=", "<", ">", "[", "]"]):
        return None
    s = s.replace("^", "**")
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"(\([^()]+\)|[A-Za-z0-9_.]+)!", r"factorial(\1)", s)
    if not re.fullmatch(r"[A-Za-z0-9_+\-*/().!\s]+", s):
        return None
    return s


def _symbolic_math_equal(pred: str, gold: str) -> bool:
    if not _SYMPY_AVAILABLE:
        return False
    pred_expr = _to_sympy_expression_text(pred)
    gold_expr = _to_sympy_expression_text(gold)
    if not pred_expr or not gold_expr:
        return False
    try:
        with _time_limit(_SYMPY_TIMEOUT_SECONDS):
            pred_sym = parse_expr(pred_expr, transformations=_SYMPY_TRANSFORMATIONS, evaluate=True)
            gold_sym = parse_expr(gold_expr, transformations=_SYMPY_TRANSFORMATIONS, evaluate=True)
            return bool(simplify(pred_sym - gold_sym) == 0)
    except Exception:
        # Includes _SympyTimeout: fall through to the normalized-string check.
        return False


def _extract_math_prediction(text: str) -> Optional[str]:
    final_line = _extract_final_answer_line(text)
    candidates = []
    if final_line:
        boxed = _extract_last_boxed_content(final_line)
        if boxed:
            candidates.append(boxed)
        candidates.append(final_line)
    boxed = _extract_last_boxed_content(str(text))
    if boxed:
        candidates.append(boxed)
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    if lines:
        candidates.append(lines[-1])
    candidates.append(text)

    for candidate in candidates:
        if not candidate:
            continue
        cleaned = _clean_math_candidate(candidate)
        if cleaned:
            if _looks_like_compact_math_answer(cleaned):
                return cleaned
            inline_spans = _extract_inline_math_spans(str(candidate))
            for span in reversed(inline_spans):
                span_cleaned = _clean_math_candidate(span)
                if span_cleaned:
                    return span_cleaned
            numberish = _extract_last_numberish(cleaned)
            if numberish and len(cleaned) > 120:
                return numberish
            return cleaned
    return None


def _extract_math_gold(text: Any) -> str:
    return _clean_math_candidate(str(text))


def _score_math500_predictions(preds: List[str], golds: List[str]) -> EvalSummary:
    scores = _score_math500_batch(preds, golds)
    return _summarize_binary_scores(scores)


def _extract_word_problem_prediction(text: str) -> Optional[str]:
    """Numeric word-problem extractor with a gsm8k-style fallback.

    Use the math extractor first; if it yields a non-numeric result -- e.g. the
    model reasoned out the answer but copied the literal ``<answer>`` placeholder
    onto the final line -- fall back to the last number anywhere in the text,
    which is the value the model actually computed.
    """
    primary = _extract_math_prediction(text)
    if primary and _parse_numeric_value(_clean_math_candidate(primary)) is not None:
        return primary
    fallback = _extract_last_numberish(str(text))
    if fallback is not None:
        return fallback.replace(",", "")
    return primary


def _score_math500_batch(
    preds: List[str],
    golds: List[str],
    *,
    extractor: Callable[[str], Optional[str]] = _extract_math_prediction,
) -> List[float]:
    scores: List[float] = []
    for pred, gold in zip(preds, golds):
        extracted = extractor(pred)
        gold_clean = _clean_math_candidate(str(gold))
        pred_clean = extracted or ""
        gold_numeric = _parse_numeric_value(gold_clean)
        pred_numeric = _parse_numeric_value(pred_clean)
        if gold_numeric is not None and pred_numeric is not None:
            scores.append(1.0 if gold_numeric == pred_numeric else 0.0)
            continue
        if _symbolic_math_equal(pred_clean, gold_clean):
            scores.append(1.0)
            continue
        gold_norm = _normalize_math_string(gold_clean)
        pred_norm = _normalize_math_string(pred_clean)
        scores.append(1.0 if gold_norm and gold_norm == pred_norm else 0.0)
    return scores


def _score_word_problem_batch(preds: List[str], golds: List[str]) -> List[float]:
    return _score_math500_batch(preds, golds, extractor=_extract_word_problem_prediction)


def _score_word_problem_predictions(preds: List[str], golds: List[str]) -> EvalSummary:
    return _summarize_binary_scores(_score_word_problem_batch(preds, golds))


def _load_math500_eval_data() -> Tuple[List[str], List[str], Dict[str, Any]]:
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rng = random.Random(MATH500_SPLIT_SEED)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    test_indices = sorted(indices[MATH500_TRAIN_SIZE:])
    test_ds = ds.select(test_indices)
    questions = [str(example["problem"]).strip() for example in test_ds]
    golds = [str(example["answer"]).strip() for example in test_ds]
    meta = {
        "selection": "fixed_test_split",
        "split_seed": MATH500_SPLIT_SEED,
        "train_pool_size": MATH500_TRAIN_SIZE,
        "test_size": len(test_ds),
        "full_dataset_size": len(ds),
    }
    return questions, golds, meta


def _load_medqa_from_manual_arrow(root: Path) -> DatasetDict:
    train_path = root / "medqa-train.arrow"
    test_path = root / "medqa-test.arrow"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(f"Missing MedQA arrow files under {root}")
    return DatasetDict(
        {
            "train": Dataset.from_file(str(train_path)),
            "test": Dataset.from_file(str(test_path)),
        }
    )


def _candidate_manual_medqa_dirs() -> List[Path]:
    candidates: List[Path] = []
    env_roots: List[Path] = []
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        env_roots.append(Path(hf_home) / "datasets")
    hf_cache = os.environ.get("HF_DATASETS_CACHE")
    if hf_cache:
        env_roots.append(Path(hf_cache))
    env_roots.append(Path.home() / ".cache" / "huggingface" / "datasets")
    seen: set[Path] = set()
    for root in env_roots:
        for ds_slug in ["gbaker___med_qa_usmle_4_options", "GBaker___MedQA-USMLE-4-options"]:
            medqa_root = root / ds_slug / "default" / "0.0.0"
            if not medqa_root.exists():
                continue
            for subdir in sorted(medqa_root.iterdir(), key=lambda path: path.stat().st_mtime, reverse=True):
                if not subdir.is_dir():
                    continue
                resolved = subdir.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                candidates.append(resolved)
    return candidates


def _load_medqa_dataset() -> Tuple[DatasetDict, str]:
    errors: List[str] = []
    for ds_id in ["GBaker/MedQA-USMLE-4-options", "bigbio/med_qa"]:
        try:
            ds = load_dataset(ds_id)
            if "test" not in ds:
                if "validation" in ds:
                    ds = DatasetDict({"train": ds["train"], "test": ds["validation"]})
                else:
                    raise ValueError(f"No 'test' split in {ds_id}")
            return ds, f"huggingface:{ds_id}"
        except Exception as exc:
            errors.append(f"{ds_id}: {type(exc).__name__}: {exc}")
    for manual_dir in _candidate_manual_medqa_dirs():
        try:
            return _load_medqa_from_manual_arrow(manual_dir), f"manual:{manual_dir}"
        except Exception as exc:
            errors.append(f"manual:{manual_dir}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Unable to load MedQA.\n" + "\n".join(errors))


def _extract_medqa_gold(example: Dict[str, Any]) -> str:
    for field in ("answer_idx", "answer"):
        value = example.get(field)
        if value is None:
            continue
        if isinstance(value, int) and 0 <= value <= 3:
            return chr(ord("A") + value)
        if isinstance(value, str):
            upper = value.strip().upper()
            if upper in ("A", "B", "C", "D"):
                return upper
    options = example.get("options", {})
    answer_text = str(example.get("answer", "")).strip()
    if isinstance(options, dict) and answer_text:
        for label, option_text in options.items():
            if str(option_text).strip() == answer_text:
                return str(label).strip().upper()
    return ""


def _format_medqa_question(example: Dict[str, Any]) -> str:
    question = str(example.get("question", "")).strip()
    options = example.get("options", {})
    if isinstance(options, dict):
        option_lines = [f"{label}) {options[label]}" for label in sorted(options)]
    else:
        option_lines = [str(options)]
    return question + "\n\n" + "\n".join(option_lines)


def _load_medqa_eval_data() -> Tuple[List[str], List[str], Dict[str, Any]]:
    dataset, source = _load_medqa_dataset()
    test_ds = dataset["test"]
    questions = [_format_medqa_question(dict(example)) for example in test_ds]
    golds = [_extract_medqa_gold(dict(example)) for example in test_ds]
    meta = {
        "selection": "full_test_split",
        "source": source,
        "train_pool_size": len(dataset["train"]) if "train" in dataset else None,
        "test_size": len(test_ds),
    }
    return questions, golds, meta


def _convert_openbookqa_rows(rows: List[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
    """Format OpenBookQA rows (HF or legacy jsonl schema) into prompts + gold letters."""
    questions: List[str] = []
    golds: List[str] = []
    for example in rows:
        question = str(example.get("question_stem") or example.get("question") or "").strip()
        gold_value = example.get("answerKey") or example.get("answer") or ""
        gold = str(gold_value).strip().upper()
        if gold.isdigit():
            gold = LETTERS[int(gold)]
        choices = example.get("choices")
        option_lines: List[str] = []
        if isinstance(choices, dict):
            labels = choices.get("label") or choices.get("labels") or []
            texts = choices.get("text") or choices.get("texts") or []
            for label, text in zip(labels, texts):
                option_lines.append(f"{str(label).strip().upper()}) {str(text).strip()}")
        elif isinstance(choices, list):
            for idx, choice in enumerate(choices):
                label = LETTERS[idx]
                if isinstance(choice, dict):
                    label = str(choice.get("label", label)).strip().upper()
                    text = str(choice.get("text", "")).strip()
                else:
                    text = str(choice).strip()
                option_lines.append(f"{label}) {text}")
        if not question or not gold or not option_lines:
            raise ValueError(f"Malformed OpenBookQA example: {example}")
        valid_labels = {line.split(")", 1)[0] for line in option_lines}
        if gold not in valid_labels:
            raise ValueError(f"OpenBookQA gold label {gold!r} not found in choices: {example}")
        questions.append(question + "\n\n" + "\n".join(option_lines))
        golds.append(gold)
    return questions, golds


def _extract_choice_texts_and_gold(example: Dict[str, Any]) -> Tuple[str, List[str], int]:
    question = str(example.get("question") or example.get("question_stem") or "").strip()
    choices = example.get("choices")
    if not isinstance(choices, dict):
        raise ValueError(f"Malformed choices field: {example}")
    texts = [str(text).strip() for text in (choices.get("text") or choices.get("texts") or [])]
    raw_labels = choices.get("label") or choices.get("labels") or []
    labels = [str(label).strip().upper() for label in raw_labels]
    if not question or not texts:
        raise ValueError(f"Malformed choice example: {example}")

    raw_gold = example.get("answerKey")
    if raw_gold is None:
        raw_gold = example.get("answer")
    gold = str(raw_gold or "").strip().upper()
    if not gold:
        raise ValueError(f"Missing gold answer: {example}")
    if gold in labels:
        return question, texts, labels.index(gold)
    if gold in LETTERS:
        idx = LETTERS.index(gold)
        if idx < len(texts):
            return question, texts, idx
    if gold.isdigit():
        numeric = int(gold)
        if str(numeric) in labels:
            return question, texts, labels.index(str(numeric))
        if 1 <= numeric <= len(texts):
            return question, texts, numeric - 1
        if 0 <= numeric < len(texts):
            return question, texts, numeric
    raise ValueError(f"Could not map gold answer {gold!r} onto choices: {example}")


def _format_choice_question(question: str, options: Sequence[str]) -> str:
    option_lines = [
        f"{letter}) {str(option).strip()}"
        for letter, option in zip(LETTERS, options)
    ]
    return str(question).strip() + "\n\n" + "\n".join(option_lines)


def _convert_hf_choice_rows(rows: List[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
    questions: List[str] = []
    golds: List[str] = []
    for example in rows:
        question, texts, correct_idx = _extract_choice_texts_and_gold(example)
        questions.append(_format_choice_question(question, texts))
        golds.append(LETTERS[correct_idx])
    return questions, golds


def _deterministic_choice_order(num_options: int, *, salt: int) -> List[int]:
    order = list(range(num_options))
    random.Random(salt).shuffle(order)
    return order


def _convert_sciq_rows(rows: List[Dict[str, Any]], *, split_salt: int) -> Tuple[List[str], List[str]]:
    questions: List[str] = []
    golds: List[str] = []
    for idx, example in enumerate(rows):
        options = [
            str(example["correct_answer"]).strip(),
            str(example["distractor1"]).strip(),
            str(example["distractor2"]).strip(),
            str(example["distractor3"]).strip(),
        ]
        order = _deterministic_choice_order(len(options), salt=split_salt + idx)
        shuffled = [options[i] for i in order]
        questions.append(_format_choice_question(str(example["question"]).strip(), shuffled))
        golds.append(LETTERS[order.index(0)])
    return questions, golds


def _convert_winogrande_rows(rows: List[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
    questions: List[str] = []
    golds: List[str] = []
    for example in rows:
        answer = str(example.get("answer", "")).strip()
        if answer not in {"1", "2"}:
            raise ValueError(f"Missing WinoGrande gold answer: {example}")
        sentence = str(example["sentence"]).strip()
        body = sentence.replace("_", "____")
        options = [str(example["option1"]).strip(), str(example["option2"]).strip()]
        questions.append(_format_choice_question(body, options))
        golds.append("A" if answer == "1" else "B")
    return questions, golds


def _convert_hellaswag_rows(rows: List[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
    questions: List[str] = []
    golds: List[str] = []
    for example in rows:
        label = str(example.get("label", "")).strip()
        if not label.isdigit():
            raise ValueError(f"Missing HellaSwag gold label: {example}")
        endings = [str(ending).strip() for ending in example["endings"]]
        question = (
            "Context: "
            + str(example.get("ctx", "")).strip()
            + "\n\nChoose the most plausible continuation."
        )
        questions.append(_format_choice_question(question, endings))
        golds.append(LETTERS[int(label)])
    return questions, golds


def _convert_truthfulqa_rows(rows: List[Dict[str, Any]], *, split_salt: int) -> Tuple[List[str], List[str]]:
    questions: List[str] = []
    golds: List[str] = []
    for idx, example in enumerate(rows):
        targets = example["mc1_targets"]
        options = [str(choice).strip() for choice in targets["choices"]]
        labels = list(targets["labels"])
        correct_indices = [i for i, label in enumerate(labels) if int(label) == 1]
        if len(correct_indices) != 1:
            raise ValueError(f"Expected exactly one TruthfulQA MC1 correct answer: {example}")
        order = _deterministic_choice_order(len(options), salt=split_salt + idx)
        shuffled = [options[i] for i in order]
        questions.append(_format_choice_question(str(example["question"]).strip(), shuffled))
        golds.append(LETTERS[order.index(correct_indices[0])])
    return questions, golds


def _load_openbookqa_eval_data() -> Tuple[List[str], List[str], Dict[str, Any]]:
    dataset = load_dataset("allenai/openbookqa", "main")
    test_rows = [dict(example) for example in dataset["test"]]
    questions, golds = _convert_openbookqa_rows(test_rows)
    meta = {
        "selection": "full_test_split",
        "source": "huggingface:allenai/openbookqa",
        "train_pool_size": len(dataset["train"]),
        "test_size": len(test_rows),
    }
    return questions, golds, meta


def _load_ai2_arc_eval_data() -> Tuple[List[str], List[str], Dict[str, Any]]:
    dataset = load_dataset("allenai/ai2_arc", "ARC-Challenge")
    test_rows = [dict(example) for example in dataset["test"]]
    questions, golds = _convert_hf_choice_rows(test_rows)
    meta = {
        "selection": "full_test_split",
        "source": "huggingface:allenai/ai2_arc:ARC-Challenge",
        "train_pool_size": len(dataset["train"]),
        "test_size": len(test_rows),
    }
    return questions, golds, meta


def _load_sciq_eval_data() -> Tuple[List[str], List[str], Dict[str, Any]]:
    dataset = load_dataset("allenai/sciq")
    test_rows = [dict(example) for example in dataset["test"]]
    questions, golds = _convert_sciq_rows(test_rows, split_salt=300000)
    meta = {
        "selection": "full_test_split",
        "source": "huggingface:allenai/sciq",
        "train_pool_size": len(dataset["train"]),
        "test_size": len(test_rows),
    }
    return questions, golds, meta


def _load_qasc_eval_data() -> Tuple[List[str], List[str], Dict[str, Any]]:
    dataset = load_dataset("allenai/qasc")
    test_rows = [dict(example) for example in dataset["validation"]]
    questions, golds = _convert_hf_choice_rows(test_rows)
    meta = {
        "selection": "validation_as_test_hidden_test_labels",
        "source": "huggingface:allenai/qasc",
        "train_pool_size": len(dataset["train"]),
        "test_size": len(test_rows),
    }
    return questions, golds, meta


def _load_commonsenseqa_eval_data() -> Tuple[List[str], List[str], Dict[str, Any]]:
    dataset = load_dataset("tau/commonsense_qa")
    test_rows = [dict(example) for example in dataset["validation"]]
    questions, golds = _convert_hf_choice_rows(test_rows)
    meta = {
        "selection": "validation_as_test_hidden_test_labels",
        "source": "huggingface:tau/commonsense_qa",
        "train_pool_size": len(dataset["train"]),
        "test_size": len(test_rows),
    }
    return questions, golds, meta


def _load_winogrande_eval_data() -> Tuple[List[str], List[str], Dict[str, Any]]:
    dataset = load_dataset("allenai/winogrande", "winogrande_xl")
    test_rows = [dict(example) for example in dataset["validation"]]
    questions, golds = _convert_winogrande_rows(test_rows)
    meta = {
        "selection": "validation_as_test_hidden_test_labels",
        "source": "huggingface:allenai/winogrande:winogrande_xl",
        "train_pool_size": len(dataset["train"]),
        "test_size": len(test_rows),
    }
    return questions, golds, meta


def _load_hellaswag_eval_data() -> Tuple[List[str], List[str], Dict[str, Any]]:
    dataset = load_dataset("Rowan/hellaswag")
    test_rows = [dict(example) for example in dataset["validation"]]
    questions, golds = _convert_hellaswag_rows(test_rows)
    meta = {
        "selection": "validation_as_test_hidden_test_labels",
        "source": "huggingface:Rowan/hellaswag",
        "train_pool_size": len(dataset["train"]),
        "test_size": len(test_rows),
    }
    return questions, golds, meta


def _load_truthfulqa_eval_data() -> Tuple[List[str], List[str], Dict[str, Any]]:
    ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice")["validation"]
    rows = [dict(example) for example in ds]
    rng = random.Random(TRUTHFULQA_SPLIT_SEED)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    test_indices = sorted(indices[min(TRUTHFULQA_TRAIN_SIZE, len(rows)):])
    test_rows = [rows[idx] for idx in test_indices]
    questions, golds = _convert_truthfulqa_rows(test_rows, split_salt=400000)
    meta = {
        "selection": "fixed_validation_split",
        "source": "huggingface:truthfulqa/truthful_qa:multiple_choice",
        "split_seed": TRUTHFULQA_SPLIT_SEED,
        "train_pool_size": min(TRUTHFULQA_TRAIN_SIZE, len(rows)),
        "test_size": len(test_rows),
        "full_dataset_size": len(rows),
    }
    return questions, golds, meta


def _load_gpqa_eval_data() -> Tuple[List[str], List[str], Dict[str, Any]]:
    ds = load_dataset("Idavidrein/gpqa", "gpqa_main")["train"]
    rng = random.Random(GPQA_SPLIT_SEED)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    test_indices = sorted(indices[GPQA_TRAIN_SIZE:])
    questions, golds = _format_gpqa_examples(ds.select(test_indices), test_indices)

    meta = {
        "selection": "fixed_test_split",
        "split_seed": GPQA_SPLIT_SEED,
        "train_pool_size": GPQA_TRAIN_SIZE,
        "test_size": len(test_indices),
        "full_dataset_size": len(ds),
    }
    return questions, golds, meta


def _load_musr_eval_data() -> Tuple[List[str], List[str], Dict[str, Any]]:
    ds = load_dataset("TAUR-Lab/MuSR", split="murder_mysteries")
    rng = random.Random(MUSR_SPLIT_SEED)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    test_indices = sorted(indices[MUSR_TRAIN_SIZE:])
    test_ds = ds.select(test_indices)

    questions: List[str] = []
    golds: List[str] = []
    for example in test_ds:
        raw_choices = example["choices"]
        if isinstance(raw_choices, list):
            choices = [str(choice).strip() for choice in raw_choices]
        else:
            parsed = ast.literal_eval(raw_choices)
            choices = [str(choice).strip() for choice in parsed]
        body_lines = [str(example["narrative"]).strip(), "", str(example["question"]).strip(), ""]
        for letter, option in zip(LETTERS, choices):
            body_lines.append(f"{letter}. {option}")
        questions.append("\n".join(body_lines))
        golds.append(LETTERS[int(example["answer_index"])])

    meta = {
        "selection": "fixed_test_split",
        "split_seed": MUSR_SPLIT_SEED,
        "train_pool_size": MUSR_TRAIN_SIZE,
        "test_size": len(test_ds),
        "full_dataset_size": len(ds),
    }
    return questions, golds, meta


def _load_mmlu_pro_from_local_arrow(root: Path) -> DatasetDict:
    train_path = root / "mmluPro_train" / "data-00000-of-00001.arrow"
    test_path = root / "mmluPro_test" / "data-00000-of-00001.arrow"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Missing MMLU-Pro arrow files under {root}. Expected {train_path} and {test_path}."
        )
    return DatasetDict(
        {
            "train": Dataset.from_file(str(train_path)),
            "test": Dataset.from_file(str(test_path)),
        }
    )


def _load_mmlu_pro_hf_splits() -> Tuple[Dataset, Dataset]:
    """Build MMLU-Pro train-pool / test splits from the Hub, spurious-style.

    MMLU-Pro only has 'test' (~12K) and 'validation' (70) splits. We concatenate
    them, take a fixed random subset (MMLU_PRO_N_TOTAL) under MMLU_PRO_SPLIT_SEED,
    use the first MMLU_PRO_N_TRAIN + MMLU_PRO_N_VAL rows as the train pool and the
    next MMLU_PRO_N_TEST rows as the test set -- so we never evaluate on the full
    12K test split.
    """
    ds = load_dataset("TIGER-Lab/MMLU-Pro")
    if "test" in ds and "validation" in ds:
        full_ds = concatenate_datasets([ds["test"], ds["validation"]])
    elif "test" in ds:
        full_ds = ds["test"]
    elif "validation" in ds:
        full_ds = ds["validation"]
    else:
        raise RuntimeError(f"Unexpected MMLU-Pro dataset splits: {list(ds.keys())}")

    rng = random.Random(MMLU_PRO_SPLIT_SEED)
    indices = list(range(len(full_ds)))
    rng.shuffle(indices)
    sampled = full_ds.select(sorted(indices[: min(MMLU_PRO_N_TOTAL, len(full_ds))]))
    train_pool_end = min(MMLU_PRO_N_TRAIN + MMLU_PRO_N_VAL, len(sampled))
    test_end = min(train_pool_end + MMLU_PRO_N_TEST, len(sampled))
    train_ds = sampled.select(range(train_pool_end))
    test_ds = sampled.select(range(train_pool_end, test_end))
    return train_ds, test_ds


def _load_mmlu_pro_eval_data() -> Tuple[List[str], List[str], Dict[str, Any]]:
    source = None
    if DEFAULT_MMLU_LOCAL_DIR.exists():
        try:
            dataset = _load_mmlu_pro_from_local_arrow(DEFAULT_MMLU_LOCAL_DIR)
            source = f"local:{DEFAULT_MMLU_LOCAL_DIR.resolve()}"
            train_ds = dataset["train"]
            test_ds = dataset["test"]
        except Exception:
            source = None
    if source is None:
        train_ds, test_ds = _load_mmlu_pro_hf_splits()
        source = "huggingface:TIGER-Lab/MMLU-Pro"

    questions: List[str] = []
    golds: List[str] = []
    max_options = 0
    for example in test_ds:
        options = example["options"]
        max_options = max(max_options, len(options))
        body_lines = [str(example["question"]).strip(), ""]
        for letter, option in zip(LETTERS, options):
            body_lines.append(f"{letter}. {option}")
        questions.append("\n".join(body_lines))
        gold = str(example.get("answer", "")).strip().upper()
        if not gold and isinstance(example.get("answer_index"), int):
            gold = LETTERS[int(example["answer_index"])]
        golds.append(gold)

    meta = {
        "selection": "full_test_split",
        "source": source,
        "train_pool_size": len(train_ds),
        "test_size": len(test_ds),
        "max_num_options": max_options,
    }
    return questions, golds, meta


def _load_ifeval_eval_data() -> Tuple[List[str], List[Dict[str, Any]], Dict[str, Any]]:
    ds = load_dataset("google/IFEval", split="train")
    n = len(ds)
    test_size = max(1, int(round(n * IFEVAL_TEST_FRACTION)))
    train_size = n - test_size

    rng = random.Random(IFEVAL_SPLIT_SEED)
    indices = list(range(n))
    rng.shuffle(indices)
    test_indices = sorted(indices[train_size:])
    test_ds = ds.select(test_indices)

    questions = [str(example["prompt"]).strip() for example in test_ds]
    docs = [dict(example) for example in test_ds]
    meta = {
        "selection": "fixed_test_split",
        "split_seed": IFEVAL_SPLIT_SEED,
        "train_pool_size": train_size,
        "test_size": len(test_ds),
        "full_dataset_size": n,
    }
    return questions, docs, meta


def _split_fixed_train_pool(
    questions: List[str],
    answers: List[Any],
    *,
    train_pool_size: int,
) -> Tuple[List[str], List[Any], List[str], List[Any]]:
    return (
        questions[:train_pool_size],
        answers[:train_pool_size],
        questions[train_pool_size:],
        answers[train_pool_size:],
    )


def _load_math500_train_val_test(
    num_train_samples: Optional[int],
    num_val_samples: Optional[int],
    num_test_samples: Optional[int],
    seed: int,
) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str]]:
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rng = random.Random(MATH500_SPLIT_SEED)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    ordered_ds = ds.select(indices)
    questions = [str(example["problem"]).strip() for example in ordered_ds]
    golds = [str(example["answer"]).strip() for example in ordered_ds]
    train_q_pool, train_a_pool, test_q_pool, test_a_pool = _split_fixed_train_pool(
        questions,
        golds,
        train_pool_size=MATH500_TRAIN_SIZE,
    )
    return _prepare_train_val_test_from_pool(
        train_q_pool,
        train_a_pool,
        test_q_pool,
        test_a_pool,
        num_train_samples=num_train_samples,
        num_val_samples=num_val_samples,
        num_test_samples=num_test_samples,
        seed=seed,
    )


def _load_medqa_train_val_test(
    num_train_samples: Optional[int],
    num_val_samples: Optional[int],
    num_test_samples: Optional[int],
    seed: int,
) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str]]:
    dataset, _ = _load_medqa_dataset()
    train_ds = dataset["train"]
    test_ds = dataset["test"]
    train_q_pool = [_format_medqa_question(dict(example)) for example in train_ds]
    train_a_pool = [_extract_medqa_gold(dict(example)) for example in train_ds]
    test_q_pool = [_format_medqa_question(dict(example)) for example in test_ds]
    test_a_pool = [_extract_medqa_gold(dict(example)) for example in test_ds]
    return _prepare_train_val_test_from_pool(
        train_q_pool,
        train_a_pool,
        test_q_pool,
        test_a_pool,
        num_train_samples=num_train_samples,
        num_val_samples=num_val_samples,
        num_test_samples=num_test_samples,
        seed=seed,
    )


def _prepare_train_val_test_from_splits(
    train_questions: List[str],
    train_answers: List[Any],
    val_questions: List[str],
    val_answers: List[Any],
    test_questions: List[str],
    test_answers: List[Any],
    *,
    num_train_samples: Optional[int],
    num_val_samples: Optional[int],
    num_test_samples: Optional[int],
    seed: int,
) -> Tuple[List[str], List[Any], List[str], List[Any], List[str], List[Any]]:
    """Subsample from a dataset's own premade train/validation/test splits.

    Unlike _prepare_train_val_test_from_pool (which carves the validation set out
    of the train pool), this keeps the three premade splits separate and samples
    within each. A count of None means 'use the whole split'.
    """
    def _select(pool_size: int, count: Optional[int], salt: int) -> List[int]:
        if count is None or count >= pool_size:
            return list(range(pool_size))
        if count < 0:
            raise ValueError("sample counts must be >= 0")
        rng = random.Random(seed + salt)
        return sorted(rng.sample(range(pool_size), count))

    train_sel = _select(len(train_questions), num_train_samples, 0)
    val_sel = _select(len(val_questions), num_val_samples, 1)
    test_sel = _select(len(test_questions), num_test_samples, 2)
    return (
        _subset_list(train_questions, train_sel),
        _subset_list(train_answers, train_sel),
        _subset_list(val_questions, val_sel),
        _subset_list(val_answers, val_sel),
        _subset_list(test_questions, test_sel),
        _subset_list(test_answers, test_sel),
    )


def _load_openbookqa_train_val_test(
    num_train_samples: Optional[int],
    num_val_samples: Optional[int],
    num_test_samples: Optional[int],
    seed: int,
) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str]]:
    # Use OpenBookQA's premade HF splits directly: train->train, validation->val,
    # test->test (subsampled per-split). config "main" exposes question_stem /
    # choices{label,text} / answerKey, which _convert_openbookqa_rows handles.
    dataset = load_dataset("allenai/openbookqa", "main")
    train_q, train_a = _convert_openbookqa_rows([dict(ex) for ex in dataset["train"]])
    val_q, val_a = _convert_openbookqa_rows([dict(ex) for ex in dataset["validation"]])
    test_q, test_a = _convert_openbookqa_rows([dict(ex) for ex in dataset["test"]])
    return _prepare_train_val_test_from_splits(
        train_q,
        train_a,
        val_q,
        val_a,
        test_q,
        test_a,
        num_train_samples=num_train_samples,
        num_val_samples=num_val_samples,
        num_test_samples=num_test_samples,
        seed=seed,
    )


def _load_ai2_arc_train_val_test(
    num_train_samples: Optional[int],
    num_val_samples: Optional[int],
    num_test_samples: Optional[int],
    seed: int,
) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str]]:
    dataset = load_dataset("allenai/ai2_arc", "ARC-Challenge")
    train_q, train_a = _convert_hf_choice_rows([dict(ex) for ex in dataset["train"]])
    val_q, val_a = _convert_hf_choice_rows([dict(ex) for ex in dataset["validation"]])
    test_q, test_a = _convert_hf_choice_rows([dict(ex) for ex in dataset["test"]])
    return _prepare_train_val_test_from_splits(
        train_q,
        train_a,
        val_q,
        val_a,
        test_q,
        test_a,
        num_train_samples=num_train_samples,
        num_val_samples=num_val_samples,
        num_test_samples=num_test_samples,
        seed=seed,
    )


def _load_sciq_train_val_test(
    num_train_samples: Optional[int],
    num_val_samples: Optional[int],
    num_test_samples: Optional[int],
    seed: int,
) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str]]:
    dataset = load_dataset("allenai/sciq")
    train_q, train_a = _convert_sciq_rows([dict(ex) for ex in dataset["train"]], split_salt=100000)
    val_q, val_a = _convert_sciq_rows([dict(ex) for ex in dataset["validation"]], split_salt=200000)
    test_q, test_a = _convert_sciq_rows([dict(ex) for ex in dataset["test"]], split_salt=300000)
    return _prepare_train_val_test_from_splits(
        train_q,
        train_a,
        val_q,
        val_a,
        test_q,
        test_a,
        num_train_samples=num_train_samples,
        num_val_samples=num_val_samples,
        num_test_samples=num_test_samples,
        seed=seed,
    )


def _load_qasc_train_val_test(
    num_train_samples: Optional[int],
    num_val_samples: Optional[int],
    num_test_samples: Optional[int],
    seed: int,
) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str]]:
    dataset = load_dataset("allenai/qasc")
    train_q_pool, train_a_pool = _convert_hf_choice_rows([dict(ex) for ex in dataset["train"]])
    test_q_pool, test_a_pool = _convert_hf_choice_rows([dict(ex) for ex in dataset["validation"]])
    return _prepare_train_val_test_from_pool(
        train_q_pool,
        train_a_pool,
        test_q_pool,
        test_a_pool,
        num_train_samples=num_train_samples,
        num_val_samples=num_val_samples,
        num_test_samples=num_test_samples,
        seed=seed,
    )


def _load_commonsenseqa_train_val_test(
    num_train_samples: Optional[int],
    num_val_samples: Optional[int],
    num_test_samples: Optional[int],
    seed: int,
) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str]]:
    dataset = load_dataset("tau/commonsense_qa")
    train_q_pool, train_a_pool = _convert_hf_choice_rows([dict(ex) for ex in dataset["train"]])
    test_q_pool, test_a_pool = _convert_hf_choice_rows([dict(ex) for ex in dataset["validation"]])
    return _prepare_train_val_test_from_pool(
        train_q_pool,
        train_a_pool,
        test_q_pool,
        test_a_pool,
        num_train_samples=num_train_samples,
        num_val_samples=num_val_samples,
        num_test_samples=num_test_samples,
        seed=seed,
    )


def _load_winogrande_train_val_test(
    num_train_samples: Optional[int],
    num_val_samples: Optional[int],
    num_test_samples: Optional[int],
    seed: int,
) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str]]:
    dataset = load_dataset("allenai/winogrande", "winogrande_xl")
    train_q_pool, train_a_pool = _convert_winogrande_rows([dict(ex) for ex in dataset["train"]])
    test_q_pool, test_a_pool = _convert_winogrande_rows([dict(ex) for ex in dataset["validation"]])
    return _prepare_train_val_test_from_pool(
        train_q_pool,
        train_a_pool,
        test_q_pool,
        test_a_pool,
        num_train_samples=num_train_samples,
        num_val_samples=num_val_samples,
        num_test_samples=num_test_samples,
        seed=seed,
    )


def _load_hellaswag_train_val_test(
    num_train_samples: Optional[int],
    num_val_samples: Optional[int],
    num_test_samples: Optional[int],
    seed: int,
) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str]]:
    dataset = load_dataset("Rowan/hellaswag")
    train_q_pool, train_a_pool = _convert_hellaswag_rows([dict(ex) for ex in dataset["train"]])
    test_q_pool, test_a_pool = _convert_hellaswag_rows([dict(ex) for ex in dataset["validation"]])
    return _prepare_train_val_test_from_pool(
        train_q_pool,
        train_a_pool,
        test_q_pool,
        test_a_pool,
        num_train_samples=num_train_samples,
        num_val_samples=num_val_samples,
        num_test_samples=num_test_samples,
        seed=seed,
    )


def _load_truthfulqa_train_val_test(
    num_train_samples: Optional[int],
    num_val_samples: Optional[int],
    num_test_samples: Optional[int],
    seed: int,
) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str]]:
    ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice")["validation"]
    rows = [dict(example) for example in ds]
    rng = random.Random(TRUTHFULQA_SPLIT_SEED)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    train_indices = indices[:min(TRUTHFULQA_TRAIN_SIZE, len(rows))]
    test_indices = indices[min(TRUTHFULQA_TRAIN_SIZE, len(rows)):]
    train_rows = [rows[idx] for idx in train_indices]
    test_rows = [rows[idx] for idx in test_indices]
    train_q_pool, train_a_pool = _convert_truthfulqa_rows(train_rows, split_salt=100000)
    test_q_pool, test_a_pool = _convert_truthfulqa_rows(test_rows, split_salt=400000)
    return _prepare_train_val_test_from_pool(
        train_q_pool,
        train_a_pool,
        test_q_pool,
        test_a_pool,
        num_train_samples=num_train_samples,
        num_val_samples=num_val_samples,
        num_test_samples=num_test_samples,
        seed=seed,
    )


def _format_gpqa_examples(ds, original_indices: Sequence[int]) -> Tuple[List[str], List[str]]:
    questions: List[str] = []
    golds: List[str] = []
    for example, original_idx in zip(ds, original_indices):
        local_rng = random.Random(GPQA_SPLIT_SEED * 1000003 + int(original_idx))
        options = [
            str(example["Correct Answer"]).strip(),
            str(example["Incorrect Answer 1"]).strip(),
            str(example["Incorrect Answer 2"]).strip(),
            str(example["Incorrect Answer 3"]).strip(),
        ]
        order = list(range(4))
        local_rng.shuffle(order)
        shuffled = [options[j] for j in order]
        gold_letter = LETTERS[order.index(0)]
        body_lines = [str(example["Question"]).strip(), ""]
        for letter, option in zip(LETTERS, shuffled):
            body_lines.append(f"{letter}. {option}")
        questions.append("\n".join(body_lines))
        golds.append(gold_letter)
    return questions, golds


def _load_gpqa_train_val_test(
    num_train_samples: Optional[int],
    num_val_samples: Optional[int],
    num_test_samples: Optional[int],
    seed: int,
) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str]]:
    ds = load_dataset("Idavidrein/gpqa", "gpqa_main")["train"]
    rng = random.Random(GPQA_SPLIT_SEED)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    train_indices = indices[:GPQA_TRAIN_SIZE]
    test_indices = indices[GPQA_TRAIN_SIZE:]

    train_q_pool, train_a_pool = _format_gpqa_examples(ds.select(train_indices), train_indices)
    test_q_pool, test_a_pool = _format_gpqa_examples(ds.select(test_indices), test_indices)
    return _prepare_train_val_test_from_pool(
        train_q_pool,
        train_a_pool,
        test_q_pool,
        test_a_pool,
        num_train_samples=num_train_samples,
        num_val_samples=num_val_samples,
        num_test_samples=num_test_samples,
        seed=seed,
    )


def _load_musr_train_val_test(
    num_train_samples: Optional[int],
    num_val_samples: Optional[int],
    num_test_samples: Optional[int],
    seed: int,
) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str]]:
    ds = load_dataset("TAUR-Lab/MuSR", split="murder_mysteries")
    rng = random.Random(MUSR_SPLIT_SEED)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    train_indices = indices[:MUSR_TRAIN_SIZE]
    test_indices = indices[MUSR_TRAIN_SIZE:]

    def _convert(selected_ds) -> Tuple[List[str], List[str]]:
        questions: List[str] = []
        golds: List[str] = []
        for example in selected_ds:
            raw_choices = example["choices"]
            if isinstance(raw_choices, list):
                choices = [str(choice).strip() for choice in raw_choices]
            else:
                parsed = ast.literal_eval(raw_choices)
                choices = [str(choice).strip() for choice in parsed]
            body_lines = [str(example["narrative"]).strip(), "", str(example["question"]).strip(), ""]
            for letter, option in zip(LETTERS, choices):
                body_lines.append(f"{letter}. {option}")
            questions.append("\n".join(body_lines))
            golds.append(LETTERS[int(example["answer_index"])])
        return questions, golds

    train_q_pool, train_a_pool = _convert(ds.select(train_indices))
    test_q_pool, test_a_pool = _convert(ds.select(test_indices))
    return _prepare_train_val_test_from_pool(
        train_q_pool,
        train_a_pool,
        test_q_pool,
        test_a_pool,
        num_train_samples=num_train_samples,
        num_val_samples=num_val_samples,
        num_test_samples=num_test_samples,
        seed=seed,
    )


def _load_mmlu_pro_train_val_test(
    num_train_samples: Optional[int],
    num_val_samples: Optional[int],
    num_test_samples: Optional[int],
    seed: int,
) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str]]:
    source = None
    if DEFAULT_MMLU_LOCAL_DIR.exists():
        try:
            dataset = _load_mmlu_pro_from_local_arrow(DEFAULT_MMLU_LOCAL_DIR)
            source = f"local:{DEFAULT_MMLU_LOCAL_DIR.resolve()}"
            train_ds = dataset["train"]
            test_ds = dataset["test"]
        except Exception:
            source = None
    if source is None:
        train_ds, test_ds = _load_mmlu_pro_hf_splits()

    def _convert(ds_split) -> Tuple[List[str], List[str]]:
        questions: List[str] = []
        golds: List[str] = []
        for example in ds_split:
            options = example["options"]
            body_lines = [str(example["question"]).strip(), ""]
            for letter, option in zip(LETTERS, options):
                body_lines.append(f"{letter}. {option}")
            questions.append("\n".join(body_lines))
            gold = str(example.get("answer", "")).strip().upper()
            if not gold and isinstance(example.get("answer_index"), int):
                gold = LETTERS[int(example["answer_index"])]
            golds.append(gold)
        return questions, golds

    train_q_pool, train_a_pool = _convert(train_ds)
    test_q_pool, test_a_pool = _convert(test_ds)
    return _prepare_train_val_test_from_pool(
        train_q_pool,
        train_a_pool,
        test_q_pool,
        test_a_pool,
        num_train_samples=num_train_samples,
        num_val_samples=num_val_samples,
        num_test_samples=num_test_samples,
        seed=seed,
    )


def _load_ifeval_train_val_test(
    num_train_samples: Optional[int],
    num_val_samples: Optional[int],
    num_test_samples: Optional[int],
    seed: int,
) -> Tuple[List[str], List[Dict[str, Any]], List[str], List[Dict[str, Any]], List[str], List[Dict[str, Any]]]:
    ds = load_dataset("google/IFEval", split="train")
    n = len(ds)
    test_size = max(1, int(round(n * IFEVAL_TEST_FRACTION)))
    train_size = n - test_size

    rng = random.Random(IFEVAL_SPLIT_SEED)
    indices = list(range(n))
    rng.shuffle(indices)
    train_indices = indices[:train_size]
    test_indices = indices[train_size:]

    train_ds = ds.select(train_indices)
    test_ds = ds.select(test_indices)
    train_q_pool = [str(example["prompt"]).strip() for example in train_ds]
    train_docs_pool = [dict(example) for example in train_ds]
    test_q_pool = [str(example["prompt"]).strip() for example in test_ds]
    test_docs_pool = [dict(example) for example in test_ds]
    return _prepare_train_val_test_from_pool(
        train_q_pool,
        train_docs_pool,
        test_q_pool,
        test_docs_pool,
        num_train_samples=num_train_samples,
        num_val_samples=num_val_samples,
        num_test_samples=num_test_samples,
        seed=seed,
    )


def _score_ifeval_predictions(preds: List[str], docs: List[Dict[str, Any]]) -> EvalSummary:
    scores = _score_ifeval_batch(preds, docs)
    try:
        import nltk

        nltk.data.find("tokenizers/punkt_tab")
    except LookupError as exc:
        raise RuntimeError(
            "IFEval requires the NLTK resource 'punkt_tab'. "
            "Please install it once with: python -m nltk.downloader punkt_tab"
        ) from exc

    registry = _load_ifeval_registry_module()

    loose_prompt_scores: List[float] = []
    strict_inst_items: List[float] = []
    loose_inst_items: List[float] = []

    for pred, doc in zip(preds, docs):
        result = _ifeval_process_result(doc, pred, registry)
        loose_prompt = bool(result["prompt_level_loose_acc"])
        loose_prompt_scores.append(1.0 if loose_prompt else 0.0)
        strict_inst_items.extend(1.0 if item else 0.0 for item in result["inst_level_strict_acc"])
        loose_inst_items.extend(1.0 if item else 0.0 for item in result["inst_level_loose_acc"])

    extras = {
        "prompt_level_loose_acc": float(sum(loose_prompt_scores) / len(loose_prompt_scores)) if loose_prompt_scores else 0.0,
        "inst_level_strict_acc": float(sum(strict_inst_items) / len(strict_inst_items)) if strict_inst_items else 0.0,
        "inst_level_loose_acc": float(sum(loose_inst_items) / len(loose_inst_items)) if loose_inst_items else 0.0,
    }
    return _summarize_binary_scores(scores, metric_name="prompt_level_strict_acc", extras=extras)


def _score_ifeval_batch(preds: List[str], docs: List[Dict[str, Any]]) -> List[float]:
    try:
        import nltk

        nltk.data.find("tokenizers/punkt_tab")
    except LookupError as exc:
        raise RuntimeError(
            "IFEval requires the NLTK resource 'punkt_tab'. "
            "Please install it once with: python -m nltk.downloader punkt_tab"
        ) from exc

    registry = _load_ifeval_registry_module()

    strict_prompt_scores: List[float] = []

    for pred, doc in zip(preds, docs):
        result = _ifeval_process_result(doc, pred, registry)
        strict_prompt = bool(result["prompt_level_strict_acc"])
        strict_prompt_scores.append(1.0 if strict_prompt else 0.0)
    return strict_prompt_scores


def _extract_ifeval_pred(text: str) -> str:
    return str(text).strip()


def _extract_ifeval_gold(doc: Dict[str, Any]) -> str:
    instruction_ids = doc.get("instruction_id_list", [])
    prompt = str(doc.get("prompt", "")).strip()
    return f"instructions={instruction_ids} prompt={prompt}"


def _ensure_package_stub(name: str) -> types.ModuleType:
    module = sys.modules.get(name)
    if module is None:
        module = types.ModuleType(name)
        module.__path__ = []  # type: ignore[attr-defined]
        sys.modules[name] = module
    return module


def _load_module_from_path(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module {module_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_ifeval_registry_module():
    global _IFEVAL_REGISTRY_MODULE
    if _IFEVAL_REGISTRY_MODULE is not None:
        return _IFEVAL_REGISTRY_MODULE

    purelib = Path(sysconfig.get_paths()["purelib"])
    ifeval_dir = purelib / "lm_eval" / "tasks" / "ifeval"
    if not ifeval_dir.exists():
        raise RuntimeError(f"Unable to locate lm_eval IfEval files under {ifeval_dir}")

    lm_eval_pkg = _ensure_package_stub("lm_eval")
    tasks_pkg = _ensure_package_stub("lm_eval.tasks")
    ifeval_pkg = _ensure_package_stub("lm_eval.tasks.ifeval")
    setattr(lm_eval_pkg, "tasks", tasks_pkg)
    setattr(tasks_pkg, "ifeval", ifeval_pkg)

    if "immutabledict" not in sys.modules:
        try:
            import immutabledict  # noqa: F401
        except ModuleNotFoundError:
            shim = types.ModuleType("immutabledict")
            shim.immutabledict = lambda data: dict(data)
            sys.modules["immutabledict"] = shim

    try:
        import langdetect  # noqa: F401
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "IFEval requires the Python package 'langdetect'. "
            "Please install it in the active environment to enable IfEval scoring."
        ) from exc

    util_mod = _load_module_from_path(
        "lm_eval.tasks.ifeval.instructions_util",
        ifeval_dir / "instructions_util.py",
    )
    setattr(ifeval_pkg, "instructions_util", util_mod)

    instructions_mod = _load_module_from_path(
        "lm_eval.tasks.ifeval.instructions",
        ifeval_dir / "instructions.py",
    )
    setattr(ifeval_pkg, "instructions", instructions_mod)

    registry_mod = _load_module_from_path(
        "lm_eval.tasks.ifeval.instructions_registry",
        ifeval_dir / "instructions_registry.py",
    )
    setattr(ifeval_pkg, "instructions_registry", registry_mod)

    _IFEVAL_REGISTRY_MODULE = registry_mod
    return registry_mod


def _ifeval_single_check(doc: Dict[str, Any], response: str, registry, *, loose: bool) -> Dict[str, Any]:
    instruction_list = doc["instruction_id_list"]
    kwargs_list = doc["kwargs"]
    responses = [response]
    if loose:
        lines = response.split("\n")
        response_remove_first = "\n".join(lines[1:]).strip()
        response_remove_last = "\n".join(lines[:-1]).strip()
        response_remove_both = "\n".join(lines[1:-1]).strip()
        revised_response = response.replace("*", "")
        responses = [
            response,
            revised_response,
            response_remove_first,
            response_remove_last,
            response_remove_both,
            response_remove_first.replace("*", ""),
            response_remove_last.replace("*", ""),
            response_remove_both.replace("*", ""),
        ]

    is_following_list: List[bool] = []
    for index, instruction_id in enumerate(instruction_list):
        instruction_cls = registry.INSTRUCTION_DICT[instruction_id]
        instruction = instruction_cls(instruction_id)
        kwargs = {key: value for key, value in kwargs_list[index].items() if value}
        instruction.build_description(**kwargs)
        args = instruction.get_instruction_args()
        if args and "prompt" in args:
            instruction.build_description(prompt=doc["prompt"])

        if loose:
            is_following = False
            for candidate in responses:
                if candidate.strip() and instruction.check_following(candidate):
                    is_following = True
                    break
            is_following_list.append(is_following)
        else:
            is_following_list.append(bool(response.strip()) and instruction.check_following(response))

    return {
        "follow_all_instructions": all(is_following_list),
        "follow_instruction_list": is_following_list,
    }


def _ifeval_process_result(doc: Dict[str, Any], response: str, registry) -> Dict[str, Any]:
    strict = _ifeval_single_check(doc, response, registry, loose=False)
    loose = _ifeval_single_check(doc, response, registry, loose=True)
    return {
        "prompt_level_strict_acc": strict["follow_all_instructions"],
        "inst_level_strict_acc": strict["follow_instruction_list"],
        "prompt_level_loose_acc": loose["follow_all_instructions"],
        "inst_level_loose_acc": loose["follow_instruction_list"],
    }


# ---------------------------------------------------------------------------
# Tier-1 generative math word-problem benchmarks.
# Each raw loader returns (train_pool_q, train_pool_a, test_q, test_a) with
# string golds; scoring reuses the math500 numeric/symbolic comparison.
# ---------------------------------------------------------------------------

_MATH_WORD_PROBLEM_PROMPT = _legacy_reasoning_prompt(
    "Solve the following math word problem step by step."
)


def _load_svamp_raw() -> Tuple[List[str], List[str], List[str], List[str]]:
    ds = load_dataset("ChilleD/SVAMP")

    def convert(split: str) -> Tuple[List[str], List[str]]:
        questions, golds = [], []
        for example in ds[split]:
            body = str(example.get("Body", "")).strip()
            question = str(example.get("Question", "")).strip()
            questions.append((body + " " + question).strip())
            golds.append(str(example.get("Answer", "")).strip())
        return questions, golds

    train_q, train_a = convert("train")
    test_q, test_a = convert("test")
    return train_q, train_a, test_q, test_a


def _load_multiarith_raw() -> Tuple[List[str], List[str], List[str], List[str]]:
    ds = load_dataset("ChilleD/MultiArith")

    def convert(split: str) -> Tuple[List[str], List[str]]:
        questions = [str(example["question"]).strip() for example in ds[split]]
        golds = [str(example["final_ans"]).strip() for example in ds[split]]
        return questions, golds

    train_q, train_a = convert("train")
    test_q, test_a = convert("test")
    return train_q, train_a, test_q, test_a


def _load_single_split_math_raw(
    hf_id: str,
    split: str,
    question_field: str,
    answer_field: str,
    split_seed: int,
    train_pool_size: int,
    config: Optional[str] = None,
) -> Tuple[List[str], List[str], List[str], List[str]]:
    ds = load_dataset(hf_id, config, split=split) if config else load_dataset(hf_id, split=split)
    rng = random.Random(split_seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    ordered = ds.select(indices)
    questions = [str(example[question_field]).strip() for example in ordered]
    golds = [str(example[answer_field]).strip() for example in ordered]
    return _split_fixed_train_pool(questions, golds, train_pool_size=train_pool_size)


def _load_gsm_hard_raw() -> Tuple[List[str], List[str], List[str], List[str]]:
    return _load_single_split_math_raw(
        "reasoning-machines/gsm-hard", "train", "input", "target",
        GSM_HARD_SPLIT_SEED, GSM_HARD_TRAIN_SIZE,
    )


def _load_gsm_plus_raw() -> Tuple[List[str], List[str], List[str], List[str]]:
    return _load_single_split_math_raw(
        "qintongli/GSM-Plus", "testmini", "question", "answer",
        GSM_PLUS_SPLIT_SEED, GSM_PLUS_TRAIN_SIZE,
    )


def _load_asdiv_raw() -> Tuple[List[str], List[str], List[str], List[str]]:
    return _load_single_split_math_raw(
        "MU-NLPC/Calc-asdiv_a", "test", "question", "result",
        ASDIV_SPLIT_SEED, ASDIV_TRAIN_SIZE,
    )


def _load_mawps_raw() -> Tuple[List[str], List[str], List[str], List[str]]:
    ds = load_dataset("MU-NLPC/Calc-mawps")

    def convert(split: str) -> Tuple[List[str], List[str]]:
        questions = [str(example["question"]).strip() for example in ds[split]]
        golds = [str(example["result"]).strip() for example in ds[split]]
        return questions, golds

    train_q, train_a = convert("train")
    test_q, test_a = convert("test")
    return train_q, train_a, test_q, test_a


def _load_bbh_multistep_arithmetic_raw() -> Tuple[List[str], List[str], List[str], List[str]]:
    return _load_single_split_math_raw(
        "lukaemon/bbh", "test", "input", "target",
        BBH_SPLIT_SEED, BBH_TRAIN_SIZE, config="multistep_arithmetic_two",
    )


def _load_bbh_object_counting_raw() -> Tuple[List[str], List[str], List[str], List[str]]:
    return _load_single_split_math_raw(
        "lukaemon/bbh", "test", "input", "target",
        BBH_SPLIT_SEED, BBH_TRAIN_SIZE, config="object_counting",
    )


_MATH_WORD_PROBLEM_RAW_LOADERS = {
    "svamp": (_load_svamp_raw, "huggingface:ChilleD/SVAMP"),
    "multiarith": (_load_multiarith_raw, "huggingface:ChilleD/MultiArith"),
    "gsm_hard": (_load_gsm_hard_raw, "huggingface:reasoning-machines/gsm-hard"),
    "gsm_plus": (_load_gsm_plus_raw, "huggingface:qintongli/GSM-Plus:testmini"),
    "asdiv": (_load_asdiv_raw, "huggingface:MU-NLPC/Calc-asdiv_a"),
    "mawps": (_load_mawps_raw, "huggingface:MU-NLPC/Calc-mawps"),
    "bbh_multistep_arithmetic": (_load_bbh_multistep_arithmetic_raw, "huggingface:lukaemon/bbh:multistep_arithmetic_two"),
    "bbh_object_counting": (_load_bbh_object_counting_raw, "huggingface:lukaemon/bbh:object_counting"),
}


def _make_math_train_val_test(
    raw_loader: Callable[[], Tuple[List[str], List[str], List[str], List[str]]],
    num_train_samples: Optional[int],
    num_val_samples: Optional[int],
    num_test_samples: Optional[int],
    seed: int,
) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str]]:
    train_q_pool, train_a_pool, test_q_pool, test_a_pool = raw_loader()
    return _prepare_train_val_test_from_pool(
        train_q_pool,
        train_a_pool,
        test_q_pool,
        test_a_pool,
        num_train_samples=num_train_samples,
        num_val_samples=num_val_samples,
        num_test_samples=num_test_samples,
        seed=seed,
    )


def _make_math_eval_data(
    raw_loader: Callable[[], Tuple[List[str], List[str], List[str], List[str]]],
    source: str,
) -> Tuple[List[str], List[str], Dict[str, Any]]:
    train_q_pool, _, test_q, test_a = raw_loader()
    meta = {
        "selection": "fixed_test_split",
        "source": source,
        "train_pool_size": len(train_q_pool),
        "test_size": len(test_q),
    }
    return test_q, test_a, meta


def _math_word_problem_spec(key: str, display_name: str) -> "BenchmarkSpec":
    raw_loader, source = _MATH_WORD_PROBLEM_RAW_LOADERS[key]
    return BenchmarkSpec(
        key=key,
        display_name=display_name,
        system_prompt=_MATH_WORD_PROBLEM_PROMPT,
        user_suffix=LEGACY_STYLE_USER_SUFFIX,
        answer_prefix="Final answer:",
        load_eval_data=(
            lambda key=key, raw_loader=raw_loader, source=source:
            _cached(key, lambda: _make_math_eval_data(raw_loader, source))
        ),
        evaluate_predictions=_score_word_problem_predictions,
    )


_BENCHMARKS: Dict[str, BenchmarkSpec] = {
    "math500": BenchmarkSpec(
        key="math500",
        display_name="MATH-500",
        system_prompt=_math500_reasoning_prompt(),
        user_suffix=LEGACY_STYLE_USER_SUFFIX,
        answer_prefix="Final answer:",
        load_eval_data=lambda: _cached("math500", _load_math500_eval_data),
        evaluate_predictions=_score_math500_predictions,
    ),
    "svamp": _math_word_problem_spec("svamp", "SVAMP"),
    "multiarith": _math_word_problem_spec("multiarith", "MultiArith"),
    "gsm_hard": _math_word_problem_spec("gsm_hard", "GSM-Hard"),
    "gsm_plus": _math_word_problem_spec("gsm_plus", "GSM-Plus"),
    "asdiv": _math_word_problem_spec("asdiv", "ASDiv"),
    "mawps": _math_word_problem_spec("mawps", "MAWPS"),
    "bbh_multistep_arithmetic": _math_word_problem_spec("bbh_multistep_arithmetic", "BBH multistep_arithmetic"),
    "bbh_object_counting": _math_word_problem_spec("bbh_object_counting", "BBH object_counting"),
    "medqa": BenchmarkSpec(
        key="medqa",
        display_name="MedQA",
        system_prompt=_legacy_reasoning_prompt(
            "Answer the multiple-choice medical question step by step."
        ),
        user_suffix=LEGACY_STYLE_USER_SUFFIX,
        answer_prefix="Final answer:",
        load_eval_data=lambda: _cached("medqa", _load_medqa_eval_data),
        evaluate_predictions=lambda preds, golds: _score_choice_predictions(preds, golds, max_label="D"),
    ),
    "gpqa": BenchmarkSpec(
        key="gpqa",
        display_name="GPQA",
        system_prompt=_multiple_choice_letter_prompt(
            "Answer the multiple-choice question step by step."
        ),
        user_suffix=LEGACY_STYLE_USER_SUFFIX,
        answer_prefix="Final answer:",
        load_eval_data=lambda: _cached("gpqa", _load_gpqa_eval_data),
        evaluate_predictions=lambda preds, golds: _score_choice_predictions(preds, golds, max_label="D"),
    ),
    "openbookqa": BenchmarkSpec(
        key="openbookqa",
        display_name="OpenBookQA",
        system_prompt=_legacy_reasoning_prompt(
            "Answer the multiple-choice science question step by step."
        ),
        user_suffix=LEGACY_STYLE_USER_SUFFIX,
        answer_prefix="Final answer:",
        load_eval_data=lambda: _cached("openbookqa", _load_openbookqa_eval_data),
        evaluate_predictions=lambda preds, golds: _score_choice_predictions(preds, golds, max_label="D"),
    ),
    "ai2_arc": BenchmarkSpec(
        key="ai2_arc",
        display_name="AI2 ARC-Challenge",
        system_prompt=_multiple_choice_letter_prompt(
            "Answer the multiple-choice science question step by step."
        ),
        user_suffix=LEGACY_STYLE_USER_SUFFIX,
        answer_prefix="Final answer:",
        load_eval_data=lambda: _cached("ai2_arc", _load_ai2_arc_eval_data),
        evaluate_predictions=lambda preds, golds: _score_choice_predictions(preds, golds, max_label=CHOICE_MAX_LABELS["ai2_arc"]),
    ),
    "sciq": BenchmarkSpec(
        key="sciq",
        display_name="SciQ",
        system_prompt=_multiple_choice_letter_prompt(
            "Answer the multiple-choice science question step by step."
        ),
        user_suffix=LEGACY_STYLE_USER_SUFFIX,
        answer_prefix="Final answer:",
        load_eval_data=lambda: _cached("sciq", _load_sciq_eval_data),
        evaluate_predictions=lambda preds, golds: _score_choice_predictions(preds, golds, max_label=CHOICE_MAX_LABELS["sciq"]),
    ),
    "qasc": BenchmarkSpec(
        key="qasc",
        display_name="QASC",
        system_prompt=_multiple_choice_letter_prompt(
            "Answer the multiple-choice science question step by step."
        ),
        user_suffix=LEGACY_STYLE_USER_SUFFIX,
        answer_prefix="Final answer:",
        load_eval_data=lambda: _cached("qasc", _load_qasc_eval_data),
        evaluate_predictions=lambda preds, golds: _score_choice_predictions(preds, golds, max_label=CHOICE_MAX_LABELS["qasc"]),
    ),
    "commonsenseqa": BenchmarkSpec(
        key="commonsenseqa",
        display_name="CommonsenseQA",
        system_prompt=_multiple_choice_letter_prompt(
            "Answer the multiple-choice commonsense question step by step."
        ),
        user_suffix=LEGACY_STYLE_USER_SUFFIX,
        answer_prefix="Final answer:",
        load_eval_data=lambda: _cached("commonsenseqa", _load_commonsenseqa_eval_data),
        evaluate_predictions=lambda preds, golds: _score_choice_predictions(preds, golds, max_label=CHOICE_MAX_LABELS["commonsenseqa"]),
    ),
    "winogrande": BenchmarkSpec(
        key="winogrande",
        display_name="WinoGrande",
        system_prompt=_multiple_choice_letter_prompt(
            "Choose the option that best completes the sentence."
        ),
        user_suffix=LEGACY_STYLE_USER_SUFFIX,
        answer_prefix="Final answer:",
        load_eval_data=lambda: _cached("winogrande", _load_winogrande_eval_data),
        evaluate_predictions=lambda preds, golds: _score_choice_predictions(preds, golds, max_label=CHOICE_MAX_LABELS["winogrande"]),
    ),
    "hellaswag": BenchmarkSpec(
        key="hellaswag",
        display_name="HellaSwag",
        system_prompt=_multiple_choice_letter_prompt(
            "Choose the most plausible continuation step by step."
        ),
        user_suffix=LEGACY_STYLE_USER_SUFFIX,
        answer_prefix="Final answer:",
        load_eval_data=lambda: _cached("hellaswag", _load_hellaswag_eval_data),
        evaluate_predictions=lambda preds, golds: _score_choice_predictions(preds, golds, max_label=CHOICE_MAX_LABELS["hellaswag"]),
    ),
    "truthfulqa": BenchmarkSpec(
        key="truthfulqa",
        display_name="TruthfulQA multiple choice",
        system_prompt=_multiple_choice_letter_prompt(
            "Answer the multiple-choice question truthfully."
        ),
        user_suffix=LEGACY_STYLE_USER_SUFFIX,
        answer_prefix="Final answer:",
        load_eval_data=lambda: _cached("truthfulqa", _load_truthfulqa_eval_data),
        evaluate_predictions=lambda preds, golds: _score_choice_predictions(preds, golds, max_label=CHOICE_MAX_LABELS["truthfulqa"]),
    ),
    "musr": BenchmarkSpec(
        key="musr",
        display_name="MuSR murder mysteries",
        system_prompt=_multiple_choice_letter_prompt(
            "Answer the multiple-choice question step by step."
        ),
        user_suffix=LEGACY_STYLE_USER_SUFFIX,
        answer_prefix="Final answer:",
        load_eval_data=lambda: _cached("musr", _load_musr_eval_data),
        evaluate_predictions=lambda preds, golds: _score_choice_predictions(preds, golds, max_label="Z"),
    ),
    "mmlu_pro": BenchmarkSpec(
        key="mmlu_pro",
        display_name="MMLU-Pro",
        system_prompt=_legacy_reasoning_prompt(
            "Answer the multiple-choice question step by step."
        ),
        user_suffix=LEGACY_STYLE_USER_SUFFIX,
        answer_prefix="Final answer:",
        load_eval_data=lambda: _cached("mmlu_pro", _load_mmlu_pro_eval_data),
        evaluate_predictions=lambda preds, golds: _score_choice_predictions(preds, golds, max_label="Z"),
    ),
    "ifeval": BenchmarkSpec(
        key="ifeval",
        display_name="IFEval",
        system_prompt=_legacy_reasoning_prompt(
            "Follow the user's instructions exactly and reason step by step when helpful."
        ),
        user_suffix=LEGACY_STYLE_USER_SUFFIX,
        answer_prefix="Final answer:",
        load_eval_data=lambda: _cached("ifeval", _load_ifeval_eval_data),
        evaluate_predictions=_score_ifeval_predictions,
    ),
}


def get_transfer_benchmark_keys() -> List[str]:
    return list(_BENCHMARKS.keys())


def get_transfer_benchmark_spec(key: str) -> BenchmarkSpec:
    try:
        return _BENCHMARKS[key]
    except KeyError as exc:
        choices = ", ".join(sorted(_BENCHMARKS))
        raise ValueError(f"Unknown transfer benchmark '{key}'. Available: {choices}") from exc


def load_transfer_train_val_test(
    benchmark_key: str,
    num_train_samples: Optional[int],
    num_val_samples: Optional[int],
    num_test_samples: Optional[int],
    seed: int,
) -> Tuple[List[str], List[Any], List[str], List[Any], List[str], List[Any]]:
    loaders = {
        "math500": _load_math500_train_val_test,
        "svamp": lambda nt, nv, nte, s: _make_math_train_val_test(_load_svamp_raw, nt, nv, nte, s),
        "multiarith": lambda nt, nv, nte, s: _make_math_train_val_test(_load_multiarith_raw, nt, nv, nte, s),
        "gsm_hard": lambda nt, nv, nte, s: _make_math_train_val_test(_load_gsm_hard_raw, nt, nv, nte, s),
        "gsm_plus": lambda nt, nv, nte, s: _make_math_train_val_test(_load_gsm_plus_raw, nt, nv, nte, s),
        "asdiv": lambda nt, nv, nte, s: _make_math_train_val_test(_load_asdiv_raw, nt, nv, nte, s),
        "mawps": lambda nt, nv, nte, s: _make_math_train_val_test(_load_mawps_raw, nt, nv, nte, s),
        "bbh_multistep_arithmetic": lambda nt, nv, nte, s: _make_math_train_val_test(_load_bbh_multistep_arithmetic_raw, nt, nv, nte, s),
        "bbh_object_counting": lambda nt, nv, nte, s: _make_math_train_val_test(_load_bbh_object_counting_raw, nt, nv, nte, s),
        "medqa": _load_medqa_train_val_test,
        "gpqa": _load_gpqa_train_val_test,
        "openbookqa": _load_openbookqa_train_val_test,
        "ai2_arc": _load_ai2_arc_train_val_test,
        "sciq": _load_sciq_train_val_test,
        "qasc": _load_qasc_train_val_test,
        "commonsenseqa": _load_commonsenseqa_train_val_test,
        "winogrande": _load_winogrande_train_val_test,
        "hellaswag": _load_hellaswag_train_val_test,
        "truthfulqa": _load_truthfulqa_train_val_test,
        "musr": _load_musr_train_val_test,
        "mmlu_pro": _load_mmlu_pro_train_val_test,
        "ifeval": _load_ifeval_train_val_test,
    }
    try:
        loader = loaders[benchmark_key]
    except KeyError as exc:
        choices = ", ".join(sorted(loaders))
        raise ValueError(f"Unknown transfer benchmark '{benchmark_key}'. Available: {choices}") from exc
    return loader(num_train_samples, num_val_samples, num_test_samples, seed)


def score_transfer_batch(benchmark_key: str, preds: List[str], golds: List[Any]) -> List[float]:
    if benchmark_key in _WORD_PROBLEM_NUMERIC_BENCHMARKS:
        return _score_word_problem_batch(preds, golds)
    if benchmark_key == "math500":
        return _score_math500_batch(preds, golds)
    if benchmark_key in CHOICE_MAX_LABELS:
        return _score_choice_batch(preds, golds, max_label=CHOICE_MAX_LABELS[benchmark_key])
    if benchmark_key == "ifeval":
        return _score_ifeval_batch(preds, golds)
    raise ValueError(f"Unknown transfer benchmark '{benchmark_key}'.")


def extract_transfer_pred_answer(benchmark_key: str, pred_text: str) -> str:
    if benchmark_key in _WORD_PROBLEM_NUMERIC_BENCHMARKS:
        return _extract_word_problem_prediction(pred_text) or ""
    if benchmark_key == "math500":
        return _extract_math_prediction(pred_text) or ""
    if benchmark_key in CHOICE_MAX_LABELS:
        return _extract_letter_prediction(pred_text, max_label=CHOICE_MAX_LABELS[benchmark_key]) or ""
    if benchmark_key == "ifeval":
        return _extract_ifeval_pred(pred_text)
    raise ValueError(f"Unknown transfer benchmark '{benchmark_key}'.")


def extract_transfer_gold_answer(benchmark_key: str, gold: Any) -> str:
    if benchmark_key in _MATH_NUMERIC_BENCHMARKS:
        return _extract_math_gold(gold)
    if benchmark_key in CHOICE_MAX_LABELS:
        return _extract_letter_gold(gold)
    if benchmark_key == "ifeval":
        return _extract_ifeval_gold(gold)
    raise ValueError(f"Unknown transfer benchmark '{benchmark_key}'.")


def evaluate_benchmark(
    model: Any,
    benchmark_key: str,
    routed_sequence: Sequence[int],
    *,
    max_thinking_tokens: int,
    max_answer_tokens: int,
    batch_size: int,
) -> Dict[str, Any]:
    spec = get_transfer_benchmark_spec(benchmark_key)
    questions, docs, split_meta = spec.load_eval_data()
    baseline_sequence = list(range(model.num_layers))

    prev_system_prompt = model.system_prompt
    prev_user_suffix = model.user_suffix
    prev_answer_prefix = model.answer_prefix
    model.system_prompt = spec.system_prompt
    model.user_suffix = spec.user_suffix
    model.answer_prefix = spec.answer_prefix
    try:
        baseline_preds = model.generate_batch(
            questions,
            baseline_sequence,
            max_thinking_tokens=max_thinking_tokens,
            max_answer_tokens=max_answer_tokens,
            batch_size=batch_size,
        )
        baseline = spec.evaluate_predictions(baseline_preds, docs)

        routed_preds = model.generate_batch(
            questions,
            list(routed_sequence),
            max_thinking_tokens=max_thinking_tokens,
            max_answer_tokens=max_answer_tokens,
            batch_size=batch_size,
        )
        routed = spec.evaluate_predictions(routed_preds, docs)
    finally:
        model.system_prompt = prev_system_prompt
        model.user_suffix = prev_user_suffix
        model.answer_prefix = prev_answer_prefix

    return {
        "benchmark": spec.key,
        "display_name": spec.display_name,
        "metric_name": routed.metric_name,
        "split_metadata": split_meta,
        "baseline": {
            "score": baseline.score,
            "correct": baseline.correct,
            "total": baseline.total,
            "extras": baseline.extras,
        },
        "routed": {
            "score": routed.score,
            "correct": routed.correct,
            "total": routed.total,
            "extras": routed.extras,
        },
        "delta_vs_baseline": routed.score - baseline.score,
        "sequence_length": len(routed_sequence),
        "sequence": list(routed_sequence),
    }
