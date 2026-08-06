from typing import Any, Callable, List, NamedTuple, Optional, Tuple

LEGACY_GSM8K_SYSTEM_PROMPT = (
    "You are a careful mathematical reasoning assistant.\n"
    "Solve the problem step by step.\n"
    "The very last line of your response must be exactly:\n\n"
    "Final answer: <answer>\n\n"
    "Do not put anything after the final answer line."
)
LEGACY_GSM8K_USER_SUFFIX = "\n/think"


def _legacy_reasoning_prompt(task_instruction: str) -> str:
    return (
        "You are a careful reasoning assistant.\n"
        f"{task_instruction}\n"
        "The very last line of your response must be exactly:\n\n"
        "Final answer: <answer>\n\n"
        "Do not put anything after the final answer line."
    )

from gsm8k_utils import (
    extract_gold_answer as gsm8k_extract_gold_answer,
    extract_pred_answer as gsm8k_extract_pred_answer,
    load_gsm8k,
    load_gsm8k_train_val,
    score_batch as gsm8k_score_batch,
)
from musr_utils import (
    SYSTEM_PROMPT as MUSR_SYSTEM_PROMPT,
    USER_SUFFIX as MUSR_USER_SUFFIX,
    extract_gold_answer as musr_extract_gold_answer,
    extract_pred_answer as musr_extract_pred_answer,
    load_musr_train_val_test,
    score_batch as musr_score_batch,
)
from transfer_eval_utils import (
    extract_transfer_gold_answer,
    extract_transfer_pred_answer,
    get_transfer_benchmark_keys,
    get_transfer_benchmark_spec,
    load_transfer_train_val_test,
    score_transfer_batch,
)


LoadTrainValTestFn = Callable[
    [Optional[int], Optional[int], Optional[int], int],
    Tuple[List[str], List[Any], List[str], List[Any], List[str], List[Any]],
]
ScoreBatchFn = Callable[[List[str], List[Any]], List[float]]
ExtractAnswerFn = Callable[[Any], str]


class TaskSpec(NamedTuple):
    dataset: str
    display_name: str
    system_prompt: str
    user_suffix: str
    answer_prefix: str
    load_train_val_test: LoadTrainValTestFn
    score_batch: ScoreBatchFn
    extract_pred_answer: ExtractAnswerFn
    extract_gold_answer: ExtractAnswerFn


def _load_gsm8k_train_val_test(
    num_train_samples: Optional[int],
    num_val_samples: Optional[int],
    num_test_samples: Optional[int],
    seed: int,
) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str]]:
    train_q, train_a, val_q, val_a = load_gsm8k_train_val(
        num_train_samples=num_train_samples,
        num_val_samples=num_val_samples,
        seed=seed,
    )
    test_q, test_a = load_gsm8k("test", num_test_samples, seed)
    return train_q, train_a, val_q, val_a, test_q, test_a


def _load_musr_murder_mysteries_train_val_test(
    num_train_samples: Optional[int],
    num_val_samples: Optional[int],
    num_test_samples: Optional[int],
    seed: int,
) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str]]:
    return load_musr_train_val_test(
        split="murder_mysteries",
        num_train_samples=num_train_samples,
        num_val_samples=num_val_samples,
        num_test_samples=num_test_samples,
        seed=seed,
    )


_TASK_SPECS = {
    "gsm8k": TaskSpec(
        dataset="gsm8k",
        display_name="GSM8K",
        system_prompt=LEGACY_GSM8K_SYSTEM_PROMPT,
        user_suffix=LEGACY_GSM8K_USER_SUFFIX,
        answer_prefix="Final answer:",
        load_train_val_test=_load_gsm8k_train_val_test,
        score_batch=gsm8k_score_batch,
        extract_pred_answer=gsm8k_extract_pred_answer,
        extract_gold_answer=gsm8k_extract_gold_answer,
    ),
    "musr_murder_mysteries": TaskSpec(
        dataset="musr_murder_mysteries",
        display_name="MuSR murder_mysteries",
        system_prompt=_legacy_reasoning_prompt(
            "Answer the multiple-choice question step by step."
        ),
        user_suffix=LEGACY_GSM8K_USER_SUFFIX,
        answer_prefix="Final answer:",
        load_train_val_test=_load_musr_murder_mysteries_train_val_test,
        score_batch=musr_score_batch,
        extract_pred_answer=musr_extract_pred_answer,
        extract_gold_answer=musr_extract_gold_answer,
    ),
}


for _benchmark_key in get_transfer_benchmark_keys():
    _benchmark_spec = get_transfer_benchmark_spec(_benchmark_key)
    _TASK_SPECS[_benchmark_key] = TaskSpec(
        dataset=_benchmark_key,
        display_name=_benchmark_spec.display_name,
        system_prompt=_benchmark_spec.system_prompt,
        user_suffix=_benchmark_spec.user_suffix,
        answer_prefix=_benchmark_spec.answer_prefix,
        load_train_val_test=(
            lambda num_train_samples, num_val_samples, num_test_samples, seed, key=_benchmark_key:
            load_transfer_train_val_test(
                key,
                num_train_samples=num_train_samples,
                num_val_samples=num_val_samples,
                num_test_samples=num_test_samples,
                seed=seed,
            )
        ),
        score_batch=(lambda preds, golds, key=_benchmark_key: score_transfer_batch(key, preds, golds)),
        extract_pred_answer=(lambda pred, key=_benchmark_key: extract_transfer_pred_answer(key, pred)),
        extract_gold_answer=(lambda gold, key=_benchmark_key: extract_transfer_gold_answer(key, gold)),
    )


def get_task_keys() -> List[str]:
    return list(_TASK_SPECS.keys())


def get_task_spec(dataset: str) -> TaskSpec:
    try:
        return _TASK_SPECS[dataset]
    except KeyError as exc:
        choices = ", ".join(sorted(_TASK_SPECS))
        raise ValueError(f"Unknown dataset '{dataset}'. Available choices: {choices}") from exc
