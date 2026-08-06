"""Shared helper utilities for MACRO search drivers."""

import json
import os
from typing import Callable, List, Optional, Tuple

import numpy as np


def _build_iteration_summary(
    iteration: int,
    state_context: str,
    include_prev_layer: bool,
    include_delta: bool,
    exclude_normal: bool,
    local_radius: int,
    sequences: List[List[int]],
    train_scores: List[float],
    best_train_score: float,
    best_sequence: List[int],
) -> dict:
    train_arr = np.array(train_scores, dtype=float)
    best_idx = int(np.argmax(train_arr))
    return {
        "iteration": iteration,
        "state_context": state_context,
        "include_prev_layer": include_prev_layer,
        "include_delta": include_delta,
        "exclude_normal": exclude_normal,
        "local_radius": local_radius,
        "mean_train_score": float(train_arr.mean()),
        "median_train_score": float(np.median(train_arr)),
        "min_train_score": float(train_arr.min()),
        "max_train_score": float(train_arr.max()),
        "std_train_score": float(train_arr.std()),
        "best_sequence_this_iter": sequences[best_idx],
        "best_train_score_this_iter": float(train_arr[best_idx]),
        "overall_best_train_score": float(best_train_score),
        "overall_best_sequence": best_sequence,
    }


def _save_iteration_metrics_json(output_dir: str, summaries: List[dict]) -> None:
    out_path = os.path.join(output_dir, "iteration_metrics.json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(summaries, handle, indent=2)


def _compute_plot_ylim(series: List[List[float]]) -> Tuple[float, float]:
    values = [value for line in series for value in line]
    raw_min = min(values)
    raw_max = max(values)

    min_span = 0.05
    if raw_max == raw_min:
        lower = raw_min - min_span / 2
        upper = raw_max + min_span / 2
    else:
        span = raw_max - raw_min
        padding = max(0.01, span * 0.15)
        lower = raw_min - padding
        upper = raw_max + padding

    lower = max(0.0, lower)
    upper = min(1.0, upper)

    if upper - lower < min_span:
        center = (lower + upper) / 2
        lower = max(0.0, center - min_span / 2)
        upper = min(1.0, center + min_span / 2)
        if upper - lower < min_span:
            if lower <= 0.0:
                upper = min(1.0, min_span)
            else:
                lower = max(0.0, 1.0 - min_span)

    return lower, upper


def _save_iteration_metrics_plot(output_dir: str, summaries: List[dict]) -> None:
    if not summaries:
        return

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required for iteration plotting. "
            "Install it with `pip install matplotlib` or `conda install matplotlib`."
        ) from exc

    iterations = [item["iteration"] for item in summaries]
    mean_scores = [item["mean_train_score"] for item in summaries]
    iter_best_scores = [item["best_train_score_this_iter"] for item in summaries]
    y_min, y_max = _compute_plot_ylim([mean_scores, iter_best_scores])
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.plot(iterations, mean_scores, marker="o", linewidth=2.5, color="#1f77b4", label="Train mean")
    ax.plot(iterations, iter_best_scores, marker="o", linewidth=2.5, color="#2ca02c", label="Train best")
    ax.set_title("MACRO train metrics")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(y_min, y_max)
    ax.set_xticks(iterations)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
    ax.legend()
    fig.tight_layout()

    png_path = os.path.join(output_dir, "iteration_metrics.png")
    svg_path = os.path.join(output_dir, "iteration_metrics.svg")
    fig.savefig(png_path, dpi=160)
    fig.savefig(svg_path)
    plt.close(fig)


def _build_examples(
    questions: List[str],
    predictions: List[str],
    golds: List[str],
    extract_pred_answer_fn: Callable[[str], str],
    extract_gold_answer_fn: Callable[[str], str],
) -> List[dict]:
    examples = []
    for idx, (q, pred, gold) in enumerate(zip(questions, predictions, golds)):
        pred_ans = extract_pred_answer_fn(pred)
        gold_ans = extract_gold_answer_fn(gold)
        try:
            correct = abs(float(pred_ans) - float(gold_ans)) < 1e-6
        except ValueError:
            correct = pred_ans.strip() == gold_ans.strip()
        examples.append(
            {
                "idx": idx,
                "question": q,
                "prediction": pred,
                "ground_truth": gold,
                "pred_answer": pred_ans,
                "gold_answer": gold_ans,
                "correct": bool(correct),
            }
        )
    return examples


def _compute_update_weights(
    scores: List[float],
    beta: float,
    elite_count: Optional[int] = None,
) -> Tuple[np.ndarray, List[int]]:
    scores_arr = np.array(scores, dtype=float)
    if scores_arr.size == 0:
        raise ValueError("Cannot compute update weights for an empty score list.")

    if elite_count is not None:
        if elite_count <= 0:
            raise ValueError("elite_count must be > 0 when provided.")
        elite_count = min(elite_count, scores_arr.size)
        elite_indices = np.argsort(scores_arr)[::-1][:elite_count]
    else:
        elite_indices = np.arange(scores_arr.size)

    weights = np.zeros_like(scores_arr)
    elite_scores = scores_arr[elite_indices]
    shifted_scores = elite_scores - elite_scores.max()
    elite_weights = np.exp(beta * shifted_scores)
    elite_weights /= elite_weights.sum()
    weights[elite_indices] = elite_weights
    return weights, elite_indices.tolist()


def _build_iteration_train_plan(
    total_train_samples: int,
    num_iterations: int,
    full_train_each_iteration: bool = False,
) -> List[dict]:
    if num_iterations <= 0:
        raise ValueError("num_iterations must be > 0.")

    if full_train_each_iteration:
        full_indices = list(range(total_train_samples))
        return [
            {
                "iteration": iteration_idx + 1,
                "base_indices": list(full_indices),
                "replay_indices": [],
                "train_indices": list(full_indices),
                "base_size": len(full_indices),
                "replay_size": 0,
                "train_subset_size": len(full_indices),
                "saved_replay_indices": [],
                "saved_replay_count": 0,
                "replay_sources": [],
                "full_train_each_iteration": True,
            }
            for iteration_idx in range(num_iterations)
        ]

    base_chunk_sizes = [
        total_train_samples // num_iterations + (1 if i < total_train_samples % num_iterations else 0)
        for i in range(num_iterations)
    ]

    base_chunks: List[List[int]] = []
    replay_chunks: List[List[int]] = []
    cursor = 0
    for chunk_size in base_chunk_sizes:
        base_indices = list(range(cursor, cursor + chunk_size))
        cursor += chunk_size
        replay_count = 0 if chunk_size == 0 else max(1, chunk_size // 10)
        replay_indices = base_indices[:replay_count]
        base_chunks.append(base_indices)
        replay_chunks.append(replay_indices)

    plan: List[dict] = []
    for iteration_idx in range(num_iterations):
        replay_indices: List[int] = []
        replay_sources = []
        for source_idx in range(iteration_idx):
            source_replay = replay_chunks[source_idx]
            replay_indices.extend(source_replay)
            replay_sources.append(
                {
                    "source_iteration": source_idx + 1,
                    "count": len(source_replay),
                }
            )

        base_indices = base_chunks[iteration_idx]
        plan.append(
            {
                "iteration": iteration_idx + 1,
                "base_indices": base_indices,
                "replay_indices": replay_indices,
                "train_indices": base_indices + replay_indices,
                "base_size": len(base_indices),
                "replay_size": len(replay_indices),
                "train_subset_size": len(base_indices) + len(replay_indices),
                "saved_replay_indices": replay_chunks[iteration_idx],
                "saved_replay_count": len(replay_chunks[iteration_idx]),
                "replay_sources": replay_sources,
                "full_train_each_iteration": False,
            }
        )
    return plan


def _subset_by_indices(values: List[str], indices: List[int]) -> List[str]:
    return [values[idx] for idx in indices]
