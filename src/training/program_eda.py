"""EDA loop over routing *programs* (layers + local +/- merges).

This mirrors :func:`eda.run_eda` but drives a :class:`ProgramMarkovChain` and a
:class:`ProgramRoutedModel`. It reuses the representation-agnostic helpers from
``eda`` (weight computation, the iteration train/replay plan, per-example dump,
metric JSON/plot) and only re-implements the parts that touch the route
representation (sampling/evaluating/serializing programs).
"""

import json
import os
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from program_chain import ProgramMarkovChain
from program_routed_model import ProgramRoutedModel
from program_types import (
    LAYER,
    Program,
    REJOIN,
    executed_layers,
    is_standard_program,
    num_layer_applications,
    program_from_json,
    program_length,
    program_to_json,
    program_trace,
    standard_program,
)
from task_registry import get_task_spec

from macro_eda_helpers import (
    _build_examples,
    _build_iteration_summary,
    _build_iteration_train_plan,
    _compute_update_weights,
    _save_iteration_metrics_json,
    _save_iteration_metrics_plot,
    _subset_by_indices,
)


ProgramBundle = Dict[int, Program]


def _maybe_save_metrics_plot(output_dir: str, iteration_summaries: List[dict]) -> None:
    """Best-effort metrics plot. The plot is a convenience artifact, so a missing
    matplotlib (or any plotting error) must not abort a long search run."""
    try:
        _save_iteration_metrics_plot(output_dir, iteration_summaries)
    except Exception as exc:  # noqa: BLE001 - intentionally non-fatal
        print(f"  [warn] skipping iteration metrics plot ({type(exc).__name__}: {exc})")


def _evaluate_program(
    model: ProgramRoutedModel,
    questions: List[str],
    answers: List[str],
    program: Program,
    score_batch_fn: Callable[[List[str], List[str]], List[float]],
    max_thinking_tokens: int,
    max_answer_tokens: int,
    batch_size: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> Tuple[float, List[str], List[float]]:
    preds = model.generate_batch(
        questions,
        program,
        max_thinking_tokens=max_thinking_tokens,
        max_answer_tokens=max_answer_tokens,
        batch_size=batch_size,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
    )
    scores = score_batch_fn(preds, answers)
    return float(np.mean(scores)), preds, scores


def _program_key(program: Program) -> Tuple:
    return tuple(program)


def _canonical_program_key(program: Program, num_layers: int) -> Tuple:
    """Execution identity used for caching equivalent route evaluations.

    REJOIN deterministically expands to the remaining plain layers, so routes
    like ``L0 REJOIN`` and ``L0 L1 ... L13 REJOIN`` execute the same layer
    sequence when all intervening steps are identity layers.
    """
    key = []
    current_layer = -1
    for step in program:
        if step.kind == REJOIN:
            for layer in range(current_layer + 1, num_layers):
                key.append((LAYER, "ID", 0, 0, layer))
            break
        key.append((step.kind, step.op, int(step.back), int(step.coeff_idx), int(step.layer)))
        if step.kind == LAYER:
            current_layer = int(step.layer)
    return tuple(key)


def _bundle_key(bundle: ProgramBundle) -> Tuple[Tuple[int, Tuple], ...]:
    return tuple((int(bucket), _program_key(program)) for bucket, program in sorted(bundle.items()))


def _canonical_bundle_key(bundle: ProgramBundle, num_layers: int) -> Tuple[Tuple[int, Tuple], ...]:
    return tuple(
        (int(bucket), _canonical_program_key(program, num_layers))
        for bucket, program in sorted(bundle.items())
    )


def _is_standard_program_bundle(bundle: ProgramBundle, num_layers: int) -> bool:
    return all(is_standard_program(program, num_layers) for program in bundle.values())


def _program_bundle_trace(bundle: ProgramBundle, coeffs: List[float], max_buckets: int = 4) -> str:
    parts = []
    for bucket, program in sorted(bundle.items())[:max_buckets]:
        parts.append(f"b{bucket}: {program_trace(program, coeffs)}")
    if len(bundle) > max_buckets:
        parts.append(f"... +{len(bundle) - max_buckets} bucket(s)")
    return " | ".join(parts)


def _program_bundle_record(bundle: ProgramBundle, num_layers: int, coeffs: List[float]) -> dict:
    lengths = {str(bucket): program_length(program, num_layers) for bucket, program in sorted(bundle.items())}
    return {
        "routing_mode": "hidden_bucket_bundle",
        "programs_by_hidden_bucket": {
            str(bucket): program_to_json(program, coeffs)
            for bucket, program in sorted(bundle.items())
        },
        "traces_by_hidden_bucket": {
            str(bucket): program_trace(program, coeffs)
            for bucket, program in sorted(bundle.items())
        },
        "executed_layers_by_hidden_bucket": {
            str(bucket): executed_layers(program, num_layers)
            for bucket, program in sorted(bundle.items())
        },
        "length_by_hidden_bucket": lengths,
        "num_layer_applications_by_hidden_bucket": {
            str(bucket): num_layer_applications(program, num_layers)
            for bucket, program in sorted(bundle.items())
        },
        "num_unique_bucket_programs": len({_program_key(program) for program in bundle.values()}),
        "length": max(lengths.values()) if lengths else 0,
        "mean_length": float(np.mean(list(lengths.values()))) if lengths else 0.0,
        "trace": _program_bundle_trace(bundle, coeffs),
    }


def _evaluate_program_bundle(
    model: ProgramRoutedModel,
    questions: List[str],
    answers: List[str],
    bundle: ProgramBundle,
    hidden_buckets: List[int],
    score_batch_fn: Callable[[List[str], List[str]], List[float]],
    max_thinking_tokens: int,
    max_answer_tokens: int,
    batch_size: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> Tuple[float, List[str], List[float]]:
    if len(questions) != len(hidden_buckets):
        raise ValueError("hidden_buckets must have one entry per question.")
    preds: List[Optional[str]] = [None] * len(questions)
    grouped: Dict[Tuple, Tuple[Program, List[int]]] = {}
    for idx, bucket in enumerate(hidden_buckets):
        program = bundle[int(bucket)]
        key = _program_key(program)
        if key not in grouped:
            grouped[key] = (program, [])
        grouped[key][1].append(idx)

    for program, indices in grouped.values():
        sub_questions = [questions[idx] for idx in indices]
        sub_preds = model.generate_batch(
            sub_questions,
            program,
            max_thinking_tokens=max_thinking_tokens,
            max_answer_tokens=max_answer_tokens,
            batch_size=batch_size,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
        for idx, pred in zip(indices, sub_preds):
            preds[idx] = pred

    final_preds = [pred if pred is not None else "" for pred in preds]
    scores = score_batch_fn(final_preds, answers)
    return float(np.mean(scores)), final_preds, scores


def _extract_prompt_hidden_states(
    model: ProgramRoutedModel,
    questions: List[str],
    *,
    hidden_state_layer: int = -1,
    pooling: str = "last_token",
    batch_size: int = 64,
) -> np.ndarray:
    import torch

    if pooling not in {"last_token", "mean"}:
        raise ValueError("hidden_state_pooling must be one of: 'last_token', 'mean'.")
    if not questions:
        return np.zeros((0, 0), dtype=np.float32)

    inner = model.model.model
    prompts = [model._make_prompt(question) for question in questions]
    outputs: List[np.ndarray] = []
    needs_all_hidden = hidden_state_layer != -1
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        tokenizer_chunk = [
            model._prepare_text_for_tokenizer(prompt)
            for prompt in chunk
        ]
        enc = model.tokenizer(tokenizer_chunk, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = inner(
                input_ids=enc.input_ids,
                attention_mask=enc.attention_mask,
                use_cache=False,
                output_hidden_states=needs_all_hidden,
                return_dict=True,
            )
        if needs_all_hidden:
            hidden_states = out.hidden_states
            layer_idx = hidden_state_layer
            if layer_idx < 0:
                layer_idx = len(hidden_states) + layer_idx
            if layer_idx < 0 or layer_idx >= len(hidden_states):
                raise ValueError(
                    f"hidden_state_layer={hidden_state_layer} is outside the available "
                    f"hidden-state range [-{len(hidden_states)}, {len(hidden_states) - 1}]."
                )
            hidden = hidden_states[layer_idx]
        else:
            hidden = out.last_hidden_state

        mask = enc.attention_mask
        if pooling == "last_token":
            positions = torch.arange(mask.shape[1], device=mask.device).unsqueeze(0)
            last_indices = (mask * positions).max(dim=1).values
            pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), last_indices]
        else:
            weights = mask.to(hidden.dtype).unsqueeze(-1)
            pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        outputs.append(pooled.float().cpu().numpy())
    return np.concatenate(outputs, axis=0).astype(np.float32)


def _fit_pca(train_hidden: np.ndarray, pca_dim: int) -> dict:
    if train_hidden.ndim != 2 or train_hidden.shape[0] == 0:
        raise ValueError("Cannot fit PCA on an empty hidden-state matrix.")
    max_dim = min(train_hidden.shape[0], train_hidden.shape[1])
    actual_dim = max(1, min(int(pca_dim), max_dim))
    mean = train_hidden.mean(axis=0, keepdims=True)
    centered = train_hidden - mean
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:actual_dim].astype(np.float32)
    denom = max(train_hidden.shape[0] - 1, 1)
    explained_variance = ((singular_values[:actual_dim] ** 2) / denom).astype(np.float32)
    total_variance = float(np.sum((singular_values ** 2) / denom))
    explained_ratio = (
        (explained_variance / total_variance).astype(np.float32)
        if total_variance > 0.0
        else np.zeros_like(explained_variance, dtype=np.float32)
    )
    return {
        "mean": mean.astype(np.float32),
        "components": components,
        "explained_variance": explained_variance,
        "explained_variance_ratio": explained_ratio,
        "requested_dim": int(pca_dim),
        "actual_dim": actual_dim,
    }


def _project_pca(hidden: np.ndarray, pca: dict) -> np.ndarray:
    if hidden.shape[0] == 0:
        return np.zeros((0, int(pca["actual_dim"])), dtype=np.float32)
    return ((hidden - pca["mean"]) @ pca["components"].T).astype(np.float32)


def _fit_kmeans(
    points: np.ndarray,
    num_clusters: int,
    rng: np.random.Generator,
    *,
    max_iter: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    if points.ndim != 2 or points.shape[0] == 0:
        raise ValueError("Cannot fit k-means on an empty matrix.")
    n = points.shape[0]
    k = max(1, min(int(num_clusters), n))

    centroids = np.empty((k, points.shape[1]), dtype=np.float32)
    first = int(rng.integers(n))
    centroids[0] = points[first]
    min_dist_sq = np.sum((points - centroids[0]) ** 2, axis=1)
    for ci in range(1, k):
        total = float(min_dist_sq.sum())
        if total <= 0.0:
            centroids[ci:] = points[rng.choice(n, size=k - ci, replace=n < (k - ci))]
            break
        probs = min_dist_sq / total
        chosen = int(rng.choice(n, p=probs))
        centroids[ci] = points[chosen]
        min_dist_sq = np.minimum(min_dist_sq, np.sum((points - centroids[ci]) ** 2, axis=1))

    labels = np.zeros(n, dtype=np.int64)
    for _ in range(max_iter):
        distances = np.sum((points[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        new_labels = distances.argmin(axis=1).astype(np.int64)
        new_centroids = centroids.copy()
        for ci in range(k):
            members = points[new_labels == ci]
            if len(members) == 0:
                farthest = int(np.argmax(distances.min(axis=1)))
                new_centroids[ci] = points[farthest]
            else:
                new_centroids[ci] = members.mean(axis=0)
        shift = float(np.max(np.abs(new_centroids - centroids)))
        centroids = new_centroids.astype(np.float32)
        labels = new_labels
        if shift < 1e-5:
            break
    distances = np.sum((points[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
    labels = distances.argmin(axis=1).astype(np.int64)
    return centroids, labels


def _assign_kmeans(points: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    if points.shape[0] == 0:
        return np.zeros((0,), dtype=np.int64)
    distances = np.sum((points[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
    return distances.argmin(axis=1).astype(np.int64)


def _bucket_counts(labels: List[int], num_buckets: int) -> List[int]:
    counts = [0] * num_buckets
    for label in labels:
        counts[int(label)] += 1
    return counts


def _build_hidden_state_context(
    *,
    model: ProgramRoutedModel,
    train_q: List[str],
    val_q: List[str],
    test_q: List[str],
    pca_dim: Optional[int],
    num_buckets: int,
    hidden_state_layer: int,
    hidden_state_pooling: str,
    hidden_state_batch_size: int,
    rng: np.random.Generator,
    output_dir: str,
) -> Optional[dict]:
    if pca_dim is None or int(pca_dim) <= 0 or int(num_buckets) <= 1:
        return None
    num_buckets = int(num_buckets)
    hidden_state_batch_size = max(1, int(hidden_state_batch_size))
    print(
        "\nFitting hidden-state PCA context: "
        f"pca_dim={pca_dim} buckets={num_buckets} layer={hidden_state_layer} "
        f"pooling={hidden_state_pooling} batch_size={hidden_state_batch_size}"
    )
    train_hidden = _extract_prompt_hidden_states(
        model,
        train_q,
        hidden_state_layer=hidden_state_layer,
        pooling=hidden_state_pooling,
        batch_size=hidden_state_batch_size,
    )
    pca = _fit_pca(train_hidden, int(pca_dim))
    train_proj = _project_pca(train_hidden, pca)
    centroids, train_labels_arr = _fit_kmeans(train_proj, num_buckets, rng)
    effective_buckets = centroids.shape[0]

    val_hidden = _extract_prompt_hidden_states(
        model,
        val_q,
        hidden_state_layer=hidden_state_layer,
        pooling=hidden_state_pooling,
        batch_size=hidden_state_batch_size,
    )
    test_hidden = _extract_prompt_hidden_states(
        model,
        test_q,
        hidden_state_layer=hidden_state_layer,
        pooling=hidden_state_pooling,
        batch_size=hidden_state_batch_size,
    )
    val_proj = _project_pca(val_hidden, pca)
    test_proj = _project_pca(test_hidden, pca)
    val_labels_arr = _assign_kmeans(val_proj, centroids)
    test_labels_arr = _assign_kmeans(test_proj, centroids)

    train_labels = [int(x) for x in train_labels_arr.tolist()]
    val_labels = [int(x) for x in val_labels_arr.tolist()]
    test_labels = [int(x) for x in test_labels_arr.tolist()]
    metadata = {
        "enabled": True,
        "method": "pca_kmeans",
        "pca_dim_requested": int(pca_dim),
        "pca_dim_actual": int(pca["actual_dim"]),
        "num_buckets_requested": num_buckets,
        "num_buckets": int(effective_buckets),
        "hidden_state_layer": int(hidden_state_layer),
        "hidden_state_pooling": hidden_state_pooling,
        "hidden_state_batch_size": hidden_state_batch_size,
        "explained_variance": [float(x) for x in pca["explained_variance"].tolist()],
        "explained_variance_ratio": [float(x) for x in pca["explained_variance_ratio"].tolist()],
        "train_bucket_counts": _bucket_counts(train_labels, effective_buckets),
        "validation_bucket_counts": _bucket_counts(val_labels, effective_buckets),
        "test_bucket_counts": _bucket_counts(test_labels, effective_buckets),
    }
    print(
        "  hidden buckets: "
        f"train={metadata['train_bucket_counts']} "
        f"val={metadata['validation_bucket_counts']} "
        f"test={metadata['test_bucket_counts']}"
    )

    os.makedirs(output_dir, exist_ok=True)
    np.savez(
        os.path.join(output_dir, "hidden_state_pca_context.npz"),
        mean=pca["mean"],
        components=pca["components"],
        centroids=centroids,
        explained_variance=pca["explained_variance"],
        explained_variance_ratio=pca["explained_variance_ratio"],
        train_buckets=np.array(train_labels, dtype=np.int64),
        val_buckets=np.array(val_labels, dtype=np.int64),
        test_buckets=np.array(test_labels, dtype=np.int64),
    )
    with open(os.path.join(output_dir, "hidden_state_pca_context.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    return {
        "metadata": metadata,
        "train_buckets": train_labels,
        "val_buckets": val_labels,
        "test_buckets": test_labels,
    }


def _sample_non_normal_program(
    mc: ProgramMarkovChain,
    max_sequence_len: int,
    rng: np.random.Generator,
    num_layers: int,
    route_sampling_temperature: float = 1.0,
    hidden_ctx: int = 0,
) -> Program:
    for _ in range(1024):
        program = mc.sample_sequence(
            max_sequence_len,
            rng,
            sampling_temperature=route_sampling_temperature,
            hidden_ctx=hidden_ctx,
        )
        if not is_standard_program(program, num_layers):
            return program
    return mc.sample_sequence(
        max_sequence_len,
        rng,
        sampling_temperature=route_sampling_temperature,
        hidden_ctx=hidden_ctx,
    )


def _generate_final_candidates_viterbi(
    mc: ProgramMarkovChain,
    max_sequence_len: int,
    num_layers: int,
    num_candidates: int,
    exclude_normal: bool = False,
) -> List[Program]:
    # Pull more Viterbi routes than requested: several typically collapse to the
    # same execution once REJOIN is expanded (e.g. ``L0 L1 REJOIN`` and
    # ``L0 L1 L2 REJOIN`` apply the identical layer sequence). Deduplicate by the
    # canonical execution key so only genuinely distinct paths are returned.
    # When ``exclude_normal`` is set, also drop any route whose execution equals
    # the standard 0..L-1 stack, so the final selection can never collapse to the
    # baseline route (REJOIN-prefixed routes expand to standard execution).
    raw = mc.top_k_viterbi_sequences(max_len=max_sequence_len, k=max(num_candidates * 8, num_candidates))
    candidates: List[Program] = []
    seen = set()
    for _, seq in raw:
        if exclude_normal and is_standard_program(seq, num_layers):
            continue
        key = _canonical_program_key(seq, num_layers)
        if key in seen:
            continue
        seen.add(key)
        candidates.append(seq)
        if len(candidates) >= num_candidates:
            break
    if len(candidates) < num_candidates and not exclude_normal:
        std = standard_program(num_layers)
        if _canonical_program_key(std, num_layers) not in seen:
            candidates.append(std)
    if not candidates and raw:
        # Degrade gracefully rather than returning an empty candidate set.
        candidates.append(raw[0][1])
    return candidates


def _generate_final_candidate_bundles_viterbi(
    mc: ProgramMarkovChain,
    max_sequence_len: int,
    num_layers: int,
    num_candidates: int,
    num_hidden_contexts: int,
    exclude_normal: bool = False,
) -> List[ProgramBundle]:
    pull_k = num_candidates * 8 if exclude_normal else num_candidates
    per_bucket = {
        bucket: [
            seq for _, seq in mc.top_k_viterbi_sequences(
                max_len=max_sequence_len,
                k=pull_k,
                hidden_ctx=bucket,
            )
        ]
        for bucket in range(num_hidden_contexts)
    }
    std = standard_program(num_layers)
    bundles: List[ProgramBundle] = []
    seen = set()
    for rank in range(pull_k):
        bundle = {
            bucket: (programs[rank] if rank < len(programs) else std)
            for bucket, programs in per_bucket.items()
        }
        if exclude_normal and _is_standard_program_bundle(bundle, num_layers):
            continue
        key = _bundle_key(bundle)
        if key in seen:
            continue
        bundles.append(bundle)
        seen.add(key)
        if len(bundles) >= num_candidates:
            break
    if not bundles and not exclude_normal:
        bundles.append({bucket: std for bucket in range(num_hidden_contexts)})
    return bundles


def _generate_final_candidates_sampled(
    mc: ProgramMarkovChain,
    max_sequence_len: int,
    rng: np.random.Generator,
    num_layers: int,
    num_candidates: int,
    route_sampling_temperature: float = 1.0,
) -> List[Program]:
    candidates: List[Program] = []
    seen = set()
    attempts = 0
    max_attempts = max(20_000, num_candidates * 5_000)
    while len(candidates) < num_candidates and attempts < max_attempts:
        program = mc.sample_sequence(
            max_sequence_len,
            rng,
            sampling_temperature=route_sampling_temperature,
        )
        key = tuple(program)
        attempts += 1
        if key in seen:
            continue
        candidates.append(program)
        seen.add(key)
    for fallback in (mc.best_sequence_greedy(max_sequence_len), standard_program(num_layers)):
        if len(candidates) >= num_candidates:
            break
        if tuple(fallback) not in seen:
            candidates.append(fallback)
            seen.add(tuple(fallback))
    return candidates


def _generate_final_candidate_bundles_sampled(
    mc: ProgramMarkovChain,
    max_sequence_len: int,
    rng: np.random.Generator,
    num_layers: int,
    num_candidates: int,
    num_hidden_contexts: int,
    route_sampling_temperature: float = 1.0,
) -> List[ProgramBundle]:
    candidates: List[ProgramBundle] = []
    seen = set()
    attempts = 0
    max_attempts = max(20_000, num_candidates * 5_000)
    while len(candidates) < num_candidates and attempts < max_attempts:
        bundle = {
            bucket: mc.sample_sequence(
                max_sequence_len,
                rng,
                sampling_temperature=route_sampling_temperature,
                hidden_ctx=bucket,
            )
            for bucket in range(num_hidden_contexts)
        }
        key = _bundle_key(bundle)
        attempts += 1
        if key in seen:
            continue
        candidates.append(bundle)
        seen.add(key)

    fallback = {bucket: mc.best_sequence_greedy(max_sequence_len, hidden_ctx=bucket) for bucket in range(num_hidden_contexts)}
    std = {bucket: standard_program(num_layers) for bucket in range(num_hidden_contexts)}
    for bundle in (fallback, std):
        if len(candidates) >= num_candidates:
            break
        key = _bundle_key(bundle)
        if key not in seen:
            candidates.append(bundle)
            seen.add(key)
    return candidates


def _sample_program_bundle(
    mc: ProgramMarkovChain,
    max_sequence_len: int,
    rng: np.random.Generator,
    num_layers: int,
    num_hidden_contexts: int,
    *,
    exclude_normal: bool,
    route_sampling_temperature: float,
) -> ProgramBundle:
    bundle: ProgramBundle = {}
    for bucket in range(num_hidden_contexts):
        if exclude_normal:
            bundle[bucket] = _sample_non_normal_program(
                mc,
                max_sequence_len,
                rng,
                num_layers,
                route_sampling_temperature=route_sampling_temperature,
                hidden_ctx=bucket,
            )
        else:
            bundle[bucket] = mc.sample_sequence(
                max_sequence_len,
                rng,
                sampling_temperature=route_sampling_temperature,
                hidden_ctx=bucket,
            )
    return bundle


def _program_bundle_entropy(bundles: List[ProgramBundle]) -> Tuple[float, float, int]:
    if not bundles:
        return 0.0, 0.0, 0
    counts: Dict[Tuple, int] = {}
    for bundle in bundles:
        key = _bundle_key(bundle)
        counts[key] = counts.get(key, 0) + 1
    probs = np.array(list(counts.values()), dtype=float) / float(len(bundles))
    entropy = float(-np.sum(probs * np.log(probs + 1e-12)))
    max_entropy = float(np.log(len(bundles))) if len(bundles) > 1 else 0.0
    normalized = entropy / max_entropy if max_entropy > 0.0 else 0.0
    normalized = min(1.0, max(0.0, normalized))
    return entropy, normalized, len(counts)


def _bundle_fit_examples(
    bundles: List[ProgramBundle],
    weights: List[float],
    hidden_buckets: List[int],
    num_hidden_contexts: int,
) -> Tuple[List[Program], List[float], List[int]]:
    if not hidden_buckets:
        return [], [], []
    counts = np.array(_bucket_counts(hidden_buckets, num_hidden_contexts), dtype=float)
    counts /= float(len(hidden_buckets))
    fit_programs: List[Program] = []
    fit_weights: List[float] = []
    fit_contexts: List[int] = []
    for bundle, weight in zip(bundles, weights):
        if weight <= 0.0:
            continue
        for bucket in range(num_hidden_contexts):
            if counts[bucket] <= 0.0:
                continue
            fit_programs.append(bundle[bucket])
            fit_weights.append(float(weight) * float(counts[bucket]))
            fit_contexts.append(bucket)
    return fit_programs, fit_weights, fit_contexts


def _program_record(program: Program, num_layers: int, coeffs: List[float]) -> dict:
    return {
        "program": program_to_json(program, coeffs),
        "trace": program_trace(program, coeffs),
        "executed_layers": executed_layers(program, num_layers),
        "length": program_length(program, num_layers),
        "num_layer_applications": num_layer_applications(program, num_layers),
    }


def _program_sample_entropy(programs: List[Program]) -> Tuple[float, float, int]:
    """Empirical entropy of the sampled program identities in one EDA iteration."""
    if not programs:
        return 0.0, 0.0, 0
    counts: Dict[Tuple, int] = {}
    for program in programs:
        key = tuple(program)
        counts[key] = counts.get(key, 0) + 1
    probs = np.array(list(counts.values()), dtype=float) / float(len(programs))
    entropy = float(-np.sum(probs * np.log(probs + 1e-12)))
    max_entropy = float(np.log(len(programs))) if len(programs) > 1 else 0.0
    normalized = entropy / max_entropy if max_entropy > 0.0 else 0.0
    # Numerical epsilon in the log can make an all-identical batch very slightly negative.
    normalized = min(1.0, max(0.0, normalized))
    return entropy, normalized, len(counts)


def _evaluate_viterbi_validation_candidates(
    *,
    iteration: int,
    mc: ProgramMarkovChain,
    model: ProgramRoutedModel,
    val_q: List[str],
    val_a: List[str],
    test_q: List[str],
    test_a: List[str],
    score_batch_fn: Callable[[List[str], List[str]], List[float]],
    max_sequence_len: int,
    num_layers: int,
    coeffs: List[float],
    top_k_test_routes: int,
    max_thinking_tokens: int,
    max_answer_tokens: int,
    batch_size: int,
    temperature: float,
    top_p: float,
    top_k: int,
    output_dir: str,
    hidden_context_enabled: bool = False,
    val_hidden_buckets: Optional[List[int]] = None,
    test_hidden_buckets: Optional[List[int]] = None,
    num_hidden_contexts: int = 1,
) -> dict:
    print("\n  Full-train Viterbi evaluation on validation:")
    candidates = []
    candidate_bundles: List[ProgramBundle] = []
    if hidden_context_enabled:
        candidate_bundles = _generate_final_candidate_bundles_viterbi(
            mc,
            max_sequence_len,
            num_layers,
            top_k_test_routes,
            num_hidden_contexts,
        )
    else:
        candidates = _generate_final_candidates_viterbi(
            mc,
            max_sequence_len,
            num_layers,
            top_k_test_routes,
        )
    rows = []
    if hidden_context_enabled:
        if val_hidden_buckets is None or test_hidden_buckets is None:
            raise ValueError("Hidden Viterbi eval requires validation/test hidden buckets.")
        for idx, bundle in enumerate(candidate_bundles, start=1):
            print(f"    Viterbi candidate #{idx}: {_program_bundle_trace(bundle, coeffs)}")
            val_acc, _, val_scores = _evaluate_program_bundle(
                model, val_q, val_a, bundle, val_hidden_buckets, score_batch_fn,
                max_thinking_tokens, max_answer_tokens, batch_size, temperature, top_p, top_k,
            )
            row = {
                "candidate_rank_raw": idx,
                **_program_bundle_record(bundle, num_layers, coeffs),
                "validation_score": val_acc,
                "validation_correct": int(sum(val_scores)),
                "validation_total": len(val_scores),
            }
            rows.append(row)
            print(
                f"      val={val_acc:.4f} ({row['validation_correct']}/{row['validation_total']})"
            )
    else:
        for idx, program in enumerate(candidates, start=1):
            print(f"    Viterbi candidate #{idx}: {program_trace(program, coeffs)}")
            val_acc, _, val_scores = _evaluate_program(
                model, val_q, val_a, program, score_batch_fn,
                max_thinking_tokens, max_answer_tokens, batch_size, temperature, top_p, top_k,
            )
            row = {
                "candidate_rank_raw": idx,
                **_program_record(program, num_layers, coeffs),
                "validation_score": val_acc,
                "validation_correct": int(sum(val_scores)),
                "validation_total": len(val_scores),
            }
            rows.append(row)
            print(
                f"      val={val_acc:.4f} ({row['validation_correct']}/{row['validation_total']})"
            )

    rows.sort(key=lambda r: (-r["validation_score"], r["length"]))
    for rank, row in enumerate(rows, start=1):
        row["candidate_rank_by_validation"] = rank
    best = rows[0] if rows else None
    if best is not None:
        selected_raw_rank = int(best["candidate_rank_raw"]) - 1
        if hidden_context_enabled:
            selected_bundle = candidate_bundles[selected_raw_rank]
            test_acc, _, test_scores = _evaluate_program_bundle(
                model, test_q, test_a, selected_bundle, test_hidden_buckets, score_batch_fn,
                max_thinking_tokens, max_answer_tokens, batch_size, temperature, top_p, top_k,
            )
        else:
            selected_program = candidates[selected_raw_rank]
            test_acc, _, test_scores = _evaluate_program(
                model, test_q, test_a, selected_program, score_batch_fn,
                max_thinking_tokens, max_answer_tokens, batch_size, temperature, top_p, top_k,
            )
        best.update(
            {
                "test_score": test_acc,
                "test_correct": int(sum(test_scores)),
                "test_total": len(test_scores),
            }
        )

    payload = {
        "iteration": iteration,
        "selection_split": "validation",
        "candidate_method": "viterbi",
        "num_candidates_requested": top_k_test_routes,
        "num_candidates_evaluated": len(rows),
        "best_by_validation": best,
        "candidates": rows,
    }
    out_path = os.path.join(output_dir, f"iter_{iteration:02d}_viterbi_eval.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    payload["path"] = out_path
    if best is not None:
        print(
            "    best by validation: "
            f"val={best['validation_score']:.4f} test={best['test_score']:.4f}"
        )
    return payload


def run_program_eda(
    dataset: str = "gsm8k",
    model_name: str = "Qwen/Qwen3-0.6B",
    num_train_samples: int = 256,
    num_val_samples: int = 64,
    num_test_samples: Optional[int] = None,
    num_sequences: int = 15,
    num_iterations: int = 15,
    max_sequence_len: int = 40,
    state_context: str = "phase",
    include_prev_layer: bool = False,
    include_delta: bool = False,
    include_op_context: bool = False,
    exclude_normal: bool = False,
    max_thinking_tokens: int = 400,
    max_answer_tokens: int = 128,
    batch_size: int = 32,
    alpha: float = 0.01,
    local_radius: int = 2,
    beta: float = 1.0,
    elite_count: Optional[int] = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    top_k_test_routes: int = 5,
    final_candidate_method: str = "viterbi",
    final_anchor_baseline: bool = False,
    quantization: Optional[str] = None,
    # Program-specific hyperparameters:
    window_k: int = 4,
    coeffs: Tuple[float, ...] = (0.25, 0.5, 1.0),
    enable_add: bool = True,
    enable_sub: bool = True,
    enable_merge: bool = True,
    op_explore: float = 0.1,
    route_sampling_temperature: float = 1.0,
    full_train_each_iteration: bool = False,
    auto_full_train_if_train_exhausted: bool = True,
    hidden_state_pca_dim: Optional[int] = None,
    hidden_state_num_buckets: int = 1,
    hidden_state_layer: int = -1,
    hidden_state_pooling: str = "last_token",
    hidden_state_batch_size: Optional[int] = None,
    output_dir: str = "results_program",
    seed: int = 42,
) -> Tuple[ProgramMarkovChain, Program, float]:
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    task = get_task_spec(dataset)
    if num_sequences <= 0:
        raise ValueError("num_sequences must be > 0.")
    if num_val_samples <= 0:
        raise ValueError("num_val_samples must be > 0 for validation-based selection.")
    if top_k_test_routes <= 0:
        raise ValueError("top_k_test_routes must be > 0.")
    if elite_count is not None and elite_count <= 0:
        raise ValueError("elite_count must be > 0 when provided.")
    if route_sampling_temperature <= 0.0:
        raise ValueError("route_sampling_temperature must be > 0.")
    if final_candidate_method not in {"viterbi", "sample"}:
        raise ValueError("final_candidate_method must be one of: 'viterbi', 'sample'.")
    if hidden_state_pca_dim is not None and int(hidden_state_pca_dim) <= 0:
        raise ValueError("hidden_state_pca_dim must be > 0 when provided.")
    if hidden_state_num_buckets <= 0:
        raise ValueError("hidden_state_num_buckets must be > 0.")

    coeffs = [float(c) for c in coeffs]

    print("Loading model...")
    model = ProgramRoutedModel(
        model_name,
        system_prompt=task.system_prompt,
        user_suffix=task.user_suffix,
        answer_prefix=task.answer_prefix,
        coeffs=coeffs,
        window_k=window_k,
        quantization=quantization,
    )
    num_layers = model.num_layers

    print(
        f"Loading {task.display_name} train/validation/test "
        f"({num_train_samples} train, {num_val_samples} val"
        f"{'' if num_test_samples is None else f', {num_test_samples} test'} samples)..."
    )
    train_q, train_a, val_q, val_a, test_q, test_a = task.load_train_val_test(
        num_train_samples=num_train_samples,
        num_val_samples=num_val_samples,
        num_test_samples=num_test_samples,
        seed=seed,
    )
    print(f"Loaded sizes: train={len(train_q)} val={len(val_q)} test={len(test_q)}")

    hidden_context = _build_hidden_state_context(
        model=model,
        train_q=train_q,
        val_q=val_q,
        test_q=test_q,
        pca_dim=hidden_state_pca_dim,
        num_buckets=hidden_state_num_buckets,
        hidden_state_layer=hidden_state_layer,
        hidden_state_pooling=hidden_state_pooling,
        hidden_state_batch_size=hidden_state_batch_size or min(batch_size, 64),
        rng=rng,
        output_dir=output_dir,
    )
    hidden_context_enabled = hidden_context is not None
    hidden_context_metadata = (
        hidden_context["metadata"]
        if hidden_context is not None
        else {
            "enabled": False,
            "method": None,
            "num_buckets": 1,
        }
    )
    num_hidden_contexts = int(hidden_context_metadata["num_buckets"])
    train_hidden_buckets = (
        hidden_context["train_buckets"] if hidden_context_enabled else [0] * len(train_q)
    )
    val_hidden_buckets = (
        hidden_context["val_buckets"] if hidden_context_enabled else [0] * len(val_q)
    )
    test_hidden_buckets = (
        hidden_context["test_buckets"] if hidden_context_enabled else [0] * len(test_q)
    )
    requested_full_train_each_iteration = bool(full_train_each_iteration)
    train_request_exhausted = (
        num_train_samples is not None
        and len(train_q) < int(num_train_samples)
    )
    auto_full_train_triggered = bool(
        auto_full_train_if_train_exhausted and train_request_exhausted
    )
    full_train_each_iteration = bool(
        full_train_each_iteration or auto_full_train_triggered
    )
    per_iteration_viterbi_eval = requested_full_train_each_iteration
    if auto_full_train_triggered:
        print(
            "  [train plan] requested "
            f"{num_train_samples} train samples but only loaded {len(train_q)}; "
            "using the full loaded train set on every iteration."
        )
    iteration_train_plan = _build_iteration_train_plan(
        len(train_q),
        num_iterations,
        full_train_each_iteration=full_train_each_iteration,
    )

    mc = ProgramMarkovChain(
        num_layers,
        alpha=alpha,
        op_explore=op_explore,
        state_context=state_context,
        max_len=max_sequence_len,
        local_radius=local_radius,
        include_prev_layer=include_prev_layer,
        include_delta=include_delta,
        window_k=window_k,
        coeffs=coeffs,
        enable_add=enable_add,
        enable_sub=enable_sub,
        enable_merge=enable_merge,
        include_op_context=include_op_context,
        hidden_context_size=num_hidden_contexts,
    )
    print(
        f"Program chain: num_actions={mc.num_actions} num_contexts={mc._num_contexts()} "
        f"window_k={window_k} coeffs={coeffs} add={enable_add} sub={enable_sub} "
        f"merge={enable_merge} op_context={include_op_context} "
        f"hidden_contexts={num_hidden_contexts}"
    )

    history = []
    iteration_summaries: List[dict] = []
    iteration_viterbi_evals: List[dict] = []
    best_train_score = -1.0
    best_program: Program = standard_program(num_layers)
    best_bundle: ProgramBundle = {
        bucket: standard_program(num_layers)
        for bucket in range(num_hidden_contexts)
    }
    early_stop = None

    for iteration in range(num_iterations):
        sep = "=" * 60
        print(f"\n{sep}\nProgram-EDA Iteration {iteration + 1}/{num_iterations}\n{sep}")
        iter_train_plan = iteration_train_plan[iteration]
        iter_train_q = _subset_by_indices(train_q, iter_train_plan["train_indices"])
        iter_train_a = _subset_by_indices(train_a, iter_train_plan["train_indices"])
        iter_train_buckets = _subset_by_indices(train_hidden_buckets, iter_train_plan["train_indices"])
        print(
            "  train subset: "
            f"base={iter_train_plan['base_size']} "
            f"replay={iter_train_plan['replay_size']} "
            f"total={iter_train_plan['train_subset_size']}"
        )

        programs: List[Program] = []
        program_bundles: List[ProgramBundle] = []
        if hidden_context_enabled:
            greedy_bundle = {
                bucket: mc.best_sequence_greedy(max_sequence_len, hidden_ctx=bucket)
                for bucket in range(num_hidden_contexts)
            }
            if not (exclude_normal and _is_standard_program_bundle(greedy_bundle, num_layers)):
                program_bundles.append(greedy_bundle)
            while len(program_bundles) < num_sequences:
                program_bundles.append(
                    _sample_program_bundle(
                        mc,
                        max_sequence_len,
                        rng,
                        num_layers,
                        num_hidden_contexts,
                        exclude_normal=exclude_normal,
                        route_sampling_temperature=route_sampling_temperature,
                    )
                )
            route_entropy, route_entropy_normalized, num_unique_programs = _program_bundle_entropy(program_bundles)
        else:
            greedy = mc.best_sequence_greedy(max_sequence_len)
            if not (exclude_normal and is_standard_program(greedy, num_layers)):
                programs.append(greedy)
            while len(programs) < num_sequences:
                if exclude_normal:
                    programs.append(
                        _sample_non_normal_program(
                            mc,
                            max_sequence_len,
                            rng,
                            num_layers,
                            route_sampling_temperature=route_sampling_temperature,
                        )
                    )
                else:
                    programs.append(
                        mc.sample_sequence(
                            max_sequence_len,
                            rng,
                            sampling_temperature=route_sampling_temperature,
                        )
                    )
            route_entropy, route_entropy_normalized, num_unique_programs = _program_sample_entropy(programs)

        num_candidates_this_iter = len(program_bundles) if hidden_context_enabled else len(programs)
        if hidden_context_enabled:
            num_unique_canonical_programs = len(
                {_canonical_bundle_key(bundle, num_layers) for bundle in program_bundles}
            )
        else:
            num_unique_canonical_programs = len(
                {_canonical_program_key(program, num_layers) for program in programs}
            )
        # Converge on SEMANTIC uniqueness, not syntactic. The chain typically
        # settles on a single route expressed as a few syntactic variants (e.g.
        # ``L0 L1 REJOIN`` vs ``L0 L1 L2 REJOIN`` execute identically), so the raw
        # ``num_unique_programs`` count stays >1 forever and never triggers a stop.
        # Once every sampled route canonicalizes to one execution, further
        # iterations only re-evaluate the same route.
        converged_this_iteration = (
            num_candidates_this_iter > 1 and num_unique_canonical_programs == 1
        )
        convergence_reason = (
            "all_routes_semantically_identical" if converged_this_iteration else None
        )
        print(
            f"  route diversity: unique={num_unique_programs}/{num_candidates_this_iter} "
            f"semantic_unique={num_unique_canonical_programs}/{num_candidates_this_iter} "
            f"entropy={route_entropy:.4f} normalized={route_entropy_normalized:.4f} "
            f"sampling_temp={route_sampling_temperature}"
        )
        if converged_this_iteration:
            print(
                f"  [converged] {convergence_reason}; recording this iteration "
                "and stopping optimization."
            )

        train_seq_scores: List[float] = []
        iter_best_train_score = -1.0
        iter_best_train_preds: List[str] = []
        iter_best_program: Program = standard_program(num_layers)
        iter_best_bundle: ProgramBundle = {}
        equivalent_eval_reuse_count = 0
        if hidden_context_enabled:
            iter_best_bundle = program_bundles[0]
            bundle_eval_cache: Dict[Tuple, Tuple[float, List[str]]] = {}
            bundles_to_evaluate = program_bundles[:1] if converged_this_iteration else program_bundles
            for k, bundle in enumerate(bundles_to_evaluate):
                print(f"  [{k+1}/{num_sequences}] {_program_bundle_trace(bundle, coeffs)}")
                t0 = time.time()
                cache_key = _canonical_bundle_key(bundle, num_layers)
                cached = bundle_eval_cache.get(cache_key)
                if cached is not None:
                    train_avg, train_preds = cached
                    equivalent_eval_reuse_count += 1
                    cache_note = " [reused equivalent route]"
                else:
                    train_avg, train_preds, _ = _evaluate_program_bundle(
                        model,
                        iter_train_q,
                        iter_train_a,
                        bundle,
                        iter_train_buckets,
                        task.score_batch,
                        max_thinking_tokens,
                        max_answer_tokens,
                        batch_size,
                        temperature,
                        top_p,
                        top_k,
                    )
                    bundle_eval_cache[cache_key] = (train_avg, train_preds)
                    cache_note = ""
                train_seq_scores.append(train_avg)
                marker = " *** new best train ***" if train_avg > best_train_score else ""
                print(f"    train={train_avg:.4f}  time={time.time()-t0:.1f}s{cache_note}{marker}")
                if train_avg > best_train_score:
                    best_train_score = train_avg
                    best_program = bundle[0]
                    best_bundle = bundle
                if train_avg > iter_best_train_score:
                    iter_best_train_score = train_avg
                    iter_best_train_preds = train_preds
                    iter_best_program = bundle[0]
                    iter_best_bundle = bundle
        else:
            program_eval_cache: Dict[Tuple, Tuple[float, List[str]]] = {}
            programs_to_evaluate = programs[:1] if converged_this_iteration else programs
            for k, program in enumerate(programs_to_evaluate):
                print(f"  [{k+1}/{num_sequences}] {program_trace(program, coeffs)}")
                t0 = time.time()
                cache_key = _canonical_program_key(program, num_layers)
                cached = program_eval_cache.get(cache_key)
                if cached is not None:
                    train_avg, train_preds = cached
                    equivalent_eval_reuse_count += 1
                    cache_note = " [reused equivalent route]"
                else:
                    train_avg, train_preds, _ = _evaluate_program(
                        model, iter_train_q, iter_train_a, program, task.score_batch,
                        max_thinking_tokens, max_answer_tokens, batch_size, temperature, top_p, top_k,
                    )
                    program_eval_cache[cache_key] = (train_avg, train_preds)
                    cache_note = ""
                train_seq_scores.append(train_avg)
                marker = " *** new best train ***" if train_avg > best_train_score else ""
                print(f"    train={train_avg:.4f}  time={time.time()-t0:.1f}s{cache_note}{marker}")
                if train_avg > best_train_score:
                    best_train_score = train_avg
                    best_program = program
                if train_avg > iter_best_train_score:
                    iter_best_train_score = train_avg
                    iter_best_train_preds = train_preds
                    iter_best_program = program

        if converged_this_iteration:
            train_seq_scores = train_seq_scores * num_candidates_this_iter
            if num_candidates_this_iter > 1:
                print(
                    f"    reused this score for the remaining {num_candidates_this_iter - 1} "
                    "identical sequences"
                )
        if equivalent_eval_reuse_count:
            print(f"    reused {equivalent_eval_reuse_count} equivalent route evaluation(s)")

        iter_examples = _build_examples(
            iter_train_q, iter_best_train_preds, iter_train_a,
            task.extract_pred_answer, task.extract_gold_answer,
        )
        iter_detail = {
            "dataset": dataset,
            "iteration": iteration + 1,
            "state_context": state_context,
            "include_prev_layer": include_prev_layer,
            "include_delta": include_delta,
            "include_op_context": include_op_context,
            "exclude_normal": exclude_normal,
            "local_radius": local_radius,
            "selection_split": "train",
            "train_indices": iter_train_plan["train_indices"],
            "elite_count": elite_count,
            "full_train_each_iteration": full_train_each_iteration,
            "full_train_each_iteration_requested": requested_full_train_each_iteration,
            "auto_full_train_if_train_exhausted": auto_full_train_if_train_exhausted,
            "auto_full_train_triggered": auto_full_train_triggered,
            "train_request_exhausted": train_request_exhausted,
            "per_iteration_viterbi_eval": per_iteration_viterbi_eval,
            "hidden_state_context": hidden_context_metadata,
            "converged": converged_this_iteration,
            "convergence_reason": convergence_reason,
            "route_entropy": route_entropy,
            "route_entropy_normalized": route_entropy_normalized,
            "num_unique_programs": num_unique_programs,
            "num_unique_canonical_programs": num_unique_canonical_programs,
            "equivalent_eval_reuse_count": equivalent_eval_reuse_count,
            "route_sampling_temperature": route_sampling_temperature,
            **(
                _program_bundle_record(iter_best_bundle, num_layers, coeffs)
                if hidden_context_enabled
                else _program_record(iter_best_program, num_layers, coeffs)
            ),
            "train_score": iter_best_train_score,
            "examples": iter_examples,
        }
        with open(os.path.join(output_dir, f"iter_{iteration+1:02d}_best_preds.json"), "w") as f:
            json.dump(iter_detail, f, indent=2)

        weights, elite_indices = _compute_update_weights(train_seq_scores, beta=beta, elite_count=elite_count)
        if hidden_context_enabled:
            fit_programs, fit_weights, fit_contexts = _bundle_fit_examples(
                program_bundles,
                weights.tolist(),
                iter_train_buckets,
                num_hidden_contexts,
            )
            mc.fit(fit_programs, fit_weights, hidden_contexts=fit_contexts)
        else:
            mc.fit(programs, weights.tolist())

        print(
            f"\n  iter train mean={np.mean(train_seq_scores):.4f}"
            f"  iter train best={max(train_seq_scores):.4f}"
            f"  overall best train={best_train_score:.4f}"
        )

        iter_viterbi_eval = None
        iter_viterbi_best = None
        if per_iteration_viterbi_eval:
            iter_viterbi_eval = _evaluate_viterbi_validation_candidates(
                iteration=iteration + 1,
                mc=mc,
                model=model,
                val_q=val_q,
                val_a=val_a,
                test_q=test_q,
                test_a=test_a,
                score_batch_fn=task.score_batch,
                max_sequence_len=max_sequence_len,
                num_layers=num_layers,
                coeffs=coeffs,
                top_k_test_routes=top_k_test_routes,
                max_thinking_tokens=max_thinking_tokens,
                max_answer_tokens=max_answer_tokens,
                batch_size=batch_size,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                output_dir=output_dir,
                hidden_context_enabled=hidden_context_enabled,
                val_hidden_buckets=val_hidden_buckets,
                test_hidden_buckets=test_hidden_buckets,
                num_hidden_contexts=num_hidden_contexts,
            )
            iter_viterbi_best = iter_viterbi_eval.get("best_by_validation")
            iteration_viterbi_evals.append(
                {
                    "iteration": iter_viterbi_eval["iteration"],
                    "path": iter_viterbi_eval["path"],
                    "best_by_validation": iter_viterbi_best,
                    "num_candidates_evaluated": iter_viterbi_eval["num_candidates_evaluated"],
                }
            )

        if hidden_context_enabled:
            programs_json = [
                _program_bundle_record(bundle, num_layers, coeffs)
                for bundle in program_bundles
            ]
            best_sequence_json = _program_bundle_record(best_bundle, num_layers, coeffs)
            iter_traces = [_program_bundle_trace(bundle, coeffs) for bundle in program_bundles]
            iter_best_json = _program_bundle_record(iter_best_bundle, num_layers, coeffs)
        else:
            programs_json = [program_to_json(p, coeffs) for p in programs]
            best_sequence_json = program_to_json(best_program, coeffs)
            iter_traces = [program_trace(p, coeffs) for p in programs]
            iter_best_json = program_to_json(iter_best_program, coeffs)
        iter_summary = _build_iteration_summary(
            iteration=iteration + 1,
            state_context=state_context,
            include_prev_layer=include_prev_layer,
            include_delta=include_delta,
            exclude_normal=exclude_normal,
            local_radius=local_radius,
            sequences=programs_json,
            train_scores=train_seq_scores,
            best_train_score=best_train_score,
            best_sequence=best_sequence_json,
        )
        iter_summary["converged"] = converged_this_iteration
        iter_summary["convergence_reason"] = convergence_reason
        iter_summary["route_entropy"] = route_entropy
        iter_summary["route_entropy_normalized"] = route_entropy_normalized
        iter_summary["num_unique_programs"] = num_unique_programs
        iter_summary["num_unique_canonical_programs"] = num_unique_canonical_programs
        iter_summary["equivalent_eval_reuse_count"] = equivalent_eval_reuse_count
        iter_summary["route_sampling_temperature"] = route_sampling_temperature
        iter_summary["viterbi_eval_path"] = iter_viterbi_eval.get("path") if iter_viterbi_eval else None
        iter_summary["viterbi_validation_score"] = (
            iter_viterbi_best.get("validation_score") if iter_viterbi_best else None
        )
        iter_summary["viterbi_test_score"] = (
            iter_viterbi_best.get("test_score") if iter_viterbi_best else None
        )
        iter_summary["viterbi_trace"] = iter_viterbi_best.get("trace") if iter_viterbi_best else None
        iteration_summaries.append(iter_summary)

        history.append(
            {
                "iteration": iteration + 1,
                "state_context": state_context,
                "include_prev_layer": include_prev_layer,
                "include_delta": include_delta,
                "include_op_context": include_op_context,
                "exclude_normal": exclude_normal,
                "local_radius": local_radius,
                "window_k": window_k,
                "coeffs": coeffs,
                "enable_add": enable_add,
                "enable_sub": enable_sub,
                "enable_merge": enable_merge,
                "full_train_each_iteration": full_train_each_iteration,
                "full_train_each_iteration_requested": requested_full_train_each_iteration,
                "auto_full_train_if_train_exhausted": auto_full_train_if_train_exhausted,
                "auto_full_train_triggered": auto_full_train_triggered,
                "train_request_exhausted": train_request_exhausted,
                "per_iteration_viterbi_eval": per_iteration_viterbi_eval,
                "converged": converged_this_iteration,
                "convergence_reason": convergence_reason,
                "route_entropy": route_entropy,
                "route_entropy_normalized": route_entropy_normalized,
                "num_unique_programs": num_unique_programs,
                "num_unique_canonical_programs": num_unique_canonical_programs,
                "equivalent_eval_reuse_count": equivalent_eval_reuse_count,
                "route_sampling_temperature": route_sampling_temperature,
                "train_indices": iter_train_plan["train_indices"],
                "elite_count": elite_count,
                "elite_indices": elite_indices,
                "programs": programs_json,
                "traces": iter_traces,
                "train_scores": train_seq_scores,
                "weights": weights.tolist(),
                "mean_train_score": iter_summary["mean_train_score"],
                "max_train_score": iter_summary["max_train_score"],
                "best_train_score_so_far": best_train_score,
                "viterbi_eval_path": iter_summary["viterbi_eval_path"],
                "viterbi_validation_score": iter_summary["viterbi_validation_score"],
                "viterbi_test_score": iter_summary["viterbi_test_score"],
                "viterbi_trace": iter_summary["viterbi_trace"],
                "hidden_state_context": hidden_context_metadata,
                "best_this_iteration": iter_best_json,
            }
        )

        mc.save(os.path.join(output_dir, f"mc_iter_{iteration+1:02d}"))
        with open(os.path.join(output_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)
        _save_iteration_metrics_json(output_dir, iteration_summaries)
        _maybe_save_metrics_plot(output_dir, iteration_summaries)

        if converged_this_iteration:
            early_stop = {
                "iteration": iteration + 1,
                "configured_num_iterations": num_iterations,
                "reason": convergence_reason,
                "num_sequences": num_candidates_this_iter,
                "num_unique_programs": num_unique_programs,
                "num_unique_canonical_programs": num_unique_canonical_programs,
                "equivalent_eval_reuse_count": equivalent_eval_reuse_count,
                "route_entropy": route_entropy,
                "route_entropy_normalized": route_entropy_normalized,
                "route_sampling_temperature": route_sampling_temperature,
                "trace": program_trace(iter_best_program, coeffs),
                "program": (
                    _program_bundle_record(iter_best_bundle, num_layers, coeffs)
                    if hidden_context_enabled
                    else program_to_json(iter_best_program, coeffs)
                ),
                "program_selection": "best_train_this_iteration",
            }
            if hidden_context_enabled:
                early_stop["trace"] = _program_bundle_trace(iter_best_bundle, coeffs)
            with open(os.path.join(output_dir, "early_stop.json"), "w") as f:
                json.dump(early_stop, f, indent=2)
            print(
                f"  early stopping optimization at iteration {iteration + 1}/"
                f"{num_iterations}; proceeding to final evaluation."
            )
            break

    print(
        "\nSelecting final candidates via "
        f"{'top-k Viterbi' if final_candidate_method == 'viterbi' else 'sampling'}..."
    )
    final_candidates: List[Program] = []
    final_candidate_bundles: List[ProgramBundle] = []
    if hidden_context_enabled and final_candidate_method == "viterbi":
        final_candidate_bundles = _generate_final_candidate_bundles_viterbi(
            mc,
            max_sequence_len,
            num_layers,
            top_k_test_routes,
            num_hidden_contexts,
            exclude_normal=exclude_normal,
        )
    elif final_candidate_method == "viterbi":
        if final_anchor_baseline:
            # Baseline-anchored final set: the standard route is the selection floor
            # and the remaining candidates are the highest-probability nonstandard
            # neighbours, so the selected route can never be worse than not routing.
            neighbours = _generate_final_candidates_viterbi(
                mc, max_sequence_len, num_layers, max(top_k_test_routes - 1, 1),
                exclude_normal=True,
            )
            final_candidates = [standard_program(num_layers)] + neighbours
        else:
            final_candidates = _generate_final_candidates_viterbi(
                mc, max_sequence_len, num_layers, top_k_test_routes, exclude_normal=exclude_normal
            )
    elif hidden_context_enabled:
        final_candidate_bundles = _generate_final_candidate_bundles_sampled(
            mc,
            max_sequence_len,
            rng,
            num_layers,
            top_k_test_routes,
            num_hidden_contexts,
            route_sampling_temperature=route_sampling_temperature,
        )
    else:
        final_candidates = _generate_final_candidates_sampled(
            mc,
            max_sequence_len,
            rng,
            num_layers,
            top_k_test_routes,
            route_sampling_temperature=route_sampling_temperature,
        )

    baseline_program = standard_program(num_layers)
    baseline_bundle = {
        bucket: baseline_program
        for bucket in range(num_hidden_contexts)
    }
    final_candidate_rows = []
    print("\nEvaluating final candidates on train/validation:")
    if hidden_context_enabled:
        for idx, bundle in enumerate(final_candidate_bundles, start=1):
            print(f"\nFinal candidate #{idx}: {_program_bundle_trace(bundle, coeffs)}")
            train_acc, _, train_scores = _evaluate_program_bundle(
                model, train_q, train_a, bundle, train_hidden_buckets, task.score_batch,
                max_thinking_tokens, max_answer_tokens, batch_size, temperature, top_p, top_k,
            )
            val_acc, _, val_scores = _evaluate_program_bundle(
                model, val_q, val_a, bundle, val_hidden_buckets, task.score_batch,
                max_thinking_tokens, max_answer_tokens, batch_size, temperature, top_p, top_k,
            )
            row = {
                "candidate_rank_raw": idx,
                **_program_bundle_record(bundle, num_layers, coeffs),
                "train_score": train_acc,
                "validation_score": val_acc,
                "train_correct": int(sum(train_scores)),
                "validation_correct": int(sum(val_scores)),
                "train_total": len(train_scores),
                "validation_total": len(val_scores),
            }
            final_candidate_rows.append(row)
            print(
                f"  train={train_acc:.4f} ({row['train_correct']}/{row['train_total']})"
                f"  val={val_acc:.4f} ({row['validation_correct']}/{row['validation_total']})"
            )
    else:
        for idx, program in enumerate(final_candidates, start=1):
            print(f"\nFinal candidate #{idx}: {program_trace(program, coeffs)}")
            train_acc, _, train_scores = _evaluate_program(
                model, train_q, train_a, program, task.score_batch,
                max_thinking_tokens, max_answer_tokens, batch_size, temperature, top_p, top_k,
            )
            val_acc, _, val_scores = _evaluate_program(
                model, val_q, val_a, program, task.score_batch,
                max_thinking_tokens, max_answer_tokens, batch_size, temperature, top_p, top_k,
            )
            row = {
                "candidate_rank_raw": idx,
                **_program_record(program, num_layers, coeffs),
                "train_score": train_acc,
                "validation_score": val_acc,
                "train_correct": int(sum(train_scores)),
                "validation_correct": int(sum(val_scores)),
                "train_total": len(train_scores),
                "validation_total": len(val_scores),
            }
            final_candidate_rows.append(row)
            print(
                f"  train={train_acc:.4f} ({row['train_correct']}/{row['train_total']})"
                f"  val={val_acc:.4f} ({row['validation_correct']}/{row['validation_total']})"
            )

    final_candidate_rows.sort(
        key=lambda r: (-r["validation_score"], -r["train_score"], r["length"])
    )
    for rank, row in enumerate(final_candidate_rows, start=1):
        row["candidate_rank_by_validation"] = rank
    if not final_candidate_rows:
        raise RuntimeError("No final candidates were generated.")

    best_final = final_candidate_rows[0]
    print("\nEvaluating validation-selected final candidate on test:")
    selected_raw_rank = int(best_final["candidate_rank_raw"]) - 1
    if hidden_context_enabled:
        selected_bundle = final_candidate_bundles[selected_raw_rank]
        selected_test_acc, _, selected_test_scores = _evaluate_program_bundle(
            model, test_q, test_a, selected_bundle, test_hidden_buckets, task.score_batch,
            max_thinking_tokens, max_answer_tokens, batch_size, temperature, top_p, top_k,
        )
    else:
        selected_program = final_candidates[selected_raw_rank]
        selected_test_acc, _, selected_test_scores = _evaluate_program(
            model, test_q, test_a, selected_program, task.score_batch,
            max_thinking_tokens, max_answer_tokens, batch_size, temperature, top_p, top_k,
        )
    best_final.update(
        {
            "test_score": selected_test_acc,
            "test_correct": int(sum(selected_test_scores)),
            "test_total": len(selected_test_scores),
        }
    )
    print(
        f"  selected val={best_final['validation_score']:.4f} "
        f"test={selected_test_acc:.4f} ({best_final['test_correct']}/{best_final['test_total']})"
    )

    if hidden_context_enabled:
        baseline_train_acc, _, baseline_train_scores = _evaluate_program_bundle(
            model, train_q, train_a, baseline_bundle, train_hidden_buckets, task.score_batch,
            max_thinking_tokens, max_answer_tokens, batch_size, temperature, top_p, top_k,
        )
        baseline_val_acc, _, baseline_val_scores = _evaluate_program_bundle(
            model, val_q, val_a, baseline_bundle, val_hidden_buckets, task.score_batch,
            max_thinking_tokens, max_answer_tokens, batch_size, temperature, top_p, top_k,
        )
        baseline_test_acc, _, baseline_test_scores = _evaluate_program_bundle(
            model, test_q, test_a, baseline_bundle, test_hidden_buckets, task.score_batch,
            max_thinking_tokens, max_answer_tokens, batch_size, temperature, top_p, top_k,
        )
    else:
        baseline_train_acc, _, baseline_train_scores = _evaluate_program(
            model, train_q, train_a, baseline_program, task.score_batch,
            max_thinking_tokens, max_answer_tokens, batch_size, temperature, top_p, top_k,
        )
        baseline_val_acc, _, baseline_val_scores = _evaluate_program(
            model, val_q, val_a, baseline_program, task.score_batch,
            max_thinking_tokens, max_answer_tokens, batch_size, temperature, top_p, top_k,
        )
        baseline_test_acc, _, baseline_test_scores = _evaluate_program(
            model, test_q, test_a, baseline_program, task.score_batch,
            max_thinking_tokens, max_answer_tokens, batch_size, temperature, top_p, top_k,
        )

    program_settings = {
        "window_k": window_k,
        "coeffs": coeffs,
        "enable_add": enable_add,
        "enable_sub": enable_sub,
        "enable_merge": enable_merge,
        "op_explore": op_explore,
        "route_sampling_temperature": route_sampling_temperature,
        "num_actions": mc.num_actions,
        "hidden_state_context": hidden_context_metadata,
    }

    final_payload = {
        "dataset": dataset,
        "model_name": model_name,
        "seed": seed,
        "system_prompt": model.system_prompt,
        "user_suffix": model.user_suffix,
        "answer_prefix": model.answer_prefix,
        "objective": "program",
        "selection_split": "validation",
        "final_candidate_method": final_candidate_method,
        "early_stop": early_stop,
        "num_iterations_completed": len(history),
        "elite_count": elite_count,
        "state_context": state_context,
        "include_prev_layer": include_prev_layer,
        "include_delta": include_delta,
        "include_op_context": include_op_context,
        "max_thinking_tokens": max_thinking_tokens,
        "max_answer_tokens": max_answer_tokens,
        "batch_size": batch_size,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "program_settings": program_settings,
        "hidden_state_context": hidden_context_metadata,
        "iteration_train_plan": iteration_train_plan,
        "iteration_viterbi_evals": iteration_viterbi_evals,
        "full_train_each_iteration": full_train_each_iteration,
        "full_train_each_iteration_requested": requested_full_train_each_iteration,
        "auto_full_train_if_train_exhausted": auto_full_train_if_train_exhausted,
        "auto_full_train_triggered": auto_full_train_triggered,
        "train_request_exhausted": train_request_exhausted,
        "per_iteration_viterbi_eval": per_iteration_viterbi_eval,
        "effective_num_train_samples": len(train_q),
        "effective_num_val_samples": len(val_q),
        "effective_num_test_samples": len(test_q),
        "num_candidates_requested": top_k_test_routes,
        "num_candidates_evaluated": len(final_candidate_rows),
        "baseline": {
            **(
                _program_bundle_record(baseline_bundle, num_layers, coeffs)
                if hidden_context_enabled
                else _program_record(baseline_program, num_layers, coeffs)
            ),
            "train_score": baseline_train_acc,
            "validation_score": baseline_val_acc,
            "test_score": baseline_test_acc,
            "train_correct": int(sum(baseline_train_scores)),
            "validation_correct": int(sum(baseline_val_scores)),
            "test_correct": int(sum(baseline_test_scores)),
            "train_total": len(baseline_train_scores),
            "validation_total": len(baseline_val_scores),
            "test_total": len(baseline_test_scores),
        },
        "candidates": final_candidate_rows,
    }
    with open(os.path.join(output_dir, "final_candidate_results.json"), "w") as f:
        json.dump(final_payload, f, indent=2)

    mc.save(os.path.join(output_dir, "mc_final"))
    result = {
        "dataset": dataset,
        "model_name": model_name,
        "seed": seed,
        "system_prompt": model.system_prompt,
        "user_suffix": model.user_suffix,
        "answer_prefix": model.answer_prefix,
        "objective": "program",
        "program": best_final.get("program", best_final.get("programs_by_hidden_bucket")),
        "trace": best_final["trace"],
        "executed_layers": best_final.get("executed_layers", best_final.get("executed_layers_by_hidden_bucket")),
        "length": best_final["length"],
        "train_score": best_final["train_score"],
        "validation_score": best_final["validation_score"],
        "test_score": best_final["test_score"],
        "final_candidate_method": final_candidate_method,
        "early_stop": early_stop,
        "num_iterations_completed": len(history),
        "elite_count": elite_count,
        "state_context": state_context,
        "include_prev_layer": include_prev_layer,
        "include_delta": include_delta,
        "include_op_context": include_op_context,
        "exclude_normal": exclude_normal,
        "local_radius": local_radius,
        "max_sequence_len": max_sequence_len,
        "max_thinking_tokens": max_thinking_tokens,
        "max_answer_tokens": max_answer_tokens,
        "batch_size": batch_size,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "program_settings": program_settings,
        "hidden_state_context": hidden_context_metadata,
        "selection_split": "validation",
        "iteration_viterbi_evals": iteration_viterbi_evals,
        "full_train_each_iteration": full_train_each_iteration,
        "full_train_each_iteration_requested": requested_full_train_each_iteration,
        "auto_full_train_if_train_exhausted": auto_full_train_if_train_exhausted,
        "auto_full_train_triggered": auto_full_train_triggered,
        "train_request_exhausted": train_request_exhausted,
        "per_iteration_viterbi_eval": per_iteration_viterbi_eval,
        "num_train_samples": num_train_samples,
        "num_val_samples": num_val_samples,
        "num_test_samples": num_test_samples,
        "effective_num_train_samples": len(train_q),
        "effective_num_val_samples": len(val_q),
        "effective_num_test_samples": len(test_q),
        "num_final_candidates": len(final_candidate_rows),
        "final_candidate_results_path": os.path.join(output_dir, "final_candidate_results.json"),
        "best_train_only_program": (
            _program_bundle_record(best_bundle, num_layers, coeffs)
            if hidden_context_enabled
            else program_to_json(best_program, coeffs)
        ),
        "best_train_only_trace": (
            _program_bundle_trace(best_bundle, coeffs)
            if hidden_context_enabled
            else program_trace(best_program, coeffs)
        ),
        "best_train_only_score": best_train_score,
    }
    with open(os.path.join(output_dir, "best_sequence.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n{'='*60}")
    if early_stop is not None:
        print(
            "Program-EDA early stop: "
            f"{early_stop['reason']} at iteration "
            f"{early_stop['iteration']}/{early_stop['configured_num_iterations']}"
        )
    print(f"Program-EDA done. Best train score during fitting: {best_train_score:.4f}")
    print(
        "Best final candidate by validation: "
        f"val={best_final['validation_score']:.4f} test={best_final['test_score']:.4f}"
    )
    print(f"Best final program: {best_final['trace']}")
    print(
        "Baseline (standard route): "
        f"train={baseline_train_acc:.4f} val={baseline_val_acc:.4f} test={baseline_test_acc:.4f}"
    )
    if hidden_context_enabled:
        return mc, program_from_json(best_final["programs_by_hidden_bucket"]["0"]), best_final["validation_score"]
    return mc, program_from_json(best_final["program"]), best_final["validation_score"]
