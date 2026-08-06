#!/usr/bin/env python
"""Run MACRO route search on one or more benchmarks from a config file.

For each benchmark the script learns a task-specific Markov routing policy on the
training split, decodes the final candidates with top-k Viterbi, selects one route
by validation accuracy, and evaluates that route on the test split.

Example:
    python -u scripts/run_macro.py --config configs/qwen3_1_7b.py --benchmarks gsm8k
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import shutil
import sys
import traceback
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


ROOT_DIR = Path(__file__).resolve().parents[1]
# Repo root is needed so config files can do ``from configs.X import *``;
# src/ is needed for the flat cross-folder module imports.
for _path in (ROOT_DIR, ROOT_DIR / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
import _bootstrap  # noqa: E402,F401  (adds src/<category>/ dirs to sys.path)

DEFAULT_BENCHMARKS = [
    "gsm8k",
    "math500",
    "medqa",
    "gpqa",
    "openbookqa",
    "musr",
    "mmlu_pro",
]
DEFAULT_MODEL = "Qwen/Qwen3-1.7B"
DEFAULT_BATCH_SIZE = 128

REQUIRED_CONFIG_KEYS = {
    "num_iterations",
    "num_sequences",
    "beta",
    "alpha",
    "local_radius",
    "num_train_samples",
    "num_val_samples",
    "max_sequence_len",
    "elite_count",
    "state_context",
    "include_prev_layer",
    "include_delta",
    "include_op_context",
    "window_k",
    "coeffs",
    "enable_add",
    "enable_sub",
    "enable_merge",
    "op_explore",
}


def _choose_workspace_root() -> Path:
    if os.environ.get("LAYERS_WS"):
        return Path(os.environ["LAYERS_WS"])
    return ROOT_DIR


def _configure_workspace_env() -> None:
    """Mirror scripts/workspace_env.sh defaults when the user did not source it."""
    workspace = _choose_workspace_root()
    cache = workspace / ".cache"
    data = workspace / "data"
    defaults = {
        "HF_HOME": cache / "huggingface",
        "HF_HUB_CACHE": cache / "huggingface" / "hub",
        "HF_DATASETS_CACHE": cache / "huggingface" / "datasets",
        "TRANSFORMERS_CACHE": cache / "huggingface" / "hub",
        "XDG_CACHE_HOME": cache,
        "TORCH_HOME": cache / "torch",
        "TRITON_CACHE_DIR": cache / "triton",
        "NUMBA_CACHE_DIR": cache / "numba",
        "PIP_CACHE_DIR": cache / "pip",
        "MPLCONFIGDIR": cache / "matplotlib",
        "NLTK_DATA": cache / "nltk_data",
        "MARKOV_OUTPUT_ROOT": data,
        "MARKOV_RESULTS_DIR": ROOT_DIR / "results_macro_multibench",
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, str(value))


def _ensure_workspace_dirs() -> None:
    for key in (
        "HF_HOME",
        "HF_HUB_CACHE",
        "HF_DATASETS_CACHE",
        "TORCH_HOME",
        "TRITON_CACHE_DIR",
        "NUMBA_CACHE_DIR",
        "PIP_CACHE_DIR",
        "MPLCONFIGDIR",
        "NLTK_DATA",
        "MARKOV_OUTPUT_ROOT",
        "MARKOV_RESULTS_DIR",
    ):
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)


_configure_workspace_env()


def _resolve_config_path(value: str) -> Path:
    path = Path(value).expanduser()
    if path.exists():
        return path.resolve()
    repo_relative = ROOT_DIR / value
    if repo_relative.exists():
        return repo_relative.resolve()
    raise FileNotFoundError(f"Config file not found: {value}")


def _load_config_module(config_path: Path) -> ModuleType:
    module_name = f"_program_eda_config_{config_path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, config_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import config file: {config_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _parse_benchmarks(value: str | Sequence[str]) -> List[str]:
    if isinstance(value, str):
        benchmarks = [item.strip() for item in value.split(",") if item.strip()]
    else:
        benchmarks = [str(item).strip() for item in value if str(item).strip()]
    try:
        from task_registry import get_task_keys
    except ModuleNotFoundError as exc:
        print(
            "Warning: could not validate benchmark names because a dependency "
            f"is missing while importing task_registry: {exc.name}"
        )
        return benchmarks
    valid = set(get_task_keys())
    unknown = [name for name in benchmarks if name not in valid]
    if unknown:
        raise ValueError(
            f"Unknown benchmark(s): {', '.join(unknown)}. "
            f"Available: {', '.join(sorted(valid))}"
        )
    return benchmarks


def _positive_int(value: Any, *, name: str) -> int:
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be > 0")
    return value


def _validated_program_config(module: ModuleType) -> Dict[str, Any]:
    if not hasattr(module, "CONFIG"):
        raise ValueError("Config file must define CONFIG = {...}.")
    config = dict(getattr(module, "CONFIG"))
    missing = sorted(REQUIRED_CONFIG_KEYS - set(config))
    if missing:
        raise ValueError(f"CONFIG is missing required key(s): {', '.join(missing)}")
    if not isinstance(config["coeffs"], (list, tuple)):
        raise ValueError("CONFIG['coeffs'] must be a list or tuple of numbers.")
    config["coeffs"] = [float(value) for value in config["coeffs"]]
    return config


def _validated_batch_sizes(module: ModuleType) -> Dict[str, int]:
    raw = getattr(module, "BATCH_SIZES", {})
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("BATCH_SIZES must be a dict mapping benchmark -> batch size.")
    return {
        str(benchmark): _positive_int(value, name=f"BATCH_SIZES[{benchmark!r}]")
        for benchmark, value in raw.items()
    }


def _coalesce(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def _is_cuda_oom(exc: BaseException) -> bool:
    message = str(exc).lower()
    return (
        ("out of memory" in message and "cuda" in message)
        or type(exc).__name__.lower() in {"outofmemoryerror", "cudaoutofmemoryerror"}
    )


def _clean_cuda() -> None:
    gc.collect()
    try:
        import torch
    except ModuleNotFoundError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_completed_result(run_dir: Path) -> Optional[Dict[str, Any]]:
    best_path = run_dir / "best_sequence.json"
    candidates_path = run_dir / "final_candidate_results.json"
    if not best_path.exists() or not candidates_path.exists():
        return None
    with open(best_path, encoding="utf-8") as handle:
        best = json.load(handle)
    with open(candidates_path, encoding="utf-8") as handle:
        candidates = json.load(handle)
    return _summarize_result(run_dir, best, candidates, status="success")


def _summarize_result(
    run_dir: Path,
    best: Dict[str, Any],
    candidates: Dict[str, Any],
    *,
    status: str,
) -> Dict[str, Any]:
    baseline = candidates["baseline"]
    selected = candidates["candidates"][0]
    return {
        "benchmark": best["dataset"],
        "status": status,
        "run_dir": str(run_dir),
        "batch_size_used": candidates.get("batch_size", best.get("batch_size")),
        "baseline": baseline,
        "best_final": selected,
        "test_delta_vs_baseline": selected["test_score"] - baseline["test_score"],
        "trace": selected.get("trace"),
        "early_stop": candidates.get("early_stop", best.get("early_stop")),
        "num_iterations_completed": candidates.get(
            "num_iterations_completed", best.get("num_iterations_completed")
        ),
        "full_train_each_iteration": candidates.get(
            "full_train_each_iteration", best.get("full_train_each_iteration")
        ),
        "auto_full_train_triggered": candidates.get(
            "auto_full_train_triggered", best.get("auto_full_train_triggered")
        ),
        "train_request_exhausted": candidates.get(
            "train_request_exhausted", best.get("train_request_exhausted")
        ),
        "per_iteration_viterbi_eval": candidates.get(
            "per_iteration_viterbi_eval", best.get("per_iteration_viterbi_eval")
        ),
        "num_candidates_evaluated": candidates.get("num_candidates_evaluated"),
        "selection_split": candidates.get("selection_split", "validation"),
        "effective_num_train_samples": candidates.get("effective_num_train_samples"),
        "effective_num_val_samples": candidates.get("effective_num_val_samples"),
        "effective_num_test_samples": candidates.get("effective_num_test_samples"),
    }


def _initial_batch_size(benchmark: str, args: argparse.Namespace) -> int:
    if args.batch_size is not None:
        return _positive_int(args.batch_size, name="--batch_size")
    if benchmark in args.batch_sizes:
        return args.batch_sizes[benchmark]
    return args.default_batch_size


def _run_one_benchmark(
    benchmark: str,
    *,
    args: argparse.Namespace,
    run_dir: Path,
) -> Dict[str, Any]:
    from program_eda import run_program_eda

    if run_dir.exists() and args.force:
        shutil.rmtree(run_dir)
    if not args.force:
        completed = _load_completed_result(run_dir)
        if completed is not None:
            print(f"[{benchmark}] using existing result in {run_dir}")
            return completed

    config = args.program_config
    batch_size = _initial_batch_size(benchmark, args)
    while True:
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        try:
            print(f"[{benchmark}] running {args.config_id} with batch_size={batch_size}")
            run_program_eda(
                dataset=benchmark,
                model_name=args.model,
                num_train_samples=config["num_train_samples"],
                num_val_samples=config["num_val_samples"],
                num_test_samples=args.num_test_samples,
                num_sequences=config["num_sequences"],
                num_iterations=config["num_iterations"],
                max_sequence_len=config["max_sequence_len"],
                state_context=config["state_context"],
                include_prev_layer=config["include_prev_layer"],
                include_delta=config["include_delta"],
                include_op_context=config["include_op_context"],
                exclude_normal=args.exclude_normal,
                max_thinking_tokens=args.max_thinking_tokens,
                max_answer_tokens=args.max_answer_tokens,
                batch_size=batch_size,
                alpha=config["alpha"],
                local_radius=config["local_radius"],
                beta=config["beta"],
                elite_count=config["elite_count"],
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                top_k_test_routes=args.top_k_test_routes,
                final_candidate_method=args.final_candidate_method,
                final_anchor_baseline=bool(config.get("final_anchor_baseline", False)),
                quantization=config.get("quantization"),
                window_k=config["window_k"],
                coeffs=tuple(config["coeffs"]),
                enable_add=config["enable_add"],
                enable_sub=config["enable_sub"],
                enable_merge=config["enable_merge"],
                op_explore=config["op_explore"],
                route_sampling_temperature=args.route_sampling_temperature,
                full_train_each_iteration=args.full_train_each_iteration,
                auto_full_train_if_train_exhausted=args.auto_full_train_if_train_exhausted,
                output_dir=str(run_dir),
                seed=args.seed,
            )
            _clean_cuda()
            result = _load_completed_result(run_dir)
            if result is None:
                raise RuntimeError(f"{benchmark} finished without expected result files")
            result["batch_size_used"] = batch_size
            return result
        except Exception as exc:  # noqa: BLE001 - record benchmark failures cleanly
            _clean_cuda()
            if _is_cuda_oom(exc) and batch_size > 1:
                next_batch_size = max(1, batch_size // 2)
                print(
                    f"[{benchmark}] CUDA OOM at batch_size={batch_size}; "
                    f"retrying with batch_size={next_batch_size}"
                )
                batch_size = next_batch_size
                continue
            return {
                "benchmark": benchmark,
                "status": "failure",
                "run_dir": str(run_dir),
                "batch_size_attempted": batch_size,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "traceback": traceback.format_exc(),
            }


def _format_score(value: Any) -> str:
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "n/a"


def _format_delta(value: Any) -> str:
    try:
        return f"{float(value):+.4f}"
    except (TypeError, ValueError):
        return "n/a"


def _config_line(config: Mapping[str, Any]) -> str:
    fields = [
        ("iters", "num_iterations"),
        ("seqs", "num_sequences"),
        ("beta", "beta"),
        ("alpha", "alpha"),
        ("local_radius", "local_radius"),
        ("train", "num_train_samples"),
        ("val", "num_val_samples"),
        ("max_len", "max_sequence_len"),
        ("state", "state_context"),
        ("prev_layer", "include_prev_layer"),
        ("delta", "include_delta"),
        ("op_context", "include_op_context"),
        ("elite", "elite_count"),
        ("window", "window_k"),
        ("coeffs", "coeffs"),
        ("add", "enable_add"),
        ("sub", "enable_sub"),
        ("merge", "enable_merge"),
        ("op_explore", "op_explore"),
    ]
    if "quantization" in config:
        fields.append(("quantization", "quantization"))
    if config.get("final_anchor_baseline"):
        fields.append(("anchor_baseline", "final_anchor_baseline"))
    return " ".join(f"{label}={config[key]}" for label, key in fields)


def _write_summary(summary_dir: Path, results: Iterable[Dict[str, Any]], args: argparse.Namespace) -> None:
    results = list(results)
    summary_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "config_id": args.config_id,
        "config_path": str(args.config_path),
        "config": args.program_config,
        "benchmarks": args.benchmarks,
        "batch_sizes": args.batch_sizes,
        "settings": {
            "model": args.model,
            "max_thinking_tokens": args.max_thinking_tokens,
            "max_answer_tokens": args.max_answer_tokens,
            "top_k_test_routes": args.top_k_test_routes,
            "final_candidate_method": args.final_candidate_method,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "exclude_normal": args.exclude_normal,
            "quantization": args.program_config.get("quantization"),
            "route_sampling_temperature": args.route_sampling_temperature,
            "full_train_each_iteration": args.full_train_each_iteration,
            "auto_full_train_if_train_exhausted": args.auto_full_train_if_train_exhausted,
            "seed": args.seed,
            "num_test_samples": args.num_test_samples,
            "global_batch_size_override": args.batch_size,
        },
        "results": results,
    }
    json_path = summary_dir / f"{args.config_id}_all_benchmarks_summary.json"
    txt_path = summary_dir / f"{args.config_id}_all_benchmarks_summary.txt"
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    success = [row for row in results if row.get("status") == "success"]
    mean_delta = (
        sum(row["test_delta_vs_baseline"] for row in success) / len(success)
        if success else None
    )
    lines = [
        f"{args.config_id} shared-hyperparameter benchmark run",
        f"config_path: {args.config_path}",
        f"config: {_config_line(args.program_config)}",
        f"route_sampling_temperature: {args.route_sampling_temperature}",
        f"full_train_each_iteration: {args.full_train_each_iteration}",
        f"auto_full_train_if_train_exhausted: {args.auto_full_train_if_train_exhausted}",
        f"mean_delta_over_successes: {_format_delta(mean_delta)}",
        "",
        f"{'benchmark':<12} {'status':<8} {'batch':>7} {'iters':>7} {'stop':>5} "
        f"{'base':>9} {'selected':>9} {'delta':>9} {'val':>9}  trace",
        "-" * 130,
    ]
    for row in results:
        if row.get("status") != "success":
            lines.append(
                f"{row['benchmark']:<12} {'failure':<8} "
                f"{row.get('batch_size_attempted', 'n/a'):>7} "
                f"{'n/a':>7} {'n/a':>5} "
                f"{'n/a':>9} {'n/a':>9} {'n/a':>9} {'n/a':>9}  "
                f"{row.get('error_type')}: {row.get('error_message')}"
            )
            continue
        baseline = row["baseline"]
        selected = row["best_final"]
        lines.append(
            f"{row['benchmark']:<12} {'success':<8} "
            f"{row.get('batch_size_used', 'n/a'):>7} "
            f"{row.get('num_iterations_completed', 'n/a'):>7} "
            f"{'yes' if row.get('early_stop') else 'no':>5} "
            f"{_format_score(baseline.get('test_score')):>9} "
            f"{_format_score(selected.get('test_score')):>9} "
            f"{_format_delta(row.get('test_delta_vs_baseline')):>9} "
            f"{_format_score(selected.get('validation_score')):>9}  "
            f"{row.get('trace') or ''}"
        )
    with open(txt_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"\nWrote {json_path}")
    print(f"Wrote {txt_path}")


def _build_parser() -> argparse.ArgumentParser:
    env_batch_size = os.environ.get("BATCH_SIZE")
    parser = argparse.ArgumentParser(
        description="Run Program-EDA on all requested benchmarks from an editable config file."
    )
    parser.add_argument(
        "--config",
        default="configs/program_eda_rs_101.py",
        help="Python config file defining CONFIG and optional BENCHMARKS/BATCH_SIZES.",
    )
    parser.add_argument(
        "--benchmarks",
        default=None,
        help="Comma-separated benchmark override. Defaults to BENCHMARKS in the config file.",
    )
    parser.add_argument("--model", default=None, help="Model override. Defaults to MODEL in the config file.")
    parser.add_argument(
        "--batch_size",
        type=int,
        default=int(env_batch_size) if env_batch_size else None,
        help="Global batch-size override. If omitted, per-benchmark BATCH_SIZES are used.",
    )
    parser.add_argument("--max_thinking_tokens", type=int, default=None)
    parser.add_argument("--max_answer_tokens", type=int, default=None)
    parser.add_argument("--top_k_test_routes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num_test_samples", type=int, default=None)
    parser.add_argument(
        "--num_val_samples",
        type=int,
        default=None,
        help="Override CONFIG['num_val_samples'] for this run (e.g. per-benchmark val size).",
    )
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument(
        "--route_sampling_temperature",
        type=float,
        default=None,
        help=(
            "Temperature for sampling routing programs from the Markov chain. "
            "1.0 keeps current behavior; values >1.0 sample more diverse routes. "
            "Defaults to ROUTE_SAMPLING_TEMPERATURE from the config."
        ),
    )
    parser.add_argument(
        "--full_train",
        dest="full_train_each_iteration",
        action="store_true",
        help="Use the full loaded training set in every optimization iteration.",
    )
    parser.set_defaults(auto_full_train_if_train_exhausted=None)
    parser.add_argument(
        "--auto_full_train_if_train_exhausted",
        dest="auto_full_train_if_train_exhausted",
        action="store_true",
        help="Use full-train iterations when requested train samples exceed what was loaded.",
    )
    parser.add_argument(
        "--no_auto_full_train_if_train_exhausted",
        dest="auto_full_train_if_train_exhausted",
        action="store_false",
        help="Disable automatic full-train mode for exhausted/small train sets.",
    )
    parser.add_argument(
        "--final_candidate_method",
        choices=["viterbi", "sample"],
        default=None,
    )
    parser.add_argument("--exclude_normal", action="store_true")
    parser.add_argument(
        "--output_root",
        default=None,
        help="Heavy per-benchmark artifacts directory.",
    )
    parser.add_argument(
        "--summary_dir",
        default=None,
        help="Small JSON/TXT summary directory.",
    )
    parser.add_argument("--force", action="store_true", help="Rerun even if result files already exist.")
    parser.add_argument("--dry_run", action="store_true", help="Print the resolved config and exit.")

    return parser


def _resolve_args(args: argparse.Namespace) -> argparse.Namespace:
    config_path = _resolve_config_path(args.config)
    module = _load_config_module(config_path)
    program_config = _validated_program_config(module)
    config_id = str(getattr(module, "CONFIG_ID", config_path.stem))
    benchmarks = _parse_benchmarks(
        args.benchmarks if args.benchmarks is not None else getattr(module, "BENCHMARKS", DEFAULT_BENCHMARKS)
    )
    batch_sizes = _validated_batch_sizes(module)
    default_batch_size = _positive_int(
        getattr(module, "BATCH_SIZE", getattr(module, "DEFAULT_BATCH_SIZE", DEFAULT_BATCH_SIZE)),
        name="default batch size",
    )
    run_name = str(getattr(module, "RUN_NAME", f"{config_id}_all_benchmarks"))

    args.config_path = config_path
    args.config_id = config_id
    args.program_config = program_config
    if args.num_val_samples is not None:
        # Override propagates to the run call (reads config["num_val_samples"]),
        # the printed config line, and the summary payload.
        program_config["num_val_samples"] = _positive_int(
            args.num_val_samples, name="--num_val_samples"
        )
    args.benchmarks = benchmarks
    args.batch_sizes = batch_sizes
    args.default_batch_size = default_batch_size
    args.model = _coalesce(args.model, getattr(module, "MODEL", None), os.environ.get("MODEL_NAME"), DEFAULT_MODEL)
    args.max_thinking_tokens = _coalesce(args.max_thinking_tokens, getattr(module, "MAX_THINKING_TOKENS", None), 400)
    args.max_answer_tokens = _coalesce(args.max_answer_tokens, getattr(module, "MAX_ANSWER_TOKENS", None), 128)
    args.top_k_test_routes = _coalesce(args.top_k_test_routes, getattr(module, "TOP_K_TEST_ROUTES", None), 5)
    args.seed = _coalesce(args.seed, getattr(module, "SEED", None), 42)
    args.num_test_samples = _coalesce(args.num_test_samples, getattr(module, "NUM_TEST_SAMPLES", None))
    args.temperature = _coalesce(args.temperature, getattr(module, "TEMPERATURE", None), 0.0)
    args.top_p = _coalesce(args.top_p, getattr(module, "TOP_P", None), 1.0)
    args.top_k = _coalesce(args.top_k, getattr(module, "TOP_K", None), 0)
    args.route_sampling_temperature = _coalesce(
        args.route_sampling_temperature,
        getattr(module, "ROUTE_SAMPLING_TEMPERATURE", None),
        1.0,
    )
    if args.route_sampling_temperature <= 0.0:
        raise ValueError("--route_sampling_temperature must be > 0.")
    args.full_train_each_iteration = bool(
        args.full_train_each_iteration
        or getattr(module, "FULL_TRAIN_EACH_ITERATION", False)
    )
    args.auto_full_train_if_train_exhausted = bool(
        _coalesce(
            args.auto_full_train_if_train_exhausted,
            getattr(module, "AUTO_FULL_TRAIN_IF_TRAIN_EXHAUSTED", None),
            True,
        )
    )
    args.final_candidate_method = _coalesce(
        args.final_candidate_method, getattr(module, "FINAL_CANDIDATE_METHOD", None), "viterbi"
    )
    args.exclude_normal = bool(args.exclude_normal or getattr(module, "EXCLUDE_NORMAL", False))
    args.output_root = (
        Path(args.output_root).expanduser().resolve()
        if args.output_root is not None
        else (Path(os.environ["MARKOV_OUTPUT_ROOT"]) / run_name).resolve()
    )
    args.summary_dir = (
        Path(args.summary_dir).expanduser().resolve()
        if args.summary_dir is not None
        else (Path(os.environ["MARKOV_RESULTS_DIR"]) / run_name).resolve()
    )
    return args


def _print_resolved_config(args: argparse.Namespace) -> None:
    print(f"config_id: {args.config_id}")
    print(f"config_path: {args.config_path}")
    print(f"benchmarks: {', '.join(args.benchmarks)}")
    print(f"model: {args.model}")
    print(f"output_root: {args.output_root}")
    print(f"summary_dir: {args.summary_dir}")
    print(f"batch_sizes: {args.batch_sizes or {'default': args.default_batch_size}}")
    if args.batch_size is not None:
        print(f"global_batch_size_override: {args.batch_size}")
    print(f"route_sampling_temperature: {args.route_sampling_temperature}")
    print(f"full_train_each_iteration: {args.full_train_each_iteration}")
    print(f"auto_full_train_if_train_exhausted: {args.auto_full_train_if_train_exhausted}")
    print(f"config: {_config_line(args.program_config)}")


def main() -> None:
    parser = _build_parser()
    args = _resolve_args(parser.parse_args())

    _print_resolved_config(args)
    if args.dry_run:
        return

    _ensure_workspace_dirs()
    print()

    results = []
    for benchmark in args.benchmarks:
        run_dir = args.output_root / benchmark
        row = _run_one_benchmark(benchmark, args=args, run_dir=run_dir)
        results.append(row)
        _write_summary(args.summary_dir, results, args)

    failures = [row for row in results if row.get("status") != "success"]
    if failures:
        raise SystemExit(f"{len(failures)} benchmark(s) failed; see summary for details.")


if __name__ == "__main__":
    main()
