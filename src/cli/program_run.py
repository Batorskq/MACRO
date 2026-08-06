"""Single program-EDA run on one dataset with fixed hyperparameters.

The program objective generalizes layer routing: each step may combine the
current hidden state with an earlier one (sliding window, +/- with a searchable
coefficient) and may be a bare merge that updates the residual without applying
a layer. This is the program analogue of ``run.py``.
"""

# --- resolve flat cross-folder imports (see src/_bootstrap.py) ---
import sys as _sys
from pathlib import Path as _Path
for _p in _Path(__file__).resolve().parents:
    if (_p / "src" / "_bootstrap.py").exists():
        _sys.path.insert(0, str(_p / "src"))
        break
import _bootstrap  # noqa: E402,F401
# --- end import shim ---


import argparse
import os
from datetime import datetime

from program_eda import run_program_eda
from task_registry import get_task_keys


def _parse_coeffs(value: str):
    coeffs = [float(x) for x in value.split(",") if x.strip()]
    if not coeffs:
        raise argparse.ArgumentTypeError("coeffs must contain at least one float.")
    return coeffs


def main():
    p = argparse.ArgumentParser(
        description="Program-EDA (layers + local +/- merges) on supported QA datasets"
    )
    p.add_argument("--dataset", default="gsm8k", choices=sorted(get_task_keys()))
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--num_train_samples", type=int, default=32)
    p.add_argument("--num_val_samples", type=int, default=32)
    p.add_argument("--num_test_samples", type=int, default=None)
    p.add_argument("--num_sequences", type=int, default=15)
    p.add_argument("--num_iterations", type=int, default=15)
    p.add_argument("--max_sequence_len", type=int, default=80)
    p.add_argument(
        "--state_context",
        default="phase",
        choices=["current", "absolute_step", "remaining_budget", "phase"],
    )
    p.add_argument("--include_prev_layer", action="store_true")
    p.add_argument("--include_delta", action="store_true")
    p.add_argument("--include_op_context", action="store_true",
                   help="Condition the chain on how the current state was produced "
                        "(clean layer vs +/- op).")
    p.add_argument("--exclude-normal", dest="exclude_normal", action="store_true")
    p.add_argument("--max_thinking_tokens", type=int, default=400)
    p.add_argument("--max_answer_tokens", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--alpha", type=float, default=0.01, help="Laplace smoothing")
    p.add_argument("--local_radius", type=int, default=2)
    p.add_argument("--beta", type=float, default=1.0, help="Score sharpening exponent")
    p.add_argument("--elite_count", type=int, default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=0)
    p.add_argument(
        "--top_k_test_routes",
        type=int,
        default=5,
        help="Evaluate the top-k Viterbi final candidates on validation and select the validation-best route.",
    )
    p.add_argument("--final_candidate_method", default="viterbi", choices=["viterbi", "sample"])

    # Program-specific hyperparameters.
    p.add_argument("--window_k", type=int, default=4,
                   help="Max operand offset; the model keeps the last window_k+1 hidden states.")
    p.add_argument("--coeffs", type=_parse_coeffs, default=[0.25, 0.5, 1.0],
                   help="Comma-separated coefficient set for h +/- gamma*h_back, e.g. '0.25,0.5,1.0'.")
    p.add_argument("--disable_add", action="store_true", help="Disable ADD operations.")
    p.add_argument("--disable_sub", action="store_true", help="Disable SUB operations.")
    p.add_argument("--disable_merge", action="store_true", help="Disable bare (no-layer) merges.")
    p.add_argument("--op_explore", type=float, default=0.1,
                   help="Initial prior mass placed on op (ADD/SUB/merge) actions.")
    p.add_argument("--route_sampling_temperature", type=float, default=1.0,
                   help="Softmax temperature for route sampling. <1 sharpens toward the "
                        "policy mode (explore near the current best route); >1 flattens. "
                        "In continuous REINFORCE mode this controls exploration noise.")

    p.add_argument(
        "--output_dir",
        default=os.path.join(os.environ.get("MARKOV_OUTPUT_ROOT", "."), "results_program"),
        help="Defaults to $MARKOV_OUTPUT_ROOT/results_program (workspace) when the "
             "env is sourced, else ./results_program.",
    )
    p.add_argument("--seed", type=int, default=42)

    # Continuous per-sample routing (option #2). Setting --hidden_state_feature_dim
    # switches to the continuous chain trained with per-sample REINFORCE and decoded
    # with a per-sample Viterbi route. Mutually exclusive with discrete buckets.
    # (In this mode --num_sequences/--beta/--elite_count are ignored.)
    p.add_argument("--hidden_state_feature_dim", type=int, default=None,
                   help="PCA feature dim used as the continuous per-sample feature h. "
                        "When set, trains per-sample REINFORCE instead of CEM.")
    p.add_argument("--hidden_state_layer", type=int, default=-1)
    p.add_argument("--hidden_state_pooling", default="last_token", choices=["last_token", "mean"])
    p.add_argument("--hidden_state_batch_size", type=int, default=None)
    p.add_argument("--reinforce_lr", type=float, default=0.5,
                   help="REINFORCE policy-gradient step size (continuous mode).")
    p.add_argument("--reinforce_minibatch", type=int, default=64,
                   help="Examples per gradient step in continuous mode (1 = per-trajectory).")
    p.add_argument("--reinforce_l2", type=float, default=0.0,
                   help="Optional L2 pull of the continuous tilt toward the prior.")

    # Weights & Biases logging (continuous per-sample path only).
    p.add_argument("--wandb", dest="use_wandb", action="store_true",
                   help="Log metrics to Weights & Biases (continuous mode only).")
    p.add_argument("--wandb_project", default=os.environ.get("WANDB_PROJECT", "macro"))
    p.add_argument("--wandb_entity", default=os.environ.get("WANDB_ENTITY"))
    p.add_argument("--wandb_run_name", default=None)
    p.add_argument("--wandb_group", default=None)
    p.add_argument("--wandb_tags", default=None,
                   help="Comma-separated W&B run tags.")
    p.add_argument("--wandb_mode", default=os.environ.get("WANDB_MODE"),
                   choices=["online", "offline", "disabled"],
                   help="W&B mode; use 'offline' on compute nodes without network.")

    args = p.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, timestamp)
    print(f"Saving results to: {output_dir}")

    run_program_eda(
        dataset=args.dataset,
        model_name=args.model,
        num_train_samples=args.num_train_samples,
        num_val_samples=args.num_val_samples,
        num_test_samples=args.num_test_samples,
        num_sequences=args.num_sequences,
        num_iterations=args.num_iterations,
        max_sequence_len=args.max_sequence_len,
        state_context=args.state_context,
        include_prev_layer=args.include_prev_layer,
        include_delta=args.include_delta,
        include_op_context=args.include_op_context,
        exclude_normal=args.exclude_normal,
        max_thinking_tokens=args.max_thinking_tokens,
        max_answer_tokens=args.max_answer_tokens,
        batch_size=args.batch_size,
        alpha=args.alpha,
        local_radius=args.local_radius,
        beta=args.beta,
        elite_count=args.elite_count,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        top_k_test_routes=args.top_k_test_routes,
        final_candidate_method=args.final_candidate_method,
        window_k=args.window_k,
        coeffs=tuple(args.coeffs),
        enable_add=not args.disable_add,
        enable_sub=not args.disable_sub,
        enable_merge=not args.disable_merge,
        op_explore=args.op_explore,
        route_sampling_temperature=args.route_sampling_temperature,
        hidden_state_feature_dim=args.hidden_state_feature_dim,
        hidden_state_layer=args.hidden_state_layer,
        hidden_state_pooling=args.hidden_state_pooling,
        hidden_state_batch_size=args.hidden_state_batch_size,
        reinforce_lr=args.reinforce_lr,
        reinforce_minibatch=args.reinforce_minibatch,
        reinforce_l2=args.reinforce_l2,
        output_dir=output_dir,
        seed=args.seed,
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_run_name=args.wandb_run_name or f"{args.dataset}_{timestamp}",
        wandb_tags=args.wandb_tags,
        wandb_mode=args.wandb_mode,
        wandb_config={"entry": "program_run", "output_dir": output_dir},
    )


if __name__ == "__main__":
    main()
