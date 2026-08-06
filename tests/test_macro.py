"""CPU-only checks of the routing policy, the decoder and the shipped configs.

No GPU, no model download, no benchmark data:

    python tests/test_macro.py        # or: pytest tests/
"""
import glob
import importlib.util
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import _bootstrap  # noqa: E402,F401

from program_chain import ProgramMarkovChain          # noqa: E402
from program_eda import _generate_final_candidates_viterbi  # noqa: E402
from program_types import (LAYER, REJOIN, is_standard_program,  # noqa: E402
                           standard_program)
from task_registry import get_task_keys                # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _chain(num_layers=5, max_len=7, **kw):
    """A small policy in the shipped state/action space, tiny enough to enumerate."""
    params = dict(num_layers=num_layers, max_len=max_len, local_radius=2,
                  state_context="phase", include_delta=True, include_op_context=True,
                  include_prev_layer=False, window_k=2, coeffs=(1.0,),
                  enable_add=True, enable_sub=False, enable_merge=False)
    params.update(kw)
    return ProgramMarkovChain(**params)


def _enumerate_programs(mc, max_len):
    """Every complete program of the chain, with its exact log-probability.

    Mirrors the roll-out rules of ProgramMarkovChain._roll_out: start pinned at
    layer 0, stop on REJOIN, and stop with a terminal REJOIN at the last layer.
    """
    from program_types import Step, step_op_context

    results = []
    start = Step(LAYER, "ID", 0, 0, 0)

    def walk(program, current_layer, current_len, previous, op_ctx, logp):
        row = mc._masked_action_probs(current_layer, current_len - 1, current_len,
                                      max_len, previous, op_ctx, 0)
        for action_idx, prob in enumerate(row):
            if prob <= 0.0:
                continue
            kind = mc.actions[action_idx][0]
            step = mc._action_to_step(action_idx, current_layer)
            nxt = program + [step]
            nlogp = logp + float(np.log(prob))
            if kind == REJOIN:
                results.append((nlogp, nxt))
                continue
            layer = step.layer if kind == LAYER else current_layer
            if layer == mc.num_layers - 1:
                results.append((nlogp, nxt + [Step(REJOIN, "ID", 0, 0, -1)]))
                continue
            if current_len + 1 >= max_len:
                continue
            walk(nxt, layer, current_len + 1, current_layer, step_op_context(step), nlogp)

    walk([start], 0, 1, None, step_op_context(start), 0.0)
    return results


def test_top_k_viterbi_is_exact():
    """The decoder returns the true k highest-probability programs, not a beam."""
    mc = _chain()
    max_len = 7
    brute = sorted(_enumerate_programs(mc, max_len), key=lambda t: -t[0])
    assert len(brute) > 50, len(brute)

    decoded = mc.top_k_viterbi_sequences(max_len=max_len, k=5)
    assert len(decoded) == 5

    for rank, (score, program) in enumerate(decoded):
        # the k best probabilities, and each reported score is that program's own
        assert np.isclose(score, brute[rank][0], atol=1e-9), (rank, score, brute[rank][0])
        assert np.isclose(score, mc.log_prob(program), atol=1e-9)

    # no program outside the decoded set beats the worst decoded one (ties aside,
    # which is the only freedom an exact top-k decoder has)
    chosen = {tuple(p) for _, p in decoded}
    cutoff = decoded[-1][0]
    for logp, program in brute:
        if tuple(program) not in chosen:
            assert logp <= cutoff + 1e-9, (logp, cutoff)


def test_decoded_routes_are_feasible():
    """Decoded programs respect the local radius, the length cap and the endpoints."""
    mc = _chain(num_layers=8, max_len=12, local_radius=3)
    for _, program in mc.top_k_viterbi_sequences(max_len=12, k=10):
        assert program[0].kind == LAYER and program[0].layer == 0
        assert program[-1].kind == REJOIN
        assert len(program) <= 12 + 1
        layers = [s.layer for s in program if s.kind == LAYER]
        for a, b in zip(layers, layers[1:]):
            assert abs(b - a) <= 3, (a, b)


def test_sampling_stays_in_the_action_space():
    mc = _chain()
    rng = np.random.default_rng(0)
    for _ in range(25):
        program = mc.sample_sequence(7, rng)
        assert program[0].kind == LAYER and program[0].layer == 0
        assert program[-1].kind == REJOIN
        assert mc.log_prob(program) > -np.inf


def test_standard_route_round_trip():
    std = standard_program(6)
    assert is_standard_program(std, 6)
    assert [s.layer for s in std if s.kind == LAYER] == list(range(6))


def test_baseline_anchored_candidates():
    """Anchored final set: the standard route first, then nonstandard neighbours."""
    mc = _chain(num_layers=6, max_len=9)
    top_k = 5
    neighbours = _generate_final_candidates_viterbi(mc, 9, 6, top_k - 1, exclude_normal=True)
    candidates = [standard_program(6)] + neighbours

    assert is_standard_program(candidates[0], 6)
    assert len(candidates) == top_k
    for program in candidates[1:]:
        assert not is_standard_program(program, 6)
    executions = [tuple(s.layer for s in p if s.kind == LAYER) for p in candidates]
    assert len(set(executions)) == len(executions), "candidates must be distinct routes"


def test_unanchored_candidates_may_include_the_standard_route():
    mc = _chain(num_layers=6, max_len=9)
    candidates = _generate_final_candidates_viterbi(mc, 9, 6, 5, exclude_normal=False)
    assert 1 <= len(candidates) <= 5
    executions = [tuple(s.layer for s in p if s.kind == LAYER) for p in candidates]
    assert len(set(executions)) == len(executions)


def _load_config(path):
    spec = importlib.util.spec_from_file_location(f"cfg_{os.path.basename(path)[:-3]}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_shipped_configs_carry_the_reported_protocol():
    paths = sorted(p for p in glob.glob(os.path.join(ROOT, "configs", "*.py"))
                   if not os.path.basename(p).startswith("_"))
    assert len(paths) == 6, paths
    registered = set(get_task_keys())

    for path in paths:
        cfg = _load_config(path)
        c = cfg.CONFIG
        # the protocol is identical across models
        assert c["num_iterations"] == 10 and c["num_sequences"] == 30
        assert c["beta"] == 1.8262 and c["alpha"] == 0.0397
        assert c["local_radius"] == 5 and c["elite_count"] == 5
        assert c["num_train_samples"] == 1000 and c["window_k"] == 6
        assert c["coeffs"] == [1.0] and c["op_explore"] == 0.0867
        assert c["state_context"] == "phase"
        assert c["include_delta"] and c["include_op_context"]
        assert not c["include_prev_layer"]
        assert c["enable_add"] and not c["enable_sub"] and not c["enable_merge"]
        # only these vary by model
        assert c["max_sequence_len"] in (40, 44, 52)
        assert c["num_val_samples"] in (100, 200)
        assert cfg.TOP_K_TEST_ROUTES == 5 and cfg.FINAL_CANDIDATE_METHOD == "viterbi"
        assert cfg.TEMPERATURE == 0.0 and cfg.TOP_P == 1.0 and cfg.TOP_K == 0
        assert len(cfg.BENCHMARKS) == 13
        assert not set(cfg.BENCHMARKS) - registered
        assert not set(cfg.BENCHMARKS) - set(cfg.BATCH_SIZES)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(tests)} checks passed")
