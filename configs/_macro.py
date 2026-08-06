"""The MACRO route-search protocol: every hyperparameter of the reported runs.

Model-specific configs (`qwen3_1_7b.py`, `mixtral_8x7b_4bit.py`, ...) import this
file and override only the model, the batch sizes, the route-length cap, and the
final-candidate construction. Nothing here is searched at run time: these are the
values the paper reports.

Run one with:
    python -u scripts/run_macro.py --config configs/qwen3_1_7b.py
"""

CONFIG_ID = "macro"

# The thirteen reasoning and knowledge benchmarks of the main table.
BENCHMARKS = [
    "gsm8k",
    "math500",
    "medqa",
    "openbookqa",
    "sciq",
    "mmlu_pro",
    "svamp",
    "asdiv",
    "mawps",
    "gsm_hard",
    "gsm_plus",
    "bbh_multistep_arithmetic",
    "bbh_object_counting",
]

# Per-benchmark batch sizes for a 1.7B model on a 44GB A40; the larger models
# override these. `--batch_size` overrides all of them, and the runner halves the
# batch size automatically on out-of-memory.
BATCH_SIZES = {
    "asdiv": 128,
    "bbh_multistep_arithmetic": 128,
    "bbh_object_counting": 128,
    "gsm8k": 128,
    "gsm_hard": 128,
    "gsm_plus": 128,
    "math500": 128,
    "mawps": 128,
    "medqa": 128,
    "mmlu_pro": 128,
    "openbookqa": 256,
    "sciq": 256,
    "svamp": 128,
}

MODEL = "Qwen/Qwen3-1.7B"

# Generation: deterministic greedy decoding.
MAX_THINKING_TOKENS = 400
MAX_ANSWER_TOKENS = 128
TEMPERATURE = 0.0
TOP_P = 1.0
TOP_K = 0

# Final selection: decode five candidates with top-k Viterbi, score them on the
# validation split, deploy the validation-best route on the test split.
TOP_K_TEST_ROUTES = 5
FINAL_CANDIDATE_METHOD = "viterbi"
EXCLUDE_NORMAL = False

SEED = 42                      # the paper averages over seeds 1, 2 and 42
NUM_TEST_SAMPLES = None        # no test subsampling
ROUTE_SAMPLING_TEMPERATURE = 1.0
FULL_TRAIN_EACH_ITERATION = False
AUTO_FULL_TRAIN_IF_TRAIN_EXHAUSTED = True

CONFIG = {
    # search budget
    "num_iterations": 10,          # EDA iterations
    "num_sequences": 30,           # candidate programs sampled per iteration
    "num_train_samples": 1000,     # split into per-iteration chunks, 10% replayed
    "num_val_samples": 100,        # held-out split used only to pick the final route

    # policy update
    "beta": 1.8262,                # softmax sharpness over accuracy-weighted elites
    "alpha": 0.0397,               # transition-table smoothing
    "elite_count": 5,              # top-5 candidates per iteration form the elite set

    # state space
    "state_context": "phase",      # three budget-phase bins
    "include_prev_layer": False,
    "include_delta": True,         # incoming layer displacement
    "include_op_context": True,    # operator context

    # action space
    "local_radius": 5,             # local move radius r
    "max_sequence_len": 40,        # route-length cap (model-specific, see below)
    "enable_add": True,            # add-and-apply actions
    "enable_sub": False,           # subtraction disabled in the reported runs
    "enable_merge": False,         # bare merge disabled in the reported runs
    "window_k": 6,                 # history window of previous hidden states
    "coeffs": [1.0],               # add coefficient gamma
    "op_explore": 0.0867,          # initial add-and-apply probability
}

# The initial local-move / REJOIN exploration probability eps_loc = 0.2 is the
# policy default in src/core/program_chain.py.
