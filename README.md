<div align="center">

# MACRO: Markov Chain Routing of Transformer Layers

**Learn a task-specific execution route through a frozen LLM: no weight updates,
no per-sample search, no labels at inference.**

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Paweł Batorski<sup>1</sup> · Abtin Pourhadi<sup>1</sup> · Akylgali Aitaza<sup>1</sup> · Przemysław Spurek<sup>2,3</sup> · Paul Swoboda<sup>1</sup>

<sup>1</sup>Heinrich Heine University Düsseldorf · <sup>2</sup>Jagiellonian University · <sup>3</sup>IDEAS Research Institute

<img src="assets/teaser.png" width="100%">

</div>

**MACRO is more accurate and far cheaper to search.** *Left:* mean accuracy against
route-search time. MACRO improves on the strongest dynamic-routing method while
reducing search time 9.4×, from 14.8 to 1.6 hours. *Right:* the standard schedule runs
every block once, front to back; a MACRO route may skip a block, revisit an earlier one,
add a stored hidden state back into the residual stream, and rejoin the standard suffix,
all with the weights frozen.

Across thirteen reasoning and knowledge benchmarks and six open-weight LLMs, MACRO gains
**+5.0%** average accuracy over the unrouted baseline and **+7.2%** over Dr. LLM. The
gains are largest exactly where the baseline is weakest.

## How it works

<img src="assets/method.png" width="100%">

Layer routing is modelled as a **context-dependent Markov policy** over routing programs.
A route state is `(layer, budget phase, incoming displacement, operator context)`, and
from each state the policy can move to a nearby layer, add an earlier hidden state back
into the residual stream, or `REJOIN` the standard suffix, under feasibility masks that
keep layers valid and the route within its length budget.

Search is an estimation-of-distribution loop (a structured Cross-Entropy Method): each
iteration samples 30 candidate programs, scores them on a chunk of the training split,
forms an accuracy-weighted elite set, and updates the transition table by weighted
maximum likelihood. A replay buffer keeps the update stable across chunks. Exploration
stops after ten iterations, or earlier once the sampled programs collapse to one route.

Decoding is then **exact top-k Viterbi** over the augmented state, not a beam or a
sample. The five decoded candidates are scored on a held-out validation split and the
single validation-best route is deployed for the whole task. One route per task means
inference costs nothing beyond the route itself.

A single learned route, on GSM8K with Qwen3-1.7B:

<img src="assets/route_example.png" width="72%">

Running `L0` to `L7`, rewinding to `L3`, then continuing to `L27`, so that `L3` to `L7`
execute twice, raises test accuracy from 43.4% to 69.5% without changing a single weight.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

One 44GB GPU is enough for the 1.7B to 8B models; the 14B and Mixtral configs load in 4-bit
NF4 and need `bitsandbytes`. Gated checkpoints need the usual Hugging Face credentials.

## Run

Each model is one command. The configs under [`configs/`](configs) hold the exact search
protocol reported in the paper: nothing to tune, no search to re-run.

```bash
# Qwen3-1.7B
python -u scripts/run_macro.py --config configs/qwen3_1_7b.py

# Qwen3-4B
python -u scripts/run_macro.py --config configs/qwen3_4b.py

# Qwen3-8B
python -u scripts/run_macro.py --config configs/qwen3_8b.py

# Qwen3-14B, 4-bit NF4
python -u scripts/run_macro.py --config configs/qwen3_14b_4bit.py

# Mixtral-8x7B-Instruct-v0.1, 4-bit NF4
python -u scripts/run_macro.py --config configs/mixtral_8x7b_4bit.py

# DeepSeek-R1-Distill-Llama-8B
python -u scripts/run_macro.py --config configs/deepseek_r1_llama_8b.py
```

Every config runs all thirteen benchmarks, learning a separate route per benchmark.
Narrow it down with `--benchmarks`, and reproduce the reported means and standard
deviations by repeating each run over the three seeds:

```bash
for SEED in 1 2 42; do
  python -u scripts/run_macro.py --config configs/qwen3_1_7b.py \
    --benchmarks gsm8k --seed $SEED
done
```

`--dry_run` prints the resolved configuration and exits, `--batch_size` overrides the
per-benchmark batch sizes (the runner also halves them automatically on out-of-memory),
and `--force` reruns a benchmark whose results already exist.

A single benchmark on one model can also be run directly, without the multi-benchmark
driver:

```bash
python -u src/cli/program_run.py --dataset gsm8k --top_k_test_routes 5
```

## Data

Benchmarks are pulled from the Hub by `datasets` on first use and cached under `.cache/`
in the repository. Each run requests 1,000 training examples, a held-out validation split
for route selection, and the benchmark's test split, which is scored only for the route
that validation selected. Smaller benchmark pools are split proportionally by the loader.

Generation is deterministic: greedy decoding at temperature 0, `top_p` 1.0, `top_k` 0, at
most 400 thinking tokens and 128 answer tokens.

## What a run produces

Per benchmark, under `data/<config_id>_all_benchmarks/` (heavy artifacts) and
`results_macro_multibench/` (summaries):

* the learned Markov chain, so a route can be re-decoded without re-searching;
* the final Viterbi candidates with their train, validation and test accuracy;
* the selected route in both step form and executed-layer form;
* the unrouted baseline score of the same model on the same split, as a comparator.
  It is never inserted as a fallback unless it is itself one of the decoded candidates.

## Repository layout

```
macro/
├── scripts/run_macro.py    one entry point: a config in, a route per benchmark out
├── configs/                the reported protocol (_macro.py) and one file per model
├── src/
│   ├── core/
│   │   ├── program_chain.py        the routing policy: states, masks, Viterbi
│   │   ├── program_types.py        routing programs and their execution semantics
│   │   ├── program_routed_model.py runs a frozen LLM along a given route
│   │   └── markov_chain.py         the underlying transition table
│   ├── training/program_eda.py     the search loop and final route selection
│   ├── benchmarks/                 benchmark loading and answer scoring
│   └── cli/program_run.py          single-benchmark entry point
└── tests/                  CPU-only checks of the policy, the decoder and the configs
```
