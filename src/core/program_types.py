"""Typed-step representation of a routing *program*.

A program generalizes the plain ``List[int]`` route used by the layer-only
Markov chain. Instead of just "apply layer i next", each step can optionally
combine the current hidden state with an earlier hidden state (drawn from a
sliding window) via ``+`` / ``-`` before applying a layer, or perform a bare
merge that updates the residual stream without applying any layer.

Conventions (fixed during design, see plan):
  * The first step of every program is ``LAYER(ID, layer=0)`` -- the chain
    always starts at layer 0, exactly like the layer-only chain.
  * ``current_layer`` is the index of the most recently *applied* layer. Bare
    MERGE steps do not change it.
  * Operand offsets (``back``) index into the window of already-produced
    states: ``back=1`` is the state immediately before the current one. The
    pre-layer-0 embedding is never a valid operand.
  * ``REJOIN`` is terminal: it deterministically applies layers
    ``current_layer+1 .. num_layers-1`` (identity) to the running state.
"""

from typing import List, NamedTuple, Optional

# Operation alphabet. "MUL" is intentionally reserved but not enabled yet so
# that adding multiplication later is a one-line change in the chain.
OPS = ("ID", "ADD", "SUB", "MUL")
COMBINE_OPS = ("ADD", "SUB", "MUL")

LAYER = "LAYER"
MERGE = "MERGE"
REJOIN = "REJOIN"

# Op-context buckets describe *how the current hidden state was produced*, so the
# Markov chain can condition its next action on op-provenance (not just on the
# current layer / budget phase). Only the coarse clean-vs-perturbed split is used
# by default; ``step_op_context(step)`` returns the bucket for the step that
# produced the state we are now sitting on.
OPCTX_CLEAN = 0   # forced start state, or produced by a plain ID layer
OPCTX_OP = 1      # produced by a combine(ADD/SUB)-then-layer, or a bare merge
NUM_OPCTX = 2


def step_op_context(step: "Step") -> int:
    """Bucket the step that produced the current state for use as chain context."""
    clean = step.kind == LAYER and step.op == "ID"
    return OPCTX_CLEAN if clean else OPCTX_OP


class Step(NamedTuple):
    kind: str        # "LAYER" | "MERGE" | "REJOIN"
    op: str          # "ID" | "ADD" | "SUB" | "MUL"
    back: int        # operand offset into the window; 0 for ID/REJOIN
    coeff_idx: int   # index into the chain's coefficient set; 0 for ID/REJOIN
    layer: int       # absolute layer index for LAYER; -1 for MERGE/REJOIN


Program = List[Step]


def standard_program(num_layers: int) -> Program:
    """The canonical 0->1->...->L-1 forward route, as an all-identity program."""
    steps = [Step(LAYER, "ID", 0, 0, layer) for layer in range(num_layers)]
    steps.append(Step(REJOIN, "ID", 0, 0, -1))
    return steps


def executed_layers(program: Program, num_layers: int) -> List[int]:
    """The ordered list of layer indices actually applied (expands REJOIN)."""
    layers: List[int] = []
    current_layer = -1
    for step in program:
        if step.kind == LAYER:
            layers.append(step.layer)
            current_layer = step.layer
        elif step.kind == REJOIN:
            layers.extend(range(current_layer + 1, num_layers))
            break
        # MERGE applies no layer.
    return layers


def program_length(program: Program, num_layers: int) -> int:
    """Number of produced states = layer applications + bare merges.

    This is the quantity bounded by ``max_len`` in the chain.
    """
    length = 0
    current_layer = -1
    for step in program:
        if step.kind == LAYER:
            length += 1
            current_layer = step.layer
        elif step.kind == MERGE:
            length += 1
        elif step.kind == REJOIN:
            length += max(0, num_layers - 1 - current_layer)
            break
    return length


def num_layer_applications(program: Program, num_layers: int) -> int:
    """How many times a transformer layer is actually run (KV-cache depth)."""
    return len(executed_layers(program, num_layers))


def is_standard_program(program: Program, num_layers: int) -> bool:
    """True iff the program executes the plain forward route with no ops/merges."""
    if any(step.kind == MERGE for step in program):
        return False
    if any(step.kind == LAYER and step.op != "ID" for step in program):
        return False
    return executed_layers(program, num_layers) == list(range(num_layers))


def program_to_json(program: Program, coeffs: Optional[List[float]] = None) -> List[dict]:
    """Serialize a program. ``coeff`` (the resolved float) is included for
    readability when ``coeffs`` is provided; ``coeff_idx`` remains the stored id."""
    out = []
    for step in program:
        record = {
            "kind": step.kind,
            "op": step.op,
            "back": step.back,
            "coeff_idx": step.coeff_idx,
            "layer": step.layer,
        }
        if coeffs is not None and step.op not in ("ID",) and step.kind != REJOIN:
            if 0 <= step.coeff_idx < len(coeffs):
                record["coeff"] = float(coeffs[step.coeff_idx])
        out.append(record)
    return out


def program_from_json(records: List[dict]) -> Program:
    return [
        Step(
            kind=record["kind"],
            op=record.get("op", "ID"),
            back=int(record.get("back", 0)),
            coeff_idx=int(record.get("coeff_idx", 0)),
            layer=int(record.get("layer", -1)),
        )
        for record in records
    ]


def program_trace(program: Program, coeffs: Optional[List[float]] = None) -> str:
    """Compact human-readable rendering, e.g. ``L0 L1 L2 L1[SUB h-1 x1.0] REJOIN``."""
    parts: List[str] = []
    for step in program:
        if step.kind == REJOIN:
            parts.append("REJOIN")
            continue
        gamma = ""
        if coeffs is not None and 0 <= step.coeff_idx < len(coeffs):
            gamma = f" x{coeffs[step.coeff_idx]}"
        if step.kind == LAYER:
            if step.op == "ID":
                parts.append(f"L{step.layer}")
            else:
                parts.append(f"L{step.layer}[{step.op} h-{step.back}{gamma}]")
        elif step.kind == MERGE:
            parts.append(f"M[{step.op} h-{step.back}{gamma}]")
    return " ".join(parts)
