"""Markov chain over routing *programs* (layers + local +/- merges).

This subclasses :class:`MarkovChain` to reuse its context-indexing machinery
(``state_context`` phases, ``include_prev_layer``, ``include_delta``,
``_remaining_slack``) unchanged, and replaces only the action space.

Where the layer-only chain had ``num_layers + 1`` actions (the layers plus
REJOIN), the program chain has a richer, *current-layer-independent* alphabet
encoded with layer *deltas*:

    REJOIN                                                          (1)
    ID layer move:           delta in [-r, +r]                      (2r+1)
    combine-then-layer: op x back x coeff x delta
    bare merge:         op x back x coeff

The transition tensor is ``trans[context, current_layer, action]``. Feasibility
(budget, history availability, layer bounds) is applied as a per-state mask and
renormalized, exactly like the base chain.

Because we generate programs ourselves and store the explicit action at each
step, ``fit`` simply replays the recorded actions and counts them -- there is no
structure to reverse-engineer (unlike the base chain's REJOIN inference).
"""

from functools import lru_cache
from typing import Dict, List, Tuple

import numpy as np

from markov_chain import MarkovChain
from program_types import LAYER, MERGE, REJOIN, NUM_OPCTX, Step, Program, step_op_context


# An action descriptor in the global (current-layer-independent) alphabet.
# (kind, op, back, coeff_idx, delta)
ActionDef = Tuple[str, str, int, int, int]


class ProgramMarkovChain(MarkovChain):
    def __init__(
        self,
        num_layers: int,
        alpha: float = 0.01,
        explore: float = 0.2,
        op_explore: float = 0.1,
        state_context: str = "phase",
        max_len: int = 40,
        local_radius: int = 2,
        include_prev_layer: bool = False,
        include_delta: bool = False,
        window_k: int = 4,
        coeffs=(0.25, 0.5, 1.0),
        enable_add: bool = True,
        enable_sub: bool = True,
        enable_merge: bool = True,
        include_op_context: bool = False,
        hidden_context_size: int = 1,
        hidden_feature_dim: int = 0,
        hidden_l2: float = 1.0,
        hidden_lr: float = 0.5,
        hidden_max_iter: int = 200,
    ):
        # Continuous per-sample conditioning (option #2): instead of quantizing the
        # prompt hidden state into ``hidden_context_size`` discrete buckets, condition
        # each transition row on a continuous feature vector ``h`` (e.g. the PCA
        # projection) via a logistic tilt. The two are mutually exclusive: either
        # bucket the hidden state, or feed it continuously.
        if int(hidden_feature_dim) > 0 and int(hidden_context_size) > 1:
            raise ValueError(
                "hidden_feature_dim (continuous) and hidden_context_size > 1 "
                "(discrete buckets) are mutually exclusive."
            )
        # When enabled, the chain conditions on how the current state was produced
        # (clean layer vs +/- op) via an extra context factor handled by the base.
        self.include_op_context = bool(include_op_context)
        # Reuse base scalar setup + context machinery. The base also builds a
        # (wrongly shaped) layer-only ``trans``; we overwrite it below.
        super().__init__(
            num_layers,
            alpha,
            explore,
            state_context=state_context,
            max_len=max_len,
            local_radius=local_radius,
            include_prev_layer=include_prev_layer,
            include_delta=include_delta,
            op_context_size=NUM_OPCTX if include_op_context else 1,
            hidden_context_size=hidden_context_size,
        )
        if window_k < 1:
            raise ValueError("window_k must be >= 1.")
        if explore + op_explore >= 1.0:
            raise ValueError("explore + op_explore must be < 1 (forward mass must stay positive).")
        self.op_explore = op_explore
        self.window_k = int(window_k)
        self.coeffs = [float(c) for c in coeffs]
        self.enable_add = bool(enable_add)
        self.enable_sub = bool(enable_sub)
        self.enable_merge = bool(enable_merge)

        self._build_action_table()
        self.trans = self._build_program_transitions()

        # Continuous-hidden parameters. ``self.trans`` always holds the (fixed)
        # standard-forward prior; in continuous mode it is *not* refit by counting.
        # Instead we learn an additive logit tilt on top of ``log(prior)``:
        #
        #   logit(a | ctx, layer, h) = log(prior[ctx, layer, a])
        #                              + intercept[ctx, layer, a]
        #                              + slope[layer, a] . h
        #
        # ``intercept`` (per full context) absorbs the role of the discrete
        # per-context counts; ``slope`` carries the continuous dependence on h.
        # With ``slope == 0`` and ``intercept == 0`` this reduces to the prior.
        self.hidden_feature_dim = max(0, int(hidden_feature_dim))
        self.continuous_hidden = self.hidden_feature_dim > 0
        self.hidden_l2 = float(hidden_l2)
        self.hidden_lr = float(hidden_lr)
        self.hidden_max_iter = int(hidden_max_iter)
        if self.continuous_hidden:
            nc = self._num_contexts()
            self.hidden_intercept = np.zeros((nc, self.num_layers, self.num_actions))
            self.hidden_slope = np.zeros(
                (self.num_layers, self.num_actions, self.hidden_feature_dim)
            )
        else:
            self.hidden_intercept = None
            self.hidden_slope = None

    # ------------------------------------------------------------------ #
    # Continuous-hidden logits
    # ------------------------------------------------------------------ #
    def _coerce_hidden_vec(self, hidden_vec) -> np.ndarray:
        if hidden_vec is None:
            raise ValueError(
                "continuous hidden mode (hidden_feature_dim > 0) requires a "
                "hidden_vec; got None."
            )
        h = np.asarray(hidden_vec, dtype=float).reshape(-1)
        if h.shape[0] != self.hidden_feature_dim:
            raise ValueError(
                f"hidden_vec has length {h.shape[0]}, expected "
                f"{self.hidden_feature_dim}."
            )
        return h

    def _continuous_logits(
        self, context: int, current_layer: int, hidden_vec: np.ndarray
    ) -> np.ndarray:
        base = np.log(self.trans[context, current_layer] + 1e-12)
        tilt = self.hidden_intercept[context, current_layer] + (
            self.hidden_slope[current_layer] @ hidden_vec
        )
        return base + tilt

    # ------------------------------------------------------------------ #
    # Action alphabet
    # ------------------------------------------------------------------ #
    def _combine_ops(self) -> List[str]:
        ops = []
        if self.enable_add:
            ops.append("ADD")
        if self.enable_sub:
            ops.append("SUB")
        return ops

    def _build_action_table(self) -> None:
        r = self.local_radius
        deltas = list(range(-r, r + 1))
        combine_ops = self._combine_ops()
        n_coeffs = len(self.coeffs)

        actions: List[ActionDef] = []
        actions.append((REJOIN, "ID", 0, 0, 0))
        for delta in deltas:
            actions.append((LAYER, "ID", 0, 0, delta))
        for op in combine_ops:
            for back in range(1, self.window_k + 1):
                for ci in range(n_coeffs):
                    for delta in deltas:
                        actions.append((LAYER, op, back, ci, delta))
        if self.enable_merge:
            for op in combine_ops:
                for back in range(1, self.window_k + 1):
                    for ci in range(n_coeffs):
                        actions.append((MERGE, op, back, ci, 0))

        self.actions: List[ActionDef] = actions
        self.num_actions = len(actions)
        self.action_index: Dict[ActionDef, int] = {a: i for i, a in enumerate(actions)}
        self.rejoin_idx = self.action_index[(REJOIN, "ID", 0, 0, 0)]
        # With local_radius == 0 there is no delta=+1 move, so "forward" simply
        # means snapping onto the standard suffix via REJOIN.
        self.forward_idx = self.action_index.get((LAYER, "ID", 0, 0, 1), self.rejoin_idx)
        self._id_layer_indices = [
            self.action_index[(LAYER, "ID", 0, 0, d)] for d in deltas
        ]
        self._op_action_indices = [
            i for i, a in enumerate(actions) if a[1] in ("ADD", "SUB", "MUL")
        ]

    def _build_program_transitions(self) -> np.ndarray:
        nc = self._num_contexts()
        L = self.num_layers
        trans = np.zeros((nc, L, self.num_actions))

        base_explore_actions = list(self._id_layer_indices) + [self.rejoin_idx]
        op_actions = self._op_action_indices
        mass_fwd = max(0.0, 1.0 - self.explore - self.op_explore)

        for i in range(L):
            if i == L - 1:
                trans[:, i, self.rejoin_idx] = 1.0
                continue
            trans[:, i, self.forward_idx] += mass_fwd
            for idx in base_explore_actions:
                trans[:, i, idx] += self.explore / len(base_explore_actions)
            if op_actions:
                for idx in op_actions:
                    trans[:, i, idx] += self.op_explore / len(op_actions)
            row_sum = trans[:, i, :].sum(axis=-1, keepdims=True)
            row_sum[row_sum == 0.0] = 1.0
            trans[:, i, :] /= row_sum
        return trans

    # ------------------------------------------------------------------ #
    # Masking / feasibility
    # ------------------------------------------------------------------ #
    def _allowed_action_indices(self, current_layer: int, current_len: int, max_len: int) -> List[int]:
        L = self.num_layers
        if current_layer == L - 1:
            return [self.rejoin_idx]

        allowed: List[int] = []
        if current_len + (L - 1 - current_layer) <= max_len:
            allowed.append(self.rejoin_idx)

        max_back = min(self.window_k, current_len - 1)
        for idx, (kind, op, back, _ci, delta) in enumerate(self.actions):
            if kind == REJOIN:
                continue
            if kind == LAYER:
                dest = current_layer + delta
                if dest < 0 or dest > L - 1:
                    continue
                if current_len + 1 + (L - 1 - dest) > max_len:
                    continue
                if op != "ID" and back > max_back:
                    continue
                allowed.append(idx)
            else:  # MERGE: stays at current_layer
                if current_len + 1 + (L - 1 - current_layer) > max_len:
                    continue
                if back > max_back:
                    continue
                allowed.append(idx)

        if not allowed:
            allowed = [self.rejoin_idx]
        return allowed

    def _masked_action_probs(
        self,
        current_layer: int,
        step_idx: int,
        current_len: int,
        max_len: int,
        previous: int | None = None,
        op_ctx: int = 0,
        hidden_ctx: int = 0,
        hidden_vec=None,
    ) -> np.ndarray:
        context = self._context_index(
            current_layer,
            step_idx,
            current_len,
            previous,
            op_ctx,
            hidden_ctx,
        )
        if self.continuous_hidden:
            h = self._coerce_hidden_vec(hidden_vec)
            z = self._continuous_logits(context, current_layer, h)
            z = z - z.max()
            row = np.exp(z)
            row /= row.sum()
        else:
            row = self.trans[context, current_layer].copy()
        allowed = self._allowed_action_indices(current_layer, current_len, max_len)
        mask = np.zeros_like(row)
        mask[allowed] = 1.0
        row *= mask
        total = row.sum()
        if total <= 0.0:
            row[allowed] = 1.0 / len(allowed)
        else:
            row /= total
        return row

    # ------------------------------------------------------------------ #
    # Step <-> action helpers
    # ------------------------------------------------------------------ #
    def _action_to_step(self, action_idx: int, current_layer: int) -> Step:
        kind, op, back, ci, delta = self.actions[action_idx]
        if kind == REJOIN:
            return Step(REJOIN, "ID", 0, 0, -1)
        if kind == LAYER:
            return Step(LAYER, op, back if op != "ID" else 0, ci if op != "ID" else 0, current_layer + delta)
        return Step(MERGE, op, back, ci, -1)

    def _step_to_action_index(self, step: Step, current_layer: int) -> int:
        if step.kind == REJOIN:
            key: ActionDef = (REJOIN, "ID", 0, 0, 0)
        elif step.kind == LAYER:
            if step.op == "ID":
                key = (LAYER, "ID", 0, 0, step.layer - current_layer)
            else:
                key = (LAYER, step.op, step.back, step.coeff_idx, step.layer - current_layer)
        else:
            key = (MERGE, step.op, step.back, step.coeff_idx, 0)
        return self.action_index[key]

    # ------------------------------------------------------------------ #
    # Sampling
    # ------------------------------------------------------------------ #
    def _roll_out(self, max_len: int, choose, hidden_ctx: int = 0, hidden_vec=None) -> Program:
        L = self.num_layers
        program: Program = [Step(LAYER, "ID", 0, 0, 0)]  # forced start at layer 0
        current_layer = 0
        current_len = 1
        previous: int | None = None
        op_ctx = step_op_context(program[0])
        while True:
            row = self._masked_action_probs(
                current_layer,
                current_len - 1,
                current_len,
                max_len,
                previous,
                op_ctx,
                hidden_ctx,
                hidden_vec=hidden_vec,
            )
            action_idx = choose(row)
            kind = self.actions[action_idx][0]
            step = self._action_to_step(action_idx, current_layer)
            program.append(step)
            if kind == REJOIN:
                break
            previous = current_layer
            op_ctx = step_op_context(step)
            if kind == LAYER:
                current_layer = step.layer
            # MERGE leaves current_layer unchanged (delta 0 next time).
            current_len += 1
            if current_layer == L - 1:
                # Reached the final layer: the only legal continuation is the
                # (empty) terminal REJOIN, so append it directly.
                program.append(Step(REJOIN, "ID", 0, 0, -1))
                break
        return program

    @staticmethod
    def _with_sampling_temperature(row: np.ndarray, sampling_temperature: float) -> np.ndarray:
        if sampling_temperature <= 0.0:
            raise ValueError("sampling_temperature must be > 0.")
        if sampling_temperature == 1.0:
            return row
        adjusted = np.power(np.clip(row, 0.0, None), 1.0 / sampling_temperature)
        total = adjusted.sum()
        if total <= 0.0:
            return row
        return adjusted / total

    def sample_sequence(
        self,
        max_len: int = 40,
        rng=None,
        sampling_temperature: float = 1.0,
        hidden_ctx: int = 0,
        hidden_vec=None,
    ) -> Program:
        if rng is None:
            rng = np.random.default_rng()
        max_len = self._resolve_max_len(max_len)
        return self._roll_out(
            max_len,
            lambda row: int(
                rng.choice(
                    self.num_actions,
                    p=self._with_sampling_temperature(row, sampling_temperature),
                )
            ),
            hidden_ctx=hidden_ctx,
            hidden_vec=hidden_vec,
        )

    def best_sequence_greedy(self, max_len: int = 40, hidden_ctx: int = 0, hidden_vec=None) -> Program:
        max_len = self._resolve_max_len(max_len)
        return self._roll_out(
            max_len, lambda row: int(np.argmax(row)), hidden_ctx=hidden_ctx, hidden_vec=hidden_vec
        )

    # ------------------------------------------------------------------ #
    # Fitting
    # ------------------------------------------------------------------ #
    def fit(
        self,
        sequences: List[Program],
        weights: List[float],
        hidden_contexts: List[int] | None = None,
        hidden_vectors: List[np.ndarray] | None = None,
        continuous_warm_start: bool = False,
    ):
        """Weighted MLE with Laplace smoothing toward the standard-forward prior.

        In continuous-hidden mode (``hidden_feature_dim > 0``) this instead runs a
        weighted multinomial logistic regression of the action given the
        continuous feature ``hidden_vectors`` (see :meth:`_fit_continuous`). Pass
        ``continuous_warm_start=True`` to keep the current tilt as the gradient
        initialization instead of resetting to the prior -- useful for carrying
        signal across CEM iterations.
        """
        if self.continuous_hidden:
            if hidden_vectors is None:
                raise ValueError(
                    "continuous hidden mode requires hidden_vectors (one feature "
                    "vector per sequence)."
                )
            if len(hidden_vectors) != len(sequences):
                raise ValueError("hidden_vectors must have the same length as sequences.")
            self._fit_continuous(
                sequences, weights, hidden_vectors, reset=not continuous_warm_start
            )
            self.start_dist = np.zeros(self.num_layers)
            self.start_dist[0] = 1.0
            return
        if hidden_contexts is None:
            hidden_contexts = [0] * len(sequences)
        if len(hidden_contexts) != len(sequences):
            raise ValueError("hidden_contexts must have the same length as sequences.")
        L = self.num_layers
        counts = self.alpha * self.trans.copy()
        for program, w, hidden_ctx in zip(sequences, weights, hidden_contexts):
            if not program:
                continue
            current_layer = 0
            current_len = 1
            previous: int | None = None
            op_ctx = step_op_context(program[0])
            for step in program[1:]:  # program[0] is the forced start state
                context = self._context_index(
                    current_layer,
                    current_len - 1,
                    current_len,
                    previous,
                    op_ctx,
                    hidden_ctx,
                )
                action_idx = self._step_to_action_index(step, current_layer)
                counts[context, current_layer, action_idx] += w
                if step.kind == REJOIN:
                    break
                previous = current_layer
                op_ctx = step_op_context(step)
                if step.kind == LAYER:
                    current_layer = step.layer
                current_len += 1
        self.start_dist = np.zeros(L)
        self.start_dist[0] = 1.0
        self.trans = counts / counts.sum(axis=2, keepdims=True)

    def _fit_continuous(
        self,
        sequences: List[Program],
        weights: List[float],
        hidden_vectors: List[np.ndarray],
        reset: bool = True,
    ) -> None:
        """Weighted multinomial logistic regression of action ~ continuous h.

        Replays each program (exactly like :meth:`fit`) to collect, per transition,
        the (context, current_layer, action, weight, h) tuple. It then fits the
        logit tilt ``intercept[ctx, layer, a] + slope[layer, a] . h`` by gradient
        ascent on the weighted log-likelihood with an L2 penalty toward 0, so cells
        without supporting data stay at the standard-forward prior held in
        ``self.trans``. The softmax is over *all* actions (the per-state feasibility
        mask is applied later at decode time, exactly as in the discrete path).
        """
        d = self.hidden_feature_dim
        A = self.num_actions
        ctx_list: List[int] = []
        layer_list: List[int] = []
        act_list: List[int] = []
        w_list: List[float] = []
        h_list: List[np.ndarray] = []

        for program, w, hidden_vec in zip(sequences, weights, hidden_vectors):
            if not program:
                continue
            h = self._coerce_hidden_vec(hidden_vec)
            current_layer = 0
            current_len = 1
            previous: int | None = None
            op_ctx = step_op_context(program[0])
            for step in program[1:]:  # program[0] is the forced start state
                context = self._context_index(
                    current_layer, current_len - 1, current_len, previous, op_ctx, 0
                )
                try:
                    action_idx = self._step_to_action_index(step, current_layer)
                except KeyError:
                    break
                ctx_list.append(context)
                layer_list.append(current_layer)
                act_list.append(action_idx)
                w_list.append(float(w))
                h_list.append(h)
                if step.kind == REJOIN:
                    break
                previous = current_layer
                op_ctx = step_op_context(step)
                if step.kind == LAYER:
                    current_layer = step.layer
                current_len += 1

        # By default start from the prior (zero tilt); ``reset=False`` warm-starts
        # from the current tilt so CEM iterations accumulate signal.
        if reset:
            self.hidden_intercept[...] = 0.0
            self.hidden_slope[...] = 0.0
        if not ctx_list:
            return

        ctxs = np.asarray(ctx_list, dtype=np.int64)
        layers = np.asarray(layer_list, dtype=np.int64)
        acts = np.asarray(act_list, dtype=np.int64)
        ws = np.asarray(w_list, dtype=float)
        H = np.stack(h_list).astype(float)  # (N, d)
        N = ctxs.shape[0]

        base = np.log(self.trans[ctxs, layers] + 1e-12)  # (N, A) fixed prior offset
        onehot = np.zeros((N, A))
        onehot[np.arange(N), acts] = 1.0
        # Flat (context, layer) index for scattering intercept gradients.
        flat_cl = ctxs * self.num_layers + layers
        total_w = max(ws.sum(), 1e-12)

        for _ in range(self.hidden_max_iter):
            inter_sel = self.hidden_intercept[ctxs, layers]            # (N, A)
            slope_contrib = np.einsum(
                "nad,nd->na", self.hidden_slope[layers], H
            )                                                          # (N, A)
            z = base + inter_sel + slope_contrib
            z -= z.max(axis=1, keepdims=True)
            probs = np.exp(z)
            probs /= probs.sum(axis=1, keepdims=True)

            # Gradient of (weighted LL) wrt logits.
            g = ws[:, None] * (onehot - probs)                         # (N, A)

            grad_inter = np.zeros_like(self.hidden_intercept)
            np.add.at(grad_inter.reshape(-1, A), flat_cl, g)
            grad_inter = grad_inter / total_w - self.hidden_l2 * self.hidden_intercept

            grad_slope = np.zeros_like(self.hidden_slope)
            np.add.at(grad_slope, layers, g[:, :, None] * H[:, None, :])
            grad_slope = grad_slope / total_w - self.hidden_l2 * self.hidden_slope

            step_inter = self.hidden_lr * grad_inter
            step_slope = self.hidden_lr * grad_slope
            self.hidden_intercept += step_inter
            self.hidden_slope += step_slope

            if max(np.abs(step_inter).max(), np.abs(step_slope).max()) < 1e-6:
                break

    def reinforce_step(
        self,
        programs: List[Program],
        hidden_vectors: List[np.ndarray],
        advantages: List[float],
        lr: float,
        l2: float = 0.0,
    ) -> dict:
        """One REINFORCE (policy-gradient) update of the continuous tilt.

        Maximizes the advantage-weighted log-likelihood of the *sampled* routes
        under the **masked per-step policy** -- the softmax over the feasible action
        set ``A(s)`` the route was actually sampled from (local window + REJOIN, with
        the budget mask). Positive advantage pushes the route's chosen actions up,
        negative advantage pushes them down; out-of-window actions get exactly zero
        gradient, so the windowed Markov structure is preserved.

        On-policy: ``programs`` must be routes freshly sampled from the *current*
        policy at the matching ``hidden_vectors``; ``advantages`` = reward - baseline
        (signed). A single gradient-ascent step is taken (this is SGD, not a refit),
        optionally with an L2 pull toward the prior (``l2``).
        """
        if not self.continuous_hidden:
            raise ValueError("reinforce_step requires continuous-hidden mode (hidden_feature_dim > 0).")
        if not (len(programs) == len(hidden_vectors) == len(advantages)):
            raise ValueError("programs, hidden_vectors and advantages must align.")
        max_len = self.max_len
        grad_inter = np.zeros_like(self.hidden_intercept)
        grad_slope = np.zeros_like(self.hidden_slope)
        n_examples = 0
        n_transitions = 0

        for program, hidden_vec, adv in zip(programs, hidden_vectors, advantages):
            if not program or adv == 0.0:
                continue
            h = self._coerce_hidden_vec(hidden_vec)
            current_layer = 0
            current_len = 1
            previous: int | None = None
            op_ctx = step_op_context(program[0])
            touched = False
            for step in program[1:]:
                context = self._context_index(
                    current_layer, current_len - 1, current_len, previous, op_ctx, 0
                )
                try:
                    a_star = self._step_to_action_index(step, current_layer)
                except KeyError:
                    break
                allowed = self._allowed_action_indices(current_layer, current_len, max_len)
                advance = step.kind != REJOIN
                if a_star in allowed:
                    allowed_arr = np.asarray(allowed, dtype=np.int64)
                    # Masked policy: softmax over the feasible set only.
                    z = (
                        np.log(self.trans[context, current_layer, allowed_arr] + 1e-12)
                        + self.hidden_intercept[context, current_layer, allowed_arr]
                        + self.hidden_slope[current_layer, allowed_arr] @ h
                    )
                    z -= z.max()
                    p = np.exp(z)
                    p /= p.sum()
                    resid = -p
                    resid[allowed.index(a_star)] += 1.0  # d log pi / d z over A(s)
                    g = adv * resid
                    grad_inter[context, current_layer, allowed_arr] += g
                    grad_slope[current_layer, allowed_arr] += np.outer(g, h)
                    touched = True
                    n_transitions += 1
                if not advance:
                    break
                previous = current_layer
                op_ctx = step_op_context(step)
                if step.kind == LAYER:
                    current_layer = step.layer
                current_len += 1
            if touched:
                n_examples += 1

        if n_examples == 0:
            return {"n_examples": 0, "n_transitions": 0, "grad_norm": 0.0}

        scale = 1.0 / n_examples
        step_inter = lr * (grad_inter * scale - l2 * self.hidden_intercept)
        step_slope = lr * (grad_slope * scale - l2 * self.hidden_slope)
        self.hidden_intercept += step_inter
        self.hidden_slope += step_slope
        grad_norm = float(np.sqrt((step_inter ** 2).sum() + (step_slope ** 2).sum()))
        return {"n_examples": n_examples, "n_transitions": n_transitions, "grad_norm": grad_norm}

    # ------------------------------------------------------------------ #
    # Scoring / decoding
    # ------------------------------------------------------------------ #
    def log_prob(self, program: Program, hidden_ctx: int = 0, hidden_vec=None) -> float:
        if not program:
            return float("-inf")
        max_len = self.max_len
        lp = float(np.log(self.start_dist[0] + 1e-12))
        current_layer = 0
        current_len = 1
        previous: int | None = None
        op_ctx = step_op_context(program[0])
        for step in program[1:]:
            row = self._masked_action_probs(
                current_layer,
                current_len - 1,
                current_len,
                max_len,
                previous,
                op_ctx,
                hidden_ctx,
                hidden_vec=hidden_vec,
            )
            try:
                action_idx = self._step_to_action_index(step, current_layer)
            except KeyError:
                return float("-inf")
            lp += float(np.log(row[action_idx] + 1e-12))
            if step.kind == REJOIN:
                break
            previous = current_layer
            op_ctx = step_op_context(step)
            if step.kind == LAYER:
                current_layer = step.layer
            current_len += 1
        return lp

    def top_k_viterbi_sequences(
        self,
        max_len: int | None = None,
        k: int = 5,
        hidden_ctx: int = 0,
        hidden_vec=None,
    ) -> List[Tuple[float, Program]]:
        if k <= 0:
            raise ValueError("k must be > 0.")
        max_len = self._resolve_max_len(max_len)
        L = self.num_layers

        @lru_cache(maxsize=None)
        def _top_k_from_state(
            current_layer: int,
            current_len: int,
            previous_idx: int,
            op_ctx: int,
        ) -> Tuple[Tuple[float, Tuple[Step, ...]], ...]:
            previous = None if previous_idx < 0 else previous_idx
            row = self._masked_action_probs(
                current_layer,
                current_len - 1,
                current_len,
                max_len,
                previous,
                op_ctx,
                hidden_ctx,
                hidden_vec=hidden_vec,
            )
            candidates: List[Tuple[float, Tuple[Step, ...]]] = []
            for action_idx in self._allowed_action_indices(current_layer, current_len, max_len):
                prob = float(row[action_idx])
                if prob <= 0.0:
                    continue
                logp = float(np.log(prob + 1e-12))
                kind = self.actions[action_idx][0]
                step = self._action_to_step(action_idx, current_layer)
                if kind == REJOIN:
                    candidates.append((logp, (step,)))
                    continue
                if kind == LAYER:
                    next_layer = step.layer
                else:  # MERGE
                    next_layer = current_layer
                child_op_ctx = step_op_context(step)
                for child_logp, child_seq in _top_k_from_state(next_layer, current_len + 1, current_layer, child_op_ctx):
                    candidates.append((logp + child_logp, (step,) + child_seq))

            best_by_seq: Dict[Tuple[Step, ...], float] = {}
            for logp, seq in candidates:
                if seq not in best_by_seq or logp > best_by_seq[seq]:
                    best_by_seq[seq] = logp
            return tuple(
                sorted(
                    ((logp, seq) for seq, logp in best_by_seq.items()),
                    key=lambda item: (-item[0], len(item[1]), item[1]),
                )[:k]
            )

        start_step = Step(LAYER, "ID", 0, 0, 0)
        start_lp = float(np.log(self.start_dist[0] + 1e-12))
        results: List[Tuple[float, Program]] = []
        for logp, seq in _top_k_from_state(0, 1, -1, step_op_context(start_step)):
            results.append((start_lp + logp, [start_step] + list(seq)))
        return results

    def best_sequence_viterbi(
        self, max_len: int | None = None, hidden_ctx: int = 0, hidden_vec=None
    ) -> Program:
        return self.top_k_viterbi_sequences(
            max_len=max_len, k=1, hidden_ctx=hidden_ctx, hidden_vec=hidden_vec
        )[0][1]

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str):
        arrays = dict(
            start_dist=self.start_dist,
            trans=self.trans,
            num_layers=np.array(self.num_layers),
            alpha=np.array(self.alpha),
            explore=np.array(self.explore),
            op_explore=np.array(self.op_explore),
            state_context=np.array(self.state_context),
            max_len=np.array(self.max_len),
            local_radius=np.array(self.local_radius),
            include_prev_layer=np.array(self.include_prev_layer),
            include_delta=np.array(self.include_delta),
            window_k=np.array(self.window_k),
            coeffs=np.array(self.coeffs, dtype=float),
            enable_add=np.array(self.enable_add),
            enable_sub=np.array(self.enable_sub),
            enable_merge=np.array(self.enable_merge),
            include_op_context=np.array(self.include_op_context),
            hidden_context_size=np.array(self.hidden_context_size),
            hidden_feature_dim=np.array(self.hidden_feature_dim),
            hidden_l2=np.array(self.hidden_l2),
            hidden_lr=np.array(self.hidden_lr),
            hidden_max_iter=np.array(self.hidden_max_iter),
        )
        if self.continuous_hidden:
            arrays["hidden_intercept"] = self.hidden_intercept
            arrays["hidden_slope"] = self.hidden_slope
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str) -> "ProgramMarkovChain":
        if not path.endswith(".npz"):
            path = path + ".npz"
        data = np.load(path, allow_pickle=False)
        mc = cls(
            int(data["num_layers"]),
            float(data["alpha"]),
            float(data.get("explore", 0.2)),
            op_explore=float(data.get("op_explore", 0.1)),
            state_context=str(data["state_context"]),
            max_len=int(data["max_len"]),
            local_radius=int(data["local_radius"]),
            include_prev_layer=bool(data["include_prev_layer"]),
            include_delta=bool(data["include_delta"]),
            window_k=int(data["window_k"]),
            coeffs=[float(c) for c in data["coeffs"]],
            enable_add=bool(data["enable_add"]),
            enable_sub=bool(data["enable_sub"]),
            enable_merge=bool(data["enable_merge"]),
            include_op_context=bool(data.get("include_op_context", False)),
            hidden_context_size=int(data["hidden_context_size"]) if "hidden_context_size" in data else 1,
            hidden_feature_dim=int(data["hidden_feature_dim"]) if "hidden_feature_dim" in data else 0,
            hidden_l2=float(data["hidden_l2"]) if "hidden_l2" in data else 1.0,
            hidden_lr=float(data["hidden_lr"]) if "hidden_lr" in data else 0.5,
            hidden_max_iter=int(data["hidden_max_iter"]) if "hidden_max_iter" in data else 200,
        )
        if data["trans"].shape != mc.trans.shape:
            raise ValueError(
                f"Saved trans shape {data['trans'].shape} does not match "
                f"reconstructed action space {mc.trans.shape}."
            )
        mc.start_dist = data["start_dist"]
        mc.trans = data["trans"]
        if mc.continuous_hidden:
            if "hidden_intercept" in data and "hidden_slope" in data:
                if data["hidden_intercept"].shape != mc.hidden_intercept.shape:
                    raise ValueError(
                        f"Saved hidden_intercept shape {data['hidden_intercept'].shape} "
                        f"does not match reconstructed {mc.hidden_intercept.shape}."
                    )
                mc.hidden_intercept = data["hidden_intercept"]
                mc.hidden_slope = data["hidden_slope"]
        return mc
