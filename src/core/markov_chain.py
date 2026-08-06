from functools import lru_cache
from typing import List, Tuple

import numpy as np


class MarkovChain:
    """Context-aware first-order Markov chain over transformer layer indices.

    The chain always starts from layer 0. At each step it predicts either a
    nearby next layer (local exploration) or a special REJOIN action. REJOIN
    deterministically appends the standard suffix up to the final layer. The
    state can optionally include the previous layer and/or the incoming delta
    in addition to the configured route context.
    """

    def __init__(
        self,
        num_layers: int,
        alpha: float = 0.01,
        explore: float = 0.2,
        state_context: str = "phase",
        max_len: int = 40,
        local_radius: int = 2,
        include_prev_layer: bool = False,
        include_delta: bool = False,
        op_context_size: int = 1,
        hidden_context_size: int = 1,
    ):
        if state_context not in {"current", "absolute_step", "remaining_budget", "phase"}:
            raise ValueError(
                "state_context must be one of: 'current', 'absolute_step', "
                "'remaining_budget', 'phase'"
            )
        if local_radius < 0:
            raise ValueError("local_radius must be >= 0")
        if max_len < num_layers:
            raise ValueError(
                "max_len must be at least num_layers so every route can rejoin "
                "and reach the final layer."
            )
        self.num_layers = num_layers
        self.alpha = alpha
        self.explore = explore
        self.state_context = state_context
        self.max_len = max_len
        self.local_radius = local_radius
        self.include_prev_layer = include_prev_layer
        self.include_delta = include_delta
        # Extra (subclass-supplied) context factor; 1 means "off" and keeps the
        # context index byte-identical to the layer-only chain.
        self.op_context_size = max(1, int(op_context_size))
        # Optional sample-level context factor, e.g. PCA/k-means hidden-state
        # buckets. Size 1 preserves the original benchmark-level routing.
        self.hidden_context_size = max(1, int(hidden_context_size))
        self.REJOIN = num_layers

        # start_dist[i] = P(first layer = i); fixed to layer 0.
        self.start_dist = np.zeros(num_layers)
        self.start_dist[0] = 1.0

        self.trans = self._build_standard_transitions()

    def _num_base_contexts(self) -> int:
        if self.state_context == "current":
            return 1
        if self.state_context == "phase":
            return 3
        if self.state_context == "absolute_step":
            return self.max_len
        return self.max_len + 1

    def _num_prev_contexts(self) -> int:
        return self.num_layers + 1 if self.include_prev_layer else 1

    def _num_delta_contexts(self) -> int:
        return 2 * self.local_radius + 2 if self.include_delta else 1

    def _num_op_contexts(self) -> int:
        return self.op_context_size

    def _num_hidden_contexts(self) -> int:
        return self.hidden_context_size

    def _num_contexts(self) -> int:
        return (
            self._num_base_contexts()
            * self._num_prev_contexts()
            * self._num_delta_contexts()
            * self._num_op_contexts()
            * self._num_hidden_contexts()
        )

    def _base_allowed_actions(self, current: int) -> List[int]:
        if current == self.num_layers - 1:
            return [self.REJOIN]
        lo = max(0, current - self.local_radius)
        hi = min(self.num_layers - 1, current + self.local_radius)
        actions = list(range(lo, hi + 1))
        actions.append(self.REJOIN)
        return actions

    def _build_standard_transition_rows(self) -> np.ndarray:
        # trans[i, j] = P(action = j | current = i), where j in 0..num_layers
        # and num_layers indexes REJOIN. Standard forward motion gets most mass,
        # and the rest is spread over local alternatives plus REJOIN.
        trans = np.zeros((self.num_layers, self.num_layers + 1))
        for i in range(self.num_layers):
            allowed = self._base_allowed_actions(i)
            if i == self.num_layers - 1:
                trans[i, self.REJOIN] = 1.0
                continue
            uniform = self.explore / len(allowed)
            trans[i, allowed] = uniform
            trans[i, i + 1] += 1.0 - self.explore
        return trans

    def _build_standard_transitions(self) -> np.ndarray:
        base = self._build_standard_transition_rows()
        if self._num_contexts() == 1:
            return base
        return np.repeat(base[None, :, :], self._num_contexts(), axis=0)

    def _remaining_slack(self, current: int, current_len: int) -> int:
        return self.max_len - current_len - ((self.num_layers - 1) - current)

    def _base_context_index(self, current: int, step_idx: int, current_len: int) -> int:
        if self.state_context == "current":
            return 0
        if self.state_context == "phase":
            total_slack = max(self.max_len - self.num_layers, 0)
            if total_slack == 0:
                return 2
            remaining = min(max(self._remaining_slack(current, current_len), 0), total_slack)
            frac_remaining = remaining / total_slack
            if frac_remaining > 2.0 / 3.0:
                return 0
            if frac_remaining > 1.0 / 3.0:
                return 1
            return 2
        if self.state_context == "absolute_step":
            return step_idx
        return self.max_len - current_len

    def _prev_context_index(self, previous: int | None) -> int:
        if not self.include_prev_layer:
            return 0
        if previous is None:
            return 0
        return previous + 1

    def _delta_context_index(self, current: int, previous: int | None) -> int:
        if not self.include_delta:
            return 0
        if previous is None:
            return 0
        delta = current - previous
        if delta < -self.local_radius or delta > self.local_radius:
            raise ValueError(
                f"Observed delta={delta} is outside the configured local_radius={self.local_radius}."
            )
        return delta + self.local_radius + 1

    def _context_index(
        self,
        current: int,
        step_idx: int,
        current_len: int,
        previous: int | None = None,
        op_ctx: int = 0,
        hidden_ctx: int = 0,
    ) -> int:
        base_idx = self._base_context_index(current, step_idx, current_len)
        prev_idx = self._prev_context_index(previous)
        delta_idx = self._delta_context_index(current, previous)
        op_idx = op_ctx if self.op_context_size > 1 else 0
        hidden_idx = hidden_ctx if self.hidden_context_size > 1 else 0
        if hidden_idx < 0 or hidden_idx >= self.hidden_context_size:
            raise ValueError(
                f"hidden_ctx={hidden_ctx} is outside [0, {self.hidden_context_size})."
            )
        idx = (base_idx * self._num_prev_contexts()) + prev_idx
        idx = idx * self._num_delta_contexts() + delta_idx
        idx = idx * self._num_op_contexts() + op_idx
        idx = idx * self._num_hidden_contexts() + hidden_idx
        return idx

    def _transition_row(
        self,
        current: int,
        step_idx: int,
        current_len: int,
        previous: int | None = None,
        hidden_ctx: int = 0,
    ) -> np.ndarray:
        if self.trans.ndim == 2:
            return self.trans[current]
        context = self._context_index(
            current,
            step_idx,
            current_len,
            previous,
            hidden_ctx=hidden_ctx,
        )
        return self.trans[context, current]

    def _rejoin_suffix(self, current: int) -> List[int]:
        return list(range(current + 1, self.num_layers))

    def _allowed_actions(self, current: int, current_len: int, max_len: int) -> List[int]:
        if current == self.num_layers - 1:
            return [self.REJOIN]

        actions: List[int] = []
        len_after_rejoin = current_len + (self.num_layers - 1 - current)
        if len_after_rejoin <= max_len:
            actions.append(self.REJOIN)

        lo = max(0, current - self.local_radius)
        hi = min(self.num_layers - 1, current + self.local_radius)
        for nxt in range(lo, hi + 1):
            len_after_step = current_len + 1
            min_final_len = len_after_step + (self.num_layers - 1 - nxt)
            if min_final_len <= max_len:
                actions.append(nxt)

        if not actions:
            # This should be unreachable because max_len >= num_layers, but keep
            # a deterministic fallback instead of crashing mid-run.
            actions.append(self.REJOIN)
        return actions

    def _masked_transition_probs(
        self,
        current: int,
        step_idx: int,
        current_len: int,
        max_len: int,
        previous: int | None = None,
        hidden_ctx: int = 0,
    ) -> np.ndarray:
        row = self._transition_row(
            current,
            step_idx,
            current_len,
            previous,
            hidden_ctx=hidden_ctx,
        ).copy()
        allowed = self._allowed_actions(current, current_len, max_len)
        mask = np.zeros_like(row)
        mask[allowed] = 1.0
        row *= mask
        total = row.sum()
        if total <= 0.0:
            row[allowed] = 1.0 / len(allowed)
        else:
            row /= total
        return row

    def _resolve_max_len(self, max_len: int | None) -> int:
        if max_len is None:
            return self.max_len
        if self.state_context != "current" and max_len != self.max_len:
            raise ValueError(
                f"MarkovChain with state_context='{self.state_context}' was initialized "
                f"for max_len={self.max_len}, but got max_len={max_len}."
            )
        return max_len

    def sample_sequence(self, max_len: int = 40, rng=None, hidden_ctx: int = 0) -> List[int]:
        if rng is None:
            rng = np.random.default_rng()
        max_len = self._resolve_max_len(max_len)
        current = 0
        seq = [current]
        while True:
            row = self._masked_transition_probs(
                current,
                step_idx=len(seq) - 1,
                current_len=len(seq),
                max_len=max_len,
                previous=seq[-2] if len(seq) > 1 else None,
                hidden_ctx=hidden_ctx,
            )
            action = int(rng.choice(self.num_layers + 1, p=row))
            if action == self.REJOIN:
                seq.extend(self._rejoin_suffix(current))
                break
            seq.append(action)
            current = action
        return seq

    def _prior_transition_counts(self):
        return self.alpha * self.trans.copy()

    def _infer_rejoin_index(self, seq: List[int]) -> int:
        if not seq:
            raise ValueError("Cannot infer REJOIN point for an empty sequence.")
        for idx in range(len(seq)):
            expected = list(range(seq[idx], self.num_layers))
            if seq[idx:] == expected:
                return idx
        if seq[-1] == self.num_layers - 1:
            return len(seq) - 1
        raise ValueError(
            "Sequence does not reach the final layer, so it cannot be represented "
            "by the current local+REJOIN search space."
        )

    def fit(
        self,
        sequences: List[List[int]],
        weights: List[float],
        hidden_contexts: List[int] | None = None,
    ):
        """Weighted MLE with Laplace smoothing."""
        if hidden_contexts is None:
            hidden_contexts = [0] * len(sequences)
        if len(hidden_contexts) != len(sequences):
            raise ValueError("hidden_contexts must have the same length as sequences.")
        trans_counts = self._prior_transition_counts()
        for seq, w, hidden_ctx in zip(sequences, weights, hidden_contexts):
            if not seq:
                continue
            rejoin_idx = self._infer_rejoin_index(seq)
            for t in range(rejoin_idx):
                previous = seq[t - 1] if t > 0 else None
                if trans_counts.ndim == 2:
                    trans_counts[seq[t], seq[t + 1]] += w
                else:
                    context = self._context_index(
                        current=seq[t],
                        step_idx=t,
                        current_len=t + 1,
                        previous=previous,
                        hidden_ctx=hidden_ctx,
                    )
                    trans_counts[context, seq[t], seq[t + 1]] += w
            previous = seq[rejoin_idx - 1] if rejoin_idx > 0 else None
            if trans_counts.ndim == 2:
                trans_counts[seq[rejoin_idx], self.REJOIN] += w
            else:
                context = self._context_index(
                    current=seq[rejoin_idx],
                    step_idx=rejoin_idx,
                    current_len=rejoin_idx + 1,
                    previous=previous,
                    hidden_ctx=hidden_ctx,
                )
                trans_counts[context, seq[rejoin_idx], self.REJOIN] += w
        self.start_dist = np.zeros(self.num_layers)
        self.start_dist[0] = 1.0
        if trans_counts.ndim == 2:
            self.trans = trans_counts / trans_counts.sum(axis=1, keepdims=True)
        else:
            self.trans = trans_counts / trans_counts.sum(axis=2, keepdims=True)

    def log_prob(self, seq: List[int], hidden_ctx: int = 0) -> float:
        if not seq:
            return float("-inf")
        if seq[0] != 0:
            return float("-inf")
        lp = np.log(self.start_dist[seq[0]] + 1e-12)
        try:
            rejoin_idx = self._infer_rejoin_index(seq)
        except ValueError:
            return float("-inf")
        for t in range(rejoin_idx):
            row = self._transition_row(
                seq[t],
                step_idx=t,
                current_len=t + 1,
                previous=seq[t - 1] if t > 0 else None,
                hidden_ctx=hidden_ctx,
            )
            lp += np.log(row[seq[t + 1]] + 1e-12)
        row = self._transition_row(
            seq[rejoin_idx],
            step_idx=rejoin_idx,
            current_len=rejoin_idx + 1,
            previous=seq[rejoin_idx - 1] if rejoin_idx > 0 else None,
            hidden_ctx=hidden_ctx,
        )
        lp += np.log(row[self.REJOIN] + 1e-12)
        return float(lp)

    def best_sequence_greedy(self, max_len: int = 40, hidden_ctx: int = 0) -> List[int]:
        max_len = self._resolve_max_len(max_len)
        current = 0
        seq = [current]
        while True:
            row = self._masked_transition_probs(
                current,
                step_idx=len(seq) - 1,
                current_len=len(seq),
                max_len=max_len,
                previous=seq[-2] if len(seq) > 1 else None,
                hidden_ctx=hidden_ctx,
            )
            action = int(np.argmax(row))
            if action == self.REJOIN:
                seq.extend(self._rejoin_suffix(current))
                break
            seq.append(action)
            current = action
        return seq

    def top_k_viterbi_sequences(
        self,
        max_len: int | None = None,
        k: int = 5,
        hidden_ctx: int = 0,
    ) -> List[Tuple[float, List[int]]]:
        """Returns the top-k highest-probability valid routes under the masked sampler.

        The returned scores are log-probabilities under the actual route sampler,
        i.e. after invalid actions are masked out and the remaining mass is
        renormalized at each state.
        """
        if k <= 0:
            raise ValueError("k must be > 0.")
        max_len = self._resolve_max_len(max_len)

        @lru_cache(maxsize=None)
        def _top_k_from_state(
            current: int,
            current_len: int,
            previous_idx: int,
        ) -> Tuple[Tuple[float, Tuple[int, ...]], ...]:
            previous = None if previous_idx < 0 else previous_idx
            row = self._masked_transition_probs(
                current=current,
                step_idx=current_len - 1,
                current_len=current_len,
                max_len=max_len,
                previous=previous,
                hidden_ctx=hidden_ctx,
            )
            candidates: List[Tuple[float, Tuple[int, ...]]] = []
            for action in self._allowed_actions(current, current_len, max_len):
                prob = float(row[action])
                if prob <= 0.0:
                    continue
                logp = float(np.log(prob + 1e-12))
                if action == self.REJOIN:
                    candidates.append(
                        (logp, tuple([current] + self._rejoin_suffix(current)))
                    )
                    continue
                for child_logp, child_seq in _top_k_from_state(
                    action,
                    current_len + 1,
                    current,
                ):
                    candidates.append((logp + child_logp, (current,) + child_seq))

            best_by_seq = {}
            for logp, seq in candidates:
                if seq not in best_by_seq or logp > best_by_seq[seq]:
                    best_by_seq[seq] = logp

            return tuple(
                sorted(
                    ((logp, seq) for seq, logp in best_by_seq.items()),
                    key=lambda item: (-item[0], len(item[1]), item[1]),
                )[:k]
            )

        start_lp = float(np.log(self.start_dist[0] + 1e-12))
        results = []
        for logp, seq in _top_k_from_state(0, 1, -1):
            results.append((start_lp + logp, list(seq)))
        return results

    def best_sequence_viterbi(self, max_len: int | None = None, hidden_ctx: int = 0) -> List[int]:
        top = self.top_k_viterbi_sequences(max_len=max_len, k=1, hidden_ctx=hidden_ctx)
        return top[0][1]

    def save(self, path: str):
        np.savez(
            path,
            start_dist=self.start_dist,
            trans=self.trans,
            num_layers=np.array(self.num_layers),
            alpha=np.array(self.alpha),
            explore=np.array(self.explore),
            state_context=np.array(self.state_context),
            max_len=np.array(self.max_len),
            local_radius=np.array(self.local_radius),
            include_prev_layer=np.array(self.include_prev_layer),
            include_delta=np.array(self.include_delta),
            hidden_context_size=np.array(self.hidden_context_size),
        )

    @classmethod
    def load(cls, path: str) -> "MarkovChain":
        if not path.endswith(".npz"):
            path = path + ".npz"
        data = np.load(path)
        state_context = str(data["state_context"]) if "state_context" in data else "current"
        max_len = int(data["max_len"]) if "max_len" in data else 40
        mc = cls(
            int(data["num_layers"]),
            float(data["alpha"]),
            float(data.get("explore", 0.2)),
            state_context=state_context,
            max_len=max_len,
            local_radius=int(data["local_radius"]) if "local_radius" in data else 2,
            include_prev_layer=bool(data["include_prev_layer"]) if "include_prev_layer" in data else False,
            include_delta=bool(data["include_delta"]) if "include_delta" in data else False,
            hidden_context_size=int(data["hidden_context_size"]) if "hidden_context_size" in data else 1,
        )
        mc.start_dist = data["start_dist"]
        mc.trans = data["trans"]
        return mc
