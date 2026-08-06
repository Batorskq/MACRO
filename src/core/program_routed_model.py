"""RoutedModel variant that executes a *program* instead of a plain layer route.

It reuses everything from :class:`RoutedModel` (tokenization, two-phase
think->answer generation, token sampling, RoPE/left-pad handling, attention
mask construction) and overrides only ``_routed_forward``. The base higher-level
methods (``generate_batch`` -> ``_generate_chunk`` -> ``_generate_from_prompts``)
pass the second positional argument through untouched, so we can hand them a
``Program`` where they expect ``routing`` and they keep working unchanged.

The hidden-state window lives entirely inside a single forward pass, exactly as
the base model runs a whole route inside one ``_routed_forward`` call. Across
decode steps the only carried state is the KV cache (one slot per *applied*
layer; bare merges never touch it).
"""

from typing import List, Optional, Tuple

import torch
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

from routed_model import RoutedModel, _create_compatible_causal_mask, _get_past_len
from program_types import LAYER, MERGE, REJOIN, Program


class ProgramRoutedModel(RoutedModel):
    """Qwen3 that runs a typed-step program (layers + local +/- merges)."""

    def __init__(
        self,
        *args,
        coeffs: Optional[List[float]] = None,
        window_k: int = 4,
        slot_lora: Optional[dict] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.coeffs = list(coeffs) if coeffs is not None else [0.25, 0.5, 1.0]
        # We retain the current state plus ``window_k`` earlier states so that
        # operand offsets back=1..window_k are always resolvable.
        self.window_k = int(window_k)
        self.slot_ctx = None
        if slot_lora is not None:
            self._attach_slot_lora(**slot_lora)
        print(
            f"ProgramRoutedModel: window_k={self.window_k} coeffs={self.coeffs}"
            + (f" slot_lora_slots={self._slot_lora_num_slots}" if self.slot_ctx is not None else "")
        )

    def _attach_slot_lora(
        self,
        *,
        adapter_path,
        target_modules,
        r: int,
        alpha: float,
        num_slots: int,
        dropout: float = 0.0,
    ) -> None:
        """Wrap this model's linears with a trained multi-slot LoRA adapter.

        Multi-slot adapters are application-dependent, so unlike ordinary LoRA
        they cannot be merged into the base weights ahead of time; the adapter
        stays live and ``_routed_forward`` selects the slot per layer call.
        """
        from lora_slots import SlotContext, apply_slot_lora, load_slot_lora_state_dict

        ctx = SlotContext()
        apply_slot_lora(
            self.model,
            target_modules=target_modules,
            r=int(r),
            alpha=float(alpha),
            # Dropout is a training-time regularizer; eval always runs it off.
            dropout=0.0,
            num_slots=int(num_slots),
            ctx=ctx,
        )
        state = torch.load(adapter_path, map_location="cpu")
        load_slot_lora_state_dict(self.model, state)
        self.model.eval()
        self.slot_ctx = ctx
        self._slot_lora_num_slots = int(num_slots)

    def _combine(
        self,
        op: str,
        current: torch.Tensor,
        other: torch.Tensor,
        coeff: float,
    ) -> torch.Tensor:
        # When the model is sharded across GPUs, the cached hidden state was
        # produced by a layer on another device. Accelerate's hooks only move
        # tensors into module calls, and this combine happens between them, so
        # align it here. A no-op on the single-device path.
        if other.device != current.device:
            other = other.to(current.device)
        if op == "ADD":
            return current + coeff * other
        if op == "SUB":
            return current - coeff * other
        if op == "MUL":
            return current * (coeff * other)
        raise ValueError(f"Unsupported combine op '{op}'.")

    @torch.no_grad()
    def _routed_forward(
        self,
        input_ids: torch.Tensor,                          # (B, L)
        program: Program,                                 # typed-step program
        past_kv: Optional[DynamicCache] = None,
        attention_mask: Optional[torch.Tensor] = None,    # (B, L) for prefill
        decode_positions: Optional[torch.Tensor] = None,  # (B, 1) during decode
    ) -> Tuple[torch.Tensor, DynamicCache]:
        B, L = input_ids.shape
        past_len = _get_past_len(past_kv)

        hidden = self.embed_tokens(input_ids) * self.embedding_multiplier
        cache_position = torch.arange(past_len, past_len + L, device=hidden.device)

        if decode_positions is not None:
            position_ids = decode_positions
        elif attention_mask is not None and past_len == 0:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids = position_ids.masked_fill(attention_mask == 0, 1)
        else:
            position_ids = torch.arange(
                past_len, past_len + L, device=self.device
            ).unsqueeze(0).expand(B, -1)

        position_embeddings = None
        if self.rotary_emb is not None and not self._rotary_accepts_layer_type:
            position_embeddings = self._position_embeddings(hidden, position_ids)

        if past_kv is None:
            # Untyped, auto-growing cache: a program may apply more steps than the
            # model has layers and may map sliding-window layers onto arbitrary KV
            # slots. A config-typed cache pre-allocates exactly ``num_layers`` slots
            # with fixed sliding/full types, which (a) overflows once a route exceeds
            # ``num_layers`` applications and (b) caps sliding slots at the window
            # length, desyncing them from the mask. An untyped cache grows per
            # ``kv_step`` and stores full K/V; the per-layer sliding *mask* (built
            # below) still enforces the window for in-window positions.
            past_kv = DynamicCache()

        if not isinstance(attention_mask, dict):
            causal_mask_mapping = {
                "full_attention": _create_compatible_causal_mask(
                    create_causal_mask,
                    config=self.config,
                    hidden=hidden,
                    attention_mask=attention_mask,
                    cache_position=cache_position,
                    past_kv=past_kv,
                    position_ids=position_ids,
                ),
            }
            if self.has_sliding_layers:
                causal_mask_mapping["sliding_attention"] = _create_compatible_causal_mask(
                    create_sliding_window_causal_mask,
                    config=self.config,
                    hidden=hidden,
                    attention_mask=attention_mask,
                    cache_position=cache_position,
                    past_kv=past_kv,
                    position_ids=position_ids,
                )
        else:
            causal_mask_mapping = attention_mask

        # Slot-LoRA bookkeeping: slot s is the s-th application of that block
        # within this forward, so a block applied once always uses slot 0.
        slot_counts = [0] * self.num_layers if self.slot_ctx is not None else None

        def apply_layer(layer_idx: int, layer_input: torch.Tensor, kv_step: int) -> torch.Tensor:
            layer = self.layers[layer_idx]
            if slot_counts is not None:
                self.slot_ctx.index = slot_counts[layer_idx]
                slot_counts[layer_idx] += 1
            orig_idx = layer.self_attn.layer_idx
            layer.self_attn.layer_idx = kv_step
            layer_type = self._layer_attention_type(layer_idx)
            layer_position_embeddings = position_embeddings
            if self._rotary_accepts_layer_type:
                layer_position_embeddings = self._position_embeddings(
                    layer_input,
                    position_ids,
                    layer_type=layer_type,
                )
            kwargs = dict(
                attention_mask=causal_mask_mapping[layer_type],
                position_ids=position_ids,
                past_key_values=past_kv,
                use_cache=True,
                cache_position=cache_position,
            )
            if self._pass_pos_emb and layer_position_embeddings is not None:
                kwargs["position_embeddings"] = layer_position_embeddings
            out = layer(layer_input, **kwargs)
            layer.self_attn.layer_idx = orig_idx
            return out if isinstance(out, torch.Tensor) else out[0]

        # Rolling window of produced states; window[-1] is always "current".
        window: List[torch.Tensor] = []
        max_window = self.window_k + 1
        current = hidden          # layer-0 input (the embedding); never an operand
        current_layer = -1
        kv_step = 0               # KV-cache slot index; advances only on layer calls

        def operand(back: int) -> torch.Tensor:
            # window[-1] is current; back=1 -> the state just before current.
            idx = -1 - back
            if -idx > len(window):
                raise ValueError(
                    f"Program references back={back} but only {len(window)} "
                    f"states are available."
                )
            return window[idx]

        for step in program:
            if step.kind == REJOIN:
                for layer_idx in range(current_layer + 1, self.num_layers):
                    current = apply_layer(layer_idx, current, kv_step)
                    kv_step += 1
                    window.append(current)
                    if len(window) > max_window:
                        window.pop(0)
                    current_layer = layer_idx
                break

            if step.kind == MERGE:
                coeff = self.coeffs[step.coeff_idx]
                current = self._combine(step.op, current, operand(step.back), coeff)
                window.append(current)
                if len(window) > max_window:
                    window.pop(0)
                # current_layer unchanged.
                continue

            # LAYER step.
            if step.op == "ID":
                layer_input = current
            else:
                coeff = self.coeffs[step.coeff_idx]
                layer_input = self._combine(step.op, current, operand(step.back), coeff)
            current = apply_layer(step.layer, layer_input, kv_step)
            kv_step += 1
            window.append(current)
            if len(window) > max_window:
                window.pop(0)
            current_layer = step.layer

        # Only the last position's logits are consumed downstream.
        hidden = self.norm(current[:, -1:, :])
        logits = self.lm_head(hidden) / self.logits_scaling
        return logits, past_kv
