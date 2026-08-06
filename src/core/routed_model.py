import torch
import inspect
from typing import Any, List, Optional, Tuple
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask


def _get_past_len(cache: Optional[DynamicCache]) -> int:
    if cache is None:
        return 0
    try:
        if hasattr(cache, "key_cache") and len(cache.key_cache) > 0:
            return cache.key_cache[0].shape[2]
    except Exception:
        pass
    try:
        return cache.get_seq_length(0)
    except Exception:
        return 0


def _create_compatible_causal_mask(
    mask_fn,
    *,
    config,
    hidden: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    cache_position: torch.Tensor,
    past_kv: DynamicCache,
    position_ids: torch.Tensor,
):
    """Call Transformers' mask helpers across old/new argument names.

    Transformers 5.x renamed ``input_embeds`` to ``inputs_embeds`` and removed
    ``cache_position`` from these helpers; earlier versions used the older
    spelling and sometimes required cache positions.
    """
    params = inspect.signature(mask_fn).parameters
    kwargs = {
        "config": config,
        "attention_mask": attention_mask,
        "past_key_values": past_kv,
        "position_ids": position_ids,
    }
    if "input_embeds" in params:
        kwargs["input_embeds"] = hidden
    elif "inputs_embeds" in params:
        kwargs["inputs_embeds"] = hidden
    elif "input_tensor" in params:
        kwargs["input_tensor"] = hidden
    if "cache_position" in params:
        kwargs["cache_position"] = cache_position
    return mask_fn(**kwargs)


class RoutedModel:
    """Qwen3 with a custom layer routing sequence for each forward pass."""

    DEFAULT_SYSTEM_PROMPT = (
        "You are a careful mathematical reasoning assistant.\n"
        "Solve the problem step by step.\n"
        "The very last line of your response must be exactly:\n\n"
        "Final answer: <answer>\n\n"
        "Do not put anything after the final answer line."
    )
    DEFAULT_USER_SUFFIX = "\n/think"

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-0.6B",
        device: str = "cuda",
        system_prompt: Optional[str] = None,
        user_suffix: Optional[str] = None,
        answer_prefix: str = "Final answer:",
        quantization: Optional[str] = None,
    ):
        self.model_name = model_name
        self.device = device
        self.system_prompt = (
            system_prompt if system_prompt is not None else self.DEFAULT_SYSTEM_PROMPT
        )
        requested_user_suffix = (
            user_suffix if user_suffix is not None else self.DEFAULT_USER_SUFFIX
        )
        self._is_deepseek_r1_distill = (
            "deepseek-r1-distill" in model_name.lower()
        )
        self._is_mixtral = "mixtral" in model_name.lower()
        if self._is_mixtral and torch.cuda.is_available():
            # CuDNN SDPA intermittently fails for Mixtral on these routed runs
            # with an mha_graph.execute(...).is_good() runtime error. Keep the
            # normal SDPA path available, but avoid that backend for Mixtral.
            torch.backends.cuda.enable_cudnn_sdp(False)
        if self._is_deepseek_r1_distill and requested_user_suffix == self.DEFAULT_USER_SUFFIX:
            # DeepSeek R1 Distill chat templates already append <think> after the
            # assistant marker. The legacy Qwen suffix is tokenized as literal
            # "/think" in the user question and can corrupt the last MCQ option.
            requested_user_suffix = ""
        self.user_suffix = requested_user_suffix
        self._normalize_decoded_byte_markers = self._is_deepseek_r1_distill
        # Prefilled at the start of the answer phase so the model must emit the
        # final value immediately after thinking (prevents it from re-entering
        # reasoning or echoing a format placeholder). Set "" to disable.
        self.answer_prefix = answer_prefix

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # quantization: None -> bf16 on a single device (the original path);
        # "4bit"/"8bit" -> bitsandbytes load via accelerate device_map (no .to()).
        self.quantization = quantization
        if quantization in ("4bit", "8bit"):
            from transformers import BitsAndBytesConfig

            if quantization == "4bit":
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
            else:
                bnb_config = BitsAndBytesConfig(load_in_8bit=True)
            # bitsandbytes loads onto a single GPU via accelerate; map the whole
            # model to one explicit visible device index.
            # With several GPUs visible, shard instead: Mixtral-8x7B in nf4 does not
            # fit on one 44 GiB a40 (materializing the fused MoE expert tensors OOMs
            # before quantization), so it needs its weights spread over two of them.
            # The routed forward passes hidden states and every kwarg into each layer
            # call, so accelerate's per-module hooks move them across devices for us.
            dev_index = torch.device(device).index or 0
            device_map: Any = {"": dev_index}
            if torch.cuda.device_count() > 1:
                device_map = self._sharded_device_map(model_name, torch.cuda.device_count())
            self.model = self._from_pretrained(
                model_name,
                quantization_config=bnb_config,
                dtype=torch.bfloat16,
                device_map=device_map,
            )
        elif quantization is not None:
            raise ValueError(f"Unsupported quantization '{quantization}'; use None, '4bit', or '8bit'.")
        else:
            self.model = self._from_pretrained(model_name, dtype=torch.bfloat16).to(device)
        self.model.eval()

        inner = self.model.model
        if hasattr(inner, "language_model"):
            inner = inner.language_model
        self.config = inner.config
        self.embed_tokens = inner.embed_tokens
        self.layers = inner.layers
        self.norm = inner.norm
        self.lm_head = self.model.lm_head
        self.embedding_multiplier = float(getattr(self.config, "embedding_multiplier", 1.0))
        self.logits_scaling = float(getattr(self.config, "logits_scaling", 1.0))
        self.rotary_emb = getattr(inner, "rotary_emb", None)
        self.num_layers = len(self.layers)
        config_layer_types = getattr(self.config, "layer_types", None)
        self.layer_types = (
            list(config_layer_types)
            if config_layer_types is not None
            else [getattr(layer, "attention_type", None) for layer in self.layers]
        )
        self.has_sliding_layers = "sliding_attention" in self.layer_types
        self._rotary_accepts_layer_type = False
        if self.rotary_emb is not None:
            rotary_sig = inspect.signature(self.rotary_emb.forward)
            self._rotary_accepts_layer_type = "layer_type" in rotary_sig.parameters

        # Check if layer forward accepts position_embeddings
        sig = inspect.signature(self.layers[0].forward)
        self._pass_pos_emb = "position_embeddings" in sig.parameters

        print(
            f"Loaded {model_name}: {self.num_layers} layers, "
            f"pass_pos_emb={self._pass_pos_emb}"
        )

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.eos_id = self.tokenizer.eos_token_id

    def _normalize_decoded_text(self, text: str) -> str:
        if not self._normalize_decoded_byte_markers:
            return text
        return text.replace("\u0120", " ").replace("\u010a", "\n")

    def _prepare_text_for_tokenizer(self, text: str) -> str:
        if not self._normalize_decoded_byte_markers:
            return text
        return text.replace(" ", "\u0120").replace("\n", "\u010a")

    def _decode_generated_tokens(self, tokens: List[int]) -> str:
        text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        return self._normalize_decoded_text(text)

    @staticmethod
    def _sharded_device_map(model_name: str, num_gpus: int) -> dict:
        """Place decoder layers evenly across GPUs, everything else on cuda:0.

        With ``device_map="auto"`` accelerate sizes the shards from the
        unquantized dtype rather than the 4-bit one, decides the model does not
        fit, and offloads the remainder to CPU, which the bitsandbytes path then
        rejects. Naming every module explicitly removes accelerate's estimate
        from the decision: nothing can land off-GPU because no module is left for
        it to place. Mixtral-8x7B in nf4 needs this, since it does not fit on one
        44 GiB a40.
        """
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(model_name)
        text_config = getattr(config, "text_config", config)
        num_layers = int(getattr(text_config, "num_hidden_layers"))

        # Split evenly. The binding constraint is load time, not generation:
        # weights are materialized in bf16 on the target device before being
        # quantized, so a GPU holding a larger share OOMs while the tensors are
        # still full precision, even though the finished 4-bit shards would fit.
        # Balance the layers and control activation memory with the batch size.
        base, extra = divmod(num_layers, num_gpus)
        counts = [base + (gpu < extra) for gpu in range(num_gpus)]

        device_map = {
            "model.embed_tokens": 0,
            "model.rotary_emb": 0,
            "model.norm": num_gpus - 1,
            "lm_head": num_gpus - 1,
        }
        layer = 0
        for gpu, count in enumerate(counts):
            for _ in range(count):
                device_map[f"model.layers.{layer}"] = gpu
                layer += 1
        return device_map

    @staticmethod
    def _from_pretrained(model_name: str, **kwargs):
        try:
            return AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        except ValueError as exc:
            message = str(exc)
            if "AutoModelForCausalLM" not in message and "recognized" not in message:
                raise
            return AutoModelForImageTextToText.from_pretrained(model_name, **kwargs)

    def _position_embeddings(
        self,
        hidden: torch.Tensor,
        position_ids: torch.Tensor,
        layer_type: Optional[str] = None,
    ):
        if self.rotary_emb is None:
            return None
        if self._rotary_accepts_layer_type:
            return self.rotary_emb(hidden, position_ids, layer_type=layer_type)
        return self.rotary_emb(hidden, position_ids)

    def _layer_attention_type(self, layer_idx: int) -> str:
        layer_type = None
        if 0 <= layer_idx < len(self.layer_types):
            layer_type = self.layer_types[layer_idx]
        if layer_type is None:
            layer_type = getattr(self.layers[layer_idx], "attention_type", None)
        return layer_type or "full_attention"

    @torch.no_grad()
    def _routed_forward(
        self,
        input_ids: torch.Tensor,       # (B, L)
        routing: List[int],
        past_kv: Optional[DynamicCache] = None,
        attention_mask: Optional[torch.Tensor] = None,  # (B, L) for prefill
        decode_positions: Optional[torch.Tensor] = None,  # (B, 1) per-example position during decode
    ) -> Tuple[torch.Tensor, DynamicCache]:
        """
        Run input through transformer layers in routing order.
        Each routing step gets its own KV-cache slot by temporarily remapping
        layer.self_attn.layer_idx = step before each layer call.
        """
        B, L = input_ids.shape
        past_len = _get_past_len(past_kv)

        hidden = self.embed_tokens(input_ids) * self.embedding_multiplier
        cache_position = torch.arange(past_len, past_len + L, device=hidden.device)

        if decode_positions is not None:
            # Caller supplies exact per-example positions (fixes left-padding offset bug)
            position_ids = decode_positions
        elif attention_mask is not None and past_len == 0:
            # Prefill: derive per-example positions from the attention mask so
            # left-padded examples get correct RoPE positions (0 = first real token).
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids = position_ids.masked_fill(attention_mask == 0, 1)
        else:
            position_ids = torch.arange(past_len, past_len + L, device=self.device).unsqueeze(0).expand(B, -1)

        position_embeddings = None
        if self.rotary_emb is not None and not self._rotary_accepts_layer_type:
            position_embeddings = self._position_embeddings(hidden, position_ids)

        if past_kv is None:
            # Untyped, auto-growing cache so a route may revisit layers / exceed
            # num_layers without overflowing a config-typed slot list, and so
            # sliding-window layers are not capped at the window length in the KV
            # store (the per-layer sliding mask still enforces the window). See
            # ProgramRoutedModel._routed_forward for the full rationale.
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

        for step, layer_idx in enumerate(routing):
            layer = self.layers[layer_idx]
            orig_idx = layer.self_attn.layer_idx
            layer.self_attn.layer_idx = step
            layer_type = self._layer_attention_type(layer_idx)
            layer_position_embeddings = position_embeddings
            if self._rotary_accepts_layer_type:
                layer_position_embeddings = self._position_embeddings(
                    hidden,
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

            # transformers 5.x DecoderLayer returns Tensor directly (not a tuple)
            out = layer(hidden, **kwargs)
            hidden = out if isinstance(out, torch.Tensor) else out[0]
            layer.self_attn.layer_idx = orig_idx

        # Only the last position's logits are ever consumed by the samplers,
        # so restrict lm_head to it — full-sequence logits (B, L, vocab) would
        # otherwise blow up memory on long prompts (e.g. 24 GiB on MCQ batches).
        hidden = self.norm(hidden[:, -1:, :])
        logits = self.lm_head(hidden) / self.logits_scaling
        return logits, past_kv

    def _sample_next_token(
        self,
        logits: torch.Tensor,  # (B, vocab_size)
        temperature: float,
        top_p: float,
        top_k: int,
    ) -> torch.Tensor:  # (B, 1)
        if temperature == 0.0:
            return logits.argmax(dim=-1, keepdim=True)
        logits = logits / temperature
        if top_k > 0:
            kth_vals = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1).values[..., -1:]
            logits = logits.masked_fill(logits < kth_vals, float("-inf"))
        if top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, dim=-1, descending=True)
            cum_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_remove = cum_probs - torch.softmax(sorted_logits, dim=-1) > top_p
            sorted_logits = sorted_logits.masked_fill(sorted_remove, float("-inf"))
            logits = torch.full_like(logits, float("-inf")).scatter_(-1, sorted_idx, sorted_logits)
        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    def _make_prompt(self, question: str) -> str:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": question.strip() + self.user_suffix},
        ]
        if not self.tokenizer.chat_template:
            return (
                f"{self.system_prompt.strip()}\n\n"
                f"User: {question.strip()}{self.user_suffix}\n"
                "Assistant:"
            )
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception as exc:
            if "system" not in str(exc).lower():
                raise
            fallback_messages = [
                {
                    "role": "user",
                    "content": (
                        f"{self.system_prompt.strip()}\n\n"
                        f"{question.strip()}{self.user_suffix}"
                    ),
                }
            ]
            return self.tokenizer.apply_chat_template(
                fallback_messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    @torch.no_grad()
    def generate_batch(
        self,
        questions: List[str],
        routing: List[int],
        max_thinking_tokens: int = 400,
        max_answer_tokens: int = 128,
        batch_size: int = 32,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
    ) -> List[str]:
        outputs = []
        for i in range(0, len(questions), batch_size):
            chunk = questions[i : i + batch_size]
            outputs.extend(
                self._generate_chunk(
                    chunk, routing, max_thinking_tokens, max_answer_tokens,
                    temperature, top_p, top_k,
                )
            )
        return outputs

    def _generate_from_prompts(
        self,
        prompts: List[str],
        routing: List[int],
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        stop_strings: Optional[List[str]] = None,
    ) -> List[str]:
        if not prompts or max_new_tokens <= 0:
            return [""] * len(prompts)
        stop_strings = [text for text in (stop_strings or []) if text]

        B = len(prompts)
        tokenizer_prompts = [
            self._prepare_text_for_tokenizer(prompt)
            for prompt in prompts
        ]
        enc = self.tokenizer(
            tokenizer_prompts,
            return_tensors="pt",
            padding=True,
        ).to(self.device)

        input_ids = enc.input_ids
        attention_mask = enc.attention_mask
        logits, past_kv = self._routed_forward(input_ids, routing, attention_mask=attention_mask)

        # Actual (non-padded) prompt lengths per example — needed for correct decode positions.
        # With left padding, past_len == max_prompt_len != actual_len for shorter examples.
        actual_lengths = attention_mask.sum(dim=1)  # (B,)

        # Growing padding mask over [prompt + generated] positions. Without this,
        # decode steps would attend to the left-pad tokens still sitting in the
        # KV cache from prefill, corrupting batched generation.
        full_mask = attention_mask

        current_tok = self._sample_next_token(logits[:, -1, :], temperature, top_p, top_k)
        generated = [[] for _ in range(B)]
        done = [False] * B

        for decode_step in range(max_new_tokens):
            step_input = current_tok.clone()
            for b in range(B):
                if done[b]:
                    step_input[b, 0] = self.eos_id
                    continue
                tok = current_tok[b, 0].item()
                generated[b].append(tok)
                if tok == self.eos_id:
                    done[b] = True
                    continue
                if stop_strings:
                    text = self._decode_generated_tokens(generated[b])
                    if any(stop in text for stop in stop_strings):
                        done[b] = True

            if all(done):
                break

            full_mask = torch.cat(
                [full_mask, torch.ones((B, 1), dtype=full_mask.dtype, device=self.device)],
                dim=1,
            )
            decode_pos = (actual_lengths + decode_step).unsqueeze(1)  # (B, 1)
            logits, past_kv = self._routed_forward(
                step_input, routing, past_kv,
                attention_mask=full_mask, decode_positions=decode_pos,
            )
            current_tok = self._sample_next_token(logits[:, -1, :], temperature, top_p, top_k)

        return [
            self._decode_generated_tokens(tokens)
            for tokens in generated
        ]

    def _generate_chunk(
        self,
        questions: List[str],
        routing: List[int],
        max_thinking_tokens: int,
        max_answer_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
    ) -> List[str]:
        # Phase 1: thinking.
        # In deterministic mode, phase 1 stops at </think> because anything
        # after that marker is discarded before phase 2.
        # Phase 2: answering. Always runs; we forcibly close the </think>
        # block and let the model produce the final answer in a fresh phase.
        prompts = [self._make_prompt(q) for q in questions]
        phase1_stop_strings = ["</think>"] if temperature == 0.0 else []
        if temperature == 0.0 and self.answer_prefix:
            phase1_stop_strings.append(self.answer_prefix)

        phase1_texts = self._generate_from_prompts(
            prompts, routing, max_thinking_tokens,
            temperature, top_p, top_k,
            stop_strings=phase1_stop_strings,
        )

        # Truncate each phase-1 text if the model closed thinking or started
        # answering early; everything after that would leak into phase 2.
        thinking_texts = []
        for text in phase1_texts:
            cuts = []
            for marker in ("</think>", self.answer_prefix):
                idx = text.find(marker)
                if idx != -1:
                    cuts.append(idx)
            cut = min(cuts) if cuts else -1
            thinking_texts.append(text[:cut].rstrip() if cut != -1 else text.rstrip())

        answer_lead = "\n</think>\n\n" + self.answer_prefix
        phase2_prompts = [
            prompts[i] + thinking_texts[i] + answer_lead
            for i in range(len(prompts))
        ]
        phase2_answers = self._generate_from_prompts(
            phase2_prompts,
            routing,
            max_answer_tokens,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            stop_strings=["\n"],
        )

        return [
            thinking_texts[i] + answer_lead + phase2_answers[i]
            for i in range(len(prompts))
        ]
