"""A real open-source Transformer running on this computer. No API key, nothing simulated.

Because the weights are local, this client can also expose what an API hides: attention
weights and next-token probabilities, which the Transformer Fundamentals page uses.
"""
from __future__ import annotations

import threading
import time

from promptlab.llm.base import LLMClient, LLMError
from promptlab.schemas import GenerationParams, LLMResult, Message, Usage

# Two browser sessions can arrive while transformers is still importing itself, which breaks the
# import in one of them. Everything that imports or loads takes this lock.
_LOADING = threading.RLock()


class LocalTransformerClient(LLMClient):
    provider = "local"
    label = "Local open-source model"
    supported_params = ("temperature", "max_tokens", "top_p", "top_k", "repetition_penalty", "seed")

    def __init__(self, model: str, context_window: int):
        self.model = model
        self.context_window = context_window
        self._lock = threading.Lock()  # one generation at a time: the CPU and the RNG are shared
        self._tok = None
        self._net = None

    # -- loading -----------------------------------------------------------
    @property
    def tokenizer(self):
        with _LOADING:
            if self._tok is None:
                from transformers import AutoTokenizer
                try:
                    self._tok = AutoTokenizer.from_pretrained(self.model)
                except Exception as exc:
                    raise LLMError(self._load_help()) from exc
            return self._tok

    def _load(self):
        with _LOADING:
            if self._net is None:
                import torch
                from transformers import AutoModelForCausalLM
                from transformers.utils import logging as hf_logging
                hf_logging.set_verbosity_error()
                try:
                    self._net = AutoModelForCausalLM.from_pretrained(self.model, dtype=torch.float32).eval()
                except Exception as exc:
                    raise LLMError(self._load_help()) from exc
            return self._net

    def _load_help(self) -> str:
        return (f"The local model {self.model} could not be loaded. The first run needs internet for the download "
                "(remove HF_HUB_OFFLINE from .env) and about 3 GB of free memory.")

    # -- generation ----------------------------------------------------------
    def encode_chat(self, messages: list[Message]) -> list[int]:
        text = self.tokenizer.apply_chat_template([m.model_dump() for m in messages], tokenize=False,
                                                  add_generation_prompt=True)
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def complete(self, messages: list[Message], params: GenerationParams) -> LLMResult:
        import torch

        sent, ignored = params.split(self.supported_params)
        ids = self.encode_chat(messages)
        # Every sampling setting is passed explicitly. Otherwise the model's bundled
        # generation_config would silently apply its own top-k, top-p and repetition penalty.
        kwargs = {"max_new_tokens": params.max_tokens, "repetition_penalty": params.repetition_penalty or 1.0,
                  "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id}
        if params.temperature > 0:
            kwargs |= {"do_sample": True, "temperature": params.temperature, "top_p": params.top_p,
                       "top_k": params.top_k or 0}
        else:  # temperature 0 = greedy decoding, where top-p, top-k and the seed have no effect
            kwargs |= {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
            for name in ("top_p", "top_k", "seed"):
                if name in sent:
                    ignored[name] = sent.pop(name)
        with self._lock:
            net = self._load()
            if params.seed is not None:
                torch.manual_seed(params.seed)
            else:
                torch.seed()
            x = torch.tensor([ids])
            start = time.perf_counter()
            try:
                with torch.inference_mode():
                    out = net.generate(input_ids=x, attention_mask=torch.ones_like(x), **kwargs)[0][len(ids):]
            except (RuntimeError, MemoryError) as exc:
                raise LLMError("The local model failed while generating. Try a shorter prompt or fewer output "
                               "tokens; the computer may be low on memory.") from exc
            latency = time.perf_counter() - start
        eos = net.generation_config.eos_token_id
        eos = set(eos) if isinstance(eos, (list, tuple)) else {eos}
        stopped = len(out) > 0 and int(out[-1]) in eos
        return LLMResult(text=self.tokenizer.decode(out, skip_special_tokens=True).strip(), provider=self.provider,
                         model=self.model, latency_s=round(latency, 3), finish_reason="stop" if stopped else "length",
                         usage=Usage(input_tokens=len(ids), output_tokens=len(out), source="reported"),
                         sent_params=sent, ignored_params=ignored)

    # -- looking inside the model ------------------------------------------------
    def next_logits(self, text: str):
        """(function from token id to text, raw score of every vocabulary token) for the next position."""
        import torch

        ids = self.tokenizer(text)["input_ids"][-256:]
        if not ids:
            raise LLMError("Enter some text first.")
        with self._lock, torch.inference_mode():
            logits = self._load()(input_ids=torch.tensor([ids])).logits[0, -1]
        size = min(len(self.tokenizer), len(logits))  # the output layer is padded past the real vocabulary
        return lambda i: self.tokenizer.decode([int(i)]), logits[:size].float().numpy()

    def attention(self, text: str, max_tokens: int = 24) -> dict:
        """Real attention weights: tokens plus an array [layer, head, to, from]."""
        import torch

        ids = self.tokenizer(text)["input_ids"][:max_tokens]
        if not ids:
            raise LLMError("Enter some text first.")
        with self._lock, torch.inference_mode():
            net = self._load()
            before = net.config._attn_implementation
            net.set_attn_implementation("eager")  # the fast kernels do not return the weights
            try:
                att = net(input_ids=torch.tensor([ids]), output_attentions=True).attentions
            finally:
                net.set_attn_implementation(before)
        return {"tokens": [self.tokenizer.decode([i]) for i in ids],
                "weights": torch.stack([a[0] for a in att]).numpy()}

    def embedding_similarity(self, words: list[str]) -> tuple[list[str], list[list[float]]]:
        """Cosine similarity of the model's input embeddings (mean over a word's tokens)."""
        import torch

        words = [w.strip() for w in words if w.strip()][:12]
        if len(words) < 2:
            raise LLMError("Enter at least two words.")
        with self._lock, torch.inference_mode():
            table = self._load().get_input_embeddings().weight
            vecs = torch.stack([table[self.tokenizer(" " + w)["input_ids"]].mean(0) for w in words])
            vecs = torch.nn.functional.normalize(vecs, dim=-1)
            return words, (vecs @ vecs.T).tolist()

    def architecture(self) -> dict:
        with _LOADING:
            from transformers import AutoConfig
            try:
                c = AutoConfig.from_pretrained(self.model)
            except Exception as exc:
                raise LLMError(self._load_help()) from exc
        return {"Layers": c.num_hidden_layers, "Attention heads": c.num_attention_heads,
                "Embedding size": c.hidden_size, "Vocabulary": c.vocab_size,
                "Context window": c.max_position_embeddings}
