"""Batched generation with vLLM (fast) or Hugging Face transformers (fallback).

T4 has no bfloat16 and Gemma 3 can overflow in float16 (empty or garbled
outputs). The default here is float32 split over the two T4s of a Kaggle
"GPU T4 x2" session (tensor parallel). Use `sanity_check` after loading.
"""
from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Dict, List, Optional

Message = Dict[str, str]

MODELS = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
    "qwen3": "Qwen/Qwen3-4B",  # teacher only, never used for test answers
}


@dataclass
class GenConfig:
    max_tokens: int = 768
    temperature: float = 0.0
    top_p: float = 1.0
    n: int = 1
    seed: int = 0


class Engine:
    def generate(self, convs: List[List[Message]], cfg: GenConfig) -> List[List[str]]:
        raise NotImplementedError

    def close(self):
        pass


class VLLMEngine(Engine):
    def __init__(self, model: str, dtype: str = "float32", tp: int = 2, max_model_len: int = 4096,
                 gpu_mem: float = 0.90, lora_path: Optional[str] = None, chat_kwargs: Optional[dict] = None,
                 attention: Optional[str] = None):
        from vllm import LLM
        kw = dict(model=model, dtype=dtype, tensor_parallel_size=tp, max_model_len=max_model_len,
                  gpu_memory_utilization=gpu_mem, enable_prefix_caching=True, seed=0)
        # The default Triton attention kernel needs more shared memory than a T4 has for
        # float32 with Gemma's head size 256; FlexAttention picks smaller blocks.
        attention = attention or ("FLEX_ATTENTION" if dtype == "float32" else None)
        if attention == "FLEX_ATTENTION":
            # 16x16 tiles keep a float32 head-256 tile set under the T4's 64 KB of shared memory
            kw["attention_config"] = {"backend": attention, "flex_attn_block_m": 16, "flex_attn_block_n": 16}
        elif attention:
            kw["attention_config"] = {"backend": attention}
        if _is_multimodal(model):
            kw["limit_mm_per_prompt"] = {"image": 0}  # text only, skip the vision tower memory
        if lora_path:
            kw.update(enable_lora=True, max_lora_rank=64)
        self.llm = LLM(**kw)
        self.lora = None
        if lora_path:
            from vllm.lora.request import LoRARequest
            self.lora = LoRARequest("adapter", 1, lora_path)
        self.chat_kwargs = chat_kwargs or {}

    def generate(self, convs, cfg):
        from vllm import SamplingParams
        sp = SamplingParams(n=cfg.n, temperature=cfg.temperature, top_p=cfg.top_p,
                            max_tokens=cfg.max_tokens, seed=cfg.seed)
        kw = {}
        if self.lora is not None:
            kw["lora_request"] = self.lora
        if self.chat_kwargs:
            kw["chat_template_kwargs"] = self.chat_kwargs
        outs = self.llm.chat(convs, sp, use_tqdm=True, **kw)
        return [[o.text for o in out.outputs] for out in outs]

    def close(self):
        del self.llm
        try:  # release the tensor-parallel workers so another model can be loaded
            from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
            destroy_model_parallel()
            destroy_distributed_environment()
        except Exception:
            pass
        _free()


class HFEngine(Engine):
    """Slow but dependable fallback with plain transformers."""

    def __init__(self, model: str, dtype: str = "float32", batch_size: int = 32, lora_path: Optional[str] = None,
                 chat_kwargs: Optional[dict] = None, token_budget: int = 24000, quant: Optional[str] = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        td = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
        try:
            from transformers import Gemma3ForConditionalGeneration
            cls = Gemma3ForConditionalGeneration if "gemma" in model.lower() or "mamay" in model.lower() else AutoModelForCausalLM
        except ImportError:
            cls = AutoModelForCausalLM
        load_kw = dict(torch_dtype=td, device_map="auto")
        if quant == "4bit":  # fits one 16 GB GPU (P100 / single T4); compute stays float32
            from transformers import BitsAndBytesConfig
            load_kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float32)
        self.model = cls.from_pretrained(model, **load_kw).eval()
        if lora_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, lora_path)
            self.model = (self.model if quant else self.model.merge_and_unload()).eval()
        self.bs = batch_size
        self.token_budget = token_budget  # (prompt + new tokens) x batch; ~6.5 GB of float32 KV cache for Gemma-3-4B
        self.chat_kwargs = chat_kwargs or {}

    def generate(self, convs, cfg):
        """Length-sorted batches under a token budget; a batch that runs out of memory is split in half."""
        from tqdm.auto import tqdm
        torch = self.torch
        torch.manual_seed(cfg.seed)
        texts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, **self.chat_kwargs)
                 for c in convs]
        lens = [len(self.tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
        order = sorted(range(len(texts)), key=lambda i: -lens[i])
        budget = self.token_budget // max(1, cfg.n)
        batches, cur = [], []
        for i in order:
            if cur and (len(cur) + 1) * (lens[cur[0]] + cfg.max_tokens) > budget or len(cur) >= self.bs:
                batches.append(cur); cur = []
            cur.append(i)
        if cur:
            batches.append(cur)
        res: List[Optional[List[str]]] = [None] * len(texts)
        bar = tqdm(total=len(texts))
        stack = list(reversed(batches))
        while stack:
            idx = stack.pop()
            try:
                outs = self._run([texts[i] for i in idx], cfg)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(idx) == 1:
                    outs = [[""] * cfg.n]
                else:
                    h = len(idx) // 2
                    stack += [idx[h:], idx[:h]]
                    continue
            for i, o in zip(idx, outs):
                res[i] = o
            bar.update(len(idx))
        bar.close()
        return res

    def _run(self, batch, cfg):
        torch = self.torch
        enc = self.tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
        gen_kw = dict(max_new_tokens=cfg.max_tokens, num_return_sequences=cfg.n, pad_token_id=self.tok.pad_token_id)
        if cfg.temperature > 0:
            gen_kw.update(do_sample=True, temperature=cfg.temperature, top_p=cfg.top_p)
        else:
            gen_kw.update(do_sample=False)
        with torch.no_grad():
            out = self.model.generate(**enc, **gen_kw)
        dec = self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        del out, enc
        return [dec[j * cfg.n:(j + 1) * cfg.n] for j in range(len(batch))]

    def close(self):
        del self.model
        _free()


def _is_multimodal(model: str) -> bool:
    try:
        from transformers import AutoConfig
        archs = AutoConfig.from_pretrained(model).architectures or []
        return any("ConditionalGeneration" in a for a in archs)
    except Exception:
        return "gemma" in model.lower() or "mamay" in model.lower()


def _free():
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def load_engine(name: str, backend: str = "auto", **kw) -> Engine:
    """backend: "vllm", "hf" or "auto" (try vLLM float32 -> vLLM float16 -> transformers float32).

    In "auto" mode every candidate must pass `sanity_check`; the first that works is returned.
    """
    model = MODELS.get(name, name)
    if backend == "vllm":
        return VLLMEngine(model, **kw)
    if backend == "hf":
        for k in ("tp", "max_model_len", "gpu_mem", "attention"):
            kw.pop(k, None)
        return HFEngine(model, **kw)
    tries = [("vllm", dict(dtype="float32")), ("vllm", dict(dtype="float16")), ("hf", dict(dtype="float32"))]
    if kw.get("dtype") == "float16":  # e.g. Qwen3 teacher: float16 is safe, try it first
        tries = [tries[1], tries[0], tries[2]]
    errors = []
    for be, over in tries:
        eng = None
        try:
            print(f"[load_engine] trying {be} {over}")
            eng = load_engine(name, backend=be, **{**kw, **over})
            sanity_check(eng)
            print(f"[load_engine] using {be} {over}")
            eng.config = (be, over)
            return eng
        except Exception as e:  # noqa: BLE001 - we report all failures below
            errors.append(f"{be} {over}: {type(e).__name__}: {str(e)[:300]}")
            print("[load_engine] failed:", errors[-1])
            if eng is not None:
                eng.close()
            _free()
    raise RuntimeError("no working engine:\n" + "\n".join(errors))


def sanity_check(engine: Engine) -> None:
    """Fails loudly if the model produces empty/garbled text (float16 overflow on T4)."""
    convs = [[{"role": "user", "content": "Скільки буде 2 + 3? Відповідь: <число>"}]] * 4
    outs = [o[0] for o in engine.generate(convs, GenConfig(max_tokens=32))]
    print("sanity:", outs)
    bad = sum(1 for o in outs if len(o.strip()) == 0 or "5" not in o)
    if bad >= 2:
        raise RuntimeError("Model output looks broken (try dtype='float32' or the HF backend)")
