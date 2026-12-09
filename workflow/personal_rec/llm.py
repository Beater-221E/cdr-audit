"""Auditable local inference; no mock or network fallback."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path


def _sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class LocalLLM:
    def __init__(self, model_path, device="cuda:0", max_new_tokens=128, seed=2026,
                 dtype_name=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        path = Path(model_path).expanduser().resolve(strict=True)
        if not path.is_dir():
            raise ValueError("model_path must be a local model directory")
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("device must be cpu or cuda[:index]")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; explicitly choose device='cpu'")
        self.max_new_tokens = int(max_new_tokens)
        self.seed = int(seed)
        set_seed(self.seed)
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = False
        dtype_options = {"float16": torch.float16, "bfloat16": torch.bfloat16,
                         "float32": torch.float32}
        if dtype_name is not None and dtype_name not in dtype_options:
            raise ValueError("dtype_name must be float16, bfloat16, or float32")
        dtype = (dtype_options[dtype_name] if dtype_name is not None else
                 torch.float16 if self.device.type == "cuda" else torch.float32)
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        if not self.tokenizer.chat_template:
            raise ValueError("Tokenizer must provide an explicit chat template")
        self.model = AutoModelForCausalLM.from_pretrained(
            str(path), local_files_only=True, torch_dtype=dtype,
            attn_implementation="eager",
        ).to(self.device).eval()
        config = self.model.config.to_dict()
        config_json = json.dumps(config, sort_keys=True, ensure_ascii=False, default=str)
        bounds = [
            value for value in (
                getattr(self.model.config, "max_position_embeddings", None),
                getattr(self.model.config, "n_positions", None),
                getattr(self.tokenizer, "model_max_length", None),
            ) if isinstance(value, int) and 0 < value < 10**9
        ]
        if not bounds:
            raise ValueError("Cannot establish supported context length")
        self.context_limit = min(bounds)
        self.identity = {
            "model_path": str(path), "model_type": config.get("model_type"),
            "architectures": config.get("architectures"),
            "config_sha256": _sha256(config_json),
            "chat_template_sha256": _sha256(str(self.tokenizer.chat_template)),
            "context_limit": self.context_limit, "device": str(self.device),
            "dtype": str(dtype), "seed": self.seed, "decoding": "greedy",
            "local_files_only": True,
        }
        manifest = path / "personal_rec_download.json"
        if manifest.is_file():
            self.identity["download_provenance"] = json.loads(manifest.read_text(encoding="utf-8"))

    def _render(self, messages):
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        try:
            return self.tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
        except TypeError as error:
            if "enable_thinking" not in str(error):
                raise
            return self.tokenizer.apply_chat_template(messages, **kwargs)

    def generate(self, messages, max_new_tokens=None, stage="query"):
        if not messages:
            raise ValueError("messages cannot be empty")
        limit = self.max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        if limit < 1:
            raise ValueError("max_new_tokens must be positive")
        prompt = self._render(messages)
        # The chat template already supplies its special tokens.
        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_tokens = int(encoded["input_ids"].shape[-1])
        if input_tokens + limit > self.context_limit:
            raise ValueError(
                f"Prompt ({input_tokens}) + output allowance ({limit}) exceeds "
                f"context ({self.context_limit}); truncate history explicitly"
            )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(
                **encoded, max_new_tokens=limit, do_sample=False, num_beams=1,
                pad_token_id=pad_token_id, use_cache=True, repetition_penalty=1.0,
                temperature=1.0, top_p=1.0, top_k=0,
            )
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - started
        token_ids = output[0, input_tokens:].detach().cpu().tolist()
        return {
            "text": self.tokenizer.decode(token_ids, skip_special_tokens=True),
            "prompt": prompt, "input_tokens": input_tokens,
            "output_tokens": len(token_ids), "output_token_ids": token_ids,
            "token_source": "tokenizer_actual", "stage": stage,
            "elapsed_seconds": elapsed, "prompt_sha256": _sha256(prompt),
            "max_new_tokens": limit, "model_identity": self.identity,
        }
