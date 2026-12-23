"""Single-worker model ownership. Only explicit CLI setup can fetch weights."""

import base64
import gc
import io
import os
from pathlib import Path
from time import perf_counter
from typing import Literal

import mlx.core as mx
from PIL import Image
from pydantic import BaseModel, Field, model_validator

from .kernels import METAL, activation

ROOT = Path(os.getenv("SMOL_HOME", ".smol")).resolve()
MODELS = {
    "mini": "thinkingmachines/Inkling-2-Mini",
    "qwen": "mlx-community/Qwen2-VL-2B-Instruct-4bit",
}


def directory(name):
    return ROOT / "models" / name


def ready(name):
    path = directory(name)
    return (
        (path / "config.json").is_file()
        and any(path.glob("*.safetensors"))
        and (name != "mini" or (path / "hf_quant_config.json").is_file())
    )


def setup(name):
    from huggingface_hub import snapshot_download

    path = directory(name)
    if path.exists():
        if ready(name):
            return path
        raise ValueError(f"Check incomplete model directory {path}.")
    snapshot = Path(snapshot_download(MODELS[name]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(snapshot, target_is_directory=True)
    if not ready(name):
        path.unlink()
        raise ValueError("Checkpoint is incomplete.")
    return path


def adapters(name):
    root = ROOT / "adapters" / name
    return sorted(
        p.name
        for p in root.glob("*")
        if (p / "adapter_config.json").is_file()
        and any(
            (p / f).is_file() for f in ("adapters.safetensors", "weights.safetensors")
        )
    )


class Turn(BaseModel):
    role: Literal["assistant", "user"]
    content: str = Field(min_length=1, max_length=16000)
    image: str | None = Field(default=None, max_length=6_000_000)


class Request(BaseModel):
    model: Literal["mini", "qwen"] = "mini"
    messages: list[Turn] = Field(min_length=1, max_length=31)
    adapter: str = ""
    mode: Literal["stock", "metal", "dspark"] = "stock"
    max_tokens: int = Field(default=256, ge=1, le=1024)
    effort: Literal["none", "low", "medium", "high"] = "none"

    @model_validator(mode="after")
    def validate_chat(self):
        if self.model != "mini" and (self.mode != "stock" or self.effort != "none"):
            raise ValueError("DSpark, reasoning and custom kernels require Mini.")
        if self.mode == "metal" and not METAL:
            raise ValueError("Metal is unavailable on this host.")
        if sum(bool(m.image) for m in self.messages) > 1:
            raise ValueError("Use one image per conversation.")
        if self.messages[-1].role != "user":
            raise ValueError("Finish the prompt with a user turn.")
        return self


def prepare_messages(messages):
    history, images = [], []
    for m in messages:
        content = m.content
        if m.image:
            data = base64.b64decode(m.image.split(",", 1)[-1], validate=True)
            image = Image.open(io.BytesIO(data), formats=["PNG", "JPEG", "WEBP"])
            if image.width * image.height > 16_000_000:
                raise ValueError("Image exceeds 16 megapixels.")
            image.thumbnail((896, 896))
            images.append(image.convert("RGB"))
            content = [{"type": "image"}, {"type": "text", "text": content}]
        history.append(dict(role=m.role, content=content))
    return history, images


def load_adapter(model, path):
    # Upstream loads non-strictly. Reject missing or unmatched LoRA tensors.
    from mlx.utils import tree_flatten
    from mlx_vlm.trainer.common.model import (
        _read_checkpoint,
        _record_adapter_config,
        _restore_quantization,
    )
    from mlx_vlm.trainer.peft.utils import _apply_lora_layers

    weights, config = _read_checkpoint(path)
    if (
        config.get("fine_tune_type", "lora") != "lora"
        or "lora_parameters" not in config
    ):
        raise ValueError("Use an MLX-VLM LoRA checkpoint with lora_parameters.")
    saved = mx.load(str(weights))
    if not saved or not all(k.endswith((".lora_a", ".lora_b")) for k in saved):
        raise ValueError("Only native MLX-VLM LoRA A/B weights are supported.")
    _restore_quantization(model, config.get("base_quantization", {}))
    model.freeze()
    _apply_lora_layers(model, config)
    actual = {
        k: v
        for k, v in tree_flatten(model.parameters())
        if k.endswith((".lora_a", ".lora_b"))
    }
    if saved.keys() != actual.keys() or any(
        actual[k].shape != v.shape for k, v in saved.items()
    ):
        raise ValueError("Adapter tensors do not match this base model.")
    model.load_weights(list(saved.items()), strict=False)
    _record_adapter_config(model, config)
    model.eval()
    return model


class Engine:
    key = model = processor = draft = None

    def unload(self):
        self.key = self.model = self.processor = self.draft = None
        gc.collect()
        mx.clear_cache()

    def load(self, req):
        key = (req.model, req.adapter)
        if self.key == key:
            return
        if req.adapter and req.adapter not in adapters(req.model):
            raise ValueError("Unknown adapter for this model.")
        if not ready(req.model):
            raise ValueError(
                f"Install weights on the host with uv run smol setup --model {req.model}"
            )
        from mlx_vlm import load

        self.unload()
        model, processor = load(str(directory(req.model)), trust_remote_code=False)
        if req.adapter:
            model = load_adapter(model, ROOT / "adapters" / req.model / req.adapter)
        self.model, self.processor, self.key = model, processor, key

    def generate(self, req):
        history, images = prepare_messages(req.messages)
        self.load(req)
        from mlx_vlm import stream_generate
        from mlx_vlm.prompt_utils import apply_chat_template

        kwargs = {"reasoning_effort": req.effort} if req.model == "mini" else {}
        prompt = apply_chat_template(
            self.processor, self.model.config, history, num_images=len(images), **kwargs
        )
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        if len(tokenizer.encode(prompt)) + req.max_tokens + len(images) * 1200 > 8192:
            raise ValueError(
                "The estimated context exceeds 8K. Start a new chat or reduce the output limit."
            )
        options = {}
        if req.mode == "dspark":
            from mlx_vlm.speculative.drafters import (
                load_drafter,
                validate_drafter_compatibility,
            )

            if self.draft is None:
                draft, kind = load_drafter(
                    str(directory("mini")), trust_remote_code=False
                )
                validate_drafter_compatibility(self.model, draft, kind)
                self.draft = (draft, kind)
            options.update(draft_model=self.draft[0], draft_kind=self.draft[1])
        with activation(self.model, req.mode == "metal"):
            mx.synchronize()
            mx.reset_peak_memory()
            start = perf_counter()
            first = None
            last = None
            for part in stream_generate(
                self.model,
                self.processor,
                prompt,
                image=images or None,
                max_tokens=req.max_tokens,
                temperature=0.0,
                skip_special_tokens=True,
                prefill_step_size=128,
                **options,
            ):
                last = part
                if first is None and part.generation_tokens:
                    first = (perf_counter() - start) * 1000
                yield {"text": part.text, "tps": part.generation_tps}
            mx.synchronize()
            if last is None or not last.generation_tokens:
                raise ValueError("Model returned no tokens.")
            yield {
                "metrics": dict(
                    tokens=last.generation_tokens,
                    prompt=last.prompt_tokens,
                    prefill=last.prompt_tps,
                    decode=last.generation_tps,
                    first_ms=first,
                    seconds=perf_counter() - start,
                    peak_gb=last.peak_memory,
                ),
                "ids": last.token_ids,
            }
