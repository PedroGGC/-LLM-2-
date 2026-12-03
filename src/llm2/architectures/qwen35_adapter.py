"""Lumina 2 adapter for Qwen3.5-9B / Ornith-1.5-9B (Qwen3_5ForConditionalGeneration).

Handles:
- Deduplicated exact parameter accounting by section (embed, lm_head, visual, mtp, backbone).
- Explicit preservation of the 15 native `mtp.*` tensors across safetensors save/load cycles.
- On-demand ViT offload/reload for text-only inference (-0.85 GiB FP16 VRAM).
- Lumina-Q4/Q5/Q6/Q8 quantization with dedicated `embed_tokens` INT4 + `lm_head` INT8
  so untied 248,320-vocab checkpoints fit comfortably inside 8 GiB GPUs (~5.43-6.56 GiB).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .profiles import Int8GroupLinear, quantize_model_profile
from .sub4bit import _set_module_by_name

EXPECTED_QWEN35_MTP_KEYS = 15


class QuantizedEmbeddingINT4(nn.Module):
    """Symmetric group-wise INT4 nn.Embedding (packed 2 weights/byte) for untied 248k-vocab tables."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        group_size: int = 64,
        scale_dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.group_size = math.gcd(self.embedding_dim, int(group_size)) or 2
        if self.group_size % 2 != 0:
            self.group_size = 2
        self.n_groups = self.embedding_dim // self.group_size
        self.register_buffer("qweight", torch.zeros((self.num_embeddings, self.embedding_dim // 2), dtype=torch.uint8))
        self.register_buffer("weight_scale", torch.ones((self.num_embeddings, self.n_groups), dtype=scale_dtype))

    @torch.no_grad()
    def pack_from_weight(self, weight: torch.Tensor) -> None:
        w = weight.detach().float().view(self.num_embeddings, self.n_groups, self.group_size)
        sc = (w.abs().amax(dim=-1) / 7.0).clamp_min(1e-8)
        q = (w / sc.unsqueeze(-1)).round().clamp(-8, 7).to(torch.int16) + 8  # unsigned 0..15
        q_flat = q.view(self.num_embeddings, self.embedding_dim)
        packed = ((q_flat[:, 0::2] & 0x0F) | ((q_flat[:, 1::2] & 0x0F) << 4)).to(torch.uint8)
        self.qweight.copy_(packed)
        self.weight_scale.copy_(sc.to(dtype=self.weight_scale.dtype))

    @classmethod
    def from_embedding(cls, emb: nn.Embedding, *, group_size: int = 64) -> QuantizedEmbeddingINT4:
        sdtype = emb.weight.dtype if emb.weight.dtype in (torch.float16, torch.bfloat16) else torch.float16
        layer = cls(emb.num_embeddings, emb.embedding_dim, group_size=group_size, scale_dtype=sdtype).to(
            device=emb.weight.device
        )
        layer.pack_from_weight(emb.weight)
        return layer

    def weight_memory_bytes(self) -> int:
        return int(self.qweight.numel() + self.weight_scale.numel() * self.weight_scale.element_size())

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        packed = self.qweight[input_ids]  # (..., D//2)
        lo = (packed & 0x0F).to(torch.float32) - 8.0
        hi = ((packed >> 4) & 0x0F).to(torch.float32) - 8.0
        unpacked = torch.stack((lo, hi), dim=-1).reshape(*input_ids.shape, self.n_groups, self.group_size)
        scales = self.weight_scale[input_ids].to(torch.float32).unsqueeze(-1)
        out = (unpacked * scales).reshape(*input_ids.shape, self.embedding_dim)
        return out.to(dtype=self.weight_scale.dtype)


def count_unique_parameters(model: nn.Module) -> dict[str, int]:
    """Count unique parameters deduplicated by data_ptr() across Qwen3.5/Ornith sections."""
    seen: set[int] = set()
    counts = {"total": 0, "embed_tokens": 0, "lm_head": 0, "visual": 0, "mtp": 0, "text_backbone": 0}
    for name, p in model.named_parameters():
        ptr = p.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        n = int(p.numel())
        counts["total"] += n
        if "embed_tokens" in name or name.startswith("embedding."):
            counts["embed_tokens"] += n
        elif "lm_head" in name:
            counts["lm_head"] += n
        elif "visual." in name or name.startswith("visual"):
            counts["visual"] += n
        elif "mtp." in name or name.startswith("mtp"):
            counts["mtp"] += n
        else:
            counts["text_backbone"] += n
    return counts


def detect_global_attention_layers(model: nn.Module) -> list[int]:
    """Return 0-based indices of full global attention layers in Qwen3.5/Ornith hybrid backbones."""
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    if text_cfg is None:
        return []
    layer_types = getattr(text_cfg, "layer_types", None)
    if layer_types:
        return [idx for idx, lt in enumerate(layer_types) if lt == "full_attention"]
    n_layers = int(getattr(text_cfg, "num_hidden_layers", 0) or 0)
    interval = int(getattr(text_cfg, "full_attention_interval", 4) or 4)
    return [idx for idx in range(n_layers) if (idx + 1) % interval == 0]


def _find_vision_holder(model: nn.Module) -> tuple[nn.Module, str, nn.Module] | None:
    if hasattr(model, "visual") and isinstance(model.visual, nn.Module):
        return model, "visual", model.visual
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "visual") and isinstance(inner.visual, nn.Module):
        return inner, "visual", inner.visual
    return None


def offload_vision_tower(model: nn.Module, *, device: str | torch.device = "cpu") -> int:
    """Move ViT weights to CPU during text-only inference without tricking HF `model.device`."""
    found = _find_vision_holder(model)
    if found is None:
        return 0
    parent, attr, vis = found
    nbytes = sum(p.numel() * p.element_size() for p in vis.parameters())
    vis.to(device=device)
    # Detach from nn.Module._modules so `next(model.parameters()).device` stays on CUDA for `.generate()`
    setattr(parent, attr, None)
    model.__dict__["_lumina_offloaded_visual"] = (parent, attr, vis)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return int(nbytes)


def reload_vision_tower(model: nn.Module, *, device: str | torch.device = "cuda") -> int:
    """Restore ViT weights to GPU for multimodal turns; returns loaded parameter bytes."""
    stashed = model.__dict__.pop("_lumina_offloaded_visual", None)
    if stashed is not None:
        parent, attr, vis = stashed
        vis.to(device=device)
        setattr(parent, attr, vis)
        return int(sum(p.numel() * p.element_size() for p in vis.parameters()))
    found = _find_vision_holder(model)
    if found is None:
        return 0
    _, _, vis = found
    vis.to(device=device)
    return int(sum(p.numel() * p.element_size() for p in vis.parameters()))


def extract_mtp_state_dict(
    model: nn.Module | None = None,
    *,
    raw_checkpoint_dir: str | Path | None = None,
) -> dict[str, torch.Tensor]:
    """Collect all `mtp.*` tensors from a live model or directly from HF safetensors shards."""
    mtp: dict[str, torch.Tensor] = {}
    if model is not None:
        for name, tensor in model.state_dict().items():
            if name.startswith("mtp.") or ".mtp." in name:
                mtp[name] = tensor.detach().cpu().contiguous()
    if not mtp and raw_checkpoint_dir is not None:
        from safetensors.torch import safe_open

        ckpt = Path(raw_checkpoint_dir)
        index_path = ckpt / "model.safetensors.index.json"
        if index_path.is_file():
            wmap = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
            by_shard: dict[str, list[str]] = {}
            for k, shard in wmap.items():
                if k.startswith("mtp.") or ".mtp." in k:
                    by_shard.setdefault(shard, []).append(k)
            for shard, keys in by_shard.items():
                with safe_open(str(ckpt / shard), framework="pt", device="cpu") as sf:
                    for k in keys:
                        mtp[k] = sf.get_tensor(k).contiguous()
        else:
            single = ckpt / "model.safetensors"
            if single.is_file():
                with safe_open(str(single), framework="pt", device="cpu") as sf:
                    for k in sf.keys():
                        if k.startswith("mtp.") or ".mtp." in k:
                            mtp[k] = sf.get_tensor(k).contiguous()
    return mtp


def save_qwen35_checkpoint(
    model: nn.Module,
    save_dir: str | Path,
    *,
    mtp_tensors: dict[str, torch.Tensor] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save model via safetensors `save_model` while explicitly persisting `mtp.*` tensors."""
    from safetensors.torch import save_file, save_model

    out = Path(save_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_model(model, str(out / "model.safetensors"))

    mtp = dict(mtp_tensors) if mtp_tensors is not None else extract_mtp_state_dict(model)
    mtp_file = out / "mtp_head.safetensors"
    if mtp:
        save_file({k: v.detach().cpu().contiguous() for k, v in mtp.items()}, str(mtp_file))

    manifest = {
        "params": count_unique_parameters(model),
        "global_layers": detect_global_attention_layers(model),
        "mtp_tensor_count": len(mtp),
        "mtp_keys": sorted(mtp.keys()),
        "metadata": metadata or {},
    }
    (out / "lumina2_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_qwen35_mtp_tensors(save_dir: str | Path, *, device: str = "cpu") -> dict[str, torch.Tensor]:
    """Load persisted `mtp_head.safetensors` from a Lumina 2 checkpoint directory."""
    from safetensors.torch import load_file

    mtp_file = Path(save_dir) / "mtp_head.safetensors"
    if not mtp_file.is_file():
        return {}
    return load_file(str(mtp_file), device=device)


def write_hf_mtp_sharded_index(save_dir: str | Path) -> dict[str, Any]:
    """Create a zero-copy HF `model.safetensors.index.json` uniting `model.safetensors` + `mtp_head.safetensors`
    and ensure `num_nextn_predict_layers = 1` in `config.json` so `llama.cpp` exports native MTP GGUFs.
    """
    from safetensors import safe_open

    out = Path(save_dir)
    main_file = out / "model.safetensors"
    mtp_file = out / "mtp_head.safetensors"
    if not main_file.is_file() or not mtp_file.is_file():
        raise FileNotFoundError(f"Expected both model.safetensors and mtp_head.safetensors in {out}")

    weight_map: dict[str, str] = {}
    total_size = 0
    for fname in ("model.safetensors", "mtp_head.safetensors"):
        fpath = out / fname
        total_size += fpath.stat().st_size
        with safe_open(str(fpath), framework="pt", device="cpu") as f:
            for k in f.keys():
                weight_map[k] = fname

    index_obj = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    (out / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2), encoding="utf-8")

    cfg_path = out / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(cfg.get("text_config"), dict):
            cfg["text_config"].setdefault("num_nextn_predict_layers", 1)
        else:
            cfg.setdefault("num_nextn_predict_layers", 1)
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    return {"total_keys": len(weight_map), "mtp_keys": sum(1 for k in weight_map if k.startswith("mtp.")), "total_size": total_size}


def quantize_qwen35_lumina_profile(
    model: nn.Module,
    profile: str = "q4",
    *,
    quantize_embed_int4: bool = True,
    lm_head_int8: bool = True,
    protect_linear_attn: bool = False,
    embed_group_size: int = 64,
    int8_group_size: int = 128,
    int4_group_size: int = 32,
    inplace: bool = True,
    use_triton: bool = True,
    sensitivity_mode: str = "mp",
) -> tuple[nn.Module, dict[str, Any]]:
    """Apply Lumina-Q4/Q5/Q6/Q8 to Qwen3.5/Ornith including untied embed_tokens (INT4) and lm_head (INT8)."""
    target, info = quantize_model_profile(
        model,
        profile,
        int8_group_size=int8_group_size,
        int4_group_size=int4_group_size,
        inplace=inplace,
        use_triton=use_triton,
        sensitivity_mode=sensitivity_mode,
        protect_linear_attn=protect_linear_attn,
    )

    embed_bytes = 0
    lm_head_bytes = 0
    if quantize_embed_int4:
        for full_name, mod in list(target.named_modules()):
            if isinstance(mod, nn.Embedding) and full_name.rsplit(".", 1)[-1] == "embed_tokens":
                q_emb = QuantizedEmbeddingINT4.from_embedding(mod, group_size=embed_group_size)
                _set_module_by_name(target, full_name, q_emb)
                embed_bytes += q_emb.weight_memory_bytes()
    if lm_head_int8:
        for full_name, mod in list(target.named_modules()):
            if isinstance(mod, nn.Linear) and full_name.rsplit(".", 1)[-1] == "lm_head":
                if mod.in_features % int8_group_size == 0 or math.gcd(mod.in_features, int8_group_size) > 1:
                    q_head = Int8GroupLinear.from_linear(mod, group_size=int8_group_size, use_triton=use_triton)
                    _set_module_by_name(target, full_name, q_head)
                    lm_head_bytes += q_head.weight_memory_bytes()

    info["embed_int4_bytes"] = embed_bytes
    info["lm_head_int8_bytes"] = lm_head_bytes
    info["total_quant_bytes"] = int(info["quant_weight_bytes"] + embed_bytes + lm_head_bytes)
    return target, info
