"""Fase D — MetaQueryBridge connecting Lumina V1 O(1) recurrent state + GRM visual anchors to Nano Lumina (DiT / VAE 16ch & 3D GIF)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from ..architectures.fractal_delta import FractalDeltaMemory
from ..model import RMSNorm, SwiGLU
from ..research.decode_optimization import SegmentMemoryCache
from .vision_bridge import LuminaMultimodalWrapper


@dataclass
class MetaQueryOutput:
    seq_cond: torch.Tensor  # (B, Q, dit_cond_dim) for image or (B, F, Q, dit_cond_dim) for multi-frame GIF
    pooled_cond: torch.Tensor  # (B, dit_pooled_dim) for DiT AdaLN / timestep conditioning
    query_hidden: torch.Tensor  # (B, Q, d_model) raw hidden states from Lumina V1
    state: object  # FractalDeltaState (fixed O(1) bytes)


class _ConnectorBlock(nn.Module):
    """Pre-norm bidirectional query refinement block with FP32 RMSNorm and SwiGLU."""

    def __init__(self, d_model: int, n_heads: int, norm_eps: float = 1e-6):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.attn_norm = RMSNorm(self.d_model, eps=norm_eps)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ffn_norm = RMSNorm(self.d_model, eps=norm_eps)
        self.ffn = SwiGLU(self.d_model, self.d_model * 2)
        nn.init.normal_(self.qkv.weight, std=0.02)
        nn.init.normal_(self.out_proj.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, q_len, d = x.shape
        h = self.attn_norm(x)
        q, k, v = self.qkv(h).reshape(b, q_len, 3, self.n_heads, self.head_dim).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        x = x + self.out_proj(attn.transpose(1, 2).contiguous().reshape(b, q_len, d))
        x = x + self.ffn(self.ffn_norm(x))
        return x


def _infer_backbone_dims(backbone: nn.Module) -> tuple[int, int, float]:
    """Extract (d_model, n_heads, norm_eps) from FractalDeltaMemory or HF/Qwen3.5 models."""
    cfg = getattr(backbone, "config", None)
    if cfg is None:
        raise ValueError("MetaQueryBridge requires a backbone with a `.config` attribute")
    text_cfg = getattr(cfg, "text_config", cfg)
    d = getattr(text_cfg, "d_model", None) or getattr(text_cfg, "hidden_size", None)
    heads = getattr(text_cfg, "n_heads", None) or getattr(text_cfg, "num_attention_heads", None)
    eps = getattr(text_cfg, "norm_eps", None) or getattr(text_cfg, "rms_norm_eps", 1e-6)
    if d is None or heads is None:
        raise ValueError("Backbone config must define d_model/hidden_size and n_heads/num_attention_heads")
    return int(d), int(heads), float(eps)


def _infer_embedding_dtype(backbone: nn.Module, fallback: torch.dtype) -> torch.dtype:
    emb = getattr(backbone, "embedding", None)
    if emb is not None and hasattr(emb, "weight"):
        return emb.weight.dtype
    get_in = getattr(backbone, "get_input_embeddings", None)
    if callable(get_in):
        in_emb = get_in()
        if in_emb is not None and hasattr(in_emb, "weight"):
            return in_emb.weight.dtype
    return fallback


class MetaQueryBridge(nn.Module):
    """Learnable MetaQuery tokens + 2-layer connector bridging Lumina V1/V2 backbones to Nano Lumina DiT."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        num_queries: int = 64,
        dit_cond_dim: int = 2048,
        dit_pooled_dim: int = 768,
        connector_layers: int = 2,
        max_frames: int = 32,
        grm_alpha: float = 0.25,
    ):
        super().__init__()
        if num_queries < 1 or dit_cond_dim < 1 or dit_pooled_dim < 1 or max_frames < 1:
            raise ValueError("num_queries, dit_cond_dim, dit_pooled_dim, and max_frames must be positive")
        self.backbone = backbone
        self._is_fractal = isinstance(backbone, FractalDeltaMemory)
        d, heads, eps = _infer_backbone_dims(backbone)

        self.num_queries = int(num_queries)
        self.dit_cond_dim = int(dit_cond_dim)
        self.dit_pooled_dim = int(dit_pooled_dim)
        self.max_frames = int(max_frames)
        self.grm_alpha = float(grm_alpha)

        self.meta_queries = nn.Parameter(torch.empty(1, self.num_queries, d))
        self.temporal_frame_emb = nn.Parameter(torch.zeros(self.max_frames, d))
        nn.init.normal_(self.meta_queries, std=0.02)
        nn.init.normal_(self.temporal_frame_emb, std=0.01)

        self.blocks = nn.ModuleList([_ConnectorBlock(d, heads, norm_eps=eps) for _ in range(connector_layers)])
        self.final_norm = RMSNorm(d, eps=eps)
        self.seq_proj = nn.Linear(d, self.dit_cond_dim, bias=False)
        self.pool_proj = nn.Linear(d, self.dit_pooled_dim, bias=False)
        nn.init.normal_(self.seq_proj.weight, std=0.02)
        nn.init.normal_(self.pool_proj.weight, std=0.02)

    def freeze_backbone_for_metaquery(self, wrapper: LuminaMultimodalWrapper | None = None) -> dict[str, int]:
        """Freeze Lumina V1 backbone (and vision wrapper if provided), leaving only MetaQuery + Connector trainable."""
        self.backbone.requires_grad_(False)
        if wrapper is not None:
            wrapper.requires_grad_(False)
        self.meta_queries.requires_grad_(True)
        self.temporal_frame_emb.requires_grad_(True)
        self.blocks.requires_grad_(True)
        self.final_norm.requires_grad_(True)
        self.seq_proj.requires_grad_(True)
        self.pool_proj.requires_grad_(True)

        all_params = list(self.parameters()) + (list(wrapper.parameters()) if wrapper is not None else [])
        trainable = sum(p.numel() for p in {p.data_ptr(): p for p in all_params if p.requires_grad}.values())
        frozen = sum(p.numel() for p in {p.data_ptr(): p for p in all_params if not p.requires_grad}.values())
        return {"trainable_params": trainable, "frozen_params": frozen}

    def forward(
        self,
        *,
        prompt_ids: torch.Tensor | None = None,
        images: Sequence[torch.Tensor] | None = None,
        wrapper: LuminaMultimodalWrapper | None = None,
        state=None,
        grm_cache: SegmentMemoryCache | None = None,
        num_frames: int = 1,
    ) -> MetaQueryOutput:
        """Run prompt (+ optional reference images) into O(1) state, then read out Q MetaQuery tokens for DiT/GIF generation."""
        if not 1 <= int(num_frames) <= self.max_frames:
            raise ValueError(f"num_frames must be in 1..{self.max_frames}")
        cur_state = state
        b = 1
        target_dtype = self.meta_queries.dtype

        if self._is_fractal:
            if prompt_ids is not None:
                if prompt_ids.ndim != 2:
                    raise ValueError("prompt_ids must have shape (B, T)")
                b = prompt_ids.shape[0]
                if images and wrapper is not None:
                    if b != 1:
                        raise ValueError("multimodal prefill with images requires batch=1")
                    _, _, cur_state = wrapper.prefill_multimodal(
                        images=images,
                        prompt_ids=prompt_ids,
                        grm_cache=grm_cache,
                    )
                else:
                    out_p = self.backbone(prompt_ids, state=cur_state, return_logits=False)
                    cur_state = out_p.state
            elif cur_state is not None:
                b = cur_state.levels[0].memory.shape[0]

            queries = self.meta_queries.to(dtype=_infer_embedding_dtype(self.backbone, target_dtype)).expand(b, -1, -1)
            out_q = self.backbone(inputs_embeds=queries, state=cur_state, return_logits=False)
            q_hidden = out_q.hidden_states  # (B, Q, d_model)
            next_state = out_q.state
        else:
            if prompt_ids is not None:
                if prompt_ids.ndim != 2:
                    raise ValueError("prompt_ids must have shape (B, T)")
                b = prompt_ids.shape[0]
                out_p = self.backbone(input_ids=prompt_ids, past_key_values=cur_state, use_cache=True)
                cur_state = getattr(out_p, "past_key_values", None)
            emb_dtype = _infer_embedding_dtype(self.backbone, target_dtype)
            queries = self.meta_queries.to(dtype=emb_dtype).expand(b, -1, -1)
            out_q = self.backbone(
                inputs_embeds=queries,
                past_key_values=cur_state,
                use_cache=True,
                output_hidden_states=True,
            )
            q_hidden = out_q.hidden_states[-1]
            next_state = getattr(out_q, "past_key_values", None)

        if self._is_fractal and grm_cache is not None and len(grm_cache._grm_segments) > 0 and self.grm_alpha > 0.0:
            grm_delta, _ = grm_cache.query_grm_readout(q_hidden, model=self.backbone, top_k=2, temperature=0.5)
            q_hidden = q_hidden + self.grm_alpha * grm_delta.to(dtype=q_hidden.dtype)

        h = q_hidden.to(dtype=target_dtype)
        for blk in self.blocks:
            h = blk(h)
        h_norm = self.final_norm(h)
        pooled = self.pool_proj(h_norm.mean(dim=1))

        if num_frames == 1:
            seq_cond = self.seq_proj(h_norm)  # (B, Q, dit_cond_dim)
        else:
            # Broadcast temporal frame embeddings across F frames -> (B, F, Q, dit_cond_dim) for VAE 3D / animated GIF DiT
            t_emb = self.temporal_frame_emb[:num_frames].to(dtype=h_norm.dtype)[None, :, None, :]  # (1, F, 1, d_model)
            h_frames = self.final_norm(h_norm.unsqueeze(1) + t_emb)  # (B, F, Q, d_model)
            seq_cond = self.seq_proj(h_frames)

        return MetaQueryOutput(
            seq_cond=seq_cond,
            pooled_cond=pooled,
            query_hidden=q_hidden,
            state=next_state,
        )


def lejepa_sigreg_loss(
    embeddings: torch.Tensor,
    *,
    num_slices: int = 32,
    t_grid: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0),
) -> torch.Tensor:
    """Isotropic Gaussian regularizer (LeJEPA / SIGReg Epps-Pulley sliced test, arXiv:2511.08544).

    Prevents representation collapse in MetaQueryBridge without needing EMA teachers or stop-grad tricks.
    """
    z = embeddings.float().reshape(-1, embeddings.shape[-1])
    if z.shape[0] < 4:
        return z.new_zeros(())
    # Normalize per-feature mean/std softly before random 1D projections
    z = (z - z.mean(dim=0, keepdim=True)) / z.std(dim=0, keepdim=True).clamp_min(1e-4)
    d = z.shape[-1]
    proj = torch.randn(d, int(num_slices), device=z.device, dtype=torch.float32)
    proj = F.normalize(proj, dim=0)
    u = z @ proj  # (N, S)
    loss = z.new_zeros(())
    for t in t_grid:
        tf = float(t)
        emp_cos = torch.cos(tf * u).mean(dim=0)
        emp_sin = torch.sin(tf * u).mean(dim=0)
        target_cos = math.exp(-0.5 * tf * tf)
        loss = loss + ((emp_cos - target_cos).pow(2) + emp_sin.pow(2)).mean()
    return loss / max(len(t_grid), 1)


def compute_metaquery_alignment_loss(
    output: MetaQueryOutput,
    target_seq_cond: torch.Tensor,
    target_pooled_cond: torch.Tensor | None = None,
    *,
    cosine_weight: float = 0.5,
    sigreg_weight: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """FP32 alignment loss matching MetaQuery outputs to target DiT / Anima 2B conditioning latents."""
    pred_s = output.seq_cond.float()
    targ_s = target_seq_cond.detach().float()
    if pred_s.shape != targ_s.shape:
        raise ValueError(f"seq_cond shape mismatch: {pred_s.shape} != {targ_s.shape}")
    mse_s = F.mse_loss(pred_s, targ_s)
    cos_s = 1.0 - F.cosine_similarity(pred_s, targ_s, dim=-1, eps=1e-6).mean()
    total = mse_s + float(cosine_weight) * cos_s
    metrics = {"seq_mse": float(mse_s.detach().item()), "seq_cos_dist": float(cos_s.detach().item())}

    if sigreg_weight > 0.0:
        sr = lejepa_sigreg_loss(pred_s)
        total = total + float(sigreg_weight) * sr
        metrics["sigreg"] = float(sr.detach().item())

    if target_pooled_cond is not None:
        pred_p = output.pooled_cond.float()
        targ_p = target_pooled_cond.detach().float()
        if pred_p.shape != targ_p.shape:
            raise ValueError(f"pooled_cond shape mismatch: {pred_p.shape} != {targ_p.shape}")
        mse_p = F.mse_loss(pred_p, targ_p)
        total = total + 0.5 * mse_p
        metrics["pooled_mse"] = float(mse_p.detach().item())

    metrics["total_loss"] = float(total.detach().item())
    return total, metrics
