"""Numerically stable FP32 KL / OSPD distillation loss (0.0% negative KL even on BF16 logits)."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def stable_kl_div(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    mode: str = "forward",
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact non-negative KL divergence in FP32 log-space (Bregman/logsumexp safe).

    Args:
        student_logits: (..., V)
        teacher_logits: (..., V)
        temperature: softmax temperature T > 0
        mode: 'forward' = KL(P_teacher || P_student), 'reverse' = KL(P_student || P_teacher),
              'ospd' = entropy-adaptive blend between forward and reverse KL.
        mask: optional boolean/float mask of shape (...,)
    """
    t = float(temperature)
    if t <= 0.0:
        raise ValueError("temperature must be positive")
    s_logp = F.log_softmax(student_logits.float() / t, dim=-1)
    t_logp = F.log_softmax(teacher_logits.detach().float() / t, dim=-1)
    s_p = s_logp.exp()
    t_p = t_logp.exp()

    # Exact non-negative token-wise KL in FP32 with clamp_min(0.0) against IEEE rounding
    kl_fwd = (t_p * (t_logp - s_logp)).sum(dim=-1).clamp_min(0.0)
    if mode == "forward":
        kl = kl_fwd
    elif mode == "reverse":
        kl = (s_p * (s_logp - t_logp)).sum(dim=-1).clamp_min(0.0)
    elif mode == "ospd":
        kl_rev = (s_p * (s_logp - t_logp)).sum(dim=-1).clamp_min(0.0)
        # Entropy-adaptive weight: high teacher entropy -> more reverse KL (mode-seeking)
        ent = -(t_p * t_logp).sum(dim=-1)
        w_rev = torch.sigmoid((ent - 1.5) * 0.5).clamp(0.15, 0.85)
        kl = (1.0 - w_rev) * kl_fwd + w_rev * kl_rev
    else:
        raise ValueError(f"Unsupported KL mode: {mode}")

    kl = kl * (t * t)
    if mask is not None:
        m = mask.float()
        return (kl * m).sum() / m.sum().clamp_min(1.0)
    return kl.mean()
