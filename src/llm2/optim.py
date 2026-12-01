"""Optimizer and step-indexed LR schedule, independent of backbone and loss."""

import math

import torch


# Polar Express (arXiv:2505.16932) 5-step minimax optimal quintic coefficients for fast orthogonalization.
_POLAR_EXPRESS_COEFFS = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)


def _supports_native_bf16(tensor: torch.Tensor) -> bool:
    if not tensor.is_cuda:
        return False
    major, _ = torch.cuda.get_device_capability(tensor.device)
    return major >= 8 and torch.cuda.is_bf16_supported()


def _zeropower_via_newtonschulz5(
    grad: torch.Tensor,
    steps: int = 5,
    *,
    polar_express: bool = False,
) -> torch.Tensor:
    # C5 fix: only use BF16 on Ampere+ (sm_80+); Turing (sm_75 / T4) and CPU run in FP32.
    x = grad.bfloat16() if _supports_native_bf16(grad) else grad.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.mT
    x = x / (x.norm() + 1e-7)
    if polar_express:
        for i in range(steps):
            a, b, c = _POLAR_EXPRESS_COEFFS[min(i, len(_POLAR_EXPRESS_COEFFS) - 1)]
            aa = x @ x.mT
            x = a * x + (b * aa + c * (aa @ aa)) @ x
    else:
        a, b, c = (3.4445, -4.7750, 2.0315)
        for _ in range(steps):
            aa = x @ x.mT
            x = a * x + (b * aa + c * (aa @ aa)) @ x
    if transposed:
        x = x.mT
    return x.to(dtype=grad.dtype)


class MuonAdamW(torch.optim.Optimizer):
    """Muon (NS/Polar-Express orthogonalized Nesterov, optional NorMuon) on 2D matrices + AdamW elsewhere."""

    def __init__(
        self,
        param_groups,
        *,
        lr: float,
        betas: tuple[float, float],
        eps: float,
        momentum: float = 0.95,
        ns_steps: int = 5,
        polar_express: bool = False,
        normuon: bool = False,
        normuon_beta2: float = 0.95,
    ):
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=0.0,
            momentum=momentum,
            ns_steps=ns_steps,
            polar_express=polar_express,
            normuon=normuon,
            normuon_beta2=normuon_beta2,
            use_muon=False,
        )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            if group.get("use_muon", False):
                momentum = group["momentum"]
                ns_steps = group["ns_steps"]
                polar_express = bool(group.get("polar_express", False))
                normuon = bool(group.get("normuon", False))
                nm_beta2 = float(group.get("normuon_beta2", 0.95))
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = torch.zeros_like(p)
                        state["momentum_buffer"] = buf
                    buf.lerp_(g, 1.0 - momentum)
                    u = g.lerp(buf, momentum)
                    u = _zeropower_via_newtonschulz5(u, steps=ns_steps, polar_express=polar_express)
                    if normuon:
                        # Row-wise adaptive second-moment normalization preserving global Frobenius norm.
                        u_f = u.float()
                        row_v = u_f.pow(2).mean(dim=-1, keepdim=True)
                        v_buf = state.get("normuon_v")
                        if v_buf is None:
                            v_buf = row_v.clone()
                            state["normuon_v"] = v_buf
                        else:
                            v_buf.lerp_(row_v, 1.0 - nm_beta2)
                        u_normed = u_f / (v_buf.sqrt() + 1e-7)
                        # Match original Frobenius norm so LR scale stays directly comparable to Muon.
                        u = (u_normed * (u_f.norm() / (u_normed.norm() + 1e-7))).to(dtype=u.dtype)
                    scale = 0.2 * math.sqrt(max(p.size(0), p.size(1)))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(u, alpha=-lr * scale)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    state["step"] += 1
                    step_idx = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.lerp_(g, 1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    step_size = lr / (1.0 - beta1**step_idx)
                    denom = (exp_avg_sq.sqrt() / math.sqrt(1.0 - beta2**step_idx)).add_(eps)
                    p.add_((exp_avg / denom).to(dtype=p.dtype), alpha=-step_size)
        return loss


_ADAM_ONLY_NAME_TOKENS = ("embed_tokens", "lm_head", "mtp_heads", ".mtp.", "mtp.")
_NEW_ADAPTER_TOKENS = ("lora", "engram", "meta_queries", "attn_res", "canon")


def build_optimizer(model, objective, config):
    seen, muon_params, decay, no_decay = set(), [], [], []
    adam_only = set()
    for owner in (model, objective):
        if owner is None:
            continue
        for attr in ("embedding", "embed_tokens", "lm_head", "mtp_heads", "mtp"):
            sub = getattr(owner, attr, None)
            if sub is not None:
                for p in sub.parameters():
                    adam_only.add(id(p))
        for name, p in owner.named_parameters():
            if any(tok in name for tok in _ADAM_ONLY_NAME_TOKENS):
                adam_only.add(id(p))
    use_muon = getattr(config, "kind", "adamw") == "muon"
    # Optimizer Mismatch guard (arXiv:2605.10468): restrict Muon to new adapters when fine-tuning AdamW donors
    muon_adapters_only = bool(getattr(config, "muon_adapters_only", False))
    for module in (model, objective):
        if module is None:
            continue
        for name, parameter in module.named_parameters():
            if not parameter.requires_grad or id(parameter) in seen:
                continue
            seen.add(id(parameter))
            allow_muon = use_muon and parameter.ndim == 2 and id(parameter) not in adam_only
            if allow_muon and muon_adapters_only:
                allow_muon = any(tok in name.lower() for tok in _NEW_ADAPTER_TOKENS)
            if allow_muon:
                muon_params.append(parameter)
            elif parameter.ndim >= 2:
                decay.append(parameter)
            else:
                no_decay.append(parameter)
    if use_muon:
        groups = []
        if muon_params:
            groups.append({"params": muon_params, "weight_decay": config.weight_decay, "use_muon": True})
        if decay:
            groups.append({"params": decay, "weight_decay": config.weight_decay, "use_muon": False})
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0, "use_muon": False})
        return MuonAdamW(groups, lr=config.lr, betas=(config.beta1, config.beta2), eps=config.eps)
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": config.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=config.lr, betas=(config.beta1, config.beta2), eps=config.eps, foreach=False)


def build_scheduler(optimizer, config):
    def multiplier(completed_steps):
        if completed_steps < config.warmup_steps:
            return (completed_steps + 1) / config.warmup_steps
        progress = min(1.0, (completed_steps - config.warmup_steps) /
                       (config.schedule_steps - config.warmup_steps))
        return config.min_lr_ratio + (1 - config.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)

