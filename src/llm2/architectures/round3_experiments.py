"""Round 3 (Trilha II) experimental modules for 50M FP32 pre-training probes on Tesla T4:
- E5: mHC-lite (Birkhoff doubly-stochastic residual streams) + Post-SDPA Gated Attention + Canon causal Conv1D
- E6: Tested directly via MuonAdamW(polar_express=True, normuon=True) in llm2.optim
- E7: Native ReLU^2 FFN (exact sparsity tracking) + Log-Linear Fenwick multi-scale causal memory + 2 KV heads
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..model import RMSNorm


class CanonConv1D(nn.Module):
    """Causal depthwise Conv1D (k=4) mixing local tokens before attention/FFN (arXiv:2512.17351)."""

    def __init__(self, dim: int, kernel_size: int = 4):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.conv = nn.Conv1d(dim, dim, kernel_size=self.kernel_size, groups=dim, bias=True)
        # Initialize near identity (last causal tap = 1.0, others = 0.0) for stable start.
        nn.init.zeros_(self.conv.weight)
        with torch.no_grad():
            self.conv.weight[:, 0, -1] = 1.0
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        xt = x.transpose(1, 2)
        xt = F.pad(xt, (self.kernel_size - 1, 0))
        return self.conv(xt).transpose(1, 2)


class MHCLiteMixer(nn.Module):
    """Birkhoff doubly-stochastic hyper-connection mixer over `n_streams` residual lanes (arXiv:2601.05732).

    Uses a convex combination of exact cyclic permutation matrices (guaranteed doubly-stochastic,
    spectral norm <= 1 without Sinkhorn iterations).
    """

    def __init__(self, d_model: int, n_streams: int = 4):
        super().__init__()
        self.n_streams = int(n_streams)
        # Learnable logits over cyclic shifts 0..n_streams-1; shift 0 (identity) initialized dominant.
        logits = torch.zeros(self.n_streams)
        logits[0] = 3.0
        self.mix_logits = nn.Parameter(logits)
        self.read_logits = nn.Parameter(torch.zeros(self.n_streams))
        self.write_logits = nn.Parameter(torch.zeros(self.n_streams))
        self.norm = RMSNorm(d_model)

    def read(self, streams: torch.Tensor) -> torch.Tensor:
        # streams: [B, T, S, D] -> [B, T, D]
        w = torch.softmax(self.read_logits, dim=0)
        return self.norm(torch.einsum("s,btsd->btd", w, streams))

    def mix_and_write(self, streams: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        # Convex combination of cyclic shifts -> exact doubly-stochastic transition matrix.
        probs = torch.softmax(self.mix_logits, dim=0)
        mixed = torch.zeros_like(streams)
        for shift in range(self.n_streams):
            mixed = mixed + probs[shift] * torch.roll(streams, shifts=shift, dims=2)
        w_write = torch.softmax(self.write_logits, dim=0)
        return mixed + w_write.view(1, 1, self.n_streams, 1) * delta.unsqueeze(2)


class GatedCausalGQAAttention(nn.Module):
    """Causal GQA with optional Post-SDPA sigmoid gate (arXiv:2505.06708) and Canon local conv."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        *,
        use_post_sdpa_gate: bool = False,
        use_canon_conv: bool = False,
    ):
        super().__init__()
        assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = d_model // n_heads
        self.use_post_sdpa_gate = bool(use_post_sdpa_gate)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.canon = CanonConv1D(d_model) if use_canon_conv else None
        self.out_gate = nn.Linear(d_model, d_model, bias=True) if use_post_sdpa_gate else None
        if self.out_gate is not None:
            nn.init.zeros_(self.out_gate.weight)
            nn.init.constant_(self.out_gate.bias, 2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        x_in = self.canon(x) if self.canon is not None else x
        q = self.q_proj(x_in).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x_in).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x_in).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        if self.out_gate is not None:
            out = out * torch.sigmoid(self.out_gate(x_in))
        return self.o_proj(out)


class LogLinearFenwickMixer(nn.Module):
    """E7: Causal Log-Linear Fenwick multi-scale associative memory (arXiv:2506.04761).

    Aggregates causal K^T V memory across dyadic exponentially decaying time constants
    (lambda_l = 1 - 2^{-(l+1)}) with learned per-token scale routing, strictly causal.
    """

    def __init__(self, d_model: int, n_heads: int, n_scales: int = 5):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.n_scales = int(n_scales)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.scale_proj = nn.Linear(d_model, n_heads * n_scales, bias=True)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        # Dyadic log-spaced retention factors (half-lives ~ 2, 4, 8, 16, 32+ tokens).
        decays = torch.tensor([1.0 - 2.0 ** (-(l + 1)) for l in range(n_scales)], dtype=torch.float32)
        self.register_buffer("log_decays", torch.log(decays.clamp(1e-4, 0.9999)), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, hd = self.n_heads, self.head_dim
        q = F.silu(self.q_proj(x)).view(B, T, H, hd).transpose(1, 2)  # [B, H, T, hd]
        k = F.silu(self.k_proj(x)).view(B, T, H, hd).transpose(1, 2)
        k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
        v = self.v_proj(x).view(B, T, H, hd).transpose(1, 2)
        scale_w = torch.softmax(self.scale_proj(x).view(B, T, H, self.n_scales), dim=-1)  # [B, T, H, L]

        # Build exact causal multi-scale decay kernel: M[l, i, j] = exp(log_decay[l] * (i - j)) for i >= j.
        idx = torch.arange(T, device=x.device)
        dist = (idx[:, None] - idx[None, :]).clamp(min=0).to(torch.float32)
        causal = idx[:, None] >= idx[None, :]
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(hd)  # [B, H, T, T]

        out = torch.zeros_like(v, dtype=torch.float32)
        for l in range(self.n_scales):
            decay_mat = torch.where(causal, torch.exp(self.log_decays[l] * dist), torch.zeros_like(dist))
            attn_l = scores * decay_mat.unsqueeze(0).unsqueeze(0)
            y_l = torch.matmul(attn_l, v.float())  # [B, H, T, hd]
            w_l = scale_w[:, :, :, l].transpose(1, 2).unsqueeze(-1)  # [B, H, T, 1]
            out = out + w_l * y_l
        out = out.transpose(1, 2).contiguous().view(B, T, D).to(x.dtype)
        return self.o_proj(out)


class ConfigurableFFN(nn.Module):
    """SwiGLU or native ReLU^2 FFN with exact activation zero-sparsity meter."""

    def __init__(self, d_model: int, hidden_dim: int, activation: str = "silu"):
        super().__init__()
        self.activation = activation
        if activation == "silu":
            self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
            self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
            self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)
        elif activation == "relu2":
            # Match parameter count of SwiGLU (3*D*H) by using 1.5x hidden_dim in 2-matrix ReLU^2 FFN.
            h_eq = int((3 * hidden_dim) // 2)
            self.up_proj = nn.Linear(d_model, h_eq, bias=False)
            self.down_proj = nn.Linear(h_eq, d_model, bias=False)
            self.gate_proj = None
        else:
            raise ValueError(f"Unknown activation: {activation}")
        self.last_zero_frac: float = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation == "silu":
            h = F.silu(self.gate_proj(x)) * self.up_proj(x)
        else:
            h = F.relu(self.up_proj(x)).pow(2)
        with torch.no_grad():
            self.last_zero_frac = float((h == 0).float().mean().item())
        return self.down_proj(h)


class Round3Block(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        hidden_dim: int,
        *,
        use_mhc: bool = False,
        n_streams: int = 4,
        use_post_sdpa_gate: bool = False,
        use_canon_conv: bool = False,
        use_fenwick: bool = False,
        activation: str = "silu",
    ):
        super().__init__()
        self.use_mhc = bool(use_mhc)
        self.mixer = (
            LogLinearFenwickMixer(d_model, n_heads)
            if use_fenwick
            else GatedCausalGQAAttention(
                d_model,
                n_heads,
                n_kv_heads,
                use_post_sdpa_gate=use_post_sdpa_gate,
                use_canon_conv=use_canon_conv,
            )
        )
        self.ffn = ConfigurableFFN(d_model, hidden_dim, activation=activation)
        if self.use_mhc:
            self.mhc_attn = MHCLiteMixer(d_model, n_streams=n_streams)
            self.mhc_ffn = MHCLiteMixer(d_model, n_streams=n_streams)
        else:
            self.norm1 = RMSNorm(d_model)
            self.norm2 = RMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_mhc:
            x = self.mhc_attn.mix_and_write(x, self.mixer(self.mhc_attn.read(x)))
            x = self.mhc_ffn.mix_and_write(x, self.ffn(self.mhc_ffn.read(x)))
            return x
        x = x + self.mixer(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class Round3MiniLM(nn.Module):
    """Configurable ~25M-50M causal LM for clean FP32 A/B probes of E5, E6, and E7."""

    def __init__(
        self,
        vocab_size: int = 4096,
        d_model: int = 512,
        n_layers: int = 8,
        n_heads: int = 8,
        n_kv_heads: int = 8,
        hidden_dim: int = 1376,
        *,
        use_mhc: bool = False,
        n_streams: int = 4,
        use_post_sdpa_gate: bool = False,
        use_canon_conv: bool = False,
        fenwick_stride: int = 0,
        activation: str = "silu",
    ):
        super().__init__()
        self.use_mhc = bool(use_mhc)
        self.n_streams = int(n_streams)
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [
                Round3Block(
                    d_model,
                    n_heads,
                    n_kv_heads,
                    hidden_dim,
                    use_mhc=use_mhc,
                    n_streams=n_streams,
                    use_post_sdpa_gate=use_post_sdpa_gate,
                    use_canon_conv=use_canon_conv,
                    use_fenwick=(fenwick_stride > 0 and ((i + 1) % fenwick_stride != 0)),
                    activation=activation,
                )
                for i in range(n_layers)
            ]
        )
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight

    def mean_ffn_zero_frac(self) -> float:
        return sum(b.ffn.last_zero_frac for b in self.blocks) / max(1, len(self.blocks))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embedding(input_ids)
        if self.use_mhc:
            h = h.unsqueeze(2).expand(-1, -1, self.n_streams, -1).contiguous()
        for blk in self.blocks:
            h = blk(h)
        if self.use_mhc:
            h = h.mean(dim=2)
        return self.lm_head(self.norm_f(h))
