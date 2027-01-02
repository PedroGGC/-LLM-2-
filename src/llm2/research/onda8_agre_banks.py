"""Onda 8 (H2) — AGRE-Offload (Bank S Static Multi-N-gram Host RAM + Async PCIe Prefetch).

Decouples compact reasoning backbone (GPU VRAM) from massive factual n-gram memory (Host RAM):
  - Bank S: H=4 independent causal hashes over (1,2,3)-grams mapping into a host-RAM table
    of M_S entries x engram_dim (0 bytes VRAM for table weights & optimizer state).
  - Training: coalesced torch.unique CPU lookup + GPU bilinear contextual gate with Dropout
    + sparse CPU Adagrad with decoupled weight decay strictly on touched rows.
  - Inference (batch=1): zero-stall async PCIe DMA prefetch launched BEFORE layer 0 on a
    dedicated CUDA copy stream and fused at layer l_inj (hiding CPU+PCIe inside layers 0..l_inj-1).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm2.architectures.engram_offload import _HEAD_PRIMES
from llm2.research.onda8_sandwich import StaticKVCache, TransformerBlock, build_rope_tables
from llm2.research.principia_lab5 import count_unique_params
from llm2.research.principia_primitives import RMSNormFP32


def hash_causal_ngrams(
    tok_cur: torch.Tensor,
    tok_prev1: torch.Tensor,
    tok_prev2: torch.Tensor,
    *,
    num_entries: int,
    num_heads: int = 4,
) -> torch.Tensor:
    """Deterministic causal (1,2,3)-gram hashes on any device (CPU or CUDA). Returns int64 [..., num_heads]."""
    heads = []
    for h in range(num_heads):
        p0, p1, p2 = _HEAD_PRIMES[h]
        # Head 0: unigram+bigram; Heads 1..3: full trigram with distinct primes
        if h == 0:
            val = (tok_cur * p0) ^ (tok_prev1 * p1)
        else:
            val = (tok_cur * p0) ^ (tok_prev1 * p1) ^ (tok_prev2 * p2)
        heads.append((val & 0x7FFFFFFF) % num_entries)
    return torch.stack(heads, dim=-1)


def hash_causal_ngrams_cpu(
    tok_cur: torch.Tensor,
    tok_prev1: torch.Tensor,
    tok_prev2: torch.Tensor,
    *,
    num_entries: int,
    num_heads: int = 4,
) -> torch.Tensor:
    """Backwards-compatible alias for causal (1,2,3)-gram hashing."""
    return hash_causal_ngrams(tok_cur, tok_prev1, tok_prev2, num_entries=num_entries, num_heads=num_heads)


def pack_int2_sym_rows(rows: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack float rows [N, D] (D % 4 == 0) into real 4x2-bit uint8 [N, D//4] + FP16 scales [N, 1].

    Symmetric 4-level grid {-1.5, -0.5, +0.5, +1.5} * scale -> 2-bit codes {0, 1, 2, 3}.
    For N=1M, D=128: 32.0 MiB uint8 + 2.0 MiB fp16 scales = 34.0 MiB total (7.53x smaller than FP16).
    """
    if rows.ndim != 2 or (rows.shape[1] % 4) != 0:
        raise ValueError(f"Expected 2D tensor with D divisible by 4, got {tuple(rows.shape)}")
    rf = rows.detach().float()
    scale = (rf.abs().amax(dim=-1, keepdim=True).clamp_min(eps)) / 1.5
    codes = torch.clamp(torch.round(rf / scale + 1.5), 0.0, 3.0).to(torch.uint8)
    c = codes.view(rows.shape[0], rows.shape[1] // 4, 4)
    packed = c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)
    return packed.contiguous(), scale.to(torch.float16).contiguous()


def unpack_int2_sym_rows(packed: torch.Tensor, scales: torch.Tensor, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Unpack 4x2-bit uint8 [..., D//4] + FP16 scales [..., 1] back to symmetric float values [..., D]."""
    c0 = (packed & 0x03).to(torch.float32) - 1.5
    c1 = ((packed >> 2) & 0x03).to(torch.float32) - 1.5
    c2 = ((packed >> 4) & 0x03).to(torch.float32) - 1.5
    c3 = ((packed >> 6) & 0x03).to(torch.float32) - 1.5
    vals = torch.stack([c0, c1, c2, c3], dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 4)
    return (vals * scales.float()).to(dtype=dtype)


class BankSOffloadTable(nn.Module):
    """Trainable Bank S table living in Host RAM (default) or resident GPU VRAM for fast Modal training.

    When resident_gpu=True, host_table & host_acc are registered as non-persistent buffers so
    `.to(device)` places them in VRAM (zero CPU/PCIe training stall) while keeping `state_dict()`
    and `count_unique_params()` 100% identical to Host-RAM offload mode.
    """

    def __init__(
        self,
        *,
        num_entries: int = 1 << 20,
        engram_dim: int = 128,
        d_model: int = 512,
        d_gate: int = 64,
        num_heads: int = 4,
        dropout: float = 0.15,
        gate_bias_init: float = -4.0,
        pin_for_eval: bool = False,
        resident_gpu: bool = False,
    ) -> None:
        super().__init__()
        self.num_entries = int(num_entries)
        self.engram_dim = int(engram_dim)
        self.d_model = int(d_model)
        self.d_gate = int(d_gate)
        self.num_heads = int(num_heads)
        self.resident_gpu = bool(resident_gpu)

        init_table = torch.randn(self.num_entries, self.engram_dim, dtype=torch.float32) * 0.02
        init_acc = torch.zeros(self.num_entries, self.engram_dim, dtype=torch.float32)
        if self.resident_gpu:
            # Non-persistent buffers: move with .to(device) for GPU training, but keep state_dict portable to offload mode.
            self.register_buffer("host_table", init_table, persistent=False)
            self.register_buffer("host_acc", init_acc, persistent=False)
        else:
            # Plain CPU attributes: never moved to GPU VRAM by .to("cuda").
            self.host_table: torch.Tensor = init_table
            self.host_acc: torch.Tensor = init_acc
        self._eval_table_fp16: torch.Tensor | None = None
        self._eval_table_2bit_packed: torch.Tensor | None = None
        self._eval_table_2bit_scales: torch.Tensor | None = None
        if pin_for_eval and not self.resident_gpu:
            self.prepare_eval_table(use_fp16=torch.cuda.is_available())

        # Tiny GPU-resident contextual fusion head (~0.19M params for d=512, d_e=128, d_g=64)
        self.e_norm = RMSNormFP32(self.engram_dim)
        self.w_up = nn.Linear(self.engram_dim, self.d_model, bias=False)
        self.v_drop = nn.Dropout(p=dropout)
        self.w_q = nn.Linear(self.d_model, self.d_gate, bias=False)
        self.w_k = nn.Linear(self.d_model, self.d_gate, bias=False)
        self.gate_bias = nn.Parameter(torch.tensor(float(gate_bias_init)))

        self._copy_stream: Any = None
        self._pinned_stage: torch.Tensor | None = None
        self._pending_grads: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._last_uniq_idx: torch.Tensor | None = None
        self._last_uniq_gpu: torch.Tensor | None = None
        self.last_gate_mean: float = 0.0
        self.last_gate_std: float = 0.0

    def host_table_bytes(self) -> int:
        if self._eval_table_2bit_packed is not None and self._eval_table_2bit_scales is not None:
            return int(
                self._eval_table_2bit_packed.numel() * self._eval_table_2bit_packed.element_size()
                + self._eval_table_2bit_scales.numel() * self._eval_table_2bit_scales.element_size()
            )
        tbl = self._eval_table_fp16 if self._eval_table_fp16 is not None else self.host_table
        return int(tbl.numel() * tbl.element_size())

    def bank_s_state_dict(self) -> dict[str, torch.Tensor]:
        """Portable CPU checkpoint snapshot of Bank S weights & Adagrad accumulators."""
        return {
            "host_table": self.host_table.detach().to(device="cpu", dtype=torch.float32).clone(),
            "host_acc": self.host_acc.detach().to(device="cpu", dtype=torch.float32).clone(),
        }

    def load_bank_s_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.host_table.copy_(state["host_table"].to(device=self.host_table.device, dtype=self.host_table.dtype))
        self.host_acc.copy_(state["host_acc"].to(device=self.host_acc.device, dtype=self.host_acc.dtype))
        self._eval_table_fp16 = None
        self._eval_table_2bit_packed = None
        self._eval_table_2bit_scales = None

    def prepare_eval_table(self, *, use_fp16: bool = True) -> None:
        t = self.host_table.detach().to(device="cpu", dtype=torch.float16 if use_fp16 else torch.float32).contiguous()
        if torch.cuda.is_available():
            t = t.pin_memory()
        self._eval_table_fp16 = t
        self._eval_table_2bit_packed = None
        self._eval_table_2bit_scales = None

    def prepare_eval_table_2bit(self) -> None:
        """Pack host_table into real 4x2-bit uint8 + FP16 scales in pinned Host RAM (~34 MiB for 1M x 128)."""
        packed, scales = pack_int2_sym_rows(self.host_table.detach().to(device="cpu", dtype=torch.float32))
        if torch.cuda.is_available():
            packed = packed.pin_memory()
            scales = scales.pin_memory()
        self._eval_table_2bit_packed = packed
        self._eval_table_2bit_scales = scales
        self._eval_table_fp16 = None

    def export_to_pinned_host_ram_2bit(self) -> None:
        """Move resident_gpu table to real packed 4x2-bit uint8 pinned Host RAM (0 MiB VRAM, ~34 MiB RAM)."""
        self.export_to_pinned_host_ram(use_fp16=False)
        self.prepare_eval_table_2bit()

    def export_to_pinned_host_ram(self, *, use_fp16: bool = True) -> None:
        """Move a resident_gpu table back to pinned Host RAM for 0-MiB-VRAM batch=1 inference."""
        tbl_cpu = self.host_table.detach().to(device="cpu", dtype=torch.float32).contiguous()
        acc_cpu = self.host_acc.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if "host_table" in self._buffers:
            del self._buffers["host_table"]
        if "host_acc" in self._buffers:
            del self._buffers["host_acc"]
        self._non_persistent_buffers_set.discard("host_table")
        self._non_persistent_buffers_set.discard("host_acc")
        self.resident_gpu = False
        self.host_table = tbl_cpu
        self.host_acc = acc_cpu
        self.clear_pending_grads()
        self.prepare_eval_table(use_fp16=use_fp16)

    def hash_sequence(self, token_ids: torch.Tensor, *, device: torch.device | str | None = None) -> torch.Tensor:
        target_dev = self.host_table.device if device is None else torch.device(device)
        ids = token_ids.detach().to(device=target_dev, dtype=torch.int64)
        prev1 = F.pad(ids[:, :-1], (1, 0), value=0)
        prev2 = F.pad(ids[:, :-2], (2, 0), value=0)
        return hash_causal_ngrams(ids, prev1, prev2, num_entries=self.num_entries, num_heads=self.num_heads)

    def hash_sequence_cpu(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.hash_sequence(token_ids, device="cpu")

    def fetch_sequence(self, token_ids: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Coalesced torch.unique lookup (Host RAM or resident GPU) -> [B, T, engram_dim]."""
        if not (self.training and torch.is_grad_enabled()) and self._eval_table_2bit_packed is not None:
            idx_cpu = self.hash_sequence(token_ids, device="cpu")
            bsz, seqlen, n_h = idx_cpu.shape
            uniq_idx, inv = torch.unique(idx_cpu.reshape(-1), return_inverse=True)
            p_sub = self._eval_table_2bit_packed.index_select(0, uniq_idx)
            s_sub = self._eval_table_2bit_scales.index_select(0, uniq_idx)  # type: ignore[union-attr]
            uniq_tbl = unpack_int2_sym_rows(p_sub, s_sub, dtype=dtype)
            uniq_gpu = uniq_tbl.to(device=device, dtype=dtype, non_blocking=False)
            inv_gpu = inv.to(device=device, non_blocking=False)
            self._last_uniq_idx = None
            self._last_uniq_gpu = None
            return uniq_gpu.index_select(0, inv_gpu).view(bsz, seqlen, n_h, self.engram_dim).mean(dim=2)

        table_dev = self.host_table.device
        idx_tbl = self.hash_sequence(token_ids, device=table_dev)  # [B, T, H]
        bsz, seqlen, n_h = idx_tbl.shape
        uniq_idx, inv = torch.unique(idx_tbl.reshape(-1), return_inverse=True)
        uniq_tbl = self.host_table.index_select(0, uniq_idx)

        uniq_gpu = uniq_tbl.to(device=device, dtype=dtype, non_blocking=False)
        inv_gpu = inv if inv.device == device else inv.to(device=device, non_blocking=False)
        if self.training and torch.is_grad_enabled():
            uniq_gpu = uniq_gpu.detach().requires_grad_(True)
            self._last_uniq_idx = uniq_idx
            self._last_uniq_gpu = uniq_gpu
        else:
            self._last_uniq_idx = None
            self._last_uniq_gpu = None

        gathered = uniq_gpu.index_select(0, inv_gpu).view(bsz, seqlen, n_h, self.engram_dim)
        return gathered.mean(dim=2)

    def capture_microbatch_grad(self) -> None:
        """Call right after loss.backward() to stage coalesced grads onto the table's device (CPU or GPU)."""
        if self._last_uniq_idx is not None and self._last_uniq_gpu is not None and self._last_uniq_gpu.grad is not None:
            table_dev = self.host_table.device
            g_tbl = self._last_uniq_gpu.grad.detach().to(device=table_dev, dtype=torch.float32)
            idx_tbl = self._last_uniq_idx if self._last_uniq_idx.device == table_dev else self._last_uniq_idx.to(table_dev)
            self._pending_grads.append((idx_tbl, g_tbl))
        self._last_uniq_idx = None
        self._last_uniq_gpu = None

    def clear_pending_grads(self) -> None:
        self._pending_grads.clear()
        self._last_uniq_idx = None
        self._last_uniq_gpu = None

    def sparse_adagrad_step(self, *, lr: float = 1.5e-2, weight_decay: float = 0.05, grad_scale: float = 1.0) -> bool:
        """Apply coalesced Adagrad + decoupled weight decay strictly on touched rows (CPU or GPU)."""
        if not self._pending_grads:
            return False
        table_dev = self.host_table.device
        inv_scale = 1.0 / max(1e-12, float(grad_scale))
        all_idx = torch.cat([pair[0] for pair in self._pending_grads], dim=0)
        all_g = torch.cat([pair[1] for pair in self._pending_grads], dim=0) * inv_scale
        self._pending_grads.clear()

        if not torch.isfinite(all_g).all():
            return False

        u_idx, inv = torch.unique(all_idx, return_inverse=True)
        g_sum = torch.zeros((u_idx.numel(), self.engram_dim), device=table_dev, dtype=torch.float32)
        g_sum.index_add_(0, inv, all_g)

        w_sub = self.host_table.index_select(0, u_idx).float()
        acc_sub = self.host_acc.index_select(0, u_idx).float() + g_sum * g_sum
        self.host_acc.index_copy_(0, u_idx, acc_sub.to(dtype=self.host_acc.dtype))
        w_new = w_sub * (1.0 - lr * weight_decay) - lr * g_sum / (acc_sub.sqrt() + 1e-8)
        self.host_table.index_copy_(0, u_idx, w_new.to(dtype=self.host_table.dtype))
        return True

    def prefetch_step_async(
        self,
        tok_cur: int,
        tok_prev1: int,
        tok_prev2: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, Any]:
        """Single-token batch=1 CPU lookup + non-blocking PCIe H2D transfer on dedicated CUDA stream."""
        t0 = torch.tensor([[tok_cur]], dtype=torch.int64)
        t1 = torch.tensor([[tok_prev1]], dtype=torch.int64)
        t2 = torch.tensor([[tok_prev2]], dtype=torch.int64)
        idx = hash_causal_ngrams_cpu(t0, t1, t2, num_entries=self.num_entries, num_heads=self.num_heads).reshape(-1)
        if self._eval_table_2bit_packed is not None and self._eval_table_2bit_scales is not None:
            p_rows = self._eval_table_2bit_packed.index_select(0, idx)
            s_rows = self._eval_table_2bit_scales.index_select(0, idx)
            vec_cpu = unpack_int2_sym_rows(p_rows, s_rows, dtype=torch.float32).mean(dim=0).view(1, 1, self.engram_dim).to(dtype=dtype)
        else:
            src = self._eval_table_fp16 if self._eval_table_fp16 is not None else self.host_table
            # Average H=4 rows on CPU -> transfer only 1 vector [1, 1, engram_dim] (256 bytes in fp16!)
            vec_cpu = src.index_select(0, idx).float().mean(dim=0).view(1, 1, self.engram_dim).to(dtype=dtype)

        if device.type == "cuda":
            if self._copy_stream is None:
                self._copy_stream = torch.cuda.Stream(device=device)
            if (
                self._pinned_stage is None
                or self._pinned_stage.shape != vec_cpu.shape
                or self._pinned_stage.dtype != vec_cpu.dtype
            ):
                self._pinned_stage = torch.empty_like(vec_cpu, pin_memory=True)
            self._pinned_stage.copy_(vec_cpu)
            with torch.cuda.stream(self._copy_stream):
                vec_gpu = self._pinned_stage.to(device=device, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(self._copy_stream)
            return vec_gpu, ev
        return vec_cpu.to(device=device), None

    def fuse_residual(self, hidden: torch.Tensor, e_s: torch.Tensor, *, record_gate_stats: bool = True) -> torch.Tensor:
        """Context-dependent bilinear gate residual fusion into GPU stream."""
        v = self.v_drop(self.w_up(self.e_norm(e_s)))
        q = self.w_q(hidden).float()
        k = self.w_k(v).float()
        logits = (q * k).sum(dim=-1, keepdim=True) / math.sqrt(float(self.d_gate)) + self.gate_bias.float()
        g = torch.sigmoid(logits).to(hidden.dtype)
        if record_gate_stats:
            gd = g.detach().float()
            self.last_gate_mean = float(gd.mean().item())
            self.last_gate_std = float(gd.std(unbiased=False).item())
        return hidden + g * v

    def consume_prefetch(self, hidden: torch.Tensor, handle: tuple[torch.Tensor, Any]) -> torch.Tensor:
        vec_gpu, ev = handle
        if ev is not None and hidden.is_cuda:
            torch.cuda.current_stream(hidden.device).wait_event(ev)
        return self.fuse_residual(hidden, vec_gpu, record_gate_stats=False)


class AGREBankSLM(nn.Module):
    """Compact dense Transformer backbone coupled with Host-RAM Bank S at mid-layer l_inj."""

    def __init__(
        self,
        *,
        vocab_size: int = 50257,
        dim: int = 512,
        n_layers: int = 12,
        n_heads: int = 8,
        hidden_dim: int = 1536,
        inject_layer: int = 6,
        num_entries: int = 1 << 20,
        engram_dim: int = 128,
        d_gate: int = 64,
        dropout: float = 0.15,
        max_seq_len: int = 1024,
        resident_gpu: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.inject_layer = int(inject_layer)
        self.max_seq_len = max_seq_len

        self.embed = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.embed.weight, 0.0, 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(dim, n_heads, hidden_dim, ffn_type="swiglu") for _ in range(n_layers)])
        self.bank_s = BankSOffloadTable(
            num_entries=num_entries,
            engram_dim=engram_dim,
            d_model=dim,
            d_gate=d_gate,
            num_heads=4,
            dropout=dropout,
            gate_bias_init=-4.0,
            resident_gpu=resident_gpu,
        )
        self.final_norm = RMSNormFP32(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

        cos, sin = build_rope_tables(max_seq_len, self.head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    @property
    def num_kv_slots(self) -> int:
        return self.n_layers

    def allocate_kv_cache(self, max_seq_len: int | None = None, *, device: torch.device, dtype: torch.dtype) -> StaticKVCache:
        return StaticKVCache(self.num_kv_slots, self.n_heads, max_seq_len or self.max_seq_len, self.head_dim, device=device, dtype=dtype)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        t = input_ids.shape[1]
        cos = self.rope_cos[:t][None, None, :, :]
        sin = self.rope_sin[:t][None, None, :, :]
        x = self.embed(input_ids)
        e_s = self.bank_s.fetch_sequence(input_ids, device=x.device, dtype=x.dtype)
        for i, blk in enumerate(self.blocks):
            if i == self.inject_layer:
                x = self.bank_s.fuse_residual(x, e_s, record_gate_stats=True)
            x, _ = blk.forward_full(x, cos, sin)
        return self.lm_head(self.final_norm(x))

    def decode_step(
        self,
        token_id_gpu: torch.Tensor,
        tok_cur_int: int,
        tok_prev1_int: int,
        tok_prev2_int: int,
        pos_buf: torch.Tensor,
        kv_cache: StaticKVCache,
    ) -> torch.Tensor:
        """Single-token batch=1 decode overlapping Bank S async PCIe DMA with layers 0..inject_layer-1."""
        x = self.embed(token_id_gpu)
        handle = self.bank_s.prefetch_step_async(
            tok_cur_int, tok_prev1_int, tok_prev2_int, device=x.device, dtype=x.dtype
        )
        cos = self.rope_cos.index_select(0, pos_buf).view(1, 1, 1, -1)
        sin = self.rope_sin.index_select(0, pos_buf).view(1, 1, 1, -1)
        mask = kv_cache.mask_for_pos(pos_buf)
        for i, blk in enumerate(self.blocks):
            if i == self.inject_layer:
                x = self.bank_s.consume_prefetch(x, handle)
            x = blk.decode_step(x, cos, sin, kv_cache.k[i], kv_cache.v[i], pos_buf, mask, update_kv=True)
        return self.lm_head(self.final_norm(x))


__all__ = [
    "AGREBankSLM",
    "BankSOffloadTable",
    "count_unique_params",
    "hash_causal_ngrams",
    "hash_causal_ngrams_cpu",
    "pack_int2_sym_rows",
    "unpack_int2_sym_rows",
]
