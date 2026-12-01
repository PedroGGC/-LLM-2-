"""#7 Engram GPU/CPU offload table (pinned host RAM with async PCIe transfer) and L4 2:4 semi-structured sparsity helper."""

from __future__ import annotations

import time

import torch
from torch import nn
from torch.nn import functional as F


_HEAD_PRIMES = (
    (1315423911, 2654435761, 2246822519),
    (3266489917, 668265263, 374761393),
    (1640531527, 2166136261, 16777619),
    (2971215073, 19349663, 83492791),
)


class EngramTableCPU(nn.Module):
    """Static N-gram / factual memory table resident in pinned host CPU RAM (0 bytes VRAM for table weights).

    Supports C4 upgrades:
    - Canonical token-ID remapping (case/whitespace normalization table on CPU)
    - Multi-head causal 2-gram + 3-gram hashing (`num_heads >= 1`) to suppress collisions
    - Async PCIe DMA prefetch on a dedicated CUDA copy stream (`prefetch_async` / `consume_prefetch`)
    """

    def __init__(
        self,
        num_entries: int,
        engram_dim: int,
        d_model: int,
        *,
        pin_memory: bool = True,
        dtype: torch.dtype = torch.float16,
        num_heads: int = 1,
        use_trigram: bool = False,
        canonical_map: torch.Tensor | None = None,
        contextual_gate: bool = False,
        conv_kernel_size: int = 4,
    ):
        super().__init__()
        if num_entries < 16 or engram_dim < 8:
            raise ValueError("EngramTableCPU requires num_entries >= 16 and engram_dim >= 8")
        if num_heads < 1 or num_heads > len(_HEAD_PRIMES):
            raise ValueError(f"num_heads must be in [1, {len(_HEAD_PRIMES)}]")
        self.num_entries = int(num_entries)
        self.engram_dim = int(engram_dim)
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.use_trigram = bool(use_trigram)
        self.contextual_gate = bool(contextual_gate)
        self.conv_kernel_size = int(conv_kernel_size)
        self.canonical_map = (
            canonical_map.detach().to(device="cpu", dtype=torch.int64) if canonical_map is not None else None
        )
        # Keep the massive table off-GPU in host RAM (not registered as a GPU parameter/buffer).
        table = torch.randn(self.num_entries, self.engram_dim, dtype=torch.float32) * 0.02
        table = table.to(dtype=dtype)
        if pin_memory and torch.cuda.is_available():
            table = table.pin_memory()
        self.host_table = table
        self.proj = nn.Linear(self.engram_dim, self.d_model, bias=False)
        self.gate = nn.Linear(self.d_model, 1, bias=True)
        if self.contextual_gate:
            self.key_proj = nn.Linear(self.engram_dim, self.d_model, bias=False)
            self.causal_conv = nn.Conv1d(
                self.d_model, self.d_model, kernel_size=self.conv_kernel_size, groups=self.d_model, bias=False
            )
            # Zero-init proj for exact Step-0 identity over pretrained backbones
            nn.init.zeros_(self.proj.weight)
            nn.init.normal_(self.key_proj.weight, std=0.02)
        else:
            self.key_proj = None
            self.causal_conv = None
            nn.init.normal_(self.proj.weight, std=0.02)
        nn.init.constant_(self.gate.bias, -2.0)
        self._copy_stream = None
        self._pinned_stage: torch.Tensor | None = None

    def host_table_bytes(self) -> int:
        return int(self.host_table.numel() * self.host_table.element_size())

    def gpu_param_bytes(self) -> int:
        return int(sum(p.numel() * p.element_size() for p in self.parameters()))

    def _canonicalize(self, ids_cpu: torch.Tensor) -> torch.Tensor:
        if self.canonical_map is None:
            return ids_cpu
        clamped = ids_cpu.clamp(0, self.canonical_map.numel() - 1)
        return self.canonical_map[clamped]

    def hash_ngrams(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Deterministic causal bigram/trigram hash indices in [0, num_entries).
        Returns [B, T] when num_heads==1, or [B, T, num_heads] when num_heads>1.
        """
        ids_cpu = self._canonicalize(token_ids.detach().to(device="cpu", dtype=torch.int64))
        prev1 = F.pad(ids_cpu[:, :-1], (1, 0), value=0)
        prev2 = F.pad(ids_cpu[:, :-2], (2, 0), value=0) if self.use_trigram else None
        heads = []
        for h in range(self.num_heads):
            p0, p1, p2 = _HEAD_PRIMES[h]
            val = (ids_cpu * p0) ^ (prev1 * p1)
            if prev2 is not None:
                val = val ^ (prev2 * p2)
            heads.append((val & 0x7FFFFFFF) % self.num_entries)
        return heads[0] if self.num_heads == 1 else torch.stack(heads, dim=-1)

    def _lookup_cpu(self, token_ids: torch.Tensor) -> torch.Tensor:
        idx_cpu = self.hash_ngrams(token_ids)
        fetched = F.embedding(idx_cpu, self.host_table)
        if self.num_heads > 1:
            fetched = fetched.mean(dim=-2)
        return fetched

    def prefetch_async(self, token_ids: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, object | None]:
        """Lookup on CPU into a pre-allocated pinned staging buffer and issue async PCIe H2D copy."""
        fetched_cpu = self._lookup_cpu(token_ids)
        proj_dtype = self.proj.weight.dtype
        if device.type == "cuda":
            if self._copy_stream is None:
                self._copy_stream = torch.cuda.Stream(device=device)
            # Reuse pre-allocated pinned staging buffer to avoid per-token pin_memory() page-lock syscalls.
            if (
                self._pinned_stage is None
                or self._pinned_stage.shape != fetched_cpu.shape
                or self._pinned_stage.dtype != fetched_cpu.dtype
            ):
                self._pinned_stage = torch.empty_like(fetched_cpu, pin_memory=True)
            self._pinned_stage.copy_(fetched_cpu)
            with torch.cuda.stream(self._copy_stream):
                fetched_gpu = self._pinned_stage.to(device=device, dtype=proj_dtype, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(self._copy_stream)
            return fetched_gpu, ev
        return fetched_cpu.to(device=device, dtype=proj_dtype), None

    def consume_prefetch(self, hidden: torch.Tensor, handle: tuple[torch.Tensor, object | None]) -> torch.Tensor:
        """Wait on prefetch event (zero CPU stall) and fuse into GPU residual stream."""
        fetched_gpu, ev = handle
        if ev is not None and hidden.device.type == "cuda":
            torch.cuda.current_stream(hidden.device).wait_event(ev)
        projected = self.proj(fetched_gpu)
        if self.contextual_gate and self.key_proj is not None and self.causal_conv is not None:
            # DeepSeek Engram contextual gate: sigmoid(RMSNorm(h)^T RMSNorm(W_k e) / sqrt(d))
            h_f = hidden.float()
            k_f = self.key_proj(fetched_gpu).float()
            h_n = h_f * h_f.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
            k_n = k_f * k_f.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
            alpha = torch.sigmoid((h_n * k_n).sum(dim=-1, keepdim=True) / (self.d_model**0.5))
            gated = (alpha * projected.float()).to(dtype=self.causal_conv.weight.dtype)
            # Strictly causal depthwise Conv1D over sequence dimension
            t_len = gated.shape[1]
            conv_in = F.pad(gated.transpose(1, 2), (self.conv_kernel_size - 1, 0))
            conv_out = self.causal_conv(conv_in)[..., :t_len].transpose(1, 2)
            return hidden + (gated + conv_out).to(hidden.dtype)
        alpha = torch.sigmoid(self.gate(hidden.to(self.gate.weight.dtype)))
        return hidden + (alpha * projected).to(hidden.dtype)

    def save_engram(self, path: str) -> None:
        """Persist host_table + canonical_map + GPU adapter weights cleanly in safetensors."""
        from safetensors.torch import save_file

        tensors = {f"adapter.{k}": v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        tensors["host_table"] = self.host_table.detach().cpu().contiguous()
        if self.canonical_map is not None:
            tensors["canonical_map"] = self.canonical_map.detach().cpu().contiguous()
        save_file(tensors, str(path))

    def load_engram(self, path: str) -> None:
        """Restore host_table + canonical_map + GPU adapter weights from safetensors."""
        from safetensors.torch import load_file

        tensors = load_file(str(path), device="cpu")
        self.host_table.copy_(tensors["host_table"].to(dtype=self.host_table.dtype))
        if "canonical_map" in tensors:
            self.canonical_map = tensors["canonical_map"].to(dtype=torch.int64)
        adapter_sd = {k[len("adapter.") :]: v for k, v in tensors.items() if k.startswith("adapter.")}
        self.load_state_dict(adapter_sd, strict=True)

    def forward(self, hidden: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        handle = self.prefetch_async(token_ids, hidden.device)
        return self.consume_prefetch(hidden, handle)


def attach_engram_l0_to_l2(
    layers: nn.ModuleList,
    engram: EngramTableCPU,
    token_id_provider,
    *,
    prefetch_layer: int = 0,
    consume_layer: int = 2,
) -> list:
    """Overlap PCIe H2D transfer across layers [prefetch_layer .. consume_layer] via forward hooks."""
    state: dict[str, object] = {"handle": None}

    def _pre_l0(_mod, inputs):
        ids = token_id_provider()
        if ids is not None:
            dev = inputs[0].device if isinstance(inputs, tuple) and len(inputs) > 0 else torch.device("cpu")
            state["handle"] = engram.prefetch_async(ids, dev)

    def _post_l2(_mod, _inputs, output):
        h = state["handle"]
        state["handle"] = None
        if h is None:
            return output
        if isinstance(output, tuple):
            return (engram.consume_prefetch(output[0], h),) + output[1:]
        return engram.consume_prefetch(output, h)

    return [
        layers[prefetch_layer].register_forward_pre_hook(_pre_l0),
        layers[consume_layer].register_forward_hook(_post_l2),
    ]


def benchmark_semi_structured_24(
    in_features: int,
    out_features: int,
    m_rows: int,
    device: torch.device,
    *,
    iters: int = 100,
) -> dict:
    """Measure native 2:4 semi-structured Tensor Core speedup vs Dense BF16 on CUDA."""
    if device.type != "cuda":
        return {"supported": False, "reason": "non_cuda"}
    try:
        from torch.sparse import to_sparse_semi_structured
    except Exception as exc:
        return {"supported": False, "reason": str(exc)}

    torch.manual_seed(42)
    x = torch.randn(m_rows, in_features, device=device, dtype=torch.bfloat16)
    w = torch.randn(out_features, in_features, device=device, dtype=torch.bfloat16) * 0.02
    # Enforce exact 2:4 sparsity pattern (zero smallest 2 of every 4 contiguous weights)
    w_4 = w.view(out_features, in_features // 4, 4)
    topk_idx = w_4.abs().topk(2, dim=-1).indices
    mask = torch.zeros_like(w_4, dtype=torch.bool).scatter_(-1, topk_idx, True)
    w_pruned = (w_4 * mask).view(out_features, in_features).contiguous()

    try:
        w_sparse = to_sparse_semi_structured(w_pruned)
        # Warmup & check support on current GPU/cuSPARSELt
        with torch.inference_mode():
            for _ in range(15):
                _ = F.linear(x, w_pruned)
                _ = F.linear(x, w_sparse)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = F.linear(x, w_pruned)
            torch.cuda.synchronize(device)
            dense_us = ((time.perf_counter() - t0) / iters) * 1e6

            t1 = time.perf_counter()
            for _ in range(iters):
                _ = F.linear(x, w_sparse)
            torch.cuda.synchronize(device)
            sparse_us = ((time.perf_counter() - t1) / iters) * 1e6
        return {
            "supported": True,
            "shape": [m_rows, in_features, out_features],
            "dense_bf16_us": round(dense_us, 1),
            "sparse_24_us": round(sparse_us, 1),
            "speedup": round(dense_us / max(sparse_us, 1e-6), 2),
        }
    except Exception as exc:
        return {"supported": False, "shape": [m_rows, in_features, out_features], "reason": str(exc)}
