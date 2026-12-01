"""CPU unit tests for Lumina 2 Onda 2: EngramTableCPU v2 (L0->L2 overlap, contextual gate, safetensors) & stable_kl."""

from __future__ import annotations

import torch
from torch import nn

from llm2.architectures.engram_offload import EngramTableCPU, attach_engram_l0_to_l2
from llm2.research.stable_kl import stable_kl_div


def test_engram_v2_step0_identity_causality_safetensors_and_l0_l2_hooks(tmp_path):
    torch.manual_seed(0)
    engram = EngramTableCPU(
        num_entries=64,
        engram_dim=16,
        d_model=32,
        pin_memory=False,
        num_heads=4,
        use_trigram=True,
        contextual_gate=True,
        conv_kernel_size=4,
    )
    x = torch.randn(2, 10, 32)
    ids = torch.randint(0, 1000, (2, 10))

    # 1. Exact Step-0 identity (proj is zero-init)
    y0 = engram(x, ids)
    assert torch.allclose(y0, x, atol=1e-6)

    # 2. Strict causality when proj is active
    nn.init.normal_(engram.proj.weight, std=0.05)
    ids_pert = ids.clone()
    ids_pert[:, 5:] = (ids_pert[:, 5:] + 7) % 1000
    ya = engram(x, ids)
    yb = engram(x, ids_pert)
    assert torch.allclose(ya[:, :5], yb[:, :5], atol=1e-6)

    # 3. Safetensors round-trip preserves host_table & adapter weights exactly
    save_p = tmp_path / "engram_v2.safetensors"
    engram.save_engram(str(save_p))
    engram2 = EngramTableCPU(
        num_entries=64,
        engram_dim=16,
        d_model=32,
        pin_memory=False,
        num_heads=4,
        use_trigram=True,
        contextual_gate=True,
        conv_kernel_size=4,
    )
    engram2.load_engram(str(save_p))
    assert torch.equal(engram.host_table, engram2.host_table)
    assert torch.allclose(engram(x, ids), engram2(x, ids), atol=1e-6)

    # 4. L0 -> L2 async hook overlap works cleanly on a 4-layer stack
    layers = nn.ModuleList([nn.Linear(32, 32, bias=False) for _ in range(4)])
    cur_ids = {"ids": ids}
    handles = attach_engram_l0_to_l2(layers, engram2, lambda: cur_ids["ids"], prefetch_layer=0, consume_layer=2)
    h = x
    for lyr in layers:
        h = lyr(h)
    assert h.shape == x.shape and torch.isfinite(h).all()
    for hd in handles:
        hd.remove()


def test_stable_kl_div_zero_negative_and_ospd_gradients():
    torch.manual_seed(1)
    # Identical BF16 logits must produce >= 0.0 (zero negative KL)
    base = torch.randn(4, 16, 256, dtype=torch.bfloat16)
    for mode in ("forward", "reverse", "ospd"):
        kl_zero = stable_kl_div(base, base, mode=mode)
        assert kl_zero.item() >= 0.0 and kl_zero.item() < 1e-5

    # Perturbed student logits produce strictly positive KL and finite grads
    s_logits = (base.float() + 0.3 * torch.randn(4, 16, 256)).requires_grad_(True)
    t_logits = base
    mask = torch.ones(4, 16)
    mask[:, -4:] = 0.0
    loss = stable_kl_div(s_logits, t_logits, temperature=1.5, mode="ospd", mask=mask)
    assert loss.item() > 0.0 and torch.isfinite(loss)
    loss.backward()
    assert s_logits.grad is not None and torch.isfinite(s_logits.grad).all()
    assert torch.equal(s_logits.grad[:, -4:], torch.zeros_like(s_logits.grad[:, -4:]))
