"""Unit tests for Onda 8 Fusion (H1 + H4 + H2) and resident_gpu Bank S training mode.

Validates AGENTS.md invariants:
  - Unique parameter counting (tied embeddings counted once; Bank S table excluded in both modes).
  - Strict causality in eval mode.
  - Exact numerical equivalence (<1e-5) between Host-RAM offload and resident_gpu Bank S + export_to_pinned_host_ram.
  - Forward/backward finiteness and loss decrease on memorization mini-batch.
  - Strict optimizer-step-boundary checkpoint resume equivalence (CPU FP32, dropout active, grad accumulation).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from llm2.research.onda8_agre_banks import AGREBankSLM, count_unique_params
from llm2.research.onda8_fusion import FusionH1H4H2LM
from llm2.research.onda8_sandwich import DenseRoPELM


def test_fusion_unique_params_and_topology() -> None:
    dense = DenseRoPELM(vocab_size=256, dim=64, n_layers=12, n_heads=4, hidden_dim=128)
    f_cpu = FusionH1H4H2LM(
        vocab_size=256,
        dim=64,
        n_heads=4,
        hidden_dim=128,
        core_layers=2,
        n_loops=4,
        coda_layers=3,
        action_heads=1,
        chunk_size=16,
        num_entries=4096,
        engram_dim=32,
        d_gate=16,
        resident_gpu=False,
    )
    f_gpu = FusionH1H4H2LM(
        vocab_size=256,
        dim=64,
        n_heads=4,
        hidden_dim=128,
        core_layers=2,
        n_loops=4,
        coda_layers=3,
        action_heads=1,
        chunk_size=16,
        num_entries=4096,
        engram_dim=32,
        d_gate=16,
        resident_gpu=True,
    )
    assert f_cpu.effective_layers == 12
    assert f_cpu.unique_layers == 6
    assert f_cpu.inject_layer == 9
    assert f_cpu.global_layer_indices == [9, 10, 11]

    _, d_bb = count_unique_params(dense)
    tot_cpu, bb_cpu = count_unique_params(f_cpu)
    tot_gpu, bb_gpu = count_unique_params(f_gpu)
    # Tied embeddings counted once
    assert tot_cpu - bb_cpu == 256 * 64
    assert tot_cpu == tot_gpu and bb_cpu == bb_gpu
    # 6 unique layers -> roughly half of 12L dense backbone (Bank S 4096*32=131K table excluded)
    assert bb_cpu < 0.65 * d_bb, f"Expected ~2x smaller backbone, got fusion={bb_cpu} vs dense={d_bb}"
    # state_dict keys must be 100% portable between resident_gpu=True and resident_gpu=False
    assert set(f_cpu.state_dict().keys()) == set(f_gpu.state_dict().keys())
    assert "bank_s.host_table" not in f_gpu.state_dict()


def test_fusion_strict_causality() -> None:
    torch.manual_seed(19)
    m = FusionH1H4H2LM(
        vocab_size=128,
        dim=64,
        n_heads=4,
        hidden_dim=128,
        action_heads=1,
        chunk_size=16,
        num_entries=1024,
        engram_dim=32,
        d_gate=16,
        dropout=0.15,
        resident_gpu=True,
    ).eval()
    x = torch.randint(0, 128, (2, 24))
    x_pert = x.clone()
    x_pert[:, 14:] = (x_pert[:, 14:] + 1) % 128
    with torch.no_grad():
        y1 = m(x)
        y2 = m(x_pert)
    assert (y1[:, :14, :] - y2[:, :14, :]).abs().max().item() < 1e-5


def test_bank_s_offload_vs_resident_gpu_numerical_equivalence() -> None:
    for cls_name in ("agre", "fusion"):
        torch.manual_seed(42)
        if cls_name == "agre":
            m_off = AGREBankSLM(
                vocab_size=128, dim=64, n_layers=4, n_heads=4, hidden_dim=128,
                inject_layer=2, num_entries=1024, engram_dim=32, d_gate=16, dropout=0.0, resident_gpu=False,
            )
            m_res = AGREBankSLM(
                vocab_size=128, dim=64, n_layers=4, n_heads=4, hidden_dim=128,
                inject_layer=2, num_entries=1024, engram_dim=32, d_gate=16, dropout=0.0, resident_gpu=True,
            )
        else:
            m_off = FusionH1H4H2LM(
                vocab_size=128, dim=64, n_heads=4, hidden_dim=128, core_layers=2, n_loops=2, coda_layers=2,
                action_heads=1, chunk_size=8, num_entries=1024, engram_dim=32, d_gate=16, dropout=0.0, resident_gpu=False,
            )
            m_res = FusionH1H4H2LM(
                vocab_size=128, dim=64, n_heads=4, hidden_dim=128, core_layers=2, n_loops=2, coda_layers=2,
                action_heads=1, chunk_size=8, num_entries=1024, engram_dim=32, d_gate=16, dropout=0.0, resident_gpu=True,
            )

        m_res.load_state_dict(m_off.state_dict())
        m_res.bank_s.load_bank_s_state_dict(m_off.bank_s.bank_s_state_dict())

        x = torch.randint(1, 128, (2, 17))
        for m in (m_off, m_res):
            m.train()
            lg = m(x[:, :-1])
            loss = F.cross_entropy(lg.float().reshape(-1, 128), x[:, 1:].reshape(-1))
            loss.backward()
            m.bank_s.capture_microbatch_grad()
            assert m.bank_s.sparse_adagrad_step(lr=1.5e-2, weight_decay=0.05, grad_scale=1.0)

        tbl_diff = (m_off.bank_s.host_table - m_res.bank_s.host_table.cpu()).abs().max().item()
        acc_diff = (m_off.bank_s.host_acc - m_res.bank_s.host_acc.cpu()).abs().max().item()
        assert tbl_diff < 1e-5, f"{cls_name} host_table mismatch: {tbl_diff}"
        assert acc_diff < 1e-5, f"{cls_name} host_acc mismatch: {acc_diff}"

        # Export resident_gpu table back to pinned Host RAM and verify exact eval logits parity
        m_res.bank_s.export_to_pinned_host_ram(use_fp16=False)
        assert not m_res.bank_s.resident_gpu
        assert "host_table" not in m_res.bank_s._buffers
        m_off.eval()
        m_res.eval()
        with torch.no_grad():
            y_off = m_off(x[:, :-1])
            y_res = m_res(x[:, :-1])
        assert (y_off - y_res).abs().max().item() < 1e-5


def test_fusion_forward_backward_finiteness_and_memorization() -> None:
    torch.manual_seed(77)
    m = FusionH1H4H2LM(
        vocab_size=96,
        dim=64,
        n_heads=4,
        hidden_dim=128,
        core_layers=2,
        n_loops=2,
        coda_layers=2,
        action_heads=1,
        chunk_size=8,
        num_entries=512,
        engram_dim=32,
        d_gate=16,
        dropout=0.0,
        resident_gpu=True,
    ).train()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
    x = torch.randint(1, 96, (2, 17))
    losses = []
    for _ in range(8):
        opt.zero_grad(set_to_none=True)
        m.bank_s.clear_pending_grads()
        lg = m(x[:, :-1])
        loss = F.cross_entropy(lg.float().reshape(-1, 96), x[:, 1:].reshape(-1))
        assert torch.isfinite(loss)
        loss.backward()
        m.bank_s.capture_microbatch_grad()
        for name, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in {name}"
        opt.step()
        assert m.bank_s.sparse_adagrad_step(lr=2e-2, weight_decay=0.05)
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0] - 0.5, f"Failed to memorize mini-batch: {losses}"


def test_checkpoint_resume_exact_next_step_equivalence(tmp_path) -> None:
    """AGENTS.md strict equivalence: CPU FP32, active dropout, grad_accum=2, resume at optimizer boundary."""
    torch.manual_seed(123)
    kwargs = dict(
        vocab_size=96,
        dim=64,
        n_heads=4,
        hidden_dim=128,
        core_layers=2,
        n_loops=2,
        coda_layers=2,
        action_heads=1,
        chunk_size=8,
        num_entries=512,
        engram_dim=32,
        d_gate=16,
        dropout=0.15,
        resident_gpu=True,
    )
    batches = [torch.randint(1, 96, (2, 17)) for _ in range(4)]

    def _run_step(model: FusionH1H4H2LM, opt: torch.optim.Optimizer, micro_batches: list[torch.Tensor]) -> float:
        opt.zero_grad(set_to_none=True)
        model.bank_s.clear_pending_grads()
        total_loss = 0.0
        for mb in micro_batches:
            lg = model(mb[:, :-1])
            loss = F.cross_entropy(lg.float().reshape(-1, 96), mb[:, 1:].reshape(-1)) / float(len(micro_batches))
            loss.backward()
            model.bank_s.capture_microbatch_grad()
            total_loss += float(loss.item())
        opt.step()
        model.bank_s.sparse_adagrad_step(lr=1.5e-2, weight_decay=0.05)
        opt.zero_grad(set_to_none=True)
        return total_loss

    # Uninterrupted run: step 1 -> snapshot -> step 2
    m_full = FusionH1H4H2LM(**kwargs).train()
    opt_full = torch.optim.AdamW(m_full.parameters(), lr=1e-3, weight_decay=0.05)
    _run_step(m_full, opt_full, batches[:2])

    ckpt_path = tmp_path / "fusion_step1.pt"
    torch.save(
        {
            "model": m_full.state_dict(),
            "bank_s": m_full.bank_s.bank_s_state_dict(),
            "optimizer": opt_full.state_dict(),
            "rng_cpu": torch.get_rng_state(),
        },
        ckpt_path,
    )

    loss_uninterrupted = _run_step(m_full, opt_full, batches[2:4])

    # Resumed run: load step-1 boundary checkpoint + RNG -> run step 2
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m_res = FusionH1H4H2LM(**kwargs).train()
    opt_res = torch.optim.AdamW(m_res.parameters(), lr=1e-3, weight_decay=0.05)
    m_res.load_state_dict(ckpt["model"])
    m_res.bank_s.load_bank_s_state_dict(ckpt["bank_s"])
    opt_res.load_state_dict(ckpt["optimizer"])
    torch.set_rng_state(ckpt["rng_cpu"])

    loss_resumed = _run_step(m_res, opt_res, batches[2:4])

    assert abs(loss_uninterrupted - loss_resumed) < 1e-6
    for (n1, p1), (n2, p2) in zip(m_full.named_parameters(), m_res.named_parameters()):
        assert n1 == n2
        assert (p1 - p2).abs().max().item() < 1e-6, f"Param drift after resume in {n1}"
    assert (m_full.bank_s.host_table - m_res.bank_s.host_table).abs().max().item() < 1e-6
    assert (m_full.bank_s.host_acc - m_res.bank_s.host_acc).abs().max().item() < 1e-6
