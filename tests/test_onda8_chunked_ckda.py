"""Unit tests for Onda 8 (H4) — WY-Chunked Antikythera Action-Angle CKDA & 3:1 Hybrid LM."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from llm2.research.onda8_chunked_ckda import (
    ChunkedAntikytheraCKDALayer,
    HybridAntikytheraLM,
    count_unique_params,
)
from llm2.research.principia_lab3a import AntikytheraCKDALayer


def test_chunked_matches_sequential_forward_and_backward() -> None:
    torch.manual_seed(42)
    dim, n_heads, action_heads = 64, 4, 1
    for content_so2 in (False, True):
        for chunk_size in (16, 32):
            chk = ChunkedAntikytheraCKDALayer(
                dim, n_heads=n_heads, action_heads=action_heads, chunk_size=chunk_size, action_content_so2=content_so2
            )
            x1 = torch.randn(2, 40, dim, requires_grad=True)
            x2 = x1.detach().clone().requires_grad_(True)

            y1 = chk(x1, use_sequential=True)
            y1.sum().backward()
            g1_x = x1.grad.detach().clone()  # type: ignore[union-attr]
            g1_params = {n: p.grad.detach().clone() for n, p in chk.named_parameters() if p.grad is not None}
            chk.zero_grad(set_to_none=True)

            y2 = chk(x2, use_sequential=False)
            fwd_err = (y1.detach() - y2.detach()).abs().max().item()
            assert fwd_err < 1e-4, f"Forward mismatch (so2={content_so2}, chunk={chunk_size}): {fwd_err}"

            y2.sum().backward()
            assert x2.grad is not None
            grad_err = (g1_x - x2.grad).abs().max().item()
            assert grad_err < 1e-3, f"Input grad mismatch (so2={content_so2}, chunk={chunk_size}): {grad_err}"
            for n, p in chk.named_parameters():
                assert p.grad is not None and n in g1_params
                perr = (g1_params[n] - p.grad).abs().max().item()
                assert perr < 1e-3, f"Param grad mismatch in {n} (so2={content_so2}, chunk={chunk_size}): {perr}"

    # Also verify Action heads have zero positional dependence on theta
    layer = ChunkedAntikytheraCKDALayer(64, n_heads=4, action_heads=1, action_content_so2=True).eval()
    x_const = torch.randn(1, 1, 64).expand(1, 8, 64)
    th0 = layer._build_theta(x_const, 1, 8, pos_offset=0)
    th500 = layer._build_theta(x_const, 1, 8, pos_offset=500)
    assert (th0[:, :, :1, :] - th500[:, :, :1, :]).abs().max().item() == 0.0
    assert (th0[:, :, 1:, :] - th500[:, :, 1:, :]).abs().max().item() > 1e-2


def test_single_step_decode_matches_chunked_forward() -> None:
    torch.manual_seed(9)
    layer = ChunkedAntikytheraCKDALayer(64, n_heads=4, action_heads=1, chunk_size=16).eval()
    x = torch.randn(1, 20, 64)
    with torch.no_grad():
        y_full, st_full = layer(x, return_state=True)
        st = None
        steps = []
        for t in range(x.shape[1]):
            yt, st = layer(x[:, t : t + 1, :], state=st, pos_offset=t, return_state=True)
            steps.append(yt)
        y_inc = torch.cat(steps, dim=1)
    assert (y_full - y_inc).abs().max().item() < 1e-4
    assert (st_full - st).abs().max().item() < 1e-4


def test_hybrid_lm_causality_layouts_and_unique_params() -> None:
    torch.manual_seed(17)
    for layout, expected_globals in (("interleaved", [3, 7, 11]), ("top_global", [9, 10, 11])):
        m = HybridAntikytheraLM(
            vocab_size=128,
            dim=64,
            n_layers=12,
            n_heads=4,
            hidden_dim=128,
            action_heads=1,
            chunk_size=16,
            layout=layout,  # type: ignore[arg-type]
        )
        assert m.global_layer_indices == expected_globals
        tot, bb = count_unique_params(m)
        assert tot - bb == 128 * 64

        m.eval()
        x = torch.randint(0, 128, (2, 24))
        x_p = x.clone()
        x_p[:, 14:] = (x_p[:, 14:] + 1) % 128
        with torch.no_grad():
            y1 = m(x)
            y2 = m(x_p)
        assert (y1[:, :14, :] - y2[:, :14, :]).abs().max().item() < 1e-5

        m.train()
        lg = m(x[:, :-1])
        loss = F.cross_entropy(lg.float().reshape(-1, 128), x[:, 1:].reshape(-1))
        loss.backward()
        assert torch.isfinite(loss)
        for name, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
