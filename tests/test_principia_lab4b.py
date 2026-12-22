"""CPU unit tests for Onda 6 (Lab 4B) primitives."""

from __future__ import annotations

import torch

from llm2.research.principia_lab4b import (
    CTALNeuralPreconditioner,
    EnergySpecCoupler,
    KanervaSDMRAM,
    MPOLinearScratch,
    gibbs_3sat_solve,
    lut_mac_gemv,
    pack_ternary_4bit_lut,
    solve_poisson_pcg,
)


def test_energy_spec_and_sdm_ram() -> None:
    coupler = EnergySpecCoupler(vocab_size=128, rank=16)
    logits = torch.randn(2, 6, 128)
    ids = coupler.viterbi_decode(logits, top_m=16)
    assert ids.shape == (2, 6)

    sdm = KanervaSDMRAM(key_dim=32, val_dim=16, n_slots=1024, n_hashes=4)
    k = torch.randn(20, 32)
    v = torch.randn(20, 16)
    sdm.write_batch(k, v)
    got = sdm.read_batch(k)
    assert got.shape == v.shape
    cos = torch.nn.functional.cosine_similarity(got, v, dim=-1).mean().item()
    assert cos > 0.85


def test_ctal_lut_mac_mpo_and_gibbs() -> None:
    pre = CTALNeuralPreconditioner(hidden=8)
    rhs = torch.randn(2, 16)
    iters, rel = solve_poisson_pcg(rhs, pre, tol=1e-3, max_iters=50)
    assert iters <= 50 and rel < 1e-2

    w = torch.randint(-1, 2, (32, 64)).float()
    x = torch.randn(64)
    packed = pack_ternary_4bit_lut(w)
    y_lut = lut_mac_gemv(x, packed)
    y_ref = torch.matmul(w, x)
    assert torch.allclose(y_lut, y_ref, atol=1e-4)

    mpo = MPOLinearScratch(64, 128, bond_dim=8)
    ym = mpo(torch.randn(2, 5, 64))
    assert ym.shape == (2, 5, 128) and torch.isfinite(ym).all()

    cv = torch.tensor([[0, 1, 2], [1, 2, 3], [0, 2, 3]])
    cs = torch.tensor([[1, 1, 1], [0, 1, 0], [1, 0, 1]])
    _, e = gibbs_3sat_solve(cv, cs, n_vars=4, n_sweeps=4)
    assert e >= 0
