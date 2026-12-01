"""CPU verification suite for Lumina 2 Onda 0 (Qwen3.5/Ornith adapter, optim, vlm_data, MetaQuery, Ringue v2)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from llm2.architectures.profiles import Int8GroupLinear
from llm2.architectures.quarot import HadamardLinearINT4
from llm2.architectures.qwen35_adapter import (
    QuantizedEmbeddingINT4,
    count_unique_parameters,
    detect_global_attention_layers,
    load_qwen35_mtp_tensors,
    offload_vision_tower,
    quantize_qwen35_lumina_profile,
    reload_vision_tower,
    save_qwen35_checkpoint,
)
from llm2.multimodal.metaquery_head import MetaQueryBridge
from llm2.multimodal.vlm_data import (
    DEFAULT_TEXT_SFT_PRESETS,
    DEFAULT_VISION_PRESETS,
    is_refusal_text,
    is_unsafe_prompt,
)
from llm2.optim import build_optimizer
from llm2.research.ringue_v2 import (
    compare_ringue_reports,
    compute_energy_metrics,
    extract_gsm8k_number,
    hurst_exponent_rs,
    mcnemar_exact_pvalue,
    strip_think_blocks,
    wilson_ci,
)


class _DummyGDNLayer(nn.Module):
    def __init__(self, d: int = 64):
        super().__init__()
        self.linear_attn = nn.Module()
        self.linear_attn.in_proj_qkv = nn.Linear(d, d, bias=False)
        self.linear_attn.in_proj_a = nn.Linear(d, 16, bias=False)
        self.linear_attn.in_proj_b = nn.Linear(d, 16, bias=False)
        self.linear_attn.out_proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(d, d * 2, bias=False)
        self.mlp.down_proj = nn.Linear(d * 2, d, bias=False)
        self.lora_A = nn.Linear(d, 8, bias=False)


class _DummyQwen35Model(nn.Module):
    def __init__(self, vocab: int = 128, d: int = 64):
        super().__init__()
        layer_types = ["linear_attention" if (i + 1) % 4 != 0 else "full_attention" for i in range(32)]
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(
                hidden_size=d,
                num_attention_heads=4,
                rms_norm_eps=1e-6,
                num_hidden_layers=32,
                full_attention_interval=4,
                layer_types=layer_types,
            )
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, d)
        self.model.layers = nn.ModuleList([_DummyGDNLayer(d) for _ in range(2)])
        self.visual = nn.Sequential(nn.Linear(d, d, bias=False))
        self.lm_head = nn.Linear(d, vocab, bias=False)
        # 15 MTP tensors mirroring Qwen3.5-9B / Ornith-1.5-9B
        self.mtp = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(15)])

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def forward(self, input_ids=None, inputs_embeds=None, past_key_values=None, use_cache=False, output_hidden_states=False):
        h = self.model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        h = h.float()
        logits = self.lm_head(h)
        return SimpleNamespace(
            logits=logits,
            past_key_values=("cached",),
            hidden_states=(h,) if output_hidden_states else None,
        )


def test_qwen35_params_layers_mtp_roundtrip_and_vit_offload(tmp_path):
    model = _DummyQwen35Model()
    counts = count_unique_parameters(model)
    assert counts["total"] == sum(p.numel() for p in model.parameters())
    assert counts["embed_tokens"] == 128 * 64
    assert counts["lm_head"] == 128 * 64
    assert counts["visual"] == 64 * 64
    assert counts["mtp"] == 15 * 64 * 64

    globals_idx = detect_global_attention_layers(model)
    assert globals_idx == [3, 7, 11, 15, 19, 23, 27, 31]

    manifest = save_qwen35_checkpoint(model, tmp_path / "ckpt")
    assert manifest["mtp_tensor_count"] == 15
    loaded_mtp = load_qwen35_mtp_tensors(tmp_path / "ckpt")
    assert len(loaded_mtp) == 15

    freed = offload_vision_tower(model, device="cpu")
    assert freed == 64 * 64 * 4
    assert model.visual is None  # detached so HF model.device stays on GPU during .generate()
    reloaded = reload_vision_tower(model, device="cpu")
    assert reloaded == freed
    assert model.visual is not None


def test_qwen35_quantization_protects_gdn_gates_and_quantizes_embed_and_head():
    model = _DummyQwen35Model(vocab=128, d=64)
    q_model, info = quantize_qwen35_lumina_profile(
        model,
        profile="q4",
        quantize_embed_int4=True,
        lm_head_int8=True,
        protect_linear_attn=True,
        embed_group_size=32,
        int8_group_size=32,
        int4_group_size=32,
        inplace=False,
        use_triton=False,
    )
    # GDN scalar gates MUST remain fp nn.Linear
    layer0 = q_model.model.layers[0]
    assert isinstance(layer0.linear_attn.in_proj_a, nn.Linear)
    assert isinstance(layer0.linear_attn.in_proj_b, nn.Linear)
    # protect_linear_attn=True forces linear_attn qkv/out_proj into INT8
    assert isinstance(layer0.linear_attn.in_proj_qkv, Int8GroupLinear)
    assert isinstance(layer0.linear_attn.out_proj, Int8GroupLinear)
    # MLP becomes INT4
    assert isinstance(layer0.mlp.gate_proj, HadamardLinearINT4)
    # Untied embed_tokens -> INT4, lm_head -> INT8
    assert isinstance(q_model.model.embed_tokens, QuantizedEmbeddingINT4)
    assert isinstance(q_model.lm_head, Int8GroupLinear)
    assert info["embed_int4_bytes"] > 0 and info["lm_head_int8_bytes"] > 0

    ids = torch.tensor([[1, 5, 12]])
    emb_out = q_model.model.embed_tokens(ids)
    assert emb_out.shape == (1, 3, 64) and torch.isfinite(emb_out).all()


def test_optim_keeps_embed_lm_head_mtp_out_of_muon_and_supports_adapters_only():
    model = _DummyQwen35Model()
    cfg = SimpleNamespace(kind="muon", lr=1e-3, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.01, muon_adapters_only=True)
    opt = build_optimizer(model, None, cfg)
    muon_ids = {id(p) for g in opt.param_groups if g.get("use_muon") for p in g["params"]}
    assert id(model.model.embed_tokens.weight) not in muon_ids
    assert id(model.lm_head.weight) not in muon_ids
    for p in model.mtp.parameters():
        assert id(p) not in muon_ids
    # Only lora_A weights should enter Muon when muon_adapters_only=True
    assert id(model.model.layers[0].lora_A.weight) in muon_ids
    assert id(model.model.layers[0].mlp.gate_proj.weight) not in muon_ids


def test_metaquery_bridge_decoupled_for_qwen35():
    model = _DummyQwen35Model(vocab=128, d=64)
    bridge = MetaQueryBridge(model, num_queries=8, dit_cond_dim=32, dit_pooled_dim=16, connector_layers=1)
    out = bridge(prompt_ids=torch.tensor([[1, 2, 3, 4]]))
    assert out.seq_cond.shape == (1, 8, 32)
    assert out.pooled_cond.shape == (1, 16)
    assert torch.isfinite(out.seq_cond).all() and torch.isfinite(out.pooled_cond).all()


def test_vlm_data_ptbr_refusals_safety_and_presets():
    assert is_refusal_text("Desculpe, mas não posso ajudar com isso.")
    assert is_refusal_text("Como uma IA, devo recusar.")
    assert not is_refusal_text("Aqui está o código Python solicitado.")
    assert is_unsafe_prompt("1girl, lolicon, bedroom")
    assert not is_unsafe_prompt("1girl, adult woman, sunset beach")
    assert "finevision_docvqa" in DEFAULT_VISION_PRESETS
    assert "pixmo_docs" in DEFAULT_VISION_PRESETS
    assert "civitai_nsfw_3d" not in DEFAULT_VISION_PRESETS
    assert "gigaverbo_edu" in DEFAULT_TEXT_SFT_PRESETS
    assert "openthoughts3" in DEFAULT_TEXT_SFT_PRESETS


def test_ringue_v2_stats_and_energy_invariants():
    ci = wilson_ci(80, 100)
    assert 0.70 < ci["ci_low"] < 0.80 < ci["ci_high"] < 0.88

    mc = mcnemar_exact_pvalue([True] * 20 + [False] * 5, [True] * 5 + [False] * 20)
    assert mc["significant_05"] is True and mc["p_value"] < 0.001

    h = hurst_exponent_rs([0.5 + 0.05 * ((i % 7) - 3) for i in range(128)])
    assert h is not None and 0.0 <= h <= 1.0

    # CPU invariant: null watts -> null energy metrics (never fake 0)
    cpu_e = compute_energy_metrics(tok_per_sec=12.0, avg_watts=None, quality_score=0.8)
    assert cpu_e["mj_per_tok"] is None and cpu_e["edp_js_per_tok2"] is None and cpu_e["ipw"] is None

    gpu_e = compute_energy_metrics(tok_per_sec=20.0, avg_watts=60.0, quality_score=0.8)
    assert gpu_e["mj_per_tok"] == 3000.0 and gpu_e["edp_js_per_tok2"] == pytest.approx(0.15)

    vis, think_c = strip_think_blocks("<think>2+2=4</think>\n#### 4")
    assert vis == "#### 4" and think_c > 0
    assert extract_gsm8k_number("<think>999</think> The answer is \\boxed{42}.") == "42"

    cmp_rep = compare_ringue_reports(
        {"model_id": "A", "tasks": {"qa": {"outcomes": [True] * 15 + [False] * 5}}},
        {"model_id": "B", "tasks": {"qa": {"outcomes": [True] * 5 + [False] * 15}}},
    )
    assert cmp_rep["significant_wins_a"] == 1 and cmp_rep["significant_wins_b"] == 0
