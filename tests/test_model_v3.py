"""Model v3 (Nori 1.5) support: the two-phase encoder and its tokenizer hooks.

The checks here cover what the port adds and what it must leave alone: the two-phase forward
(the first Model v3 layout and the 62M layout of induced column attention, persistent latents
and periodic read-backs), its gradients, the prompt-quantile PLE tokenizer, circular feature
groups, the options the loader refuses, and that dense checkpoints still build the original modules.
"""

from __future__ import annotations

import copy
import json

import pytest
import torch

from synthefy_nori.configs import DEFAULT_MODEL_CONFIG, config_path
from synthefy_nori.model import two_phase
from synthefy_nori.model.encoders import _TIE_HASH_WEIGHTS, MaskEmbEncoder, PromptQuantilePLEEncoder
from synthefy_nori.model.layer import MultiheadAttention
from synthefy_nori.utils.loading import build_model, finalize_arch_config

SMALL_TWO_PHASE_CONFIG = {"target_tokens": 2, "row_layers": 3, "row_heads": 4, "row_hidden_dim": 96}
# The 62M ``nori-1-5`` layout, scaled down: induced column attention, persistent-latents feature attention,
# a read-back on every second row layer, and the attention policy the 62M records.
SMALL_PERSISTENT_LATENTS_CONFIG = {
    "target_tokens": 4,
    "row_layers": 4,
    "row_heads": 4,
    "row_hidden_dim": 192,
    "column_attention": "induced_v3",
    "column_inducing_points": 6,
    "feature_attention": "persistent_latents",
    "row_readback_period": 2,
    "attention_policy": {
        "qk_normalization": "renormalize",
        "context_label_scale": "fixed",
        "reference_keys": 8,
        "head_log_scale": True,
        "qass_mode": "within_row_gate",
    },
}


def _get_small_two_phase_model_config(mask_prediction: bool = False, *, features_per_group: int = 1) -> dict:
    """Return a small Model v3 regression config built on the bundled base model config."""
    with open(config_path(DEFAULT_MODEL_CONFIG)) as stream:
        config = copy.deepcopy(json.load(stream))
    config.update(
        nlayers=2,
        nhead=2,
        embed_dim=32,
        hid_dim=64,
        features_per_group=features_per_group,
        feature_group_circular=False,
        activation="swiglu",
        norm_type="rmsnorm",
        pre_norm=True,
        deepnorm_alpha=5**-0.5,
        two_phase_config=dict(SMALL_TWO_PHASE_CONFIG),
        mask_prediction=mask_prediction,
        use_prompt_quantile_ple=True,
        prompt_quantile_ple_bins=16,
        use_target_aware_embedding=True,
        use_column_specific_y_aware=True,
        use_qassmax=True,
        qass_mode="log_only",
        omit_feature_decoder=True,
    )
    config["decoder_config"] = {"num_reg_quantiles": 9, "regression_loss": "pinball"}
    for key in ("encoder_config_x", "encoder_config_y"):
        for field in ("embedding_size", "mask_embedding_size"):
            if field in config[key]:
                config[key][field] = 32
    config["preprocess_config_x"]["num_features"] = features_per_group
    config["encoder_config_x"]["num_features"] = features_per_group
    return finalize_arch_config(config)


def _get_small_persistent_latents_model_config(row_readback_period: int = 2) -> dict:
    """Return a small regression config in the 62M layout: circular groups of 3, "random" PLE ties.

    ``row_readback_period`` 0 gives the variant with no row read-back, whose last cell layer gathers twice.
    """
    config = _get_small_two_phase_model_config(features_per_group=3)
    config["feature_group_circular"] = True
    config["two_phase_config"] = copy.deepcopy(SMALL_PERSISTENT_LATENTS_CONFIG)
    config["two_phase_config"]["row_readback_period"] = row_readback_period
    config["encoder_config_x"]["prompt_quantile_ple_tie_code"] = "random"
    return config


def _get_small_table(batch: int = 1, rows: int = 16, features: int = 5, eval_pos: int = 10):
    """Return ``(x, y)``: a random table with a tied column and a missing cell, and its context labels."""
    torch.manual_seed(0)
    x = torch.randn(batch, rows, features)
    x[:, :, 1] = torch.randint(0, 2, (batch, rows)).float()  # ties, so the "random" PLE code is exercised
    x[:, 3, 2] = float("nan")
    return x, torch.randn(batch, eval_pos)


def test_two_phase_model_is_regression_only():
    model = build_model(_get_small_two_phase_model_config())
    keys = model.state_dict()
    assert "transformer_encoder.target_encoder.mlp.0.weight" in keys
    assert not any(key.startswith("cls_") for key in keys)
    assert model.supports_context_cache is False
    with pytest.raises(ValueError, match="regression only"):
        model(x=torch.randn(1, 12, 3), y=torch.randn(1, 8), eval_pos=8, task_type="cls")


@pytest.mark.parametrize("features_per_group", [1, 2])
def test_query_rows_never_see_each_other(features_per_group):
    torch.manual_seed(0)
    model = build_model(_get_small_two_phase_model_config(features_per_group=features_per_group)).eval()
    x = torch.randn(1, 16, 5)
    y = torch.randn(1, 16)
    with torch.no_grad():
        full = model(x=x, y=y, eval_pos=10, task_type="reg")
        x_alt = x.clone()
        x_alt[0, 15] = torch.randn(5)  # perturb the last query row only
        alternate_labels = y.clone()
        alternate_labels[:, 10:] = 1000.0
        alt = model(x=x_alt, y=alternate_labels, eval_pos=10, task_type="reg")
    assert full.shape == (1, 6, 9)
    assert torch.allclose(full[:, :-1], alt[:, :-1], atol=1e-5)
    assert not torch.allclose(full[:, -1], alt[:, -1], atol=1e-5)


def test_two_phase_refuses_the_context_cache():
    model = build_model(_get_small_two_phase_model_config()).eval()
    x = torch.randn(1, 12, 3)
    y = torch.randn(1, 8)
    with pytest.raises(NotImplementedError, match="two-phase"):
        model.forward_cached_regression(x, y, eval_pos=8)
    with pytest.raises(NotImplementedError, match="two-phase"):
        model.build_context_cache(x[:, :8], y)


def test_every_two_phase_attention_normalises_queries_and_keys():
    model = build_model(_get_small_two_phase_model_config())
    attentions = [m for m in model.transformer_encoder.modules() if isinstance(m, MultiheadAttention)]
    assert attentions and all(m.qk_norm for m in attentions)
    # Scores no longer depend on the scale of the query and key projections.
    torch.manual_seed(0)
    attention = MultiheadAttention(64, 4, qkv_combined=False, use_qassmax=True, qass_mode="log_only", qk_norm=True)
    x = torch.randn(2, 3, 20, 64)
    with torch.no_grad():
        before = attention(x=x, x_kv=x[:, :, :12])[0]
        attention.qkv_proj_weight[:2].mul_(10.0)
        after = attention(x=x, x_kv=x[:, :, :12])[0]
    torch.testing.assert_close(after, before, rtol=1e-4, atol=1e-4)


def test_dense_attention_keeps_its_projection_path():
    attention = MultiheadAttention(64, 4, qkv_combined=False)
    assert attention.qk_norm is False and attention.q_norm is None
    assert attention._is_linear_projection_used(torch.device("cpu")) is False
    assert MultiheadAttention(64, 4, qk_norm=True)._is_linear_projection_used(torch.device("mps")) is False


def test_ple_bins_split_the_cell_token_and_default_keeps_full_width():
    rbf_config = {
        "token_embed_dim": 16,
        "n_kernels": 64,
        "sigma": 0.5,
        "use_learn_sigma": False,
        "use_learn_embeddings": False,
        "use_original_features": False,
    }
    dense = MaskEmbEncoder(1, 32, 32, numeric_embed_type="RBF", RBF_config=rbf_config)
    assert dense.numeric_mlp.out_layer.out_features == 32
    with_ple = MaskEmbEncoder(1, 32, 32, numeric_embed_type="RBF", RBF_config=rbf_config, prompt_quantile_ple_bins=8)
    assert with_ple.numeric_mlp.out_layer.out_features == 24
    with pytest.raises(TypeError, match="reference is required"):
        with_ple({"data": torch.randn(1, 4, 2, 1)})


@pytest.mark.parametrize(
    "option,value",
    [("input_transform", "asinh"), ("compute_dtype", "float32"), ("use_raw_input_residual", True)],
)
def test_rbf_options_this_release_lacks_are_refused(option, value):
    config = _get_small_two_phase_model_config()
    config["encoder_config_x"]["RBF_config"][option] = value
    with pytest.raises(ValueError, match="Unsupported RBF_config"):
        build_model(config)


@pytest.mark.parametrize(
    "option,value",
    [
        ("use_column_deepset", True),
        ("use_conditional_landmarks", True),
        ("task_type", "cls"),
    ],
)
def test_research_only_options_are_refused(option, value):
    config = _get_small_two_phase_model_config()
    config[option] = value
    with pytest.raises(ValueError, match="does not support"):
        build_model(config)


def test_released_model_v3_flags_set_off_are_accepted():
    config = _get_small_two_phase_model_config()
    config.update(
        use_column_deepset=False,
        column_deepset_hidden_dim=None,
        use_conditional_landmarks=False,
        conditional_landmark_embedding_dim=32,
    )
    config["encoder_config_x"]["RBF_config"].update(
        input_transform="scientific", compute_dtype="float64", use_raw_input_residual=False
    )
    build_model(config)


def test_ramp_tie_code_fills_tied_bins_and_leaves_untied_bins_alone():
    # One column whose context quantiles tie: bins 1, 2 and 3 have zero width on the boundary value 1.0.
    reference = {"edges": torch.tensor([[[[0.0, 1.0, 1.0, 1.0, 1.0, 2.0]]]])}
    values = torch.tensor([0.5, 1.0, 1.5, 3.0]).view(1, 4, 1, 1)  # [batch, rows, groups, features]
    legacy = PromptQuantilePLEEncoder.encode(values, reference).squeeze()
    ramp = PromptQuantilePLEEncoder.encode(values, reference, tie_code="ramp").squeeze()
    # A value on the tied boundary: legacy leaves the block at zero, ramp spreads it as 1 - (j + 0.5) / 3.
    assert legacy[1].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]
    assert ramp[1].tolist() == pytest.approx([1.0, 5 / 6, 1 / 2, 1 / 6, 0.0])
    # A value above the block is one on every bin below it under ramp, but zero on the block under legacy.
    assert legacy[2].tolist() == [1.0, 0.0, 0.0, 0.0, 0.5]
    assert ramp[2].tolist() == [1.0, 1.0, 1.0, 1.0, 0.5]
    assert ramp[3].tolist() == [1.0, 1.0, 1.0, 1.0, 1.0]
    # A value below the block, and every bin that has width, encode the same under both codes.
    assert torch.equal(legacy[0], ramp[0])
    assert torch.equal(legacy[:, [0, 4]], ramp[:, [0, 4]])
    with pytest.raises(ValueError, match="tie code"):
        PromptQuantilePLEEncoder.encode(values, reference, tie_code="unknown")


def test_fixed_context_label_scale_changes_only_the_context_rows_of_the_first_layer():
    torch.manual_seed(0)
    default_config = _get_small_two_phase_model_config()
    fixed_config = copy.deepcopy(default_config)
    fixed_config["two_phase_config"]["attention_policy"] = {
        "qk_normalization": "affine",
        "context_label_scale": "fixed",
        "reference_keys": 4,
    }
    default_layer = build_model(default_config).eval().transformer_encoder.layers[0]
    fixed_layer = build_model(fixed_config).eval().transformer_encoder.layers[0]
    fixed_layer.load_state_dict(default_layer.state_dict())
    rows = torch.randn(1, 14, default_layer.target_width)  # 10 context rows then 4 query rows
    normalized = default_layer.target_norms[0](rows).unsqueeze(1)
    with torch.no_grad():
        default_update = default_layer.attend_target_rows_to_context(rows, normalized, normalized[:, :, :10])
        fixed_update = fixed_layer.attend_target_rows_to_context(rows, normalized, normalized[:, :, :10])
        # A chunk that starts inside the query rows sees no context row, so the policy does not apply to it.
        chunk_update = fixed_layer.attend_target_rows_to_context(
            rows[:, 10:], normalized[:, :, 10:], normalized[:, :, :10], row_start=10
        )
    assert not torch.allclose(fixed_update[:, :10], default_update[:, :10])
    torch.testing.assert_close(fixed_update[:, 10:], default_update[:, 10:])
    torch.testing.assert_close(chunk_update, default_update[:, 10:])
    with pytest.raises(NotImplementedError, match="affine"):
        broken_config = copy.deepcopy(default_config)
        broken_config["two_phase_config"]["attention_policy"] = {"qk_normalization": "non_affine"}
        build_model(broken_config)


@pytest.mark.parametrize(
    "option,value,message",
    [
        ("column_inducing_dynamic", True, "does not support"),
        ("stage_a_pair_interaction", True, "does not support"),
        ("column_attention", "induced", "column_attention must be one of"),
    ],
)
def test_research_only_two_phase_options_are_refused(option, value, message):
    config = _get_small_persistent_latents_model_config()
    config["two_phase_config"][option] = value
    with pytest.raises(ValueError, match=message):
        build_model(config)


@pytest.mark.parametrize("policy_option,value", [("qass_mode", "full"), ("bounded_query_scale", True)])
def test_research_only_attention_policy_options_are_refused(policy_option, value):
    config = _get_small_persistent_latents_model_config()
    config["two_phase_config"]["attention_policy"][policy_option] = value
    with pytest.raises(NotImplementedError, match=policy_option):
        build_model(config)


def test_circular_groups_hold_the_columns_one_two_and_four_places_after_each_column():
    model = build_model(_get_small_persistent_latents_model_config())
    columns = torch.arange(5.0).view(1, 1, 5)
    tokens = model._get_feature_tokens(columns)
    assert tokens.shape == (1, 1, 5, 3)
    assert tokens[0, 0].tolist() == [[1, 2, 4], [2, 3, 0], [3, 4, 1], [4, 0, 2], [0, 1, 3]]


@pytest.mark.parametrize("row_readback_period", [2, 0])
def test_persistent_latents_model_loads_its_own_state_dict_strictly(row_readback_period):
    config = _get_small_persistent_latents_model_config(row_readback_period)
    keys = build_model(config).state_dict()
    rebuilt = build_model(config)
    rebuilt.load_state_dict(keys, strict=True)
    encoder = rebuilt.transformer_encoder
    assert any(key.endswith("column_attention.inducing") for key in keys)
    assert any(".qassmax.gate_mlp." in key for key in keys)
    assert any(key.endswith(".head_scale") for key in keys)
    assert encoder.pure_row_stage == (row_readback_period == 0)
    assert (encoder.cell_to_row is None) == encoder.pure_row_stage
    assert any(key.endswith("feature_attention.latent_mix.weight") for key in keys) == encoder.pure_row_stage
    # The row state is the only output path, so the head is at least twice the row width.
    assert rebuilt.reg_y_decoder[0].out_features == 2 * encoder.width


@pytest.mark.parametrize("row_readback_period", [2, 0])
def test_persistent_latents_query_rows_never_see_each_other(row_readback_period):
    model = build_model(_get_small_persistent_latents_model_config(row_readback_period)).eval()
    x, y = _get_small_table()
    with torch.no_grad():
        full = model(x=x, y=y, eval_pos=10, task_type="reg")
        x_alt = x.clone()
        x_alt[0, 15] = torch.randn(5)  # perturb the last query row only
        alt = model(x=x_alt, y=y, eval_pos=10, task_type="reg")
    assert full.shape == (1, 6, 9)
    assert torch.allclose(full[:, :-1], alt[:, :-1], atol=1e-5)
    assert not torch.allclose(full[:, -1], alt[:, -1], atol=1e-5)


def test_folded_readback_matches_the_unfolded_readback(monkeypatch):
    model = build_model(_get_small_persistent_latents_model_config()).eval()
    x, y = _get_small_table(rows=40)  # 40 rows x 5 columns = 200 cells, above the folding threshold
    with torch.no_grad():
        folded = model(x=x, y=y, eval_pos=10, task_type="reg")
        monkeypatch.setattr(two_phase, "READBACK_KV_FOLD_MIN_CELLS", 10**9)
        unfolded = model(x=x, y=y, eval_pos=10, task_type="reg")
    assert model.transformer_encoder.folds_readback_projection
    assert not torch.equal(folded, unfolded)  # the two paths really differ in their arithmetic
    torch.testing.assert_close(folded, unfolded, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("row_readback_period", [2, 0])
@pytest.mark.parametrize("rows", [20, 40])
def test_chunked_forward_matches_forward(row_readback_period, rows):
    encoder = build_model(_get_small_persistent_latents_model_config(row_readback_period)).eval().transformer_encoder
    torch.manual_seed(0)
    cells = torch.randn(1, rows, 5, encoder.cell_dim)
    y = torch.cat((torch.randn(1, 12), torch.full((1, rows - 12), float("nan"))), dim=1)
    with torch.no_grad():
        expected = encoder(cells, y, 12)[0]
    chunked = encoder.forward_chunked(
        cells.clone(), y, 12, row_chunk=7, column_chunk=2, compute_device=torch.device("cpu")
    )
    torch.testing.assert_close(chunked, expected, rtol=1e-5, atol=1e-5)


def test_gradients_reach_the_new_parameters_and_checkpointing_keeps_them():
    """Fine-tuning trains this model through backward(): every new parameter must get a gradient,
    and gradient checkpointing must leave the gradients unchanged."""
    model = build_model(_get_small_persistent_latents_model_config())
    model.eval()
    x, y = _get_small_table(batch=2, rows=24)
    gradients = []
    for gradient_checkpointing in (False, True):
        model.zero_grad(set_to_none=True)
        model.transformer_encoder.train(gradient_checkpointing)
        model.transformer_encoder.gradient_checkpointing = gradient_checkpointing
        model(x=x, y=y, eval_pos=10, task_type="reg").square().mean().backward()
        gradients.append({name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None})
    plain, checkpointed = gradients
    # The gate MLP's output layer starts at zero, so at initialization only that layer gets a gradient.
    for suffix in (".inducing", ".qassmax.gate_mlp.2.weight", ".head_scale", "feature_attention.target_mix.weight"):
        names = [name for name in plain if name.endswith(suffix)]
        assert names, suffix
        assert all(plain[name].abs().sum() > 0 for name in names), suffix
    assert plain.keys() == checkpointed.keys()
    for name in plain:
        torch.testing.assert_close(checkpointed[name], plain[name], rtol=1e-5, atol=1e-7)


def test_random_tie_code_places_each_tied_value_on_a_ramp_and_leaves_untied_bins_alone():
    reference = {"edges": torch.tensor([[[[0.0, 1.0, 1.0, 1.0, 1.0, 2.0]]]])}
    values = torch.tensor([0.5, 1.0, 1.0, 1.5]).view(1, 4, 1, 1)
    weights = _TIE_HASH_WEIGHTS
    ramp = PromptQuantilePLEEncoder.encode(values, reference, tie_code="ramp").squeeze()
    random = PromptQuantilePLEEncoder.encode(values, reference, tie_code="random", tie_weights=weights).squeeze()
    torch.testing.assert_close(random, PromptQuantilePLEEncoder.encode(values, reference, "random", weights).squeeze())
    tied_block = random[1, 1:4]
    # A value on the tied boundary fills the block like a ramp from a pseudo-random position: non-increasing in [0, 1].
    assert ((tied_block >= 0) & (tied_block <= 1)).all() and (tied_block.diff() <= 0).all()
    assert torch.equal(random[:, [0, 4]], ramp[:, [0, 4]])
    assert torch.equal(random[[0, 3]], ramp[[0, 3]])
