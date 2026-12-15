"""``model_v4_inference.json``, the 62M model's inference config, ships as it was evaluated.

The 62M v11.8.4 weights were scored with this file in synthefy-nori-internal, and the
released checkpoint stores its members, which are checked against the bundled file by
digest at load time. A changed byte here changes what the released model sees.
"""

import hashlib
import json
import pathlib

import numpy as np
import torch

from synthefy_nori.configs import MODEL_V4_INFERENCE_CONFIG, config_path, get_inference_config_digest
from synthefy_nori.inference.predictor import NoriPredictor


def test_model_v4_inference_config_ships_byte_identical():
    path = pathlib.Path(config_path(MODEL_V4_INFERENCE_CONFIG))

    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "f84bc2dc2baaf77bcf147af9e384deee30023443ffa72ef53c890abd2476c2a9"
    )
    # The digest the released nori-1-5 checkpoint stores with its members.
    assert get_inference_config_digest(json.loads(path.read_text())) == (
        "sha256:5507e4aa581e9a3b932f449d73373862e730c65afdef180a3ac321092b1cbeaf"
    )


def test_model_v4_members_widen_a_numeric_table_as_configured():
    """On 20 numeric columns: 10 interactions and a fingerprint, the raw columns, 50 interactions, the raw columns."""
    rng = np.random.default_rng(0)
    x_train, x_test = rng.normal(size=(120, 20)), rng.normal(size=(30, 20))
    y_train = x_train[:, 0] + rng.normal(scale=0.1, size=120)
    predictor = NoriPredictor(
        device=torch.device("cpu"), model=torch.nn.Identity(), inference_config=config_path(MODEL_V4_INFERENCE_CONFIG)
    )
    x_train_base, x_test_base, categorical_idx = predictor._prepare_inductive_features(x_train, x_test)

    member_widths = []
    for member_index, pipe in enumerate(predictor.preprocess_pipelines):
        x_train_member, x_test_member, member_categorical = x_train_base, x_test_base, list(categorical_idx)
        for step_index, step in enumerate(pipe):
            seed = predictor.seeds[
                member_index * predictor.preprocess_num + predictor._seed_step_index(pipe, step_index)
            ]
            x_train_member, x_test_member, member_categorical = predictor._fit_transform_step_inductive(
                step, x_train_member, x_test_member, member_categorical, seed, y_train=y_train
            )
        assert x_test_member.shape[1] == x_train_member.shape[1]
        member_widths.append(x_train_member.shape[1])

    assert member_widths == [31, 20, 70, 20]
