"""Explicit, checkpointed controls for two-phase Q/K norm, attention temperature and context-label attention."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import torch

from synthefy_nori.model.layer import RMSNorm


class QKNormalization(str, Enum):
    """How the two-phase attentions normalize queries and keys.

    ``AFFINE`` is the learned per-head gain of the first Model v3 checkpoints. ``RENORMALIZE`` keeps that gain and
    then normalizes again without one (:class:`RenormalizedQKGain`), so the gain can reweight channels but cannot
    grow the logits. ``NON_AFFINE`` is declared by internal research checkpoints; this release refuses it (see
    ``TwoPhaseEncoder``).
    """

    AFFINE = "affine"
    NON_AFFINE = "non_affine"
    RENORMALIZE = "renormalize"


class ContextLabelScale(str, Enum):
    """Which key count scales the context-label attention (``log(n)`` query scaling)."""

    LOG_LENGTH = "log_length"
    CAP = "cap"
    FIXED = "fixed"


class QASSMode(str, Enum):
    """The query scaling of the two-phase attentions.

    ``LOG_ONLY`` scales every query by ``log(n)`` with no learned part (the first Model v3 checkpoints).
    ``WITHIN_ROW_GATE`` adds a learned, bounded per-channel gate ``1 + tanh(MLP(q))`` on phase-A feature attention
    only, the attention whose keys are a row's own columns; every other attention stays ``log(n)``. ``BASE_ONLY`` and
    ``FULL`` are declared by internal research checkpoints; this release refuses them (see ``TwoPhaseEncoder``).
    """

    LOG_ONLY = "log_only"
    BASE_ONLY = "base_only"
    FULL = "full"
    WITHIN_ROW_GATE = "within_row_gate"


@dataclass(frozen=True)
class TwoPhaseAttentionPolicy:
    """The attention settings a two-phase checkpoint records in ``two_phase_config["attention_policy"]``.

    The defaults are what a checkpoint without an entry means: ``AFFINE`` Q/K norm, ``LOG_ONLY`` query scaling, no
    per-head query scale, and a context-label log-n scale that uses the number of context keys. ``CAP`` uses
    ``min(context keys, reference_keys)`` and ``FIXED`` uses ``reference_keys`` for the context rows of the
    context-label attention. ``head_log_scale`` gives every attention a learned per-head query scale.
    ``bounded_query_scale`` is declared by internal research checkpoints; this release refuses it.
    """

    qk_normalization: QKNormalization = QKNormalization.AFFINE
    context_label_scale: ContextLabelScale = ContextLabelScale.LOG_LENGTH
    reference_keys: int | None = None
    head_log_scale: bool = False
    qass_mode: QASSMode = QASSMode.LOG_ONLY
    bounded_query_scale: bool = False

    def __post_init__(self):
        object.__setattr__(self, "qk_normalization", QKNormalization(self.qk_normalization))
        object.__setattr__(self, "context_label_scale", ContextLabelScale(self.context_label_scale))
        object.__setattr__(self, "head_log_scale", bool(self.head_log_scale))
        object.__setattr__(self, "qass_mode", QASSMode(self.qass_mode))
        object.__setattr__(self, "bounded_query_scale", bool(self.bounded_query_scale))
        if self.context_label_scale == ContextLabelScale.LOG_LENGTH:
            if self.reference_keys is not None:
                raise ValueError("reference_keys requires cap or fixed context-label scale")
        elif type(self.reference_keys) is not int or self.reference_keys < 2:
            raise ValueError("cap/fixed context-label scale requires integer reference_keys >= 2")

    def to_config(self) -> dict:
        """Return the plain-value record for ``model_config``; enums would break ``torch.load(weights_only=True)``.

        Settings at their default are left out, so a first-generation Model v3 policy records the same three keys
        as before.
        """
        config: dict[str, object] = {
            "qk_normalization": self.qk_normalization.value,
            "context_label_scale": self.context_label_scale.value,
            "reference_keys": self.reference_keys,
        }
        if self.head_log_scale:
            config["head_log_scale"] = True
        if self.qass_mode != QASSMode.LOG_ONLY:
            config["qass_mode"] = self.qass_mode.value
        if self.bounded_query_scale:
            config["bounded_query_scale"] = True
        return config

    def resolve_context_scale_keys(self, context_keys: int) -> int:
        """Return the key count that the log-n query scale of the context-label attention uses."""
        if self.context_label_scale == ContextLabelScale.LOG_LENGTH:
            return context_keys
        assert self.reference_keys is not None
        if self.context_label_scale == ContextLabelScale.CAP:
            return min(context_keys, self.reference_keys)
        return self.reference_keys


class RenormalizedQKGain(RMSNorm):
    """Q/K norm for ``QKNormalization.RENORMALIZE``: the affine RMS norm, then a second RMS norm without a gain.

    The learned gain stays at the affine norm's state-dict key (``q_norm.weight`` / ``k_norm.weight``), so the
    checkpoint schema is the same as ``AFFINE``. Both norms run in float32, so the gain-weighted square cannot
    overflow at half precision.
    """

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        """Return ``tensor`` normalized, scaled by the gain and normalized again, in ``tensor``'s dtype."""
        weighted = super().forward(tensor.float())
        return torch.nn.functional.rms_norm(weighted, self.normalized_shape, eps=self.eps).to(tensor.dtype)
