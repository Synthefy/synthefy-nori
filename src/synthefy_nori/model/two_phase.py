"""Model v3 encoder: two phases, cell layers with a target stream, then row-level ICL.

Phase A keeps Nori's per-cell tokens and adds a K-token target stream per row. Each
cell layer runs, in Nori's S -> M -> F order:

* S: column attention for cells (every row's cell reads the context rows' cells of its
  column) and train-only row attention for the flattened target stream;
* M: separate SwiGLU feed-forwards for cells and for the target stream;
* F: decoupled feature attention: cells read [cells, targets], each target token reads
  cells only, and the K readouts are mixed by one linear.

At the boundary the K target tokens of a row are flattened into one vector of width
``K * embed_dim`` and the context labels are injected again. Phase B runs row layers of
train-only row attention, a read-back from the row's own final cell states, and SwiGLU.

The second Model v3 generation (``nori-1-5`` from v11.8.4) records three options in
``two_phase_config`` that change this layout:

* ``column_attention="induced_v3"``: column attention through M learned inducing tokens per
  column (gather from the context cells, a SwiGLU on the M tokens, broadcast back to every
  cell), linear rather than quadratic in the number of context rows;
* ``feature_attention="persistent_latents"``: the K target tokens are the row's only
  cross-column channel. They gather from the row's cells, and on every cell layer but the
  last broadcast back to them; the target stream has no row attention in phase A;
* ``row_readback_period``: only every period-th row layer reads back the cells; the others
  are pure row attention plus SwiGLU.

Every attention normalises its queries and keys (per-head RMS norm with a learned gain).
Without it, the row attention's scores grow without bound during training and the
softmax collapses to one-hot. ``attention_policy`` can normalize again after the gain,
add a learned per-head query scale and a learned query gate on feature attention.

Module and parameter names mirror ``EncoderBaseLayer``
(``transformer_encoder.layers.<i>.sequence_attentions`` / ``feature_attentions`` /
``mlp``) so the hidden Muon policy routes the same kinds of weights.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from synthefy_nori.model.attention_policy import (
    QASSMode,
    QKNormalization,
    RenormalizedQKGain,
    TwoPhaseAttentionPolicy,
)
from synthefy_nori.model.layer import MultiheadAttention, QASSMaxScaling, RMSNorm, SwiGLUMLP

TWO_PHASE_COLUMN_ATTENTIONS = ("full", "induced_v3")
TWO_PHASE_FEATURE_ATTENTIONS = ("full", "persistent_latents")
#: Smallest cell count (``batch * rows * groups``) at which the row read-back folds ``cell_to_row`` into its K/V
#: projections (see ``TwoPhaseEncoder.is_readback_projection_folded``). The reference implementation uses the same
#: threshold, so a checkpoint that folds reproduces its reference predictions at every table size.
READBACK_KV_FOLD_MIN_CELLS = 171


def _build_two_phase_attention(
    embed_dim: int,
    heads: int,
    *,
    device,
    dtype,
    prefer_cudnn_inference: bool = False,
    use_qassmax: bool = True,
) -> MultiheadAttention:
    """Cross attention over the third tensor axis with query-key norm and optional log-n query scaling."""
    return MultiheadAttention(
        embed_dim=embed_dim,
        num_heads=heads,
        qkv_combined=False,
        dropout=0.0,
        use_qassmax=use_qassmax,
        qass_mode="log_only",
        device=device,
        dtype=dtype,
        qk_norm=True,
        reuse_projected_kv_storage=True,
        prefer_cudnn_inference=prefer_cudnn_inference,
    )


def _attend_to_keys(
    module: MultiheadAttention,
    queries: torch.Tensor,
    keys: torch.Tensor,
    *,
    qassmax_scale_keys: int | None = None,
    folded_input_projection: torch.Tensor | None = None,
) -> torch.Tensor:
    """``queries``/``keys``: ``[batch, groups, length, width]``; attention runs over ``length``.

    ``qassmax_scale_keys`` replaces the key count in the log-n query scale; the attention itself still runs
    over every key. ``folded_input_projection`` is passed to :meth:`MultiheadAttention.forward`.
    """
    return module(
        x=queries,
        x_kv=keys,
        copy_first_head_kv=False,
        qassmax_scale_keys=qassmax_scale_keys,
        folded_input_projection=folded_input_projection,
    )[0]


def _get_context_row_attention_update(
    module: MultiheadAttention,
    policy: TwoPhaseAttentionPolicy,
    normalized: torch.Tensor,
    context_keys: torch.Tensor,
    row_start: int,
) -> torch.Tensor:
    """Return the update of rows that attend to the context rows' keys, ``[batch, 1, n, width]``.

    ``normalized``: the attending rows ``[batch, 1, n, width]``; ``context_keys``: the context rows, normalized the
    same way. ``row_start`` is the table index of the first attending row, which tells the context rows (the first
    ``context_keys.shape[2]`` rows of the table) from the query rows. Under a capped or fixed context-label
    ``policy`` only the context rows use the policy's key count in their log-n query scale; the query rows use the
    number of context keys.
    """
    key_count = context_keys.shape[2]
    scale_keys = policy.resolve_context_scale_keys(key_count)
    context_rows = min(max(key_count - row_start, 0), normalized.shape[2])
    if scale_keys == key_count or context_rows == 0:
        return _attend_to_keys(module, normalized, context_keys)
    context_update = _attend_to_keys(
        module, normalized[:, :, :context_rows], context_keys, qassmax_scale_keys=scale_keys
    )
    if context_rows == normalized.shape[2]:
        return context_update
    query_update = _attend_to_keys(module, normalized[:, :, context_rows:], context_keys)
    return torch.cat((context_update, query_update), dim=2)


def _get_paired_readout(modules: nn.ModuleList, queries: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
    """Return ``[batch, rows, 2 * len(modules), width]``: query pair ``i`` of ``queries`` read through ``modules[i]``.

    ``queries``: ``[batch, rows, 2 * len(modules), width]``; ``cells``: the row's own cells ``[batch, rows, groups,
    width]``, the keys of every pair.
    """
    return torch.cat(
        [
            _attend_to_keys(module, queries[:, :, 2 * index : 2 * index + 2], cells)
            for index, module in enumerate(modules)
        ],
        dim=2,
    )


def _get_folded_readback_kv_weights(cell_to_row_weight: torch.Tensor, *qkv_proj_weights: torch.Tensor) -> torch.Tensor:
    """Return ``[layers, 2 * width, cell_dim]``: each read-back layer's K/V projection times ``cell_to_row_weight``.

    One matrix multiply over the stacked K/V projections, as in the reference implementation, so the folded
    weights match its values exactly.
    """
    width, cell_dim = cell_to_row_weight.shape
    stacked_kv_weights = torch.cat([weight[1:].reshape(2 * width, width) for weight in qkv_proj_weights], dim=0)
    folded = stacked_kv_weights @ cell_to_row_weight
    return folded.view(len(qkv_proj_weights), 2 * width, cell_dim)


class TargetStreamEncoder(nn.Module):
    """K target tokens per row from a regression value or a classification label."""

    def __init__(
        self,
        cell_dim: int,
        target_tokens: int,
        *,
        task_type: str,
        max_num_classes: int,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.cell_dim = int(cell_dim)
        self.target_tokens = int(target_tokens)
        self.task_type = task_type
        width = self.cell_dim * self.target_tokens
        self.width = width
        # Keep the regression module under its original ``mlp`` name so Model
        # v3 regression checkpoints retain their state-dict key contract.
        self.mlp = (
            nn.Sequential(
                nn.Linear(1, width // 2, device=device, dtype=dtype),
                nn.GELU(),
                nn.Linear(width // 2, width, device=device, dtype=dtype),
            )
            if task_type == "reg"
            else None
        )
        self.class_embedding = (
            nn.Embedding(max_num_classes, width, device=device, dtype=dtype) if task_type == "cls" else None
        )
        self.query_embedding = nn.Parameter(torch.empty(width, device=device, dtype=dtype))
        nn.init.normal_(self.query_embedding, std=0.02)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """``y``: ``[batch, rows]`` with NaN on query rows -> ``[batch, rows, K, cell_dim]``."""
        valid = torch.isfinite(y)
        labels = torch.where(valid, y, torch.zeros_like(y))
        if self.task_type == "cls":
            assert self.class_embedding is not None
            embedded = self.class_embedding(labels.long().clamp(0, self.class_embedding.num_embeddings - 1))
        else:
            assert self.mlp is not None
            embedded = self.mlp(labels.unsqueeze(-1).to(self.mlp[0].weight.dtype))
        embedded = torch.where(valid.unsqueeze(-1), embedded, self.query_embedding.to(embedded.dtype))
        return embedded.view(*y.shape, self.target_tokens, self.cell_dim)


class FullColumnAttention(nn.Module):
    """Per column: every row's cell attends to the context rows' cells of that column."""

    def __init__(self, cell_dim: int, heads: int, *, device, dtype):
        super().__init__()
        self.sequence_attentions = nn.ModuleList(
            [_build_two_phase_attention(cell_dim, heads, device=device, dtype=dtype, prefer_cudnn_inference=True)]
        )

    def forward(self, cells: torch.Tensor, eval_pos: int) -> torch.Tensor:
        columns = cells.transpose(1, 2)  # [batch, groups, rows, width]
        return _attend_to_keys(self.sequence_attentions[0], columns, columns[:, :, :eval_pos]).transpose(1, 2)


class InducedColumnAttentionV3(nn.Module):
    """Per column: M learned inducing tokens gather from the context cells, run a SwiGLU, and every cell reads them.

    Gather (M <- context rows), SwiGLU on the M tokens, then broadcast (every row <- M). Both attentions scale
    their queries by log of their key count. The cost is linear in the number of rows, and the M tokens are the
    column's whole context memory.
    """

    def __init__(
        self,
        cell_dim: int,
        heads: int,
        hidden_dim: int,
        num_inducing: int,
        *,
        deepnorm_alpha: float,
        layer_norm_eps: float = 1e-5,
        device,
        dtype,
    ):
        super().__init__()
        if num_inducing < 2:
            raise ValueError(f"induced_v3 column attention requires at least 2 inducing points, got {num_inducing}")
        self.num_inducing = int(num_inducing)
        self.deepnorm_alpha = float(deepnorm_alpha)
        self.inducing = nn.Parameter(torch.empty(self.num_inducing, cell_dim, device=device, dtype=dtype))
        bound = math.sqrt(6.0 / (2 * cell_dim))
        nn.init.uniform_(self.inducing, -bound, bound)
        self.gather_latents_norm = RMSNorm(cell_dim, eps=layer_norm_eps, elementwise_affine=False)
        self.mlp_norm = RMSNorm(cell_dim, eps=layer_norm_eps, elementwise_affine=False)
        self.bcast_latents_norm = RMSNorm(cell_dim, eps=layer_norm_eps, elementwise_affine=False)
        # [0] gathers the context cells into the inducing tokens; [1] broadcasts the tokens to every cell.
        self.sequence_attentions = nn.ModuleList(
            [_build_two_phase_attention(cell_dim, heads, device=device, dtype=dtype) for _ in range(2)]
        )
        self.mlp = nn.ModuleList(
            [SwiGLUMLP(cell_dim, hidden_dim, cell_dim, has_bias=False, device=device, dtype=dtype)]
        )

    def forward(self, normed_cells: torch.Tensor, eval_pos: int) -> torch.Tensor:
        """``normed_cells``: ``[batch, rows, groups, width]`` -> the cells' update, same shape."""
        columns = normed_cells.transpose(1, 2)  # [batch, groups, rows, width]
        batch, groups = columns.shape[:2]
        latents = self.inducing.to(columns.dtype).view(1, 1, self.num_inducing, -1).expand(batch, groups, -1, -1)
        gathered = _attend_to_keys(
            self.sequence_attentions[0], self.gather_latents_norm(latents), columns[:, :, :eval_pos]
        )
        latents = latents + gathered
        latents = latents + self.deepnorm_alpha * self.mlp[0](self.mlp_norm(latents))
        broadcast_keys = self.bcast_latents_norm(latents)
        return _attend_to_keys(self.sequence_attentions[1], columns, broadcast_keys).transpose(1, 2)


class DecoupledFeatureAttention(nn.Module):
    """Within each row: cells read [cells, targets]; target tokens read cells only."""

    def __init__(self, cell_dim: int, heads: int, target_tokens: int, *, device, dtype):
        super().__init__()
        self.target_tokens = int(target_tokens)
        self.feature_attentions = nn.ModuleList(
            [_build_two_phase_attention(cell_dim, heads, device=device, dtype=dtype) for _ in range(2)]
        )
        width = cell_dim * self.target_tokens
        self.target_mix = nn.Linear(width, width, bias=False, device=device, dtype=dtype)
        nn.init.normal_(self.target_mix.weight, std=0.02)

    def forward(self, cells: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``cells``: ``[batch, rows, groups, width]``; ``targets``: ``[batch, rows, K, width]``."""
        keys = torch.cat((cells, targets), dim=2)
        cell_update = _attend_to_keys(self.feature_attentions[0], cells, keys)
        readout = _attend_to_keys(self.feature_attentions[1], targets, cells)
        target_update = self.target_mix(readout.flatten(-2)).view_as(targets)
        return cell_update, target_update


class PersistentLatentsFeatureAttention(nn.Module):
    """Cross-column mixing through the K target tokens, linear in the number of columns.

    The K tokens (K even) gather from the row's cells in pairs, one attention per pair, and ``target_mix``
    mixes the K readouts. On every cell layer but the last, the cells then read the updated K tokens (a
    broadcast). On the last cell layer of a model with no row read-back, nothing reads the cells again, so the
    tokens gather a second time instead (``latent_mix``).
    """

    def __init__(
        self,
        cell_dim: int,
        heads: int,
        target_tokens: int,
        *,
        is_final_cell_layer: bool = False,
        layer_norm_eps: float = 1e-5,
        device,
        dtype,
    ):
        super().__init__()
        if target_tokens < 2 or target_tokens % 2 != 0:
            raise ValueError(
                f"persistent_latents feature attention requires even target_tokens >= 2, got {target_tokens}"
            )
        self.target_tokens = int(target_tokens)
        self.num_pairs = self.target_tokens // 2
        self.is_final_cell_layer = bool(is_final_cell_layer)
        self.step2_cell_norm = RMSNorm(cell_dim, eps=layer_norm_eps, elementwise_affine=False)
        self.step2_target_norm = RMSNorm(cell_dim, eps=layer_norm_eps, elementwise_affine=False)
        target_width = cell_dim * self.target_tokens
        self.target_mix = nn.Linear(target_width, target_width, bias=False, device=device, dtype=dtype)
        nn.init.xavier_uniform_(self.target_mix.weight)
        gathers = [
            _build_two_phase_attention(cell_dim, heads, device=device, dtype=dtype) for _ in range(self.num_pairs)
        ]
        if self.is_final_cell_layer:
            # A second gather per pair, read by ``latent_mix``.
            second_gathers = [
                _build_two_phase_attention(cell_dim, heads, device=device, dtype=dtype) for _ in range(self.num_pairs)
            ]
            self.feature_attentions = nn.ModuleList(gathers + second_gathers)
            self.latent_mix = nn.Linear(target_width, target_width, bias=False, device=device, dtype=dtype)
            nn.init.xavier_uniform_(self.latent_mix.weight)
        else:
            # The broadcast has K keys whatever the table, so it has no log-n query scale.
            broadcast = _build_two_phase_attention(cell_dim, heads, device=device, dtype=dtype, use_qassmax=False)
            self.feature_attentions = nn.ModuleList(gathers + [broadcast])
            self.latent_mix = None

    def get_row_latent_update(self, normed_cells: torch.Tensor, normed_targets: torch.Tensor) -> torch.Tensor:
        """Return the K tokens' update ``[batch, rows, K, width]`` from gathering the row's ``normed_cells``."""
        readout = _get_paired_readout(self.feature_attentions[: self.num_pairs], normed_targets, normed_cells)
        return self.target_mix(readout.flatten(-2)).view_as(normed_targets)

    def get_updated_cells_and_targets(
        self, cells: torch.Tensor, targets: torch.Tensor, alpha: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(cells, targets)`` after the broadcast to the cells, or after the final layer's second gather."""
        normed_cells = self.step2_cell_norm(cells)
        normed_targets = self.step2_target_norm(targets)
        if not self.is_final_cell_layer:
            # Cells query the K tokens, so a cell's update reads no other cell directly.
            cell_update = _attend_to_keys(self.feature_attentions[self.num_pairs], normed_cells, normed_targets)
            return cells + alpha * cell_update, targets
        assert self.latent_mix is not None
        readout = _get_paired_readout(self.feature_attentions[self.num_pairs :], normed_targets, normed_cells)
        final_update = self.latent_mix(readout.flatten(-2)).view_as(normed_targets)
        return cells, targets + alpha * final_update


class CellLayer2P(nn.Module):
    """One phase-A layer: S (column attention, row attention on targets) -> M -> F."""

    def __init__(
        self,
        cell_dim: int,
        heads: int,
        hidden_dim: int,
        *,
        target_tokens: int,
        target_heads: int,
        target_hidden_dim: int,
        deepnorm_alpha: float,
        layer_norm_eps: float = 1e-5,
        column_attention: str = "full",
        column_inducing_points: int = 0,
        feature_attention: str = "full",
        is_final_cell_layer: bool = False,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.cell_dim = int(cell_dim)
        self.target_tokens = int(target_tokens)
        self.target_width = self.cell_dim * self.target_tokens
        self.deepnorm_alpha = float(deepnorm_alpha)
        self.context_attention_policy = TwoPhaseAttentionPolicy()
        self.feature_attention_kind = feature_attention
        # Persistent latents carry the target stream's context through row attention in phase B only.
        self.has_stage_a_row_attn = feature_attention != "persistent_latents"
        norm = lambda width: RMSNorm(width, eps=layer_norm_eps, elementwise_affine=False)  # noqa: E731
        self.cell_norms = nn.ModuleList([norm(self.cell_dim) for _ in range(3)])
        self.target_norms = nn.ModuleList([norm(self.target_width), norm(self.target_width), norm(self.cell_dim)])
        if column_attention == "full":
            self.column_attention = FullColumnAttention(self.cell_dim, heads, device=device, dtype=dtype)
        elif column_attention == "induced_v3":
            self.column_attention = InducedColumnAttentionV3(
                self.cell_dim,
                heads,
                hidden_dim,
                column_inducing_points,
                deepnorm_alpha=deepnorm_alpha,
                layer_norm_eps=layer_norm_eps,
                device=device,
                dtype=dtype,
            )
        else:
            raise ValueError(f"unknown two-phase column attention {column_attention!r}")
        self.sequence_attentions = (
            nn.ModuleList([_build_two_phase_attention(self.target_width, target_heads, device=device, dtype=dtype)])
            if self.has_stage_a_row_attn
            else nn.ModuleList()
        )
        self.mlp = nn.ModuleList(
            [
                SwiGLUMLP(self.cell_dim, hidden_dim, self.cell_dim, has_bias=False, device=device, dtype=dtype),
                SwiGLUMLP(
                    self.target_width, target_hidden_dim, self.target_width, has_bias=False, device=device, dtype=dtype
                ),
            ]
        )
        if feature_attention == "full":
            self.feature_attention = DecoupledFeatureAttention(
                self.cell_dim, heads, self.target_tokens, device=device, dtype=dtype
            )
        elif feature_attention == "persistent_latents":
            self.feature_attention = PersistentLatentsFeatureAttention(
                self.cell_dim,
                heads,
                self.target_tokens,
                is_final_cell_layer=is_final_cell_layer,
                layer_norm_eps=layer_norm_eps,
                device=device,
                dtype=dtype,
            )
        else:
            raise ValueError(f"unknown two-phase feature attention {feature_attention!r}")

    def forward(self, cells: torch.Tensor, targets: torch.Tensor, eval_pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        # S: column memory for cells; context-only row attention for the target stream.
        cells = self.apply_column_attention(cells, eval_pos)
        rows = targets.flatten(-2)
        if self.has_stage_a_row_attn:
            normalized = self.target_norms[0](rows).unsqueeze(1)
            rows = self.attend_target_rows_to_context(rows, normalized, normalized[:, :, :eval_pos])
        return self.apply_row_mlps_and_feature_attention(cells, rows)

    # The steps below are the layer split by what each one reads, so the chunked forward
    # (TwoPhaseEncoder.forward_chunked) can run the same functions on slices of the table.

    def apply_column_attention(self, cells: torch.Tensor, eval_pos: int) -> torch.Tensor:
        """S for cells. Reads every row of a column, so it can be sliced by column only."""
        return cells + self.deepnorm_alpha * self.column_attention(self.cell_norms[0](cells), eval_pos)

    def attend_target_rows_to_context(
        self, rows: torch.Tensor, normalized: torch.Tensor, context_keys: torch.Tensor, *, row_start: int = 0
    ) -> torch.Tensor:
        """S for the target stream: ``normalized`` rows attend to the context rows' ``context_keys``.

        ``rows``: ``[batch, n, width]``; ``normalized``: ``target_norms[0](rows).unsqueeze(1)``;
        ``context_keys``: the same for the context rows. Any slice of rows may be passed; ``row_start`` is the
        index of the slice's first row in the table (see :func:`_get_context_row_attention_update`).
        """
        update = _get_context_row_attention_update(
            self.sequence_attentions[0], self.context_attention_policy, normalized, context_keys, row_start
        )
        return rows + self.deepnorm_alpha * update.squeeze(1)

    def apply_row_mlps_and_feature_attention(
        self, cells: torch.Tensor, rows: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """M then F. Each row reads only itself, so any slice of rows may be passed.

        Returns ``(cells, targets)`` with targets as ``[batch, n, K, cell_dim]``.
        """
        alpha = self.deepnorm_alpha
        # M: the cells' feed-forward.
        cells = cells + alpha * self.mlp[0](self.cell_norms[1](cells))
        if isinstance(self.feature_attention, PersistentLatentsFeatureAttention):
            # Gather into the K tokens, their feed-forward, then the broadcast back to the cells.
            targets = rows.view(*rows.shape[:-1], self.target_tokens, self.cell_dim)
            target_update = self.feature_attention.get_row_latent_update(
                self.cell_norms[2](cells), self.target_norms[2](targets)
            )
            rows = (targets + alpha * target_update).flatten(-2)
            rows = rows + alpha * self.mlp[1](self.target_norms[1](rows))
            targets = rows.view(*rows.shape[:-1], self.target_tokens, self.cell_dim)
            return self.feature_attention.get_updated_cells_and_targets(cells, targets, alpha)
        rows = rows + alpha * self.mlp[1](self.target_norms[1](rows))
        # F: decoupled feature attention inside each row.
        targets = rows.view(*rows.shape[:-1], self.target_tokens, self.cell_dim)
        cell_update, target_update = self.feature_attention(self.cell_norms[2](cells), self.target_norms[2](targets))
        return cells + alpha * cell_update, targets + alpha * target_update


class PureRowLayer2P(nn.Module):
    """One phase-B layer without a read-back: train-only row attention on the row vector, then SwiGLU."""

    def __init__(
        self,
        width: int,
        heads: int,
        hidden_dim: int,
        *,
        deepnorm_alpha: float,
        layer_norm_eps: float = 1e-5,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.deepnorm_alpha = float(deepnorm_alpha)
        self.context_attention_policy = TwoPhaseAttentionPolicy()
        self.attn_norm = RMSNorm(width, eps=layer_norm_eps, elementwise_affine=False)
        self.mlp_norm = RMSNorm(width, eps=layer_norm_eps, elementwise_affine=False)
        self.sequence_attentions = nn.ModuleList([_build_two_phase_attention(width, heads, device=device, dtype=dtype)])
        self.mlp = nn.ModuleList([SwiGLUMLP(width, hidden_dim, width, has_bias=False, device=device, dtype=dtype)])

    def forward(self, rows: torch.Tensor, eval_pos: int) -> torch.Tensor:
        normalized = self.attn_norm(rows).unsqueeze(1)
        rows = self.attend_rows_to_context(rows, normalized, normalized[:, :, :eval_pos])
        return self.apply_row_mlp(rows)

    def attend_rows_to_context(
        self, rows: torch.Tensor, normalized: torch.Tensor, context_keys: torch.Tensor, *, row_start: int = 0
    ) -> torch.Tensor:
        """Row attention: ``normalized`` rows (``attn_norm(rows).unsqueeze(1)``) attend to the
        context rows' ``context_keys``. Any slice of rows may be passed; ``row_start`` is its first row's index."""
        update = _get_context_row_attention_update(
            self.sequence_attentions[0], self.context_attention_policy, normalized, context_keys, row_start
        )
        return rows + self.deepnorm_alpha * update.squeeze(1)

    def apply_row_mlp(self, rows: torch.Tensor) -> torch.Tensor:
        """SwiGLU. Each row reads only itself."""
        return rows + self.deepnorm_alpha * self.mlp[0](self.mlp_norm(rows))


class RowLayer2P(PureRowLayer2P):
    """One phase-B layer: train-only row attention on the row vector, a read-back from the
    row's own final cell states, then SwiGLU."""

    def __init__(
        self,
        width: int,
        heads: int,
        hidden_dim: int,
        *,
        deepnorm_alpha: float,
        layer_norm_eps: float = 1e-5,
        device=None,
        dtype=None,
    ):
        super().__init__(
            width,
            heads,
            hidden_dim,
            deepnorm_alpha=deepnorm_alpha,
            layer_norm_eps=layer_norm_eps,
            device=device,
            dtype=dtype,
        )
        self.readback_norm = RMSNorm(width, eps=layer_norm_eps, elementwise_affine=False)
        # Named feature_attentions so the hidden Muon policy routes it like the cell phase.
        self.feature_attentions = nn.ModuleList([_build_two_phase_attention(width, heads, device=device, dtype=dtype)])

    def forward(
        self,
        rows: torch.Tensor,
        eval_pos: int,
        cell_source: torch.Tensor,
        folded_kv_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        normalized = self.attn_norm(rows).unsqueeze(1)
        rows = self.attend_rows_to_context(rows, normalized, normalized[:, :, :eval_pos])
        return self.apply_readback_and_mlp(rows, cell_source, folded_kv_weight)

    def apply_readback_and_mlp(
        self, rows: torch.Tensor, cell_source: torch.Tensor, folded_kv_weight: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Read-back and SwiGLU. Each row reads only itself and its own cells.

        ``cell_source`` is the row's cells projected to the row width (``cell_to_row``), or, with
        ``folded_kv_weight`` (this layer's K/V projection times ``cell_to_row``), the unprojected final cells.
        """
        # queries: [batch, rows, 1, width]; keys: the row's own cells [batch, rows, features, width or cell_dim]
        query = self.readback_norm(rows).unsqueeze(2)
        readout = _attend_to_keys(
            self.feature_attentions[0], query, cell_source, folded_input_projection=folded_kv_weight
        )
        rows = rows + self.deepnorm_alpha * readout.squeeze(2)
        return self.apply_row_mlp(rows)


class TwoPhaseEncoder(nn.Module):
    """Phase A cell layers, the boundary, and phase B row layers.

    Exposes ``layers`` and ``gradient_checkpointing`` like ``LayerStack`` so the
    trainer's compilation and checkpointing hooks apply unchanged.
    """

    def __init__(
        self,
        cell_dim: int,
        heads: int,
        hidden_dim: int,
        *,
        target_tokens: int,
        cell_layers: int,
        row_layers: int,
        row_heads: int,
        row_hidden_dim: int,
        task_type: str,
        max_num_classes: int,
        layer_norm_eps: float = 1e-5,
        attention_policy: dict | None = None,
        column_attention: str = "full",
        column_inducing_points: int = 0,
        feature_attention: str = "full",
        row_readback_period: int | None = None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.attention_policy = TwoPhaseAttentionPolicy(**(attention_policy or {}))
        unsupported_policy = [
            name
            for name, is_unsupported in (
                ("qk_normalization", self.attention_policy.qk_normalization == QKNormalization.NON_AFFINE),
                ("qass_mode", self.attention_policy.qass_mode in (QASSMode.BASE_ONLY, QASSMode.FULL)),
                ("bounded_query_scale", self.attention_policy.bounded_query_scale),
            )
            if is_unsupported
        ]
        if unsupported_policy:
            raise NotImplementedError(
                f"this release does not support the attention policy {self.attention_policy.to_config()} "
                f"(unsupported: {unsupported_policy}; supported qk_normalization: affine, renormalize; "
                "qass_mode: log_only, within_row_gate)"
            )
        if column_attention not in TWO_PHASE_COLUMN_ATTENTIONS:
            raise ValueError(f"two-phase column_attention must be one of {TWO_PHASE_COLUMN_ATTENTIONS}")
        if feature_attention not in TWO_PHASE_FEATURE_ATTENTIONS:
            raise ValueError(f"two-phase feature_attention must be one of {TWO_PHASE_FEATURE_ATTENTIONS}")
        if min(cell_layers, target_tokens, row_heads) <= 0 or row_layers < 0:
            raise ValueError("two-phase encoder needs positive cell-layer, token and head counts and row_layers >= 0")
        self.column_attention_kind = column_attention
        self.feature_attention_kind = feature_attention
        self.cell_dim = int(cell_dim)
        self.target_tokens = int(target_tokens)
        self.task_type = task_type
        self.width = self.cell_dim * self.target_tokens
        if self.width % int(row_heads):
            raise ValueError("two-phase target width (target_tokens * embed_dim) must be divisible by row_heads")
        self.num_cell_layers = int(cell_layers)
        self.num_row_layers = int(row_layers)
        # Checkpoints that record their read-back period were validated with the read-back K/V projection folded
        # into cell_to_row (see is_readback_projection_folded). The first Model v3 checkpoints record none and keep
        # their unfolded read-back, so their predictions stay bit-identical to the release they shipped in.
        self.folds_readback_projection = row_readback_period is not None
        # Which row layers read back the cells: every row layer when no period is recorded, none by default under
        # persistent latents, otherwise every period-th one (the last layer of each period).
        if row_readback_period is None:
            row_readback_period = 0 if feature_attention == "persistent_latents" else 1
        if int(row_readback_period) < 0:
            raise ValueError("two-phase row_readback_period must be >= 0")
        self.row_readback_period = int(row_readback_period)
        self.readback_row_indices = tuple(
            index
            for index in range(self.num_row_layers)
            if self.row_readback_period > 0 and (index + 1) % self.row_readback_period == 0
        )
        self.pure_row_stage = not self.readback_row_indices
        self.gradient_checkpointing = False
        alpha = float(self.num_cell_layers + self.num_row_layers) ** -0.5
        self.deepnorm_alpha = alpha
        self.target_encoder = TargetStreamEncoder(
            self.cell_dim,
            self.target_tokens,
            task_type=task_type,
            max_num_classes=max_num_classes,
            device=device,
            dtype=dtype,
        )
        self.row_y_encoder = (
            nn.Embedding(max_num_classes, self.width, device=device, dtype=dtype)
            if task_type == "cls"
            else nn.Sequential(
                nn.Linear(1, self.width, device=device, dtype=dtype),
                nn.LayerNorm(self.width, device=device, dtype=dtype),
            )
        )
        cell = [
            CellLayer2P(
                self.cell_dim,
                heads,
                hidden_dim,
                target_tokens=self.target_tokens,
                target_heads=row_heads,
                target_hidden_dim=row_hidden_dim,
                deepnorm_alpha=alpha,
                layer_norm_eps=layer_norm_eps,
                column_attention=column_attention,
                column_inducing_points=int(column_inducing_points),
                feature_attention=feature_attention,
                is_final_cell_layer=(index == self.num_cell_layers - 1) and self.pure_row_stage,
                device=device,
                dtype=dtype,
            )
            for index in range(self.num_cell_layers)
        ]
        self.cell_to_row = (
            None
            if self.pure_row_stage
            else nn.Linear(self.cell_dim, self.width, bias=False, device=device, dtype=dtype)
        )
        readback_rows = set(self.readback_row_indices)
        row = [
            (RowLayer2P if index in readback_rows else PureRowLayer2P)(
                self.width,
                row_heads,
                row_hidden_dim,
                deepnorm_alpha=alpha,
                layer_norm_eps=layer_norm_eps,
                device=device,
                dtype=dtype,
            )
            for index in range(self.num_row_layers)
        ]
        self.layers = nn.ModuleList(cell + row)
        self.cell_out_norm = RMSNorm(self.cell_dim, eps=layer_norm_eps, elementwise_affine=False)
        self.row_out_norm = RMSNorm(self.width, eps=layer_norm_eps, elementwise_affine=False)
        # The context-label attention is the first attention that reads the labels: the target stream's row
        # attention of cell layer 0, or, under persistent latents (no phase-A row attention), row layer 0.
        if feature_attention != "persistent_latents":
            self.layers[0].context_attention_policy = self.attention_policy
        elif self.num_row_layers > 0:
            self.layers[self.num_cell_layers].context_attention_policy = self.attention_policy
        self._install_attention_policy()

    def _install_attention_policy(self) -> None:
        """Apply ``attention_policy`` to every attention once all layers exist.

        * ``head_log_scale``: a learned per-head query scale on every attention (``head_scale``);
        * ``RENORMALIZE``: Q/K norms that normalize again after their gain, keeping the gain's state-dict key;
        * ``WITHIN_ROW_GATE``: phase-A feature attention (keys are a row's own columns) gets a learned query gate.

        A two-phase checkpoint never carried unread QASS weights, so every attention's QASS module keeps the
        weights of its mode strictly: a gate in the checkpoint with no gate in the model fails the load.
        """
        policy = self.attention_policy
        column_attentions = {
            module
            for layer in self.layers[: self.num_cell_layers]
            for module in layer.column_attention.modules()
            if isinstance(module, MultiheadAttention)
        }
        for attention in self.modules():
            if not isinstance(attention, MultiheadAttention):
                continue
            if policy.head_log_scale:
                reference = attention.qkv_proj_weight
                attention.head_scale = nn.Parameter(
                    torch.full(
                        (attention.num_heads,),
                        0.5 if attention in column_attentions else 1.0,
                        device=reference.device,
                        dtype=reference.dtype,
                    )
                )
            if policy.qk_normalization == QKNormalization.RENORMALIZE:
                for name in ("q_norm", "k_norm"):
                    norm = getattr(attention, name)
                    replacement = RenormalizedQKGain(norm.normalized_shape, eps=norm.eps, elementwise_affine=False)
                    replacement.weight = norm.weight
                    replacement.elementwise_affine = True
                    setattr(attention, name, replacement)
        if policy.qass_mode == QASSMode.WITHIN_ROW_GATE:
            for layer in self.layers[: self.num_cell_layers]:
                for attention in layer.feature_attention.feature_attentions:
                    if attention.qassmax is None:
                        continue
                    reference = attention.qkv_proj_weight
                    attention.qassmax = QASSMaxScaling(
                        num_heads=attention.num_heads,
                        head_dim=attention.head_dim,
                        hidden_dim=64,
                        qass_mode="gate_only",
                        device=reference.device,
                        dtype=reference.dtype,
                    )
        for attention in self.modules():
            if isinstance(attention, MultiheadAttention) and attention.qassmax is not None:
                attention.qassmax.drops_unread_legacy_weights = False

    def _run_encoder_layer(self, layer: nn.Module, *args):
        if self.gradient_checkpointing and self.training:
            return checkpoint(layer, *args, use_reentrant=False)
        return layer(*args)

    def _embed_context_labels(self, context_y: torch.Tensor) -> torch.Tensor:
        """The boundary's label re-injection for context rows ``[batch, n]`` -> ``[batch, n, width]``."""
        context_labels = torch.nan_to_num(context_y)
        if self.task_type == "cls":
            assert isinstance(self.row_y_encoder, nn.Embedding)
            return self.row_y_encoder(context_labels.long().clamp(0, self.row_y_encoder.num_embeddings - 1))
        assert isinstance(self.row_y_encoder, nn.Sequential)
        return self.row_y_encoder(context_labels.unsqueeze(-1).to(self.row_y_encoder[0].weight.dtype))

    def is_readback_projection_folded(self, n_cells: int) -> bool:
        """Whether the read-back of a table with ``n_cells`` cells (``batch * rows * groups``) folds ``cell_to_row``.

        Folded, each read-back layer projects the final cells (``cell_dim`` wide) straight to its K/V with its K/V
        projection times ``cell_to_row``, instead of projecting every cell to the row width first. That saves
        memory and work on large tables and changes results only by floating-point reassociation; below
        ``READBACK_KV_FOLD_MIN_CELLS`` cells it is not worth the extra weight product.
        """
        return self.folds_readback_projection and self.cell_to_row is not None and n_cells >= READBACK_KV_FOLD_MIN_CELLS

    def get_folded_readback_kv_weights(self) -> torch.Tensor:
        """Return ``[read-back layers, 2 * width, cell_dim]``: each read-back layer's K/V projection times ``cell_to_row``."""
        assert self.cell_to_row is not None
        return _get_folded_readback_kv_weights(
            self.cell_to_row.weight,
            *(layer.feature_attentions[0].qkv_proj_weight for layer in self.layers if isinstance(layer, RowLayer2P)),
        )

    def forward(
        self, cells: torch.Tensor, y: torch.Tensor, eval_pos: int, **_: object
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``cells``: ``[batch, rows, groups, cell_dim]``; ``y``: ``[batch, rows]`` (NaN on query rows).

        Returns ``(row_states [batch, rows, width], cell_states [batch, rows, groups, cell_dim])``.
        """
        if not 0 < eval_pos <= cells.shape[1]:
            raise ValueError("two-phase encoder requires a non-empty context prefix")
        targets = self.target_encoder(y).to(cells.dtype)
        for layer in self.layers[: self.num_cell_layers]:
            cells, targets = self._run_encoder_layer(layer, cells, targets, eval_pos)
        rows = targets.flatten(-2)
        context_bias = self._embed_context_labels(y[:, :eval_pos]).to(rows.dtype)
        rows = torch.cat((rows[:, :eval_pos] + context_bias, rows[:, eval_pos:]), dim=1)
        cell_states = self.cell_out_norm(cells)
        cell_source = cell_states
        folded_kv_weights = None
        if not self.pure_row_stage:
            assert self.cell_to_row is not None
            if self.is_readback_projection_folded(cells.shape[0] * cells.shape[1] * cells.shape[2]):
                folded_kv_weights = self.get_folded_readback_kv_weights()
            else:
                cell_source = self.cell_to_row(cell_states)
        readback_index = 0
        for layer in self.layers[self.num_cell_layers :]:
            if isinstance(layer, RowLayer2P):
                folded_kv_weight = None if folded_kv_weights is None else folded_kv_weights[readback_index]
                readback_index += 1
                rows = self._run_encoder_layer(layer, rows, eval_pos, cell_source, folded_kv_weight)
            else:
                rows = self._run_encoder_layer(layer, rows, eval_pos)
        return self.row_out_norm(rows), cell_states

    @torch.no_grad()
    def forward_chunked(
        self,
        cells: torch.Tensor,
        y: torch.Tensor,
        eval_pos: int,
        *,
        row_chunk: int,
        column_chunk: int,
        compute_device: torch.device,
    ) -> torch.Tensor:
        """:meth:`forward`'s normalized row states, never holding the whole table on ``compute_device``.

        ``cells`` is the embedded table ``[batch, rows, groups, cell_dim]`` on its residual device
        (the GPU, or host RAM when it does not fit) and is overwritten. ``y``: ``[batch, rows]``
        with NaN on query rows. Every step is the layer's own function on a slice:

        * column attention reads every row of its column, so it runs over ``column_chunk`` columns;
        * the target-stream and phase-B row attentions read only the context rows' keys, so those
          keys are normalized once per layer and each ``row_chunk`` of rows attends to them;
        * everything else is per row (MLPs, feature attention, the read-back from the row's own
          cells), so it runs over ``row_chunk`` rows. The cells' row projection is never
          materialized for the whole table: each row chunk projects its own cells.

        The target stream ``[batch, rows, width]`` lives beside ``cells`` on the residual device.
        Results match :meth:`forward` up to floating-point reassociation from the smaller batches.
        Returns ``[batch, rows, width]`` on the residual device.
        """
        if not 0 < eval_pos <= cells.shape[1]:
            raise ValueError("two-phase encoder requires a non-empty context prefix")
        residual_device = cells.device
        batch, total_rows, n_groups, _ = cells.shape
        row_slices = [slice(start, min(start + row_chunk, total_rows)) for start in range(0, total_rows, row_chunk)]
        y = y.to(compute_device)

        rows = torch.empty((batch, total_rows, self.width), dtype=cells.dtype, device=residual_device)
        for part in row_slices:
            rows[:, part] = self.target_encoder(y[:, part]).to(cells.dtype).flatten(-2).to(residual_device)

        for layer in self.layers[: self.num_cell_layers]:
            for start in range(0, n_groups, column_chunk):
                cols = slice(start, min(start + column_chunk, n_groups))
                cells[:, :, cols] = layer.apply_column_attention(cells[:, :, cols].to(compute_device), eval_pos).to(
                    residual_device
                )
            # Keys from the layer's input, taken before any row chunk below is overwritten.
            context_keys = (
                layer.target_norms[0](rows[:, :eval_pos].to(compute_device)).unsqueeze(1)
                if layer.has_stage_a_row_attn
                else None
            )
            for part in row_slices:
                part_rows = rows[:, part].to(compute_device)
                if context_keys is not None:
                    part_rows = layer.attend_target_rows_to_context(
                        part_rows, layer.target_norms[0](part_rows).unsqueeze(1), context_keys, row_start=part.start
                    )
                part_cells, part_targets = layer.apply_row_mlps_and_feature_attention(
                    cells[:, part].to(compute_device), part_rows
                )
                cells[:, part] = part_cells.to(residual_device)
                rows[:, part] = part_targets.flatten(-2).to(residual_device)
            del context_keys

        # Boundary: re-inject the context labels; cells become the final cell states in place.
        for part in row_slices:
            part_rows = rows[:, part].to(compute_device)
            n_context = min(max(eval_pos - part.start, 0), part.stop - part.start)
            if n_context:
                bias = self._embed_context_labels(y[:, part.start : part.start + n_context])
                part_rows = torch.cat(
                    (part_rows[:, :n_context] + bias.to(part_rows.dtype), part_rows[:, n_context:]), 1
                )
            rows[:, part] = part_rows.to(residual_device)
            cells[:, part] = self.cell_out_norm(cells[:, part].to(compute_device)).to(residual_device)

        folded_kv_weights = (
            self.get_folded_readback_kv_weights()
            if self.is_readback_projection_folded(batch * total_rows * n_groups)
            else None
        )
        readback_index = 0
        for layer in self.layers[self.num_cell_layers :]:
            folded_kv_weight = None
            if isinstance(layer, RowLayer2P) and folded_kv_weights is not None:
                folded_kv_weight = folded_kv_weights[readback_index]
            readback_index += int(isinstance(layer, RowLayer2P))
            context_keys = layer.attn_norm(rows[:, :eval_pos].to(compute_device)).unsqueeze(1)
            for part in row_slices:
                part_rows = rows[:, part].to(compute_device)
                part_rows = layer.attend_rows_to_context(
                    part_rows, layer.attn_norm(part_rows).unsqueeze(1), context_keys, row_start=part.start
                )
                if isinstance(layer, RowLayer2P):
                    assert self.cell_to_row is not None
                    part_cells = cells[:, part].to(compute_device)
                    cell_source = part_cells if folded_kv_weight is not None else self.cell_to_row(part_cells)
                    part_rows = layer.apply_readback_and_mlp(part_rows, cell_source, folded_kv_weight)
                else:
                    part_rows = layer.apply_row_mlp(part_rows)
                rows[:, part] = part_rows.to(residual_device)
            del context_keys

        # A new tensor, not written back into ``rows``: the output keeps the norm's dtype, as in forward().
        out = None
        for part in row_slices:
            normalized = self.row_out_norm(rows[:, part].to(compute_device))
            if out is None:
                out = torch.empty((batch, total_rows, self.width), dtype=normalized.dtype, device=residual_device)
            out[:, part] = normalized.to(residual_device)
        assert out is not None
        return out
