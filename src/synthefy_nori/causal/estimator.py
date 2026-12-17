"""NoriCausal — zero-shot causal structure from a single observational table.

    from synthefy_nori.causal import NoriCausal
    causal = NoriCausal(checkpoint="noricausal_31m.pt").fit(X, y)    # y optional
    causal.adjacency_          # (T, T) edge probabilities, [i, j] = P(node i -> node j)

By default no cutoff is applied (``threshold=None``): the output is the probability matrix. With a
cutoff, e.g. ``NoriCausal(threshold=0.8)``, ``graph_`` (0/1, no two-cycles), ``edges_`` and
``parents()`` / ``children()`` are also set.

Nodes are the columns of ``X`` followed by ``y`` (when given). Inference modes:

* ``"auto"`` (default): with ``y`` and at most ``target_max_features`` features, one target-aware pass
  with ``y`` as the target; with ``y`` and more features, target-aware subgraph voting in which ``y``
  takes the target slot of every subset that contains it; without ``y``, ``"subgraph"``.
* ``"subgraph"``: ``n_subsets`` random subsets of at most ``window`` columns; each subset is read once
  with its last column as the model's target slot (``y`` gets no special role), and every pair's
  logits are averaged over the subsets that contain it. This is the protocol of the CausalArena
  evaluation; it costs ``n_subsets`` forward passes.
* Target-aware voting (``"auto"`` on a wide table) then adds target-anchored subsets (``y`` plus the
  ``window - 1`` features least often seen with it) until every feature has shared at least
  ``min_target_coverage`` subsets with ``y``, so each feature's score against ``y`` is a model reading.

In voting, a pair never sampled together gets ``UNCOVERED_LOGIT`` (probability ~0): it is never an
edge and ranks below every scored pair. ``pair_coverage_`` counts the subsets behind every pair.
* ``"target"``: one target-aware pass with ``y`` as the target (requires ``y``).
* ``"null"``: one pass with no privileged column.
* ``"ensemble"``: ``n_targets`` target-aware passes over the full table, each with a different randomly
  chosen column (distinct, ``y`` included in the draw but given no special role) moved into the target
  slot; the edge probabilities are averaged over the passes. It costs ``n_targets`` forward passes and,
  unlike subgraph voting, every pass sees every column. ``targets_`` lists the columns used.

Focused re-scoring (``mode="ensemble"`` with ``focused=True``) is for wide tables, where the full-table passes
add spurious shortcut edges (``a -> c`` when the truth is ``a -> b -> c``). On a table with at least
``focused_min_nodes`` nodes, every node ``j`` also gets one target-aware pass over a ``focused_window``-column
table: ``j`` (in the target slot) and the ``focused_window - 1`` columns with the highest ensemble probability
with ``j`` in either direction, so that its likely causes, effects and mediators are read together at a width
the model was trained on. ``P(i -> j)`` from the passes of ``j`` and ``i`` are averaged into a focused estimate,
which is blended with the ensemble (``focused_blend`` is the focused weight). The passes are independent and run
batched. Smaller tables keep the plain ensemble output.

Rows above the model's ``max_rows`` (2048) are evenly subsampled inside the network.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from synthefy_nori.causal.registry import NORI_CAUSAL_MODELS, get_checkpoint_path_and_threshold

_NETWORK_CACHE: dict = {}
# Logit of a pair that no voting subset contained: probability ~2e-9, below every scored pair.
UNCOVERED_LOGIT = -20.0
# Focused re-scoring: rows per window at which one forward call takes the full focused_batch_size windows.
FOCUSED_ROWS_PER_WINDOW = 1024


def _get_cached_network(path, device):
    """Return ``(network, checkpoint metadata)`` for ``path`` on ``device``, loading it on first use."""
    key = (str(path), str(device))
    if key not in _NETWORK_CACHE:
        from synthefy_nori.causal._network import NoriCausalNetwork

        _NETWORK_CACHE[key] = NoriCausalNetwork.from_checkpoint(path, device)
    return _NETWORK_CACHE[key]


def get_decoded_graph(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    """Return the 0/1 graph of edges above ``threshold``, keeping only the stronger direction of any two-cycle."""
    edge_probabilities = np.asarray(probabilities, np.float64)
    graph = edge_probabilities > float(threshold)
    np.fill_diagonal(graph, False)
    both_directions = graph & graph.T
    graph &= ~(both_directions & (edge_probabilities < edge_probabilities.T))  # drop the weaker direction
    exact_tie = both_directions & (edge_probabilities == edge_probabilities.T)
    graph &= ~np.tril(exact_tie)  # exact ties: keep i -> j for i < j (as the eval harness does)
    return graph.astype(np.uint8)


def get_focused_edge_probabilities(network, table, probabilities, window, batch_size, device):
    """Focused estimate of every edge probability: one target-aware pass per node over that node and its
    ``window - 1`` strongest partners under ``probabilities``; ``P(i -> j)`` averaged over the passes of ``i`` and
    ``j`` (pairs no window covers keep ``probabilities``).

    The passes run at most ``batch_size`` at a time, fewer on long tables so that one call holds no more rows than
    ``batch_size`` windows of ``FOCUSED_ROWS_PER_WINDOW`` rows (memory stays bounded as the table grows). A node whose
    column has a missing or non-finite value gets no focused pass (a non-finite target would turn the whole pass
    into NaN); its pairs keep the focused estimates from the other side or else ``probabilities``."""
    import torch

    n_nodes = table.shape[1]
    window = min(window, n_nodes)
    rows = min(len(table), int(getattr(network, "max_rows", len(table))))
    per_call = max(1, min(int(batch_size), int(batch_size) * FOCUSED_ROWS_PER_WINDOW // max(rows, 1)))
    strength = np.maximum(probabilities, probabilities.T)
    np.fill_diagonal(strength, -1.0)
    partners = [np.argsort(-strength[node], kind="stable")[: window - 1] for node in range(n_nodes)]
    columns = torch.as_tensor(np.ascontiguousarray(table, dtype=np.float32), device=device)
    estimate_sum, estimate_count = np.zeros((n_nodes, n_nodes)), np.zeros((n_nodes, n_nodes))
    scorable = [node for node in range(n_nodes) if np.isfinite(table[:, node]).all()]
    for start in range(0, len(scorable), per_call):
        nodes = scorable[start : start + per_call]
        features = torch.stack([columns[:, torch.as_tensor(partners[node], device=device)] for node in nodes])
        targets = torch.stack([columns[:, node] for node in nodes])
        with torch.no_grad():
            logits = network.get_batched_edge_logits(features, targets).double().cpu().numpy()
        window_probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -80, 80)))
        for row, node in enumerate(nodes):
            others = partners[node]
            estimate_sum[others, node] += window_probabilities[row, : window - 1, window - 1]  # others -> node
            estimate_sum[node, others] += window_probabilities[row, window - 1, : window - 1]  # node -> others
            estimate_count[others, node] += 1
            estimate_count[node, others] += 1
    focused = np.where(estimate_count > 0, estimate_sum / np.maximum(estimate_count, 1), probabilities)
    np.fill_diagonal(focused, 0.0)
    return focused


class NoriCausal(BaseEstimator):
    """Estimate the causal graph over the columns of a table (plus an optional target).

    Parameters
    ----------
    model : str, default="noricausal-31m"
        Registry name (see :data:`synthefy_nori.causal.registry.NORI_CAUSAL_MODELS`).
    checkpoint : str or path, optional
        Checkpoint file; overrides the registry entry's environment variable.
    mode : {"auto", "subgraph", "target", "null", "ensemble"}, default="auto"
    target_max_features : int, default=25
        ``"auto"`` with ``y``: up to this many features use one target-aware pass, more use
        target-anchored subgraph voting.
    n_subsets, window : int, default=64, 30
        Subgraph voting: number of random column subsets and their maximum size.
    min_target_coverage : int, default=3
        Target-aware voting: target-anchored subsets are added until every feature has shared at least
        this many subsets with ``y``.
    n_targets : int, default=10
        ``"ensemble"``: number of distinct target columns (capped at the number of nodes).
    focused : bool, default=False
        ``"ensemble"`` only: re-score tables with at least ``focused_min_nodes`` nodes with focused passes
        (see the module docstring).
    focused_min_nodes, focused_window, focused_blend : int, int, float, default=50, 30, 0.5
        Focused re-scoring: the smallest table it applies to, the columns per focused pass (the node itself
        included) and the weight of the focused estimate in the blend with the ensemble.
    focused_batch_size : int, default=16
        Focused passes per forward call.
    threshold : None, float or "calibrated", default=None
        Edge-probability cutoff for ``graph_``. ``None`` skips decoding: only ``logits_`` /
        ``adjacency_`` are set (``graph_`` is ``None``). "calibrated" uses the registry value, which was
        calibrated on synthetic graphs in null-target mode, so it does not match the target-aware modes.
        When focused re-scoring applies, "calibrated" uses the registry's ``focused_threshold`` instead, chosen
        for the blended scores on synthetic 50-100 node graphs; a model without one needs a float threshold.
    device : str, default="auto"
    random_state : int, default=0

    Attributes
    ----------
    node_names_ : list[str]
    target_index_ : int or None
        Index of ``y`` among the nodes (the last one) when ``y`` was given.
    mode_ : str
        The procedure actually run: "target", "target_subgraph", "subgraph", "null" or "ensemble".
    targets_ : list[int] or None
        ``"ensemble"``: the node indices that took the target slot, in pass order; otherwise ``None``.
    focused_ : bool
        Whether focused re-scoring was applied (``focused=True`` and at least ``focused_min_nodes`` nodes).
    logits_, adjacency_ : np.ndarray, shape (T, T)
        Edge logits / probabilities, ``[i, j]`` for ``i -> j``; zero diagonal. In ``"ensemble"`` mode
        ``adjacency_`` is the mean probability over the passes and ``logits_`` the mean logit; with focused
        re-scoring ``adjacency_`` is the blended probability and ``logits_`` its logit.
    pair_coverage_ : np.ndarray, shape (T, T)
        Number of forward passes behind each pair (1 everywhere for the one-pass modes, ``len(targets_)``
        for ``"ensemble"``; 0 = never compared, scored ``UNCOVERED_LOGIT``).
    graph_ : np.ndarray, shape (T, T)
        0/1 graph at ``threshold_``, at most one direction per pair; ``None`` when ``threshold=None``.
    threshold_ : float or None
    edges_ : list[dict]
        Edges of ``graph_`` with their probability, most confident first.
    """

    def __init__(
        self,
        *,
        model="noricausal-31m",
        checkpoint=None,
        mode="auto",
        target_max_features=25,
        n_subsets=64,
        window=30,
        min_target_coverage=3,
        n_targets=10,
        focused=False,
        focused_min_nodes=50,
        focused_window=30,
        focused_blend=0.5,
        focused_batch_size=16,
        threshold=None,
        device="auto",
        random_state=0,
    ):
        self.model = model
        self.checkpoint = checkpoint
        self.mode = mode
        self.target_max_features = target_max_features
        self.n_subsets = n_subsets
        self.window = window
        self.min_target_coverage = min_target_coverage
        self.n_targets = n_targets
        self.focused = focused
        self.focused_min_nodes = focused_min_nodes
        self.focused_window = focused_window
        self.focused_blend = focused_blend
        self.focused_batch_size = focused_batch_size
        self.threshold = threshold
        self.device = device
        self.random_state = random_state

    # ------------------------------------------------------------------ fit
    def fit(self, X, y=None, feature_names=None, target_name="target"):
        import torch

        if self.mode not in ("auto", "subgraph", "target", "null", "ensemble"):
            raise ValueError(f"mode must be 'auto', 'subgraph', 'target', 'null' or 'ensemble', got {self.mode!r}")
        if self.mode == "ensemble" and int(self.n_targets) < 1:
            raise ValueError(f"n_targets must be at least 1, got {self.n_targets!r}")
        if self.mode == "target" and y is None:
            raise ValueError("mode='target' needs y")
        if self.focused and self.mode != "ensemble":
            raise ValueError(f"focused=True needs mode='ensemble', got mode={self.mode!r}")
        if self.focused and (int(self.focused_window) < 2 or not 0.0 <= float(self.focused_blend) <= 1.0):
            raise ValueError("focused_window must be at least 2 and focused_blend in [0, 1]")
        if feature_names is None and hasattr(X, "columns"):
            feature_names = [str(c) for c in X.columns]
        X = np.asarray(X, np.float32)
        if X.ndim != 2 or X.shape[1] < 1:
            raise ValueError(f"X must be 2-D with at least one column, got shape {X.shape}")
        names = list(feature_names) if feature_names is not None else [f"f{j}" for j in range(X.shape[1])]
        table = X if y is None else np.column_stack([X, np.asarray(y, np.float32).reshape(-1)])
        if y is not None:
            names = names + [target_name]
        if table.shape[1] < 2:
            raise ValueError("need at least two variables (columns of X plus y)")

        device = ("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else self.device
        path, calibrated_threshold = get_checkpoint_path_and_threshold(self.model, self.checkpoint)
        focused_threshold = NORI_CAUSAL_MODELS.get(self.model, {}).get("focused_threshold")
        network, self.checkpoint_meta_ = _get_cached_network(path, device)
        rng = np.random.default_rng(self.random_state)

        def _get_pass_logits(columns, null_target):
            """Logits of one forward pass over ``columns`` (last column = target slot unless ``null_target``)."""
            with torch.no_grad():
                if null_target:
                    placeholder = np.random.default_rng(0).standard_normal(len(columns)).astype(np.float32)
                    logits = network(
                        torch.as_tensor(columns, device=device),
                        torch.as_tensor(placeholder, device=device),
                        null_target=True,
                    )
                    return logits.float().cpu().numpy()[: columns.shape[1], : columns.shape[1]]
                logits = network(
                    torch.as_tensor(np.ascontiguousarray(columns[:, :-1]), device=device),
                    torch.as_tensor(np.ascontiguousarray(columns[:, -1]), device=device),
                )
                return logits.float().cpu().numpy()

        n_nodes = table.shape[1]
        target_index = n_nodes - 1 if y is not None else None
        mode = self.mode
        if mode == "auto":
            if target_index is None:
                mode = "subgraph"
            else:
                mode = "target" if X.shape[1] <= int(self.target_max_features) else "target_subgraph"
        self.mode_, self.targets_, self.focused_ = mode, None, False
        if mode in ("null", "target"):
            logits = _get_pass_logits(table, mode == "null")
            self.pair_coverage_ = np.ones((n_nodes, n_nodes), np.int64)
        elif mode == "ensemble":
            targets = [int(t) for t in rng.choice(n_nodes, size=min(int(self.n_targets), n_nodes), replace=False)]
            pass_logits = []
            for target in targets:  # the target moves to the last (target) slot; the others keep their order
                order = [column for column in range(n_nodes) if column != target] + [target]
                canonical = np.zeros((n_nodes, n_nodes))
                canonical[np.ix_(order, order)] = _get_pass_logits(table[:, order], False)
                pass_logits.append(canonical)
            pass_logits = np.asarray(pass_logits, np.float64)
            mean_probabilities = (1.0 / (1.0 + np.exp(-np.clip(pass_logits, -80, 80)))).mean(axis=0)
            self.targets_ = targets
            self.pair_coverage_ = np.full((n_nodes, n_nodes), len(targets), np.int64)
        else:
            window = min(max(int(self.window), 2), n_nodes)
            logit_sum, pair_count = np.zeros((n_nodes, n_nodes)), np.zeros((n_nodes, n_nodes), np.int64)

            def _add_subset_logits(subset):
                """Run one pass over ``subset`` (its last column in the target slot) and accumulate it."""
                logit_sum[np.ix_(subset, subset)] += _get_pass_logits(table[:, subset], False)
                pair_count[np.ix_(subset, subset)] += 1

            for _ in range(int(self.n_subsets)):
                subset = rng.permutation(n_nodes)[:window]
                if mode == "target_subgraph" and target_index in subset:  # the target takes the target slot
                    subset = np.append(subset[subset != target_index], target_index)
                _add_subset_logits(subset)
            if mode == "target_subgraph":
                features = np.arange(n_nodes - 1)
                while (target_coverage := pair_count[features, target_index]).min() < int(self.min_target_coverage):
                    least_covered = np.lexsort((rng.random(len(features)), target_coverage))[: window - 1]
                    _add_subset_logits(np.append(features[least_covered], target_index))
            logits = np.where(pair_count > 0, logit_sum / np.maximum(pair_count, 1), UNCOVERED_LOGIT)
            self.pair_coverage_ = pair_count
        if mode == "ensemble":  # average probabilities (not logits) over the passes
            logits, probabilities = pass_logits.mean(axis=0), mean_probabilities
            if self.focused and n_nodes >= int(self.focused_min_nodes):
                focused_probabilities = get_focused_edge_probabilities(
                    network, table, probabilities, int(self.focused_window), int(self.focused_batch_size), device
                )
                blend = float(self.focused_blend)
                probabilities = (1.0 - blend) * probabilities + blend * focused_probabilities
                clipped = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
                logits = np.log(clipped / (1.0 - clipped))
                self.focused_ = True
        else:
            logits = np.asarray(logits, np.float64)
            probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -80, 80)))
        np.fill_diagonal(logits, 0.0)
        np.fill_diagonal(probabilities, 0.0)

        self.node_names_, self.target_index_ = names, target_index
        self.logits_, self.adjacency_ = logits, probabilities
        self.n_rows_, self.device_ = int(len(table)), device
        if self.threshold is None:
            self.threshold_, self.graph_, self.edges_ = None, None, []
            return self
        if self.threshold == "calibrated":
            threshold = focused_threshold if self.focused_ else calibrated_threshold
            if threshold is None and self.focused_:
                raise ValueError(f"no calibrated focused threshold for model {self.model!r}; pass a float threshold")
        else:
            threshold = float(self.threshold)
        if threshold is None:
            raise ValueError(
                "threshold='calibrated' needs a registry model; pass a float threshold for a custom checkpoint"
            )
        self.threshold_ = float(threshold)
        self.graph_ = get_decoded_graph(probabilities, threshold)
        self.edges_ = sorted(
            (
                {"source": names[i], "target": names[j], "probability": float(probabilities[i, j])}
                for i, j in zip(*np.nonzero(self.graph_))
            ),
            key=lambda edge: -edge["probability"],
        )
        return self

    # ------------------------------------------------------------------ queries
    def _get_node_index(self, node):
        """Index of ``node`` (an int index or a node name) among ``node_names_``; needs a decoded graph."""
        check_is_fitted(self, "graph_")
        if self.graph_ is None:
            raise ValueError("fitted with threshold=None: no graph; read adjacency_ instead")
        return node if isinstance(node, (int, np.integer)) else self.node_names_.index(node)

    def parents(self, node):
        """Direct causes of ``node`` in ``graph_`` (names), most confident first."""
        child = self._get_node_index(node)
        parent_indices = np.nonzero(self.graph_[:, child])[0]
        order = np.argsort(-self.adjacency_[parent_indices, child])
        return [self.node_names_[i] for i in parent_indices[order]]

    def children(self, node):
        """Direct effects of ``node`` in ``graph_`` (names), most confident first."""
        parent = self._get_node_index(node)
        child_indices = np.nonzero(self.graph_[parent])[0]
        order = np.argsort(-self.adjacency_[parent, child_indices])
        return [self.node_names_[j] for j in child_indices[order]]

    def to_frame(self):
        """``adjacency_`` as a labelled pandas DataFrame (rows = cause, columns = effect)."""
        import pandas as pd

        check_is_fitted(self, "adjacency_")
        return pd.DataFrame(self.adjacency_, index=self.node_names_, columns=self.node_names_)
