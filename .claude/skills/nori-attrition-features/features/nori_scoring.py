"""Score a feature table with Nori inside a GPU memory limit, choose which labelled rows it reads, and measure it.

Nori holds the labelled rows it conditions on (its context) in GPU memory while it scores. That gives two
choices a tree model does not have: how many labelled rows to give it and which ones. A tree model gets better
with more rows; Nori can get worse when the extra rows come from cutoffs unlike the one being scored.

``get_fit_row_limit``                  how many labelled rows fit at a table width and memory limit
``get_context_row_positions``          which labelled rows to use, by one of ``CONTEXT_RULES``
``get_nori_scores``                    fit and score in memory-sized passes under a hard per-process cap
``get_nori_bagged_scores``             mean rank over Nori runs on random halves of the columns
``get_nori_replay_metrics``            snapshots: score one past cutoff from cutoffs whose outcome had ended
``get_nori_cross_validation_metrics``  one row per entity: out-of-fold scores, folds grouped by entity

Import this module before anything else imports torch, so the allocator setting below takes effect.
"""

from __future__ import annotations

import functools
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

LABELLED_CELLS_PER_GB = 40_000  # labelled rows x columns per GB of the limit; 45,000 ran within 1 GB of the cap
PASS_CELLS_PER_GB = 44_000  # labelled plus scored cells one predict call may hold per GB of the limit
MAXIMUM_CONTEXT_ROWS = 50_000  # time cap: 50,000 rows x 32 columns scored 17,000 rows in about 3 minutes
CONTEXT_RULES = ("newest cutoffs", "newest and same season last year", "random over all cutoffs")
SAME_SEASON_DAYS_BEFORE = (335, 395)  # fit cutoffs this many days before the scored cutoff count as last year's season


def get_fit_row_limit(column_count: int, limit_gb: float) -> int:
    """Return the most labelled rows Nori should read at this table width under a GPU memory limit in GB.

    Memory sets the limit for wide tables. Narrow tables would fit hundreds of thousands of rows, but the time
    each predict call takes grows faster than the row count, so the limit never exceeds MAXIMUM_CONTEXT_ROWS.
    """
    return max(1, min(MAXIMUM_CONTEXT_ROWS, int(LABELLED_CELLS_PER_GB * limit_gb / column_count)))


def get_scored_rows_per_pass(column_count: int, limit_gb: float, context_row_count: int) -> int:
    """Return how many rows to score per predict call: what the memory left after the labelled rows holds.

    Every predict call reads the whole context again, so a few large passes are much faster than many small
    ones. A context at the row limit leaves room for a few hundred scored rows per pass; a smaller one, more.
    """
    free_cells = PASS_CELLS_PER_GB * limit_gb - context_row_count * column_count
    return max(32, int(free_cells / column_count))


def get_newest_cutoff_rows(
    cutoff_of_row: np.ndarray, candidate_rows: np.ndarray, row_limit: int, generator: np.random.Generator
) -> np.ndarray:
    """Return up to ``row_limit`` of the candidate row positions, whole cutoffs from the newest backwards.

    The last cutoff taken is sampled at random to fill the limit exactly.
    """
    chosen: list[np.ndarray] = []
    room = row_limit
    for cutoff in np.sort(np.unique(cutoff_of_row[candidate_rows]))[::-1]:
        if room <= 0:
            break
        rows_of_cutoff = candidate_rows[cutoff_of_row[candidate_rows] == cutoff]
        if len(rows_of_cutoff) > room:
            rows_of_cutoff = generator.choice(rows_of_cutoff, size=room, replace=False)
        chosen.append(rows_of_cutoff)
        room -= len(rows_of_cutoff)
    return np.sort(np.concatenate(chosen)) if chosen else np.array([], dtype=int)


def get_context_row_positions(
    cutoff_of_row: np.ndarray,
    is_fit: np.ndarray,
    row_limit: int,
    rule: str = "newest cutoffs",
    score_cutoff: np.datetime64 | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Return the sorted positions of the labelled rows Nori should read, at most ``row_limit`` of them.

    ``cutoff_of_row`` is every row's cutoff (datetime64); ``is_fit`` marks the rows whose label may be used.
    When every fit row fits, all of them are returned whatever the rule. Otherwise:

    ``newest cutoffs``
        whole cutoffs from the newest backwards: the rows closest in time to the ones being scored.
    ``newest and same season last year``
        up to half the rows from fit cutoffs 335 to 395 days before ``score_cutoff`` (their outcome windows
        cover the same weeks of the year as the scored rows' window), the rest from the newest cutoffs.
        With no fit cutoff in that range it returns the same rows as ``newest cutoffs``.
    ``random over all cutoffs``
        a uniform draw over every fit row.
    """
    if rule not in CONTEXT_RULES:
        raise ValueError(f"rule must be one of {CONTEXT_RULES}, not {rule!r}")
    generator = np.random.default_rng(seed)
    fit_rows = np.flatnonzero(is_fit)
    if len(fit_rows) <= row_limit:
        return fit_rows
    if rule == "random over all cutoffs":
        return np.sort(generator.choice(fit_rows, size=row_limit, replace=False))
    if rule == "newest cutoffs":
        return get_newest_cutoff_rows(cutoff_of_row, fit_rows, row_limit, generator)
    if score_cutoff is None:
        raise ValueError("the same-season rule needs score_cutoff, the cutoff of the rows being scored")
    days_before = (np.datetime64(score_cutoff, "D") - cutoff_of_row[fit_rows].astype("datetime64[D]")).astype(int)
    is_last_season = (days_before >= SAME_SEASON_DAYS_BEFORE[0]) & (days_before <= SAME_SEASON_DAYS_BEFORE[1])
    last_season_rows = fit_rows[is_last_season]
    if len(last_season_rows) > row_limit // 2:
        last_season_rows = generator.choice(last_season_rows, size=row_limit // 2, replace=False)
    newest_rows = get_newest_cutoff_rows(
        cutoff_of_row, fit_rows[~is_last_season], row_limit - len(last_season_rows), generator
    )
    return np.sort(np.concatenate([newest_rows, last_season_rows]))


@functools.lru_cache(maxsize=4)
def get_capped_nori_regressor(device: str, limit_gb: float, model: str = "nori-1-5"):
    """Return a ``NoriRegressor`` on ``device`` whose process may use at most ``limit_gb`` of that GPU.

    The cap is hard: past it the process fails with an out-of-memory error instead of pushing another job
    off the card. One regressor per (device, limit, model) is kept, so the weights load once.
    """
    import torch
    from synthefy_nori import NoriRegressor

    torch_device = torch.device(device)
    total_bytes = torch.cuda.get_device_properties(torch_device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, limit_gb * 2**30 / total_bytes), torch_device)
    return NoriRegressor(
        model=model,
        device=torch_device,
        memory_policy={
            "allow_subsample": False,
            "gpu_budget_absolute_gb": 0.4 * limit_gb,
            "elements_budget": int(1.2 * PASS_CELLS_PER_GB * limit_gb),
        },
    )


def get_nori_scores(
    fit_matrix: np.ndarray,
    fit_labels: np.ndarray,
    score_matrix: np.ndarray,
    device: str = "cuda:0",
    limit_gb: float = 24.0,
    model: str = "nori-1-5",
) -> np.ndarray:
    """Return Nori's prediction for every scored row, conditioned on the given labelled rows, within ``limit_gb``.

    Pass a yes/no outcome as 0.0/1.0 labels; the result ranks rows by risk and is not a calibrated probability.
    Scored rows go through in passes sized to the cap. Raises ``ValueError`` when the labelled rows exceed
    ``get_fit_row_limit``: choose which ones with ``get_context_row_positions`` first.
    """
    fit_matrix = np.asarray(fit_matrix, dtype=np.float32)
    score_matrix = np.asarray(score_matrix, dtype=np.float32)
    column_count = fit_matrix.shape[1]
    fit_row_limit = get_fit_row_limit(column_count, limit_gb)
    if len(fit_matrix) > fit_row_limit:
        raise ValueError(
            f"{len(fit_matrix)} labelled rows x {column_count} columns do not fit in {limit_gb} GB; "
            f"at most {fit_row_limit} rows fit. Choose them with get_context_row_positions or drop columns."
        )
    regressor = get_capped_nori_regressor(device, float(limit_gb), model)
    regressor.fit(fit_matrix, np.asarray(fit_labels, dtype=float))
    rows_per_pass = get_scored_rows_per_pass(column_count, limit_gb, len(fit_matrix))
    return np.concatenate(
        [
            np.asarray(regressor.predict(score_matrix[start : start + rows_per_pass]), dtype=float).ravel()
            for start in range(0, len(score_matrix), rows_per_pass)
        ]
    )


def get_column_bags(column_count: int, bag_count: int, column_share: float, seed: int) -> list[np.ndarray]:
    """Return ``bag_count`` sorted arrays of column positions, each a random ``column_share`` of the columns."""
    generator = np.random.default_rng(seed)
    bag_size = max(1, int(round(column_share * column_count)))
    return [np.sort(generator.choice(column_count, size=bag_size, replace=False)) for _ in range(bag_count)]


def get_nori_bagged_scores(
    fit_matrix: np.ndarray,
    fit_labels: np.ndarray,
    score_matrix: np.ndarray,
    bag_count: int = 8,
    column_share: float = 0.5,
    seed: int = 0,
    device: str = "cuda:0",
    limit_gb: float = 24.0,
    model: str = "nori-1-5",
) -> np.ndarray:
    """Return the mean rank (0 to 1, higher is riskier) of Nori's scores over random column subsets.

    Each bag is one ``get_nori_scores`` call on the same labelled rows and a random ``column_share`` of the
    columns. Averaging the bags' ranks cuts the noise a wide table adds; it costs ``bag_count`` calls. With
    ``bag_count=1`` this is one call on every column, ranked.
    """
    score_count = len(score_matrix)
    if bag_count == 1:
        return rankdata(get_nori_scores(fit_matrix, fit_labels, score_matrix, device, limit_gb, model)) / score_count
    bags = get_column_bags(np.shape(fit_matrix)[1], bag_count, column_share, seed)
    bag_ranks = [
        rankdata(get_nori_scores(fit_matrix[:, columns], fit_labels, score_matrix[:, columns], device, limit_gb, model))
        for columns in bags
    ]
    return np.mean(bag_ranks, axis=0) / score_count


def get_ranking_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Return ROC AUC and PR AUC (average precision) of risk scores against 0/1 labels."""
    return {"roc_auc": float(roc_auc_score(labels, scores)), "pr_auc": float(average_precision_score(labels, scores))}


def get_nori_replay_metrics(
    matrix: np.ndarray,
    labels: np.ndarray,
    cutoff_of_row: np.ndarray,
    replay_cutoff: np.datetime64,
    horizon_days: int,
    rule: str = "newest cutoffs",
    row_limit: int | None = None,
    device: str = "cuda:0",
    limit_gb: float = 24.0,
    scored_row_limit: int | None = None,
    seed: int = 0,
    bag_count: int = 1,
) -> dict[str, float]:
    """Return Nori's ROC AUC and PR AUC at one replayed cutoff, with the number of context and scored rows.

    The replay scores the rows of ``replay_cutoff`` from labelled rows whose whole outcome window had ended by
    then (cutoff + ``horizon_days`` <= ``replay_cutoff``), which is the gap the real scoring will have. Rows
    with no label (NaN) are left out of both, so the whole table can be passed. ``row_limit`` caps the context
    below what memory allows (to compare context sizes); ``scored_row_limit`` scores a random subset of the
    replayed rows for speed. Keep ``seed`` fixed when comparing tables or rules,
    so every variant is scored on the same rows. ``bag_count`` above 1 scores with ``get_nori_bagged_scores``.
    """
    replay_cutoff = np.datetime64(replay_cutoff)
    has_label = ~np.isnan(np.asarray(labels, dtype=float))
    is_scored = (cutoff_of_row == replay_cutoff) & has_label
    is_fit = (cutoff_of_row + np.timedelta64(horizon_days, "D") <= replay_cutoff) & has_label
    scored_rows = np.flatnonzero(is_scored)
    if scored_row_limit is not None and len(scored_rows) > scored_row_limit:
        scored_rows = np.sort(np.random.default_rng(seed).choice(scored_rows, size=scored_row_limit, replace=False))
    context_limit = get_fit_row_limit(matrix.shape[1], limit_gb)
    if row_limit is not None:
        context_limit = min(context_limit, row_limit)
    context = get_context_row_positions(cutoff_of_row, is_fit, context_limit, rule, replay_cutoff, seed)
    scores = get_nori_bagged_scores(
        matrix[context], labels[context], matrix[scored_rows], bag_count, seed=seed, device=device, limit_gb=limit_gb
    )
    return {
        **get_ranking_metrics(labels[scored_rows], scores),
        "context_rows": len(context),
        "scored_rows": len(scored_rows),
    }


def get_nori_cross_validation_metrics(
    matrix: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    fold_count: int = 5,
    device: str = "cuda:0",
    limit_gb: float = 24.0,
    seed: int = 0,
    bag_count: int = 1,
) -> dict[str, float]:
    """Return Nori's out-of-fold ROC AUC and PR AUC, folds stratified by label and grouped by ``groups`` (the entity).

    Each fold's labelled rows are a random subset when they exceed what memory allows. ``bag_count`` above 1
    scores each fold with ``get_nori_bagged_scores``.
    """
    generator = np.random.default_rng(seed)
    scores = np.zeros(len(labels))
    context_limit = get_fit_row_limit(matrix.shape[1], limit_gb)
    folds = StratifiedGroupKFold(fold_count, shuffle=True, random_state=seed).split(matrix, labels, groups)
    for fit_rows, held_out_rows in folds:
        if len(fit_rows) > context_limit:
            fit_rows = np.sort(generator.choice(fit_rows, size=context_limit, replace=False))
        scores[held_out_rows] = get_nori_bagged_scores(
            matrix[fit_rows],
            labels[fit_rows],
            matrix[held_out_rows],
            bag_count,
            seed=seed,
            device=device,
            limit_gb=limit_gb,
        )
    return get_ranking_metrics(labels, scores)
