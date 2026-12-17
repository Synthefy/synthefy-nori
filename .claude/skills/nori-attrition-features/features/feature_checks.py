"""Two checks for a feature table: nothing reads the future, and each block earns its columns.

``get_columns_that_read_the_future`` rebuilds sampled rows from a log cut at
their cutoff and reports every column that changed. It must return an empty list.

``get_block_contributions`` measures what each block adds, two ways, with any
scorer you pass in. Use it to decide which blocks to keep.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from event_features import (
    CUTOFF_COLUMN,
    EventLogSchema,
    FeatureBlockFunction,
    FeatureSettings,
    get_feature_table,
    get_feature_vocabulary,
)


def get_sampled_row_groups(rows: pd.DataFrame, sample_size: int, seed: int) -> list[pd.DataFrame]:
    """Return groups of rows that share one cutoff, for rebuilding against a log cut at that cutoff.

    Snapshot tables (many rows per cutoff) give up to ``sample_size`` whole
    cutoffs: the oldest, the newest and evenly spaced ones between. Tables with
    a cutoff per entity give ``sample_size`` single rows chosen at random.
    """
    cutoffs = rows[CUTOFF_COLUMN].drop_duplicates().sort_values().reset_index(drop=True)
    if len(cutoffs) <= max(sample_size, len(rows) // 50):
        positions = np.unique(np.linspace(0, len(cutoffs) - 1, num=min(sample_size, len(cutoffs))).round().astype(int))
        return [rows[rows[CUTOFF_COLUMN] == cutoffs[position]] for position in positions]
    chosen = rows.sample(n=min(sample_size, len(rows)), random_state=seed)
    return [chosen.iloc[[position]] for position in range(len(chosen))]


def get_columns_that_read_the_future(
    events: pd.DataFrame,
    rows: pd.DataFrame,
    schema: EventLogSchema,
    settings: FeatureSettings,
    sample_size: int = 3,
    extra_blocks: tuple[FeatureBlockFunction, ...] = (),
    seed: int = 0,
) -> list[str]:
    """Return the feature columns whose values change when every event at or after a row's cutoff is removed.

    For each sampled group of rows sharing a cutoff, the table is built twice:
    from the whole log and from the log cut at that cutoff, with one vocabulary
    for both. A column that differs read something dated at or after the
    cutoff, so it would carry the outcome into the features. An empty list is
    the only acceptable result. Run it after adding any block of your own.
    """
    vocabulary = get_feature_vocabulary(events, schema, settings)
    leaking: set[str] = set()
    for group in get_sampled_row_groups(rows, sample_size, seed):
        cutoff = group[CUTOFF_COLUMN].iloc[0]
        from_whole_log = get_feature_table(events, group, schema, settings, vocabulary, extra_blocks)
        from_cut_log = get_feature_table(
            events[events[schema.timestamp] < cutoff], group, schema, settings, vocabulary, extra_blocks
        )
        for column in from_whole_log.columns:
            whole, cut = from_whole_log[column], from_cut_log[column]
            if pd.api.types.is_numeric_dtype(whole) and pd.api.types.is_numeric_dtype(cut):
                is_same = np.isclose(whole.to_numpy(float), cut.to_numpy(float), rtol=1e-9, atol=1e-12, equal_nan=True)
            else:
                is_same = (whole == cut) | (whole.isna() & cut.isna())
            if not bool(np.all(is_same)):
                leaking.add(column)
    return sorted(leaking)


def get_block_contributions(
    block_names: list[str],
    get_metrics_for_columns: Callable[[np.ndarray], dict[str, float]],
    core_block_name: str = "activity",
) -> dict[str, dict[str, float]]:
    """Return what each feature block adds, measured two ways.

    ``block_names`` gives the block of every feature column, in column order.
    ``get_metrics_for_columns`` takes column positions and returns ranking
    metrics (``roc_auc``, ``pr_auc``) for a model that sees only those columns,
    measured on rows the model did not fit on. Per block the result holds
    ``column_count`` and four gains:

    ``roc_auc_gain``, ``pr_auc_gain``
        every column minus every column without the block: does the full table
        need it? Blocks that repeat each other all read near zero here even when
        together they matter.
    ``roc_auc_gain_over_core``, ``pr_auc_gain_over_core``
        the core block plus this block, minus the core block alone: does the
        block carry signal of its own?

    Zero on both: noise, delete it. A gain over the core and zero when left out:
    real signal other blocks also carry. A gain on both: signal nothing else has.
    """
    block_of_column = np.asarray(block_names)
    with_all = get_metrics_for_columns(np.arange(len(block_of_column)))
    contributions = {"all blocks": {"column_count": int(len(block_of_column)), **with_all}}
    is_core = block_of_column == core_block_name
    core_alone = get_metrics_for_columns(np.flatnonzero(is_core)) if is_core.any() else None
    if core_alone is not None:
        contributions[f"{core_block_name} alone"] = {"column_count": int(is_core.sum()), **core_alone}
    for block_name in sorted(set(block_names)):
        is_block = block_of_column == block_name
        without_block = get_metrics_for_columns(np.flatnonzero(~is_block))
        contributions[block_name] = {
            "column_count": int(is_block.sum()),
            "roc_auc_gain": with_all["roc_auc"] - without_block["roc_auc"],
            "pr_auc_gain": with_all["pr_auc"] - without_block["pr_auc"],
        }
        if core_alone is not None and block_name != core_block_name:
            core_plus_block = get_metrics_for_columns(np.flatnonzero(is_core | is_block))
            contributions[block_name]["roc_auc_gain_over_core"] = core_plus_block["roc_auc"] - core_alone["roc_auc"]
            contributions[block_name]["pr_auc_gain_over_core"] = core_plus_block["pr_auc"] - core_alone["pr_auc"]
    return contributions


def get_uninformative_columns(feature_table: pd.DataFrame, feature_columns: list[str]) -> dict[str, list[str]]:
    """Return the feature columns a model cannot use, as ``constant`` and ``repeats`` lists.

    ``constant`` columns have one value or are all missing; ``repeats`` are identical to an earlier column.
    Every column costs Nori context rows, so drop these before fitting.
    """
    constant = [column for column in feature_columns if feature_table[column].nunique(dropna=True) <= 1]
    remaining = [column for column in feature_columns if column not in set(constant)]
    hashes = (
        pd.util.hash_pandas_object(feature_table[remaining].T.fillna(np.inf), index=False)
        if remaining
        else pd.Series(dtype="uint64")
    )
    seen: dict[int, str] = {}
    repeats = []
    for column, value_hash in zip(remaining, hashes.to_numpy()):
        if value_hash in seen and feature_table[column].equals(feature_table[seen[value_hash]]):
            repeats.append(column)
        else:
            seen.setdefault(value_hash, column)
    return {"constant": constant, "repeats": repeats}
