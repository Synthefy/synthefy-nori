"""Feature blocks for one dataset: the place for what the general blocks cannot know.

The blocks in ``event_features.py`` describe any event log. Your log has columns
and meanings they do not read: a fee flag, a product code, a decline reason, a
known billing cycle, the fact that one event type is a salary. Write a block for
each idea here, list it in ``EXTRA_BLOCKS``, and keep it only if it measures
(``feature_checks.get_block_contributions``) and reads no future
(``feature_checks.get_columns_that_read_the_future``).

A block is a function that takes

    history   events strictly before each row's cutoff, from
              ``get_history_before_cutoff``: every schema column plus
              ``days_before_cutoff``, ``days_since_first_event``, ``is_recent``,
              ``is_prior``, ``is_in_comparison_window``, ``event_day`` and, when
              the log has a measure, ``event_size``
    rows      one row per (entity, cutoff)
    schema    the ``EventLogSchema``
    settings  the ``FeatureSettings``

and returns a frame indexed by (entity, cutoff) with one column per feature.
Its columns are added as ``custom__<function name>__<column>``.

Rules: read only ``history`` (it holds nothing at or after the cutoff); give
every row a value or NaN, never 0 for "could not measure"; prefer ratios
inside one entity (recent against prior, the entity against its own past) to
raw totals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from event_features import EventLogSchema, FeatureSettings, get_row_index, get_row_key, get_share


def get_round_amount_features(
    history: pd.DataFrame, rows: pd.DataFrame, schema: EventLogSchema, settings: FeatureSettings
) -> pd.DataFrame:
    """Return how often the entity's event sizes are round numbers. A worked example of a block.

    Round amounts are usually transfers and cash, not purchases. An entity whose
    recent events turn round is moving money rather than spending it.

    ``round_share_of_events_recent`` and ``_prior``: events whose size is a
    whole multiple of 100. ``round_share_shift``: recent minus prior. NaN when
    the window has no events or the log has no measure.
    """
    row_key = get_row_key(schema)
    all_rows = get_row_index(rows, schema)
    features = pd.DataFrame(index=all_rows)
    if "event_size" not in history.columns:
        return features.assign(
            round_share_of_events_recent=np.nan, round_share_of_events_prior=np.nan, round_share_shift=np.nan
        )
    is_round = (history["event_size"] > 0) & (np.mod(history["event_size"], 100) == 0)
    flagged = history[row_key + ["is_recent", "is_prior"]].assign(is_round=is_round.astype(float))
    for window_name in ("recent", "prior"):
        in_window = flagged[flagged[f"is_{window_name}"]].groupby(row_key)["is_round"]
        features[f"round_share_of_events_{window_name}"] = get_share(in_window.sum(), in_window.size().astype(float))
    features["round_share_shift"] = features["round_share_of_events_recent"] - features["round_share_of_events_prior"]
    return features


# build_feature_table.py adds every function listed here when ``custom_blocks: true``.
# Example: EXTRA_BLOCKS = [get_round_amount_features]
EXTRA_BLOCKS: list = []
