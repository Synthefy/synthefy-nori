"""Turn an event log into one feature row per (entity, cutoff), ready for Nori or any tabular model.

Vocabulary used throughout:

entity
    The level that gets one row and one prediction: a customer, an account, a
    card, a subscription, a store, a device.
event
    One row of the log: a transaction, a login, an order, a call, a claim.
cutoff
    The moment a prediction is made. Features read events dated strictly before
    it. Whatever the label describes happens at or after it.
level below
    An identifier inside the entity that events carry: sub-account, authorized
    user, card, counterparty, product, merchant. Each gets a two-stage rollup:
    events -> one summary per member -> one summary of the members.
level above
    An identifier that contains the entity: relationship, household, company,
    branch. Each describes how the rest of the entity's family is doing.

Windows run back from the cutoff:

    history  ..............................................|
    prior    [cutoff - recent - prior, cutoff - recent)     |
    recent                          [cutoff - recent, cutoff)
                                                         cutoff

The comparison window is prior + recent. Most features compare an entity with
its own past, so they mean the same thing for a small entity and a large one.

Every block returns a frame indexed by (entity, cutoff) holding exactly the
rows asked for, so an entity with no usable history keeps its row: counts are 0
and ratios are NaN. NaN always means "could not be measured", never "zero".
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

CUTOFF_COLUMN = "cutoff"
DAYS_PER_YEAR = 365


@dataclass(frozen=True)
class EventSubset:
    """A named slice of the events that gets its own activity, window, decay and rhythm columns.

    name: the prefix of its columns, e.g. ``"card_purchase"``.
    column, values: the subset is the events whose ``column`` holds one of ``values``.

    Use one when the outcome is about one behaviour ("stopped buying with the
    card", "stopped receiving payroll"), or when one behaviour may be replacing
    another (card purchases falling while cash withdrawals rise).
    """

    name: str
    column: str
    values: tuple


@dataclass(frozen=True)
class EventLogSchema:
    """Which column of the event log plays which part. Only ``entity`` and ``timestamp`` are required.

    entity: the identifier that gets one row per cutoff.
    timestamp: when the event happened (datetime64).
    size_columns: non-negative additive measures: an amount with no direction,
        a quantity, a duration, a page count.
    signed_columns: additive measures whose sign is the direction: positive for
        money (or units) in, negative for out.
    state_columns: levels read off at each event, not added up: a balance, a
        credit limit, a plan price, a credit score.
    category_columns: descriptors of an event with a manageable number of values:
        event type, channel, merchant category, currency.
    levels_below: identifiers inside the entity (see the module docstring).
    levels_above: identifiers that contain the entity (see the module docstring).
    attribute_columns: describe the entity itself and (nearly) never change
        within it: industry, region, segment, acquisition channel.
    event_subsets: named slices that get their own block (see ``EventSubset``).
    recurring_stream_columns: columns whose values identify a repeating stream of
        events inside an entity: counterparty, merchant, payee, event type. A
        stream that came at a steady pace and has missed its next expected date
        is an early sign of business moving elsewhere.

    The first of ``signed_columns`` (as an absolute value), or else the first of
    ``size_columns``, is the "event size" every size-based feature reads.
    """

    entity: str
    timestamp: str
    size_columns: tuple[str, ...] = ()
    signed_columns: tuple[str, ...] = ()
    state_columns: tuple[str, ...] = ()
    category_columns: tuple[str, ...] = ()
    levels_below: tuple[str, ...] = ()
    levels_above: tuple[str, ...] = ()
    attribute_columns: tuple[str, ...] = ()
    event_subsets: tuple[EventSubset, ...] = ()
    recurring_stream_columns: tuple[str, ...] = ()


@dataclass(frozen=True)
class FeatureSettings:
    """Window lengths, limits and switches shared by every block.

    recent_days, prior_days: the two comparison windows (module docstring).
    trailing_window_days: further windows that end at the cutoff; each gets an
        event count, an active-day count and a logged size.
    decay_half_life_days: half-lives of the exponentially decayed activity rates.
        Each shorter rate is also divided by the longest one.
    maximum_history_days: events older than this are ignored, so a row built
        early in the log and a row built at its end read the same length of
        history. ``None`` reads everything.
    horizon_days: how far ahead the outcome looks. The rhythm block uses it for
        "has the entity been silent this long before?" and for the same stretch
        of the calendar one year earlier.
    period_days, period_count: the rhythm block cuts the last
        ``period_days * period_count`` days into equal periods.
    top_category_count: values of each category column that get their own share
        and count columns; the rest are pooled into ``other``.
    recurring_minimum_active_days, recurring_maximum_gap_variation,
    recurring_overdue_factor: a stream is recurring when it was active on at
        least that many days and the spread of its gaps is at most that fraction
        of their mean; it is overdue when its current silence exceeds the factor
        times its median gap.
    include_cutoff_calendar_position: add the cutoff's day number and month. Use
        it only when the rows you fit on and the rows you score have cutoffs
        spread over the same dates.
    include_time_of_week: add the time-of-week block. Off by default: turn it on
        when the way the entity uses its week is part of the story (a business
        account turning into a weekend-only one) and keep it only if it measures.
    peer_comparison_columns: feature columns to compare with the entity's peers;
        empty turns the peer block off.
    peer_group_columns: columns of the feature table that define the peers, e.g.
        ``("cutoff",)`` or ``("cutoff", "attribute__industry")``.
    peer_minimum_group_size: groups smaller than this get NaN.
    level_above_maximum_rows: the level-above block joins each parent's events to
        each row; it stops with an error above this many joined rows. A "parent"
        with thousands of members is a cohort: use the peer block for it.
    skip_blocks: block names or families to leave out, e.g. ``("rhythm",
        "mix")``. Families are the part of a block name before the colon.
    """

    recent_days: int = 30
    prior_days: int = 60
    trailing_window_days: tuple[int, ...] = (7, 14, 90, 180, 365)
    decay_half_life_days: tuple[int, ...] = (7, 30, 90)
    maximum_history_days: int | None = 365
    horizon_days: int = 60
    period_days: int = 30
    period_count: int = 12
    top_category_count: int = 8
    recurring_minimum_active_days: int = 3
    recurring_maximum_gap_variation: float = 0.5
    recurring_overdue_factor: float = 1.5
    include_cutoff_calendar_position: bool = False
    include_time_of_week: bool = False
    peer_comparison_columns: tuple[str, ...] = ()
    peer_group_columns: tuple[str, ...] = (CUTOFF_COLUMN,)
    peer_minimum_group_size: int = 30
    level_above_maximum_rows: int = 50_000_000
    skip_blocks: tuple[str, ...] = ()


@dataclass(frozen=True)
class FeatureVocabulary:
    """Values that must mean the same thing in every table built from one log.

    top_values: per category column, the values that get their own columns.
    value_codes: per category or attribute column, the number each value is
        coded as (its position among the column's sorted distinct values).
    """

    top_values: dict
    value_codes: dict


FeatureBlockFunction = Callable[[pd.DataFrame, pd.DataFrame, EventLogSchema, FeatureSettings], pd.DataFrame]


def get_schema_columns(schema: EventLogSchema) -> list[str]:
    """Return every event-log column the schema names, each once, in a stable order."""
    names = [schema.entity, schema.timestamp, *schema.size_columns, *schema.signed_columns, *schema.state_columns]
    names += [*schema.category_columns, *schema.levels_below, *schema.levels_above, *schema.attribute_columns]
    names += [subset.column for subset in schema.event_subsets] + list(schema.recurring_stream_columns)
    return list(dict.fromkeys(names))


def get_primary_size_column(schema: EventLogSchema) -> str | None:
    """Return the column whose absolute value is the event size, or ``None`` when the log has no measure."""
    if schema.signed_columns:
        return schema.signed_columns[0]
    if schema.size_columns:
        return schema.size_columns[0]
    return None


def get_row_key(schema: EventLogSchema) -> list[str]:
    """Return the two column names that identify one feature row: the entity and the cutoff."""
    return [schema.entity, CUTOFF_COLUMN]


def get_row_index(rows: pd.DataFrame, schema: EventLogSchema) -> pd.MultiIndex:
    """Return the (entity, cutoff) index of the rows asked for, in their order."""
    return pd.MultiIndex.from_frame(rows[get_row_key(schema)])


def get_share(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Return ``numerator / denominator`` with NaN where the denominator is zero or missing."""
    return numerator / denominator.where(denominator > 0)


def validate_event_log(events: pd.DataFrame, schema: EventLogSchema) -> None:
    """Raise ``ValueError`` when the event log cannot be rolled up as the schema describes."""
    missing = [name for name in get_schema_columns(schema) if name not in events.columns]
    if missing:
        raise ValueError(f"event log is missing columns: {missing}")
    if not pd.api.types.is_datetime64_any_dtype(events[schema.timestamp]):
        raise ValueError(f"{schema.timestamp!r} must be datetime64; parse it first")
    if events[schema.entity].isna().any():
        raise ValueError(f"{schema.entity!r} has missing values; every event needs an entity")
    for name in schema.size_columns:
        if (events[name] < 0).any():
            raise ValueError(f"size column {name!r} has negative values; list it under signed_columns instead")


def validate_rows(rows: pd.DataFrame, schema: EventLogSchema) -> None:
    """Raise ``ValueError`` when the rows table is not one row per (entity, cutoff) with a datetime cutoff."""
    row_key = get_row_key(schema)
    missing = [name for name in row_key if name not in rows.columns]
    if missing:
        raise ValueError(f"rows table is missing columns: {missing}")
    if not pd.api.types.is_datetime64_any_dtype(rows[CUTOFF_COLUMN]):
        raise ValueError("the rows table's cutoff column must be datetime64")
    if rows.duplicated(row_key).any():
        raise ValueError("rows table has duplicate (entity, cutoff) rows")


def get_sorted_distinct_values(values: pd.Series) -> list:
    """Return the distinct non-missing values of a column, sorted."""
    return pd.Index(values.dropna().unique()).sort_values().tolist()


def get_feature_vocabulary(
    events: pd.DataFrame, schema: EventLogSchema, settings: FeatureSettings
) -> FeatureVocabulary:
    """Return the category values that get their own columns and the code of every category and attribute value.

    Computed over the whole log, so every table built from the same log with
    this vocabulary has the same columns and codes. It reads which values
    occur, never an outcome.
    """
    top_values = {
        name: events[name].value_counts().head(settings.top_category_count).index.tolist()
        for name in schema.category_columns
    }
    coded_columns = list(dict.fromkeys([*schema.category_columns, *schema.attribute_columns]))
    value_codes = {
        name: {value: position for position, value in enumerate(get_sorted_distinct_values(events[name]))}
        for name in coded_columns
    }
    return FeatureVocabulary(top_values=top_values, value_codes=value_codes)


def get_history_before_cutoff(
    events: pd.DataFrame, rows: pd.DataFrame, schema: EventLogSchema, settings: FeatureSettings
) -> pd.DataFrame:
    """Return every event dated strictly before its row's cutoff, with window flags.

    ``rows`` has one row per prediction to make: the entity and a ``cutoff``
    timestamp. Added columns: ``days_before_cutoff``, ``days_since_first_event``
    (the row's oldest event, measured before ``maximum_history_days`` is
    applied), ``is_recent``, ``is_prior``, ``is_in_comparison_window``,
    ``event_day`` and, when the log has a measure, ``event_size``.

    The join repeats an entity's events once per row, so for many cutoffs of a
    large log build one cutoff at a time (``get_feature_blocks`` does).
    """
    row_key = get_row_key(schema)
    history = events[get_schema_columns(schema)].merge(rows[row_key], on=schema.entity, how="inner")
    history = history[history[schema.timestamp] < history[CUTOFF_COLUMN]].copy()
    history["days_before_cutoff"] = (history[CUTOFF_COLUMN] - history[schema.timestamp]) / pd.Timedelta(days=1)
    history["days_since_first_event"] = history.groupby(row_key)["days_before_cutoff"].transform("max")
    if settings.maximum_history_days is not None:
        history = history[history["days_before_cutoff"] <= settings.maximum_history_days].copy()
    comparison_days = settings.recent_days + settings.prior_days
    history["is_recent"] = history["days_before_cutoff"] <= settings.recent_days
    history["is_in_comparison_window"] = history["days_before_cutoff"] <= comparison_days
    history["is_prior"] = history["is_in_comparison_window"] & ~history["is_recent"]
    history["event_day"] = history[schema.timestamp].dt.normalize()
    size_column = get_primary_size_column(schema)
    if size_column is not None:
        history["event_size"] = history[size_column].astype(float).abs()
    return history.reset_index(drop=True)


def get_active_day_gaps(history: pd.DataFrame, schema: EventLogSchema) -> pd.DataFrame:
    """Return one row per silence between consecutive active days of an (entity, cutoff) row.

    Columns: the entity, ``cutoff`` and ``gap_days``, oldest gap first within a
    row. A row with a single active day has no gaps.
    """
    row_key = get_row_key(schema)
    active_days = history[row_key + ["event_day"]].drop_duplicates().sort_values(row_key + ["event_day"])
    active_days["gap_days"] = active_days.groupby(row_key)["event_day"].diff().dt.days
    return active_days.loc[active_days["gap_days"].notna(), row_key + ["gap_days"]]


def get_activity_features(
    history: pd.DataFrame, rows: pd.DataFrame, schema: EventLogSchema, settings: FeatureSettings
) -> pd.DataFrame:
    """Return level, recency, trend and gap features per (entity, cutoff).

    Levels for ``recent``, ``prior`` and ``history`` (0 when empty):
    ``event_count_*``, ``active_day_count_*`` and, with a measure,
    ``log_size_*`` (log1p of summed event size).

    Trend, unit-free (NaN when the comparison window is empty):
    ``recent_share_of_event_count``, ``recent_share_of_active_day_count`` and
    ``recent_share_of_size``: recent / (recent + prior). Flat activity gives
    recent_days / (recent_days + prior_days); an entity winding down sits below.
    ``events_per_active_day_recent`` and ``_prior``, and their ratio
    ``recent_over_prior_events_per_active_day``: fewer events on each visit.

    Recency and life stage: ``days_since_last_event``, ``days_since_first_event``
    (tenure), ``history_span_days``, ``observed_days_in_comparison_window``.

    The entity's own gaps between active days: ``typical_gap_days`` (median),
    ``mean_gap_days``, ``gap_days_spread``, ``longest_gap_days``,
    ``latest_gap_days``, and the current silence measured against them:
    ``current_gap_over_typical_gap``, ``current_gap_over_longest_gap``. Twenty
    quiet days mean nothing for an entity active every forty days and a lot for
    one active daily.
    """
    row_key = get_row_key(schema)
    features = pd.DataFrame(index=get_row_index(rows, schema))
    has_size = "event_size" in history.columns
    window_flags = {
        "recent": history["is_recent"].to_numpy(),
        "prior": history["is_prior"].to_numpy(),
        "history": np.ones(len(history), dtype=bool),
    }
    for window_name, is_in_window in window_flags.items():
        grouped = history[is_in_window].groupby(row_key)
        features[f"event_count_{window_name}"] = grouped.size()
        features[f"active_day_count_{window_name}"] = grouped["event_day"].nunique()
        if has_size:
            features[f"size_{window_name}"] = grouped["event_size"].sum()
    features = features.fillna(0.0)
    for quantity in ["event_count", "active_day_count"] + (["size"] if has_size else []):
        recent, prior = features[f"{quantity}_recent"], features[f"{quantity}_prior"]
        features[f"recent_share_of_{quantity}"] = get_share(recent, recent + prior)
    for window_name in ("recent", "prior"):
        features[f"events_per_active_day_{window_name}"] = get_share(
            features[f"event_count_{window_name}"], features[f"active_day_count_{window_name}"]
        )
    features["recent_over_prior_events_per_active_day"] = get_share(
        features["events_per_active_day_recent"], features["events_per_active_day_prior"]
    )
    by_row = history.groupby(row_key)
    features["days_since_last_event"] = by_row["days_before_cutoff"].min()
    features["days_since_first_event"] = by_row["days_since_first_event"].max()
    features["history_span_days"] = by_row["days_before_cutoff"].max()
    comparison_days = settings.recent_days + settings.prior_days
    features["observed_days_in_comparison_window"] = features["history_span_days"].clip(upper=comparison_days)
    gaps = get_active_day_gaps(history, schema).groupby(row_key)["gap_days"]
    features = features.join(
        gaps.agg(
            typical_gap_days="median",
            mean_gap_days="mean",
            gap_days_spread="std",
            longest_gap_days="max",
            latest_gap_days="last",
        )
    )
    for reference_gap in ("typical", "longest"):
        features[f"current_gap_over_{reference_gap}_gap"] = get_share(
            features["days_since_last_event"], features[f"{reference_gap}_gap_days"]
        )
    if has_size:
        features["log_size_comparison_window"] = np.log1p(features["size_recent"] + features["size_prior"])
        for window_name in window_flags:
            features[f"log_size_{window_name}"] = np.log1p(features.pop(f"size_{window_name}"))
    return features


def get_trailing_window_features(
    history: pd.DataFrame, rows: pd.DataFrame, schema: EventLogSchema, settings: FeatureSettings
) -> pd.DataFrame:
    """Return activity over windows of several lengths that all end at the cutoff.

    Per entry ``n`` of ``settings.trailing_window_days``:
    ``event_count_last_<n>_days``, ``active_day_count_last_<n>_days`` and, with a
    measure, ``log_size_last_<n>_days``. The short windows catch an entity that
    stopped last week; the long ones give its level.
    """
    row_key = get_row_key(schema)
    features = pd.DataFrame(index=get_row_index(rows, schema))
    has_size = "event_size" in history.columns
    for window_days in settings.trailing_window_days:
        grouped = history[history["days_before_cutoff"] <= window_days].groupby(row_key)
        features[f"event_count_last_{window_days}_days"] = grouped.size()
        features[f"active_day_count_last_{window_days}_days"] = grouped["event_day"].nunique()
        if has_size:
            features[f"log_size_last_{window_days}_days"] = np.log1p(grouped["event_size"].sum())
    return features.fillna(0.0)


def get_decayed_activity_features(
    history: pd.DataFrame, rows: pd.DataFrame, schema: EventLogSchema, settings: FeatureSettings
) -> pd.DataFrame:
    """Return exponentially decayed activity rates and how fast they are changing.

    Each event counts ``exp(-ln 2 * days_before_cutoff / half_life)``, so an
    event one half-life ago counts half. The sum times ``ln 2 / half_life`` is a
    rate in events per day: steady activity of r events a day gives about r for
    every half-life. Unlike a window, nothing jumps when an event ages past an
    edge.

    Per half-life ``h``: ``decayed_event_rate_<h>_days`` and, with a measure,
    ``log_decayed_size_rate_<h>_days``. Momentum, for each shorter half-life
    against the longest ``L``: ``decayed_event_rate_<h>_over_<L>_days`` and
    ``decayed_size_rate_<h>_over_<L>_days`` (1 = steady, below 1 = slowing).
    """
    row_key = get_row_key(schema)
    all_rows = get_row_index(rows, schema)
    features = pd.DataFrame(index=all_rows)
    has_size = "event_size" in history.columns
    half_lives = sorted(settings.decay_half_life_days)
    event_rates, size_rates = {}, {}
    for half_life in half_lives:
        rate_per_weight = math.log(2) / half_life
        weight = np.exp(-math.log(2) * history["days_before_cutoff"].to_numpy() / half_life)
        weighted = history[row_key].assign(weight=weight)
        if has_size:
            weighted["weighted_size"] = weight * history["event_size"].fillna(0.0).to_numpy()
        by_row = weighted.groupby(row_key)
        event_rates[half_life] = (by_row["weight"].sum() * rate_per_weight).reindex(all_rows).fillna(0.0)
        features[f"decayed_event_rate_{half_life}_days"] = event_rates[half_life]
        if has_size:
            size_rates[half_life] = (by_row["weighted_size"].sum() * rate_per_weight).reindex(all_rows).fillna(0.0)
            features[f"log_decayed_size_rate_{half_life}_days"] = np.log1p(size_rates[half_life])
    longest = half_lives[-1]
    for half_life in half_lives[:-1]:
        features[f"decayed_event_rate_{half_life}_over_{longest}_days"] = get_share(
            event_rates[half_life], event_rates[longest]
        )
        if has_size:
            features[f"decayed_size_rate_{half_life}_over_{longest}_days"] = get_share(
                size_rates[half_life], size_rates[longest]
            )
    return features


def get_rhythm_features(
    history: pd.DataFrame, rows: pd.DataFrame, schema: EventLogSchema, settings: FeatureSettings
) -> pd.DataFrame:
    """Return how regular the entity has been over its longer history.

    The recent-against-prior comparison cannot tell an entity that is leaving
    from one that has always come in bursts. This block describes the entity's
    own rhythm so the model can. History is cut into ``period_count`` periods
    of ``period_days`` counted back from the cutoff; only periods since the
    entity's first event count as observed.

    ``share_of_periods_active``: observed periods with at least one event.
    ``active_period_streak``: consecutive active periods ending at the latest
        (0 = the latest period was silent).
    ``latest_period_event_count_over_earlier_mean`` and, with a measure,
        ``latest_period_size_over_earlier_mean``: the latest period against the
        entity's average earlier period (1 = as usual, 0 = stopped).
    ``period_event_count_variation``: spread over mean of the per-period counts.
    ``period_event_count_trend``: straight-line change in events per period, as
        a fraction of the average period (-0.1 = losing a tenth every period).
    ``event_count_same_stretch_last_year``: events in the ``horizon_days`` that
        started one year before the cutoff, which is the outcome's part of the
        calendar a year earlier. NaN when the entity is younger than a year.
    ``share_of_past_gaps_shorter_than_current_gap``: how unusual the current
        silence is for this entity (1 = longer than any before).
    ``past_long_gap_count``: earlier silences of at least ``horizon_days`` that
        the entity came back from.
    """
    row_key = get_row_key(schema)
    all_rows = get_row_index(rows, schema)
    features = pd.DataFrame(index=all_rows)
    has_size = "event_size" in history.columns
    period_days, period_count = settings.period_days, settings.period_count
    lookback_days = period_days * period_count

    in_lookback = history[history["days_before_cutoff"] <= lookback_days]
    period_index = np.ceil(in_lookback["days_before_cutoff"] / period_days).astype(int) - 1
    aggregations = {"event_count": ("event_day", "size")}
    if has_size:
        aggregations["size"] = ("event_size", "sum")
    per_period = (
        in_lookback.assign(period_index=period_index)
        .groupby(row_key + ["period_index"])
        .agg(**aggregations)
        .reset_index()
    )
    per_period["squared_event_count"] = per_period["event_count"] ** 2
    per_period["period_index_times_count"] = per_period["period_index"] * per_period["event_count"]
    history_span_days = history.groupby(row_key)["days_before_cutoff"].max().reindex(all_rows)
    observed_periods = np.ceil(history_span_days.clip(upper=lookback_days) / period_days)

    by_row = per_period.groupby(row_key)
    active_periods = by_row.size().reindex(all_rows).fillna(0.0)
    features["share_of_periods_active"] = get_share(active_periods, observed_periods)

    ordered = per_period[row_key + ["period_index"]].sort_values(row_key + ["period_index"])
    ordered["is_in_latest_streak"] = (
        ordered["period_index"].to_numpy() == ordered.groupby(row_key).cumcount().to_numpy()
    )
    streak = ordered.groupby(row_key)["is_in_latest_streak"].sum().reindex(all_rows).fillna(0.0)
    features["active_period_streak"] = streak.where(observed_periods.notna())

    earlier = per_period[per_period["period_index"] >= 1].groupby(row_key)
    latest = per_period[per_period["period_index"] == 0].set_index(row_key)
    earlier_periods = observed_periods - 1
    for quantity in ["event_count"] + (["size"] if has_size else []):
        earlier_mean = get_share(earlier[quantity].sum().reindex(all_rows).fillna(0.0), earlier_periods)
        latest_value = latest[quantity].reindex(all_rows).fillna(0.0).where(observed_periods.notna())
        features[f"latest_period_{quantity}_over_earlier_mean"] = get_share(latest_value, earlier_mean)

    mean_count = get_share(by_row["event_count"].sum().reindex(all_rows).fillna(0.0), observed_periods)
    mean_squared_count = get_share(by_row["squared_event_count"].sum().reindex(all_rows).fillna(0.0), observed_periods)
    count_deviation = np.sqrt((mean_squared_count - mean_count**2).clip(lower=0.0))
    features["period_event_count_variation"] = get_share(count_deviation, mean_count)
    # Least-squares slope of count against time over the observed periods. Period
    # index 0 is the latest, so time runs opposite to the index.
    mean_index_times_count = get_share(
        by_row["period_index_times_count"].sum().reindex(all_rows).fillna(0.0), observed_periods
    )
    index_count_covariance = mean_index_times_count - (observed_periods - 1) / 2 * mean_count
    index_variance = (observed_periods**2 - 1) / 12
    features["period_event_count_trend"] = get_share(-get_share(index_count_covariance, index_variance), mean_count)

    is_in_stretch = (history["days_before_cutoff"] > DAYS_PER_YEAR - settings.horizon_days) & (
        history["days_before_cutoff"] <= DAYS_PER_YEAR
    )
    stretch_count = history[is_in_stretch].groupby(row_key).size().reindex(all_rows).fillna(0.0)
    first_seen_days = history.groupby(row_key)["days_since_first_event"].max().reindex(all_rows)
    reads_a_full_year = settings.maximum_history_days is None or settings.maximum_history_days >= DAYS_PER_YEAR
    features["event_count_same_stretch_last_year"] = stretch_count.where(
        (first_seen_days >= DAYS_PER_YEAR) & reads_a_full_year
    )

    gaps = get_active_day_gaps(history, schema)
    current_gap = history.groupby(row_key)["days_before_cutoff"].min().rename("current_gap_days")
    gaps = gaps.join(current_gap, on=row_key)
    gaps["is_shorter_than_current_gap"] = (gaps["gap_days"] < gaps["current_gap_days"]).astype(float)
    gaps["is_long_gap"] = (gaps["gap_days"] >= settings.horizon_days).astype(float)
    by_row_gaps = gaps.groupby(row_key)
    features["share_of_past_gaps_shorter_than_current_gap"] = by_row_gaps["is_shorter_than_current_gap"].mean()
    features["past_long_gap_count"] = by_row_gaps["is_long_gap"].sum()
    return features


def get_time_of_week_features(
    history: pd.DataFrame, rows: pd.DataFrame, schema: EventLogSchema, settings: FeatureSettings
) -> pd.DataFrame:
    """Return when in the week (and day) the entity is active, and whether that is changing.

    ``weekend_share_of_events``: comparison-window events on Saturday or Sunday.
    ``weekend_share_shift``: recent weekend share minus prior weekend share. A
        business account that starts looking like a weekend-only personal
        account has changed what it is used for.
    When the timestamps carry a time of day (any is not midnight):
    ``business_hours_share_of_events`` (weekdays 09:00 to 17:00) and
    ``night_share_of_events`` (00:00 to 06:00).
    """
    row_key = get_row_key(schema)
    all_rows = get_row_index(rows, schema)
    features = pd.DataFrame(index=all_rows)
    in_window = history[history["is_in_comparison_window"]]
    timestamps = in_window[schema.timestamp]
    flags = in_window[row_key + ["is_recent"]].assign(is_weekend=(timestamps.dt.day_of_week >= 5).astype(float))
    features["weekend_share_of_events"] = flags.groupby(row_key)["is_weekend"].mean()
    recent_share = flags[flags["is_recent"]].groupby(row_key)["is_weekend"].mean().reindex(all_rows)
    prior_share = flags[~flags["is_recent"]].groupby(row_key)["is_weekend"].mean().reindex(all_rows)
    features["weekend_share_shift"] = recent_share - prior_share
    has_time_of_day = bool((history[schema.timestamp] != history["event_day"]).any())
    if has_time_of_day:
        hour = timestamps.dt.hour
        flags["is_business_hours"] = ((timestamps.dt.day_of_week < 5) & (hour >= 9) & (hour < 17)).astype(float)
        flags["is_night"] = (hour < 6).astype(float)
        features["business_hours_share_of_events"] = flags.groupby(row_key)["is_business_hours"].mean()
        features["night_share_of_events"] = flags.groupby(row_key)["is_night"].mean()
    return features


def get_event_size_features(
    history: pd.DataFrame, rows: pd.DataFrame, schema: EventLogSchema, settings: FeatureSettings
) -> pd.DataFrame:
    """Return how big the entity's events are over the comparison window, and whether that is changing.

    ``log_median_event_size``, ``log_largest_event_size``: the typical and the
        largest event.
    ``largest_event_share_of_size``: the largest event as a share of the
        window's total (1 = one event is everything).
    ``event_size_variation``: spread over mean of event sizes.
    ``recent_median_over_prior_median_size``: whether events are getting smaller.
    ``recent_largest_over_prior_median_size``: a large one-off just happened,
        such as a balance being moved out in one go.
    """
    row_key = get_row_key(schema)
    all_rows = get_row_index(rows, schema)
    features = pd.DataFrame(index=all_rows)
    in_window = history[history["is_in_comparison_window"]]
    sizes = in_window.groupby(row_key)["event_size"]
    features["log_median_event_size"] = np.log1p(sizes.median())
    features["log_largest_event_size"] = np.log1p(sizes.max())
    features["largest_event_share_of_size"] = get_share(sizes.max(), sizes.sum())
    features["event_size_variation"] = get_share(sizes.std(ddof=0), sizes.mean())
    recent = in_window[in_window["is_recent"]].groupby(row_key)["event_size"]
    prior_median = in_window[in_window["is_prior"]].groupby(row_key)["event_size"].median().reindex(all_rows)
    features["recent_median_over_prior_median_size"] = get_share(recent.median().reindex(all_rows), prior_median)
    features["recent_largest_over_prior_median_size"] = get_share(recent.max().reindex(all_rows), prior_median)
    return features


def get_flow_features(
    history: pd.DataFrame, rows: pd.DataFrame, schema: EventLogSchema, settings: FeatureSettings, signed_column: str
) -> pd.DataFrame:
    """Return money (or units) in, out and net for one signed measure. Columns start with ``<signed_column>__``.

    ``log_inflow_recent``, ``log_inflow_prior``, ``log_outflow_recent``,
        ``log_outflow_prior``: levels.
    ``recent_share_of_inflow``, ``recent_share_of_outflow``: trend of each side.
    ``net_over_gross_recent``, ``net_over_gross_prior``: in [-1, 1]; negative
        means more went out than came in. A drain shows as a fall from prior to
        recent.
    ``days_since_last_inflow``, ``days_since_last_outflow``: an account still
        paying out after its income stopped is a different story from one that
        stopped everything.
    ``largest_outflow_share_of_outflow``: one transfer that carried most of the
        comparison window's outflow.
    """
    row_key = get_row_key(schema)
    all_rows = get_row_index(rows, schema)
    features = pd.DataFrame(index=all_rows)
    amount = history[signed_column].astype(float)
    flows = history[row_key + ["is_recent", "is_prior", "is_in_comparison_window", "days_before_cutoff"]].assign(
        inflow=amount.clip(lower=0.0), outflow=(-amount).clip(lower=0.0)
    )
    levels = pd.DataFrame(index=all_rows)
    for window_name in ("recent", "prior"):
        grouped = flows[flows[f"is_{window_name}"]].groupby(row_key)
        for direction in ("inflow", "outflow"):
            levels[f"{direction}_{window_name}"] = grouped[direction].sum()
    levels = levels.fillna(0.0)
    for direction in ("inflow", "outflow"):
        for window_name in ("recent", "prior"):
            features[f"log_{direction}_{window_name}"] = np.log1p(levels[f"{direction}_{window_name}"])
        recent, prior = levels[f"{direction}_recent"], levels[f"{direction}_prior"]
        features[f"recent_share_of_{direction}"] = get_share(recent, recent + prior)
    for window_name in ("recent", "prior"):
        inflow, outflow = levels[f"inflow_{window_name}"], levels[f"outflow_{window_name}"]
        features[f"net_over_gross_{window_name}"] = get_share(inflow - outflow, inflow + outflow)
    for direction in ("inflow", "outflow"):
        with_direction = flows[flows[direction] > 0]
        features[f"days_since_last_{direction}"] = with_direction.groupby(row_key)["days_before_cutoff"].min()
    outflow_in_window = flows[flows["is_in_comparison_window"]].groupby(row_key)["outflow"]
    features["largest_outflow_share_of_outflow"] = get_share(outflow_in_window.max(), outflow_in_window.sum())
    return features.add_prefix(f"{signed_column}__")


def get_value_at_latest_event(frame: pd.DataFrame, row_key: list[str], value_column: str) -> pd.Series:
    """Return, per row of ``frame``'s (entity, cutoff) groups, ``value_column`` at the event nearest the cutoff."""
    if frame.empty:
        return pd.Series(dtype=float)
    latest_position = frame.groupby(row_key)["days_before_cutoff"].idxmin()
    return frame.loc[latest_position.to_numpy()].set_index(row_key)[value_column]


def get_state_features(
    history: pd.DataFrame, rows: pd.DataFrame, schema: EventLogSchema, settings: FeatureSettings, state_column: str
) -> pd.DataFrame:
    """Return where a level such as a balance stands and how it has moved. Columns start with ``<state_column>__``.

    ``signed_log_last``, ``signed_log_prior_mean``: sign(x) * log(1 + |x|) of the
        latest value and of the prior-window mean.
    ``last_minus_prior_mean_over_prior_scale``: the move since the prior window,
        in units of the prior window's mean absolute value.
    ``recent_change_over_prior_scale``: the move over the recent window alone.
    ``last_over_comparison_max``: the latest value against the comparison
        window's peak (NaN when the peak is not positive). A balance drained to
        a tenth of its peak reads 0.1.
    ``days_since_comparison_max``: how long ago that peak was.
    ``recent_min_over_prior_mean``: the recent low against the usual level.
    """
    row_key = get_row_key(schema)
    all_rows = get_row_index(rows, schema)
    features = pd.DataFrame(index=all_rows)
    window_columns = ["days_before_cutoff", "is_recent", "is_prior", "is_in_comparison_window"]
    state = history.loc[history[state_column].notna(), row_key + window_columns + [state_column]].copy()
    state[state_column] = state[state_column].astype(float)
    last_value = get_value_at_latest_event(state, row_key, state_column).reindex(all_rows)
    start_of_recent = get_value_at_latest_event(state[~state["is_recent"]], row_key, state_column).reindex(all_rows)
    prior = state[state["is_prior"]].assign(absolute_value=lambda frame: frame[state_column].abs()).groupby(row_key)
    prior_mean = prior[state_column].mean().reindex(all_rows)
    prior_scale = prior["absolute_value"].mean().reindex(all_rows)
    comparison = state[state["is_in_comparison_window"]]
    comparison_max = comparison.groupby(row_key)[state_column].max().reindex(all_rows)
    recent_min = state[state["is_recent"]].groupby(row_key)[state_column].min().reindex(all_rows)
    features["signed_log_last"] = np.sign(last_value) * np.log1p(last_value.abs())
    features["signed_log_prior_mean"] = np.sign(prior_mean) * np.log1p(prior_mean.abs())
    features["last_minus_prior_mean_over_prior_scale"] = get_share(last_value - prior_mean, prior_scale)
    features["recent_change_over_prior_scale"] = get_share(last_value - start_of_recent, prior_scale)
    features["last_over_comparison_max"] = get_share(last_value, comparison_max.where(comparison_max > 0))
    if not comparison.empty:
        peak_position = comparison.groupby(row_key)[state_column].idxmax()
        peak_days = comparison.loc[peak_position.to_numpy()].set_index(row_key)["days_before_cutoff"]
        features["days_since_comparison_max"] = peak_days.reindex(all_rows)
    else:
        features["days_since_comparison_max"] = np.nan
    features["recent_min_over_prior_mean"] = get_share(recent_min, prior_mean.where(prior_mean > 0))
    return features.add_prefix(f"{state_column}__")


def get_category_mix_features(
    history: pd.DataFrame,
    rows: pd.DataFrame,
    schema: EventLogSchema,
    settings: FeatureSettings,
    category_column: str,
    top_values: list,
) -> pd.DataFrame:
    """Return what the entity's events are made of, and how that mix is changing. Columns start with ``<column>__``.

    Over the comparison window: ``share__<value>`` and ``count__<value>`` for
    each of ``top_values``, ``share__other``, ``distinct_count`` and
    ``entropy`` (Shannon, natural log; 0 = one value only).

    Change between prior and recent windows:
    ``mix_shift``: half the summed absolute difference of the two windows'
        shares (0 = same mix, 1 = nothing in common). NaN unless both windows
        have events.
    ``values_dropped_count``: values used in the prior window and not since: a
        product, channel or payee the entity stopped using.
    ``values_new_count``: values first seen in the recent window.
    ``distinct_recent_over_prior``: breadth shrinking or growing.
    """
    row_key = get_row_key(schema)
    all_rows = get_row_index(rows, schema)
    features = pd.DataFrame(index=all_rows)
    in_window = history[history["is_in_comparison_window"]]
    total_count = in_window.groupby(row_key).size().reindex(all_rows).fillna(0.0)
    value_key = row_key + [category_column]
    value_counts = in_window.groupby(value_key).size()
    listed = value_counts[value_counts.index.get_level_values(category_column).isin(top_values)]
    listed_counts = listed.unstack(category_column).reindex(index=all_rows, columns=top_values).fillna(0.0)
    for value in top_values:
        features[f"share__{value}"] = get_share(listed_counts[value], total_count)
        features[f"count__{value}"] = listed_counts[value]
    features["share__other"] = get_share(total_count - listed_counts.sum(axis=1), total_count)
    features["distinct_count"] = value_counts.groupby(level=row_key).size().reindex(all_rows).fillna(0.0)
    value_shares = value_counts / value_counts.groupby(level=row_key).transform("sum")
    features["entropy"] = (-value_shares * np.log(value_shares)).groupby(level=row_key).sum()

    by_window = in_window.groupby(value_key + ["is_recent"]).size().unstack("is_recent", fill_value=0)
    by_window = by_window.reindex(columns=[False, True], fill_value=0)
    recent_count, prior_count = by_window[True], by_window[False]
    recent_total = recent_count.groupby(level=row_key).transform("sum")
    prior_total = prior_count.groupby(level=row_key).transform("sum")
    share_difference = (get_share(recent_count, recent_total) - get_share(prior_count, prior_total)).abs()
    mix_shift = 0.5 * share_difference.groupby(level=row_key).sum(min_count=1)
    both_windows = (recent_total > 0) & (prior_total > 0)
    features["mix_shift"] = mix_shift.where(both_windows.groupby(level=row_key).all())
    is_dropped = (prior_count > 0) & (recent_count == 0)
    features["values_dropped_count"] = is_dropped.groupby(level=row_key).sum().reindex(all_rows).fillna(0.0)
    first_seen = history.groupby(value_key)["days_before_cutoff"].max()
    is_new = first_seen <= settings.recent_days
    features["values_new_count"] = is_new.groupby(level=row_key).sum().reindex(all_rows).fillna(0.0)
    distinct_recent = (recent_count > 0).groupby(level=row_key).sum().reindex(all_rows)
    distinct_prior = (prior_count > 0).groupby(level=row_key).sum().reindex(all_rows)
    features["distinct_recent_over_prior"] = get_share(distinct_recent, distinct_prior)
    return features.add_prefix(f"{category_column}__")


def get_subset_features(
    history: pd.DataFrame, rows: pd.DataFrame, schema: EventLogSchema, settings: FeatureSettings, subset: EventSubset
) -> pd.DataFrame:
    """Return the activity, trailing-window, decay and rhythm blocks on one subset of events, plus its share.

    Columns start with ``<subset name>__``. Besides the four blocks' columns:
    ``share_of_events_recent``, ``share_of_events_prior`` and
    ``share_of_events_shift`` (recent minus prior): the subset losing ground to
    other kinds of event, such as card purchases giving way to cash withdrawals.
    """
    row_key = get_row_key(schema)
    all_rows = get_row_index(rows, schema)
    subset_history = history[history[subset.column].isin(list(subset.values))]
    blocks = [
        get_activity_features(subset_history, rows, schema, settings),
        get_trailing_window_features(subset_history, rows, schema, settings),
        get_decayed_activity_features(subset_history, rows, schema, settings),
        get_rhythm_features(subset_history, rows, schema, settings),
    ]
    features = pd.concat(blocks, axis=1).drop(columns=["days_since_first_event"])
    for window_name in ("recent", "prior"):
        is_in_window = f"is_{window_name}"
        subset_count = subset_history[subset_history[is_in_window]].groupby(row_key).size()
        all_count = history[history[is_in_window]].groupby(row_key).size().reindex(all_rows).fillna(0.0)
        features[f"share_of_events_{window_name}"] = get_share(subset_count.reindex(all_rows).fillna(0.0), all_count)
    features["share_of_events_shift"] = features["share_of_events_recent"] - features["share_of_events_prior"]
    return features.add_prefix(f"{subset.name}__")


def get_recurring_stream_features(
    history: pd.DataFrame, rows: pd.DataFrame, schema: EventLogSchema, settings: FeatureSettings, stream_column: str
) -> pd.DataFrame:
    """Return how the entity's regular streams of events are doing. Columns start with ``recurring_<column>__``.

    A stream is the entity's events with one value of ``stream_column`` (one
    payee, one merchant, one event type). It is recurring when it was active on
    at least ``recurring_minimum_active_days`` days and the spread of its gaps is
    at most ``recurring_maximum_gap_variation`` times their mean. Its overdue
    ratio is its current silence over its median gap; above
    ``recurring_overdue_factor`` it is overdue. A salary that stopped arriving,
    a standing order that was cancelled, a supplier no longer paid: each shows
    up here before overall activity falls.

    ``stream_count``: recurring streams.
    ``overdue_count``, ``overdue_share``: how many have missed their next date.
    ``overdue_share_of_volume``: their share of the recurring streams' volume
        (event size, or event count when the log has no measure).
    ``share_of_events``: events that belong to recurring streams, over all
        events in the history (high = a creature of habit).
    ``largest_stream_overdue_ratio``: the overdue ratio of the biggest stream.
    ``most_overdue_ratio``: the largest overdue ratio of any recurring stream.
    """
    row_key = get_row_key(schema)
    all_rows = get_row_index(rows, schema)
    features = pd.DataFrame(index=all_rows)
    stream_key = row_key + [stream_column]
    with_stream = history[history[stream_column].notna()]
    aggregations = {"event_count": ("event_day", "size"), "days_before_cutoff": ("days_before_cutoff", "min")}
    if "event_size" in history.columns:
        aggregations["volume"] = ("event_size", "sum")
    stream_days = with_stream.groupby(stream_key + ["event_day"]).agg(**aggregations).reset_index()
    stream_days = stream_days.sort_values(stream_key + ["event_day"])
    stream_days["gap_days"] = stream_days.groupby(stream_key)["event_day"].diff().dt.days
    stream_days["squared_gap_days"] = stream_days["gap_days"] ** 2
    stream_aggregations = {
        "active_day_count": ("event_day", "size"),
        "event_count": ("event_count", "sum"),
        "days_since_last": ("days_before_cutoff", "min"),
        "median_gap": ("gap_days", "median"),
        "mean_gap": ("gap_days", "mean"),
        "mean_squared_gap": ("squared_gap_days", "mean"),
    }
    if "volume" in stream_days.columns:
        stream_aggregations["volume"] = ("volume", "sum")
    streams = stream_days.groupby(stream_key).agg(**stream_aggregations)
    if "volume" not in streams.columns:
        streams["volume"] = streams["event_count"].astype(float)
    gap_spread = np.sqrt((streams["mean_squared_gap"] - streams["mean_gap"] ** 2).clip(lower=0.0))
    streams["is_recurring"] = (
        (streams["active_day_count"] >= settings.recurring_minimum_active_days)
        & (streams["median_gap"] > 0)
        & (get_share(gap_spread, streams["mean_gap"]) <= settings.recurring_maximum_gap_variation)
    )
    streams["overdue_ratio"] = get_share(streams["days_since_last"], streams["median_gap"])
    streams["is_overdue"] = streams["overdue_ratio"] > settings.recurring_overdue_factor
    recurring = streams[streams["is_recurring"]].reset_index()
    recurring["overdue_volume"] = recurring["volume"].where(recurring["is_overdue"], 0.0)
    by_row = recurring.groupby(row_key)
    stream_count = by_row.size().reindex(all_rows).fillna(0.0)
    overdue_count = by_row["is_overdue"].sum().reindex(all_rows).fillna(0.0)
    features["stream_count"] = stream_count
    features["overdue_count"] = overdue_count
    features["overdue_share"] = get_share(overdue_count, stream_count)
    features["overdue_share_of_volume"] = get_share(by_row["overdue_volume"].sum(), by_row["volume"].sum())
    all_event_count = history.groupby(row_key).size().reindex(all_rows)
    recurring_event_count = by_row["event_count"].sum().reindex(all_rows).fillna(0.0)
    features["share_of_events"] = get_share(recurring_event_count, all_event_count)
    if recurring.empty:
        features["largest_stream_overdue_ratio"] = np.nan
    else:
        largest = recurring.loc[by_row["volume"].idxmax().to_numpy()].set_index(row_key)
        features["largest_stream_overdue_ratio"] = largest["overdue_ratio"].reindex(all_rows)
    features["most_overdue_ratio"] = by_row["overdue_ratio"].max()
    return features.add_prefix(f"recurring_{stream_column}__")


def get_last_active_day_features(
    history: pd.DataFrame,
    rows: pd.DataFrame,
    schema: EventLogSchema,
    settings: FeatureSettings,
    vocabulary: FeatureVocabulary,
) -> pd.DataFrame:
    """Return what the entity did on its latest active day, against its usual day.

    The last thing an entity does before leaving is often unusual: a burst of
    activity, one large transfer out, a final kind of event.

    ``last_day_event_count_over_typical_day``: events that day over the median
        events per active day.
    ``last_day_size_over_typical_day``: with a measure, the same for size.
    ``<signed column>__last_day_net_over_gross``: for the first signed measure,
        net over gross flow that day (-1 = only money out).
    ``last_day_<category column>_code``: the most frequent value that day, as
        its code in the vocabulary, for each category column.
    """
    row_key = get_row_key(schema)
    all_rows = get_row_index(rows, schema)
    features = pd.DataFrame(index=all_rows)
    has_size = "event_size" in history.columns
    is_last_day = history["event_day"] == history.groupby(row_key)["event_day"].transform("max")
    on_last_day = history[is_last_day]
    by_day = history.groupby(row_key + ["event_day"])
    daily = by_day.size().rename("event_count").to_frame()
    if has_size:
        daily["size"] = by_day["event_size"].sum()
    daily = daily.reset_index()
    last_day_totals = on_last_day.groupby(row_key)
    features["last_day_event_count_over_typical_day"] = get_share(
        last_day_totals.size(), daily.groupby(row_key)["event_count"].median()
    )
    if has_size:
        features["last_day_size_over_typical_day"] = get_share(
            last_day_totals["event_size"].sum(), daily.groupby(row_key)["size"].median()
        )
    if schema.signed_columns:
        signed_column = schema.signed_columns[0]
        amounts = on_last_day[row_key].assign(net=on_last_day[signed_column], gross=on_last_day[signed_column].abs())
        by_row = amounts.groupby(row_key)
        features[f"{signed_column}__last_day_net_over_gross"] = get_share(by_row["net"].sum(), by_row["gross"].sum())
    for category_column in schema.category_columns:
        counts = on_last_day.groupby(row_key + [category_column]).size().rename("value_count").reset_index()
        if counts.empty:
            features[f"last_day_{category_column}_code"] = np.nan
            continue
        most_frequent = counts.loc[counts.groupby(row_key)["value_count"].idxmax().to_numpy()].set_index(row_key)
        codes = most_frequent[category_column].map(vocabulary.value_codes[category_column]).astype(float)
        features[f"last_day_{category_column}_code"] = codes.reindex(all_rows)
    return features


def get_level_below_features(
    history: pd.DataFrame, rows: pd.DataFrame, schema: EventLogSchema, settings: FeatureSettings, level: str
) -> pd.DataFrame:
    """Return the members of one level below the entity, summarized per entity. Columns start with ``<level>__``.

    Stage one makes one summary per member (sub-account, user, card,
    counterparty); stage two summarizes the members. "Volume" is summed event
    size, or the event count when the log has no measure.

    How many members, and how that is moving: ``ever_active_count``,
    ``active_recent_count``, ``active_prior_count``, ``went_quiet_count``
    (active in the prior window, silent in the recent one),
    ``newly_active_count`` (first seen in the recent window) and
    ``active_recent_over_active_prior``.
    How much business moved: ``went_quiet_share_of_prior_volume`` (0.4 = members
    that stopped carried 40% of prior volume) and
    ``newly_active_share_of_recent_volume`` (recent volume going to members never
    seen before, such as payments to a new external account).
    Concentration over the comparison window: ``top_share_of_volume`` and
    ``volume_concentration`` (sum of squared shares; 1 = one member).
    The main member: ``top_recent_share_of_event_count`` (is it winding down?)
    and ``top_days_since_last_event``.
    ``volume_weighted_days_since_last_event``: are the big members the silent ones?
    ``missing_share_of_event_count``: comparison-window events with no member id.
    """
    row_key = get_row_key(schema)
    all_rows = get_row_index(rows, schema)
    member_key = row_key + [level]
    volume = history["event_size"] if "event_size" in history.columns else pd.Series(1.0, index=history.index)
    with_member = history.assign(volume=volume.fillna(0.0))
    with_member = with_member[with_member[level].notna()]
    summaries = with_member.groupby(member_key).agg(
        days_since_last_event=("days_before_cutoff", "min"),
        days_since_first_seen=("days_before_cutoff", "max"),
    )
    for window_name in ("recent", "prior"):
        grouped = with_member[with_member[f"is_{window_name}"]].groupby(member_key)
        summaries[f"event_count_{window_name}"] = grouped.size()
        summaries[f"volume_{window_name}"] = grouped["volume"].sum()
    level_columns = ["event_count_recent", "event_count_prior", "volume_recent", "volume_prior"]
    summaries[level_columns] = summaries[level_columns].fillna(0.0)
    summaries = summaries.reset_index()
    summaries["volume_comparison"] = summaries["volume_recent"] + summaries["volume_prior"]
    summaries["is_active_recent"] = summaries["event_count_recent"] > 0
    summaries["is_active_prior"] = summaries["event_count_prior"] > 0
    summaries["went_quiet"] = summaries["is_active_prior"] & ~summaries["is_active_recent"]
    summaries["is_newly_active"] = summaries["days_since_first_seen"] <= settings.recent_days
    summaries["prior_volume_of_quiet"] = summaries["volume_prior"].where(summaries["went_quiet"], 0.0)
    summaries["recent_volume_of_new"] = summaries["volume_recent"].where(summaries["is_newly_active"], 0.0)

    by_row = summaries.groupby(row_key)
    features = pd.DataFrame(index=all_rows)
    features["ever_active_count"] = by_row.size()
    features["active_recent_count"] = by_row["is_active_recent"].sum()
    features["active_prior_count"] = by_row["is_active_prior"].sum()
    features["went_quiet_count"] = by_row["went_quiet"].sum()
    features["newly_active_count"] = by_row["is_newly_active"].sum()
    features = features.astype(float).fillna(0.0)
    features["active_recent_over_active_prior"] = get_share(
        features["active_recent_count"], features["active_prior_count"]
    )
    features["went_quiet_share_of_prior_volume"] = get_share(
        by_row["prior_volume_of_quiet"].sum().reindex(all_rows), by_row["volume_prior"].sum().reindex(all_rows)
    )
    features["newly_active_share_of_recent_volume"] = get_share(
        by_row["recent_volume_of_new"].sum().reindex(all_rows), by_row["volume_recent"].sum().reindex(all_rows)
    )

    entity_volume = by_row["volume_comparison"].transform("sum")
    summaries["share_of_volume"] = get_share(summaries["volume_comparison"], entity_volume)
    summaries["squared_share_of_volume"] = summaries["share_of_volume"] ** 2
    summaries["weighted_days_since_last"] = summaries["share_of_volume"] * summaries["days_since_last_event"]
    by_row = summaries.groupby(row_key)
    features["top_share_of_volume"] = by_row["share_of_volume"].max()
    features["volume_concentration"] = by_row["squared_share_of_volume"].sum(min_count=1)
    features["volume_weighted_days_since_last_event"] = by_row["weighted_days_since_last"].sum(min_count=1)

    with_volume = summaries[summaries["volume_comparison"] > 0]
    if with_volume.empty:
        features["top_recent_share_of_event_count"] = np.nan
        features["top_days_since_last_event"] = np.nan
    else:
        top_members = with_volume.loc[with_volume.groupby(row_key)["volume_comparison"].idxmax().to_numpy()]
        top_members = top_members.set_index(row_key)
        features["top_recent_share_of_event_count"] = get_share(
            top_members["event_count_recent"], top_members["event_count_recent"] + top_members["event_count_prior"]
        )
        features["top_days_since_last_event"] = top_members["days_since_last_event"]

    in_window = history[history["is_in_comparison_window"]]
    total_count = in_window.groupby(row_key).size().reindex(all_rows).fillna(0.0)
    missing_count = in_window[in_window[level].isna()].groupby(row_key).size().reindex(all_rows).fillna(0.0)
    features["missing_share_of_event_count"] = get_share(missing_count, total_count)
    return features.add_prefix(f"{level}__")


LEVEL_ABOVE_COLUMN_NAMES = (
    "member_count_active_comparison",
    "siblings_went_quiet_share",
    "siblings_recent_share_of_event_count",
    "parent_days_since_last_event",
    "entity_share_of_comparison_events",
    "entity_minus_siblings_recent_share",
)


def get_level_above_features(
    history: pd.DataFrame,
    events: pd.DataFrame,
    rows: pd.DataFrame,
    schema: EventLogSchema,
    settings: FeatureSettings,
    level: str,
) -> pd.DataFrame:
    """Return how the entity's family is doing. Columns start with ``<level>__``.

    The entity's parent is the ``level`` value on its latest event before the
    cutoff. The parent's members are every entity whose events carry that value,
    read from the whole log, before the same cutoff. "Siblings" are the members
    other than the entity.

    ``member_count_active_comparison``: members active in the comparison window,
        the entity included.
    ``siblings_went_quiet_share``: of the siblings active in the prior window,
        the share silent in the recent one. Accounts of one relationship tend
        to leave together.
    ``siblings_recent_share_of_event_count``: the siblings' trend.
    ``parent_days_since_last_event``: the parent's latest event, any member.
    ``entity_share_of_comparison_events`` and, with a measure,
        ``entity_share_of_comparison_volume``: how central the entity is to
        its family.
    ``entity_minus_siblings_recent_share``: the entity's trend against its
        siblings' (below 0 = fading faster than its family).
    """
    row_key = get_row_key(schema)
    all_rows = get_row_index(rows, schema)
    size_column = get_primary_size_column(schema)
    column_names = list(LEVEL_ABOVE_COLUMN_NAMES) + (["entity_share_of_comparison_volume"] if size_column else [])
    features = pd.DataFrame(np.nan, index=all_rows, columns=column_names)
    with_level = history[history[level].notna()]
    if with_level.empty:
        return features.add_prefix(f"{level}__")
    parent_of_row = with_level.loc[
        with_level.groupby(row_key)["days_before_cutoff"].idxmin().to_numpy(), row_key + [level]
    ]
    parent_cutoffs = parent_of_row[[level, CUTOFF_COLUMN]].drop_duplicates()
    member_columns = [schema.entity, level, schema.timestamp] + ([size_column] if size_column else [])
    member_events = events.loc[events[level].isin(parent_cutoffs[level].unique()), member_columns]
    joined_row_count = int(member_events.groupby(level).size().reindex(parent_cutoffs[level]).fillna(0).sum())
    if joined_row_count > settings.level_above_maximum_rows:
        raise ValueError(
            f"level above {level!r} would join {joined_row_count:,} rows; its parents are too large to be a family. "
            "Describe it with the peer block (peer_group_columns) instead."
        )
    joined = member_events.merge(parent_cutoffs, on=level)
    joined = joined[joined[schema.timestamp] < joined[CUTOFF_COLUMN]]
    days_before = (joined[CUTOFF_COLUMN] - joined[schema.timestamp]) / pd.Timedelta(days=1)
    if settings.maximum_history_days is not None:
        joined, days_before = (
            joined[days_before <= settings.maximum_history_days],
            days_before[days_before <= settings.maximum_history_days],
        )
    is_recent = days_before <= settings.recent_days
    is_in_comparison = days_before <= settings.recent_days + settings.prior_days
    volume = joined[size_column].astype(float).abs().fillna(0.0) if size_column else pd.Series(1.0, index=joined.index)
    joined = joined[[level, CUTOFF_COLUMN, schema.entity]].assign(
        recent_count=is_recent.astype(float),
        prior_count=(is_in_comparison & ~is_recent).astype(float),
        comparison_volume=volume.where(is_in_comparison, 0.0),
        days_before_cutoff=days_before,
    )
    member_key = [level, CUTOFF_COLUMN, schema.entity]
    members = joined.groupby(member_key).agg(
        recent_count=("recent_count", "sum"),
        prior_count=("prior_count", "sum"),
        comparison_volume=("comparison_volume", "sum"),
        days_since_last_event=("days_before_cutoff", "min"),
    )
    members["is_active_recent"] = (members["recent_count"] > 0).astype(float)
    members["is_active_prior"] = (members["prior_count"] > 0).astype(float)
    members["went_quiet"] = ((members["prior_count"] > 0) & (members["recent_count"] == 0)).astype(float)
    members["is_active_comparison"] = ((members["recent_count"] + members["prior_count"]) > 0).astype(float)
    parents = members.groupby(level=[level, CUTOFF_COLUMN]).agg(
        recent_count=("recent_count", "sum"),
        prior_count=("prior_count", "sum"),
        comparison_volume=("comparison_volume", "sum"),
        active_prior=("is_active_prior", "sum"),
        went_quiet=("went_quiet", "sum"),
        active_comparison=("is_active_comparison", "sum"),
        days_since_last_event=("days_since_last_event", "min"),
    )
    table = parent_of_row.join(parents, on=[level, CUTOFF_COLUMN])
    own = members.add_prefix("own_")
    table = table.join(own, on=member_key)
    own_columns = [name for name in table.columns if name.startswith("own_")]
    table[own_columns] = table[own_columns].fillna(0.0)
    table = table.set_index(row_key)
    sibling_recent = table["recent_count"] - table["own_recent_count"]
    sibling_prior = table["prior_count"] - table["own_prior_count"]
    sibling_recent_share = get_share(sibling_recent, sibling_recent + sibling_prior)
    own_recent_share = get_share(table["own_recent_count"], table["own_recent_count"] + table["own_prior_count"])
    computed = pd.DataFrame(index=table.index)
    computed["member_count_active_comparison"] = table["active_comparison"]
    computed["siblings_went_quiet_share"] = get_share(
        table["went_quiet"] - table["own_went_quiet"], table["active_prior"] - table["own_is_active_prior"]
    )
    computed["siblings_recent_share_of_event_count"] = sibling_recent_share
    computed["parent_days_since_last_event"] = table["days_since_last_event"]
    computed["entity_share_of_comparison_events"] = get_share(
        table["own_recent_count"] + table["own_prior_count"], table["recent_count"] + table["prior_count"]
    )
    computed["entity_minus_siblings_recent_share"] = own_recent_share - sibling_recent_share
    if size_column:
        computed["entity_share_of_comparison_volume"] = get_share(
            table["own_comparison_volume"], table["comparison_volume"]
        )
    features = computed.reindex(all_rows)[column_names]
    return features.add_prefix(f"{level}__")


def get_attribute_features(
    history: pd.DataFrame,
    rows: pd.DataFrame,
    schema: EventLogSchema,
    settings: FeatureSettings,
    vocabulary: FeatureVocabulary,
) -> pd.DataFrame:
    """Return the entity's own attributes, one ``attribute__<column>`` column each.

    The value is the latest non-missing one before the cutoff, turned into its
    code in the vocabulary. Segments such as industry or region have their own
    base rates. NaN when the entity has no such value before the cutoff.
    """
    row_key = get_row_key(schema)
    all_rows = get_row_index(rows, schema)
    features = pd.DataFrame(index=all_rows)
    for attribute_column in schema.attribute_columns:
        with_value = history[history[attribute_column].notna()]
        latest_value = get_value_at_latest_event(with_value, row_key, attribute_column).reindex(all_rows)
        features[f"attribute__{attribute_column}"] = latest_value.map(vocabulary.value_codes[attribute_column]).astype(
            float
        )
    return features


def get_cutoff_calendar_features(rows: pd.DataFrame, schema: EventLogSchema) -> pd.DataFrame:
    """Return where each row's cutoff sits in the calendar.

    ``cutoff_day_number``: days from 2000-01-01 to the cutoff; lets the model
    follow rates that drift over time. ``cutoff_month_of_year``: 1 to 12.
    """
    cutoffs = rows[CUTOFF_COLUMN]
    return pd.DataFrame(
        {
            "cutoff_day_number": (cutoffs - pd.Timestamp("2000-01-01")).dt.days.to_numpy(dtype=float),
            "cutoff_month_of_year": cutoffs.dt.month.to_numpy(dtype=float),
        },
        index=get_row_index(rows, schema),
    )


def get_peer_relative_features(feature_table: pd.DataFrame, settings: FeatureSettings) -> pd.DataFrame:
    """Return each compared feature against the entity's peers. Columns start with ``peer__``.

    ``feature_table`` is indexed by (entity, cutoff); peers are the rows that
    share ``settings.peer_group_columns`` (index levels or columns). Per
    compared column: ``<column>_minus_group_median`` and ``<column>_rank_in_group``
    (0 to 1). With ``("cutoff",)`` this takes out what moves everyone at once,
    such as a quiet month or a rate that drifts over the year, and keeps what is
    particular to the entity. Groups under ``peer_minimum_group_size`` get NaN.

    Build every row you will fit on and score in one table, so peers are the
    same population for both.
    """
    frame = feature_table.reset_index()
    group_columns = list(settings.peer_group_columns)
    features = pd.DataFrame(index=frame.index)
    for column in settings.peer_comparison_columns:
        grouped = frame.groupby(group_columns, dropna=False)[column]
        is_large_enough = grouped.transform("count") >= settings.peer_minimum_group_size
        features[f"peer__{column}_minus_group_median"] = (frame[column] - grouped.transform("median")).where(
            is_large_enough
        )
        features[f"peer__{column}_rank_in_group"] = grouped.rank(pct=True).where(is_large_enough)
    features.index = feature_table.index
    return features


def is_block_skipped(block_name: str, settings: FeatureSettings) -> bool:
    """Return whether ``settings.skip_blocks`` names this block or its family (the part before the colon)."""
    return block_name in settings.skip_blocks or block_name.split(":")[0] in settings.skip_blocks


def get_blocks_for_rows(
    history: pd.DataFrame,
    events: pd.DataFrame,
    rows: pd.DataFrame,
    schema: EventLogSchema,
    settings: FeatureSettings,
    vocabulary: FeatureVocabulary,
    extra_blocks: tuple[FeatureBlockFunction, ...],
) -> dict[str, pd.DataFrame]:
    """Return every enabled block for one set of rows, keyed by block name, in a fixed order."""
    has_size = "event_size" in history.columns
    planned: list[tuple[str, Callable[[], pd.DataFrame]]] = [
        ("activity", lambda: get_activity_features(history, rows, schema, settings)),
        ("trailing windows", lambda: get_trailing_window_features(history, rows, schema, settings)),
        ("decayed activity", lambda: get_decayed_activity_features(history, rows, schema, settings)),
        ("rhythm", lambda: get_rhythm_features(history, rows, schema, settings)),
        ("last active day", lambda: get_last_active_day_features(history, rows, schema, settings, vocabulary)),
    ]
    if settings.include_time_of_week:
        planned.append(("time of week", lambda: get_time_of_week_features(history, rows, schema, settings)))
    if has_size:
        planned.append(("event size", lambda: get_event_size_features(history, rows, schema, settings)))
    for name in schema.signed_columns:
        planned.append((f"flows: {name}", lambda name=name: get_flow_features(history, rows, schema, settings, name)))
    for name in schema.state_columns:
        planned.append((f"states: {name}", lambda name=name: get_state_features(history, rows, schema, settings, name)))
    for name in schema.category_columns:
        planned.append(
            (
                f"mix: {name}",
                lambda name=name: get_category_mix_features(
                    history, rows, schema, settings, name, vocabulary.top_values[name]
                ),
            )
        )
    for subset in schema.event_subsets:
        planned.append(
            (
                f"subset: {subset.name}",
                lambda subset=subset: get_subset_features(history, rows, schema, settings, subset),
            )
        )
    for name in schema.recurring_stream_columns:
        planned.append(
            (
                f"recurring: {name}",
                lambda name=name: get_recurring_stream_features(history, rows, schema, settings, name),
            )
        )
    for level in schema.levels_below:
        planned.append(
            (f"below: {level}", lambda level=level: get_level_below_features(history, rows, schema, settings, level))
        )
    for level in schema.levels_above:
        planned.append(
            (
                f"above: {level}",
                lambda level=level: get_level_above_features(history, events, rows, schema, settings, level),
            )
        )
    if schema.attribute_columns:
        planned.append(("attributes", lambda: get_attribute_features(history, rows, schema, settings, vocabulary)))
    if settings.include_cutoff_calendar_position:
        planned.append(("calendar", lambda: get_cutoff_calendar_features(rows, schema)))
    for extra_block in extra_blocks:
        prefix = f"custom__{extra_block.__name__}__"
        planned.append(
            (
                f"custom: {extra_block.__name__}",
                lambda extra_block=extra_block, prefix=prefix: extra_block(history, rows, schema, settings).add_prefix(
                    prefix
                ),
            )
        )
    return {name: build() for name, build in planned if not is_block_skipped(name, settings)}


def get_row_chunks(rows: pd.DataFrame, schema: EventLogSchema) -> list[pd.DataFrame]:
    """Return the rows split so that no chunk holds an entity twice.

    One chunk when every entity appears once; one chunk per cutoff for snapshot
    tables with up to 100 cutoffs; otherwise chunk k holds every entity's k-th row.
    """
    if not rows[schema.entity].duplicated().any():
        return [rows]
    if rows[CUTOFF_COLUMN].nunique() <= 100:
        return [chunk for _, chunk in rows.groupby(CUTOFF_COLUMN, sort=True)]
    occurrence = rows.groupby(schema.entity).cumcount()
    return [chunk for _, chunk in rows.groupby(occurrence)]


def get_feature_blocks(
    events: pd.DataFrame,
    rows: pd.DataFrame,
    schema: EventLogSchema,
    settings: FeatureSettings,
    vocabulary: FeatureVocabulary | None = None,
    extra_blocks: tuple[FeatureBlockFunction, ...] = (),
) -> dict[str, pd.DataFrame]:
    """Return every feature block for the rows asked for, keyed by block name.

    Each frame is indexed by (entity, cutoff) in the order of ``rows``. Block
    names: ``activity``, ``trailing windows``, ``decayed activity``, ``rhythm``,
    ``time of week``, ``last active day``, ``event size``, ``flows: <column>``,
    ``states: <column>``, ``mix: <column>``, ``subset: <name>``,
    ``recurring: <column>``, ``below: <level>``, ``above: <level>``,
    ``attributes``, ``calendar``, ``custom: <function>`` and ``peers``.

    ``vocabulary`` defaults to one computed from ``events``. Pass the same one to
    every call when you build tables in pieces, so the columns match.
    ``extra_blocks`` are your own block functions (see ``custom_blocks.py``).
    """
    validate_event_log(events, schema)
    validate_rows(rows, schema)
    vocabulary = vocabulary or get_feature_vocabulary(events, schema, settings)
    pieces: dict[str, list[pd.DataFrame]] = {}
    for chunk in get_row_chunks(rows, schema):
        history = get_history_before_cutoff(events, chunk, schema, settings)
        for block_name, block in get_blocks_for_rows(
            history, events, chunk, schema, settings, vocabulary, extra_blocks
        ).items():
            pieces.setdefault(block_name, []).append(block)
    all_rows = get_row_index(rows, schema)
    blocks = {name: pd.concat(frames).reindex(all_rows).copy() for name, frames in pieces.items()}
    if settings.peer_comparison_columns and not is_block_skipped("peers", settings):
        blocks["peers"] = get_peer_relative_features(pd.concat(list(blocks.values()), axis=1), settings)
    return blocks


def get_block_of_each_column(feature_blocks: dict[str, pd.DataFrame]) -> dict[str, str]:
    """Return, for each feature column, the name of the block that made it."""
    return {column: block_name for block_name, frame in feature_blocks.items() for column in frame.columns}


def get_feature_table(
    events: pd.DataFrame,
    rows: pd.DataFrame,
    schema: EventLogSchema,
    settings: FeatureSettings,
    vocabulary: FeatureVocabulary | None = None,
    extra_blocks: tuple[FeatureBlockFunction, ...] = (),
) -> pd.DataFrame:
    """Return one feature row per row of ``rows``, in the same order: the entity, the cutoff, then every feature."""
    blocks = get_feature_blocks(events, rows, schema, settings, vocabulary, extra_blocks)
    table = pd.concat(list(blocks.values()), axis=1)
    repeated = table.columns[table.columns.duplicated()].tolist()
    if repeated:
        raise ValueError(f"two blocks wrote the same column names: {repeated}")
    return table.copy().reset_index()


def get_rows_of_entities_active_before(
    events: pd.DataFrame, schema: EventLogSchema, cutoffs: list[pd.Timestamp], eligibility_days: int
) -> pd.DataFrame:
    """Return one row per (entity, cutoff) for entities with an event in the ``eligibility_days`` before the cutoff.

    An entity that is already silent cannot newly leave, and rows for it only
    flatter any metric. Several cutoffs give several snapshots of an entity:
    keep all of them on the same side of every train/test split.
    """
    tables = []
    for cutoff in cutoffs:
        window_start = cutoff - pd.Timedelta(days=eligibility_days)
        is_in_window = (events[schema.timestamp] >= window_start) & (events[schema.timestamp] < cutoff)
        entities = events.loc[is_in_window, schema.entity].drop_duplicates()
        tables.append(pd.DataFrame({schema.entity: entities.to_numpy(), CUTOFF_COLUMN: cutoff}))
    return pd.concat(tables, ignore_index=True)


def get_snapshot_cutoffs(latest_cutoff: pd.Timestamp, snapshot_count: int, spacing_days: int) -> list[pd.Timestamp]:
    """Return ``snapshot_count`` cutoffs ``spacing_days`` apart, oldest first, ending at ``latest_cutoff``."""
    return [
        latest_cutoff - pd.Timedelta(days=spacing_days * steps_back) for steps_back in range(snapshot_count - 1, -1, -1)
    ]


def get_anchor_events(events: pd.DataFrame, anchor_subset: EventSubset | None) -> pd.DataFrame:
    """Return the events that define when an entity's observed period starts: all of them, or one subset's."""
    if anchor_subset is None:
        return events
    return events[events[anchor_subset.column].isin(list(anchor_subset.values))]


def get_observation_period_days(
    events: pd.DataFrame, schema: EventLogSchema, anchor_subset: EventSubset | None = None
) -> int:
    """Return the length in days of the period each entity was observed for, read off the data.

    When every entity is observed for a fixed period from its first event, the
    spans from first to last event day pile up just below the period and then
    fall off a cliff. The period is the most common span among the longer half
    of the entities, plus one day. The longest span is not the period: a few
    entities always run long. ``anchor_subset`` reads the spans from that
    subset's events only (the ones the outcome is defined on), when other event
    types reach outside the observed period.
    """
    anchor_events = get_anchor_events(events, anchor_subset)
    event_day = anchor_events[schema.timestamp].dt.normalize()
    first_and_last = event_day.groupby(anchor_events[schema.entity]).agg(["min", "max"])
    span_days = (first_and_last["max"] - first_and_last["min"]).dt.days
    longer_half = span_days[span_days >= span_days.median()]
    return int(longer_half.mode().iloc[0]) + 1


def get_rows_at_first_event_plus_days(
    events: pd.DataFrame,
    schema: EventLogSchema,
    days: int,
    entities: pd.Series | None = None,
    anchor_subset: EventSubset | None = None,
) -> pd.DataFrame:
    """Return one row per entity with its cutoff at its first event's day plus ``days``.

    For logs where each entity is observed for a fixed period from when it
    started. ``entities`` limits the rows to those identifiers. ``anchor_subset``
    starts the period at the entity's first event of that subset instead of its
    first event of any kind; an entity with no such event falls back to its
    first event of any kind.
    """
    first_day = events.groupby(schema.entity)[schema.timestamp].min().dt.normalize()
    if anchor_subset is not None:
        anchor_events = get_anchor_events(events, anchor_subset)
        first_anchor_day = anchor_events.groupby(schema.entity)[schema.timestamp].min().dt.normalize()
        first_day = first_anchor_day.reindex(first_day.index).fillna(first_day)
    if entities is not None:
        first_day = first_day.reindex(pd.Index(entities).drop_duplicates())
    return pd.DataFrame(
        {schema.entity: first_day.index.to_numpy(), CUTOFF_COLUMN: (first_day + pd.Timedelta(days=days)).to_numpy()}
    )


def get_signed_measure(sizes: pd.Series, direction_values: pd.Series, inflow_values: tuple) -> pd.Series:
    """Return sizes signed by direction: positive where the direction value is an inflow, negative elsewhere.

    For logs that store every amount as a size and say in another column (a
    debit/credit flag, a transaction type) which way it moved. A missing size
    stays missing; the input's own sign is ignored.
    """
    is_inflow = direction_values.isin(list(inflow_values))
    return sizes.abs().where(is_inflow, -sizes.abs())
