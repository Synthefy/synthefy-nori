"""Build the feature table for one event log from a YAML config, check it, and describe it.

Run from a copy of this folder:  python build_feature_table.py --config feature_config.yaml

Writes to ``output.directory``:

feature_table.parquet   one row per (entity, cutoff): the entity, ``cutoff``, then every feature
block_of_column.json    the block each feature column came from
feature_summary.json    columns per block, constant and repeated columns, share missing per column
leak_check.json         columns that change when events at or after the cutoff are removed (must be empty)

It builds features only. Labels, folds and the model are yours.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from event_features import (
    EventLogSchema,
    EventSubset,
    FeatureSettings,
    get_block_of_each_column,
    get_feature_blocks,
    get_observation_period_days,
    get_rows_at_first_event_plus_days,
    get_rows_of_entities_active_before,
    get_signed_measure,
    get_snapshot_cutoffs,
    CUTOFF_COLUMN,
)
from feature_checks import get_columns_that_read_the_future, get_uninformative_columns


def get_events_from_config(events_config: dict, config_directory: Path) -> pd.DataFrame:
    """Return the event log named in the ``events:`` section, with the timestamp parsed and any signed measure built.

    Keys: ``path`` (csv or parquet), ``timestamp`` (column to parse),
    ``timestamp_format`` (optional, passed to ``pandas.to_datetime``),
    ``signed_measure`` (optional: ``size_column``, ``direction_column``,
    ``inflow_values``, ``output_column``) and ``fill_missing`` (optional map of
    column to the value that replaces its missing entries).
    """
    path = (config_directory / events_config["path"]).resolve()
    events = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    timestamp = events_config["timestamp"]
    if not pd.api.types.is_datetime64_any_dtype(events[timestamp]):
        events[timestamp] = pd.to_datetime(events[timestamp], format=events_config.get("timestamp_format"))
    signed = events_config.get("signed_measure")
    if signed:
        events[signed["output_column"]] = get_signed_measure(
            events[signed["size_column"]].astype(float),
            events[signed["direction_column"]],
            tuple(signed["inflow_values"]),
        )
    for column, fill_value in (events_config.get("fill_missing") or {}).items():
        events[column] = events[column].fillna(fill_value)
    return events


def get_schema_from_config(schema_config: dict) -> EventLogSchema:
    """Return the schema described by the ``schema:`` section. Only ``entity`` and ``timestamp`` are required."""
    return EventLogSchema(
        entity=schema_config["entity"],
        timestamp=schema_config["timestamp"],
        size_columns=tuple(schema_config.get("size_columns") or ()),
        signed_columns=tuple(schema_config.get("signed_columns") or ()),
        state_columns=tuple(schema_config.get("state_columns") or ()),
        category_columns=tuple(schema_config.get("category_columns") or ()),
        levels_below=tuple(schema_config.get("levels_below") or ()),
        levels_above=tuple(schema_config.get("levels_above") or ()),
        attribute_columns=tuple(schema_config.get("attribute_columns") or ()),
        event_subsets=tuple(
            EventSubset(name=subset["name"], column=subset["column"], values=tuple(subset["values"]))
            for subset in schema_config.get("event_subsets") or ()
        ),
        recurring_stream_columns=tuple(schema_config.get("recurring_stream_columns") or ()),
    )


def get_settings_from_config(settings_config: dict) -> FeatureSettings:
    """Return the feature settings in the ``features:`` section; any field left out keeps its default."""
    tuple_fields = {
        "trailing_window_days",
        "decay_half_life_days",
        "peer_comparison_columns",
        "peer_group_columns",
        "skip_blocks",
    }
    values = {key: tuple(value) if key in tuple_fields else value for key, value in (settings_config or {}).items()}
    return FeatureSettings(**values)


def get_rows_from_config(
    rows_config: dict, events: pd.DataFrame, schema: EventLogSchema, config_directory: Path
) -> tuple[pd.DataFrame, dict]:
    """Return the rows to build (entity, cutoff) and a note of how they were chosen.

    ``rule: file`` reads ``path`` (a table with the entity column and ``cutoff``).
    ``rule: snapshots`` takes ``latest_cutoff``, ``snapshot_count``,
    ``spacing_days`` and ``eligibility_days``: one row per entity with an event in
    the eligibility window before each cutoff.
    ``rule: first_event_plus_days`` takes ``days`` (a number, or ``auto`` to read
    the observation period off the data), optional ``entities_paths`` (tables
    whose entity column lists who gets a row) and optional ``anchor_subset`` (the
    name of an ``event_subsets`` entry whose events start the period).
    """
    rule = rows_config["rule"]
    if rule == "file":
        rows = pd.read_csv((config_directory / rows_config["path"]).resolve())
        rows[CUTOFF_COLUMN] = pd.to_datetime(rows[CUTOFF_COLUMN])
        return rows[[schema.entity, CUTOFF_COLUMN]], {"rule": rule}
    if rule == "snapshots":
        cutoffs = get_snapshot_cutoffs(
            pd.Timestamp(rows_config["latest_cutoff"]),
            int(rows_config["snapshot_count"]),
            int(rows_config["spacing_days"]),
        )
        rows = get_rows_of_entities_active_before(events, schema, cutoffs, int(rows_config["eligibility_days"]))
        return rows, {"rule": rule, "cutoffs": [str(cutoff.date()) for cutoff in cutoffs]}
    if rule == "first_event_plus_days":
        anchor_subset = None
        if rows_config.get("anchor_subset"):
            subsets_by_name = {subset.name: subset for subset in schema.event_subsets}
            anchor_subset = subsets_by_name[rows_config["anchor_subset"]]
        days = rows_config["days"]
        if days == "auto":
            days = get_observation_period_days(events, schema, anchor_subset)
        entities = None
        if rows_config.get("entities_paths"):
            tables = [pd.read_csv((config_directory / path).resolve()) for path in rows_config["entities_paths"]]
            entities = pd.concat([table[schema.entity] for table in tables], ignore_index=True)
        rows = get_rows_at_first_event_plus_days(events, schema, int(days), entities, anchor_subset)
        return rows, {"rule": rule, "days": int(days), "anchor_subset": rows_config.get("anchor_subset")}
    raise ValueError(f"unknown rows rule {rule!r}; use file, snapshots or first_event_plus_days")


def main() -> None:
    """Build, check and describe the feature table named by ``--config``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    arguments = parser.parse_args()
    config_directory = arguments.config.resolve().parent
    config = yaml.safe_load(arguments.config.read_text())

    schema = get_schema_from_config(config["schema"])
    events = get_events_from_config({**config["events"], "timestamp": schema.timestamp}, config_directory)
    settings = get_settings_from_config(config.get("features"))
    rows, rows_note = get_rows_from_config(config["rows"], events, schema, config_directory)
    extra_blocks = ()
    if config.get("custom_blocks"):
        from custom_blocks import EXTRA_BLOCKS

        extra_blocks = tuple(EXTRA_BLOCKS)

    print(f"building features for {len(rows):,} rows from {len(events):,} events", flush=True)
    blocks = get_feature_blocks(events, rows, schema, settings, extra_blocks=extra_blocks)
    feature_table = pd.concat(list(blocks.values()), axis=1).reset_index()
    block_of_column = get_block_of_each_column(blocks)
    feature_columns = list(block_of_column)

    output_directory = (config_directory / config["output"]["directory"]).resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    feature_table.to_parquet(output_directory / "feature_table.parquet", index=False)
    (output_directory / "block_of_column.json").write_text(json.dumps(block_of_column, indent=2))

    uninformative = get_uninformative_columns(feature_table, feature_columns)
    summary = {
        "rows": rows_note | {"row_count": int(len(rows))},
        "feature_column_count": len(feature_columns),
        "columns_per_block": {name: int(frame.shape[1]) for name, frame in blocks.items()},
        "constant_columns": uninformative["constant"],
        "repeated_columns": uninformative["repeats"],
        "share_missing": {column: round(float(feature_table[column].isna().mean()), 4) for column in feature_columns},
    }
    (output_directory / "feature_summary.json").write_text(json.dumps(summary, indent=2))

    sample_size = int((config.get("checks") or {}).get("leak_check_sample_size", 3))
    leaking = get_columns_that_read_the_future(events, rows, schema, settings, sample_size, extra_blocks)
    (output_directory / "leak_check.json").write_text(json.dumps({"columns_that_read_the_future": leaking}, indent=2))
    print(f"{len(feature_columns)} feature columns in {len(blocks)} blocks -> {output_directory}", flush=True)
    print(f"constant: {len(uninformative['constant'])}, repeats: {len(uninformative['repeats'])}", flush=True)
    if leaking:
        raise SystemExit(f"columns read events at or after the cutoff: {leaking}")
    print("leak check: no column reads the future", flush=True)


if __name__ == "__main__":
    main()
