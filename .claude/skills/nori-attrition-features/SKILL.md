---
name: nori-attrition-features
description: How to engineer features for attrition, churn, dormancy, closure or wallet-share-loss prediction from any event log (bank transactions, card swipes, logins, orders, calls, claims), with a leak-safe library that turns the log into one row per entity per cutoff for Nori or any tabular model. Covers framing (entity, cutoff, horizon, rows), mapping log columns to roles, a catalog of feature blocks (activity, decayed rates, rhythm, flows, balances, category mix shift, recurring streams going overdue, the last active day, peers), rollups through levels below the entity (sub-accounts, authorized users, cards, counterparties) and above it (relationships, households, parent companies), how to invent dataset-specific features, and how to check that a block reads no future and earns its columns. Use this skill whenever the task involves predicting who will leave, stop, go quiet, close, downgrade or move their business from event or transaction data, even when the user only says "which customers are leaving", "build churn features", "aggregate transactions per account" or hands over a transactions table and asks for a risk score.
---

# Attrition features from an event log

This skill is about one job: turning an event log into a feature table that
lets a model tell the entities that are about to leave from the ones that are
not. It ships a general library (`features/`) and explains how to use it, how
to extend it, and how to check what you built. Labels, folds and the model are
yours; the skill says what they need from the features.

The library works on any log with an identifier and a timestamp. A bank
transaction log, card swipes, app logins, orders, support calls and insurance
claims all fit. Measures (amounts, quantities), directions, balances,
categories and hierarchy columns are optional: each one you have turns on more
blocks.

## Contents

1. Frame the problem
2. Map the log to roles
3. The feature blocks
4. Hierarchies: levels below and above
5. Invent features for your data
6. Rules every feature follows
7. Check a block
8. Feeding the table to Nori
9. Quick start
10. Pitfalls
11. Files

## 1. Frame the problem

Settle four things before writing any feature. Everything downstream depends
on them, and a mistake here cannot be repaired by better features.

**Entity**: the level that gets one row and one score. Pick the level at which
someone will act: an account manager calls a client, a retention offer goes to
a card holder. If the business acts on accounts but events also name
sub-accounts and users, the account is the entity and the others are levels
below it (section 4).

**Cutoff**: the moment a prediction is made. Features read only events dated
strictly before it. Two layouts are common:

- *Snapshots*: every eligible entity is scored on the same dates (the first of
  each month, say). Fit on past snapshots whose outcomes are known; score the
  latest. One entity appears once per snapshot.
- *One cutoff per entity*: each entity is observed for a fixed period from when
  it started (a cohort of new cards watched for 90 days), and the cutoff is its
  start plus that period. `get_observation_period_days` reads the period off the
  data when nobody tells you. Read it from the events the outcome is defined on
  (card purchases when the label is "stopped purchasing"): other event types
  can reach far outside the observed period and stretch every span. Both
  `get_observation_period_days` and `get_rows_at_first_event_plus_days` take
  `anchor_subset` for this (`rows.anchor_subset` in the config). Check whether
  the period is a number of calendar months: if many entities' last event
  falls exactly on the start plus N months, the length in days varies (89 to
  92 for three months), and a fixed day count clips some periods. Then compute
  each cutoff as start + N months + 1 day and pass them with `rule: file`.

**Horizon**: how far ahead the outcome looks (`horizon_days`). The label
describes what happens in `[cutoff, cutoff + horizon)`. Features never see that
window. The rhythm block uses the horizon to ask "has this entity been silent
this long before?". A cutoff can be labelled only when its whole horizon lies
inside the data, so the newest labelled snapshot is at least one horizon older
than the date you score. Any replay you use to check the features should keep
that same gap between its newest fit cutoff and the cutoff it scores.

**Rows**: who gets scored. Drop entities that are already gone at the cutoff
(no event in the last `eligibility_days`); they cannot newly leave, and they
make every metric look better than the model is. Keep every other row, even
those with almost no history: they get counts of 0 and ratios of NaN, and the
model learns what thin history means.

Write these four down in the config. The label definition (closed, no event in
the horizon, volume fell by more than half) is yours, but it must use the same
entity, cutoff and horizon. "No event of the outcome's kind in the horizon",
for a feature table indexed by entity and cutoff:

```python
outcome_events = events[events["transaction_type"] == "CARD_PURCHASE"]  # or all events
log_end = events["posted_at"].max()
labels = pd.Series(np.nan, index=table.index)
for cutoff in table["cutoff"].unique():
    if cutoff + pd.Timedelta(days=horizon_days) > log_end:
        continue  # horizon runs past the data: leave unlabelled
    in_window = outcome_events["posted_at"].between(cutoff, cutoff + pd.Timedelta(days=horizon_days), inclusive="left")
    active = set(outcome_events.loc[in_window, "account_id"])
    at_cutoff = table["cutoff"] == cutoff
    labels[at_cutoff] = (~table.loc[at_cutoff, "account_id"].isin(active)).astype(float)
table["label"] = labels
```

Rows left NaN never go into Nori's context; `get_nori_replay_metrics` skips
them, and anything you fit by hand must drop them first.

## 2. Map the log to roles

Every column the library reads plays one role in `EventLogSchema`. Only
`entity` and `timestamp` are required.

| Role | What it is | Banking | SaaS / app | Retail / telecom |
|---|---|---|---|---|
| `entity` | gets one row per cutoff | account, client | workspace, user | customer, subscriber |
| `timestamp` | when the event happened | posting time | event time | order time, call time |
| `size_columns` | additive, never negative | amount with no sign | minutes used, seats | basket value, data MB |
| `signed_columns` | additive, sign is direction | amount, + in / - out | credits bought (+) and used (-) | top-up (+), charge (-) |
| `state_columns` | a level read at each event | balance after, credit limit | plan price, seat count | plan price, credit score |
| `category_columns` | describes an event, few values | transaction type, channel, MCC | feature, platform | product line, channel |
| `levels_below` | an id inside the entity | sub-account, authorized user, card, counterparty | user inside a workspace | device, line, store visited |
| `levels_above` | an id containing the entity | relationship, household, company | organization | family plan, corporate account |
| `attribute_columns` | describes the entity, fixed | industry, segment, branch | plan tier, region | region, acquisition channel |
| `event_subsets` | named slices of events | payroll in, card spend | core feature use | in-store vs online |
| `recurring_stream_columns` | ids of repeating streams | payee, payer, merchant | scheduled report, integration | subscription item |

How to decide a column's role:

- **Amount stored as a size, direction in another column** (a debit/credit
  flag, a transaction type): build a signed column with `get_signed_measure` (or
  `events.signed_measure` in the config) and list it under `signed_columns`.
  Flows only make sense with a direction.
- **A category with hundreds or thousands of values** (merchant, counterparty,
  product): a share column per value would be noise. Use it as a level below
  (how many of them went quiet, how concentrated) or as a recurring stream (which
  regular ones are overdue). Keep a coarser version (merchant category group) as
  a category.
- **A column that is constant for each entity** is an attribute, not a
  category. Check with `events.groupby(entity)[column].nunique().max()`.
- **A column whose value is shared by a handful of entities** (a relationship
  id over 3 to 10 accounts) is a level above. If it is shared by thousands
  (a branch, an industry), it is a cohort: make it an attribute and compare
  entities with their cohort through the peer block.
- **One behaviour the outcome is about** ("stops using the card for purchases",
  "payroll stops arriving") becomes an event subset, so it gets its own activity,
  decay and rhythm columns and its share of all events.
- **A measure in several units** (currencies, pack sizes): convert it to one
  unit before listing it, or a size column adds roubles to euros. Keep the
  original unit as a category if it may matter.
- **Missing category values** are information (a missing channel is its own
  channel). Fill them with a value such as `"unknown"` (`events.fill_missing`).
- **One business event spread over several rows** (invoice lines, order
  items, the legs of a split payment): the library counts rows, so event
  counts measure lines, not orders. Keep the rows as they are anyway. The
  levels-below and recurring blocks need one product (or payee) per row to see
  which products an entity stopped buying and which regular reorders are
  overdue, and grouping rows into orders throws that away. Gaps and active
  days are measured in days, so they already describe orders.

Run `validate_event_log` early; it names every column problem it finds.

## 3. The feature blocks

Windows count back from the cutoff: `recent` is the last `recent_days`,
`prior` the `prior_days` before that, and the comparison window is both. Most
features compare the entity with its own past, so they read the same for a
small entity and a large one. Column-level definitions are in each function's
docstring in `features/event_features.py`.

| Block | Needs | What it catches |
|---|---|---|
| `activity` | nothing | event, active-day and size levels per window; recent share of each (recent / (recent + prior)); events per active day and its change; days since last and first event; the entity's own gaps (median, longest, latest) and the current silence measured against them |
| `trailing windows` | nothing | counts and sizes over windows that end at the cutoff (7 to 365 days): stopped last week vs a lower level all year |
| `decayed activity` | nothing | exponentially decayed rates at several half-lives (events per day) and short-over-long ratios: momentum with no window edges |
| `rhythm` | nothing | regularity over `period_count` periods: share of periods active, current active streak, latest period against the usual one, spread and straight-line trend of per-period counts, the same stretch of the calendar last year, how unusual the current silence is, past long silences the entity came back from |
| `time of week` | opt-in (`include_time_of_week`) | weekend share and its shift; business-hours and night shares when timestamps carry a time of day |
| `last active day` | nothing | what the latest active day looked like against a usual day: a burst, a net outflow, its kind of event |
| `event size` | a measure | median and largest event, concentration, events getting smaller, a recent one-off much larger than usual |
| `flows: <col>` | a signed column | money in, out, net over gross per window; days since last inflow and last outflow; one outflow carrying most of the money |
| `states: <col>` | a state column | level now vs the prior window, change over the recent window, drawdown from the recent peak and how long ago the peak was, the recent low |
| `mix: <col>` | a category | shares and counts of the top values, entropy, how much the mix moved between windows, values dropped and values new, breadth shrinking |
| `subset: <name>` | an event subset | activity, windows, decay and rhythm on the subset alone, plus its share of all events and how that share moved |
| `recurring: <col>` | a stream id | regular streams found from their own gaps; how many are overdue, their share of the regular volume, how overdue the largest stream is |
| `below: <level>` | an id inside | members ever, recently and previously active; members that went quiet and the share of prior volume they carried; new members and the share of recent volume going to them; concentration; the main member's trend and recency |
| `above: <level>` | an id containing | siblings that went quiet, the siblings' trend, the family's last event, the entity's share of the family, the entity's trend against its siblings |
| `attributes` | attribute columns | each attribute's latest value before the cutoff, as a code |
| `calendar` | opt-in | the cutoff's day number and month |
| `peers` | opt-in | chosen columns minus their group median and their rank in the group (same cutoff, or same cutoff and segment) |
| `custom: <fn>` | your code | anything particular to your data (section 5) |

Blocks are on when their inputs exist, except `time of week`, `calendar` and
`peers`, which you turn on. Turn any block off with `skip_blocks` (a name such
as `"mix: channel"` or a family such as `"mix"`).

### Where to start

Build every block your columns allow, then let Nori prune it (section 7, "Prune
with Nori") and weigh it against narrow tables that read more labelled rows
(section 8, "Width or rows"). Which blocks help is a property of the dataset, and tree models
and Nori disagree about it: trees pick the few columns they need, while Nori
conditions on every column of every labelled row, so a block that carries
nothing new can make it worse. No fixed list of blocks wins everywhere.

Map the columns so the blocks have something to work with:

1. A `mix` block for each category column that says what kind of event it was.
   What an entity does, and how that changes, often says more than how much.
2. An `event_subsets` entry for each behaviour the outcome is defined on or that
   anchors the relationship (card purchases when the label is "stopped
   purchasing"; orders when returns are also logged; money coming in; the core
   feature of an app).
3. `levels_below` for each id inside the entity, `signed_columns` when amounts
   have a direction, `state_columns` for balances, `attribute_columns`.
4. Only with a reason: `recurring_stream_columns` (you know some streams should
   be regular), `levels_above` (the column is a real family, see section 4),
   `peers` (everyone moves together over time), `time of week`, `calendar`.

Then set the windows to the history you have ("Choosing settings"). Blocks
built on windows that do not fit the data are the usual reason a library table
loses to a short hand-written one.

### Choosing settings

- `recent_days` and `prior_days`: the recent window should be long enough that
  a normal entity has several events in it, and short against the horizon. For
  a monthly-billing business, 30 and 60 days; for daily app use, 7 and 21.
- `decay_half_life_days`: one short (about the typical gap between events), one
  near the recent window, one near the comparison window.
- `period_days` × `period_count`: a year by default, so seasonal entities show
  their pattern. Use the business's billing or pay cycle as `period_days` when
  there is one. The history blocks (`rhythm`, `recurring`, the gap statistics)
  describe an entity's habits, so they need several periods of history to say
  anything.
- **When each entity is observed for a fixed short period** (one cutoff per
  entity, say 90 days from its first event), make every window fit inside that
  period: `maximum_history_days` = the longest period plus a day (93 for three
  calendar months, so the first event is never cut off), `period_days` = a third of it
  with `period_count: 3` (so `rhythm` reads month 1, 2 and 3 of the period),
  `recent_days` about a third and `prior_days` the rest,
  `trailing_window_days` and `decay_half_life_days` all shorter than the
  period. Windows that reach before the entity's first event only add columns
  that are missing or zero for everyone.
- `maximum_history_days`: every row reads the same length of history, so a row
  from early in the log and one from its end mean the same thing. Keep it at or
  above a year if you want the same-stretch-last-year column.
- `top_category_count`: values beyond it are pooled into `other`. Each value
  adds two columns per category column.
- Recurring thresholds: a stream needs `recurring_minimum_active_days` active
  days and gaps whose spread is at most `recurring_maximum_gap_variation` of
  their mean; it is overdue past `recurring_overdue_factor` times its median gap.

## 4. Hierarchies: levels below and above

### Levels below the entity

Each event can name a member inside the entity: a sub-account, the authorized
user who made the payment, the card, the counterparty. The `below: <level>`
block rolls each level up in two stages: events → one summary per member →
one summary of the members. List as many levels as the log has; each is rolled
up to the entity on its own.

What it answers: is the entity losing members (`went_quiet_count`), did the
members that stopped carry most of the business
(`went_quiet_share_of_prior_volume`), is recent money going somewhere new
(`newly_active_share_of_recent_volume`), does one member carry everything
(`top_share_of_volume`), and is that member fading
(`top_recent_share_of_event_count`, `top_days_since_last_event`).

Nested levels: when user ids repeat across sub-accounts (user `1` in every
sub-account), build a combined column (`sub_account_id + "/" + user_id`) before
listing it, or two different people will be summarized as one.

### Levels above the entity

When accounts belong to a relationship, household or company, the rest of the
family says something about the entity: accounts of one client tend to leave
together. The `above: <level>` block finds the entity's parent (the value on
its latest event before the cutoff), reads every member's events before the
same cutoff, and describes the siblings: the share of them that went quiet,
their trend, the family's last event, and how the entity compares.

Make sure the column is a family: a relationship, household or company whose
members share a fate. An anonymized id that happens to group a few entities
may be a branch code or a product code instead, and then the siblings' activity
is noise. When unsure, build it and keep it only if it measures.

It joins each parent's events to each row, so it is for small families. A
"parent" with thousands of members is a cohort; the block stops with an error
above `level_above_maximum_rows` joined rows. Describe cohorts through the peer
block instead: add the column as an attribute and group peers by it
(`peer_group_columns: [cutoff, attribute__industry]`).

### Changing the entity

The same log can be scored at any level. To score sub-accounts, make the
sub-account the entity and the account a level above. To score relationships,
make the relationship the entity and the accounts a level below. Nothing else
changes.

## 5. Invent features for your data

The general blocks describe any log. Your log knows more: which event type is
a salary, what a decline code means, when the billing cycle runs. The best
features usually come from asking how an entity leaves in this business and
writing down what that looks like in the events beforehand.

Work through these questions with the data dictionary open:

1. **How does an entity leave here?** Closes the account, stops using it, moves
   the money out, lets the card sit, stops renewing, downgrades. Each way has a
   different footprint.
2. **What is the anchor?** The one thing that keeps it here: payroll arriving,
   a direct debit for the mortgage, a daily login, the main user. Make it an
   event subset or a recurring stream and watch it go overdue.
3. **What does moving away look like?** Money going to a new external
   counterparty (`below: counterparty` new-member share), outflows above inflows
   (`flows`), one large transfer out (`event size`, `last active day`),
   recurring payments being cancelled (`recurring`).
4. **What does narrowing look like?** Fewer products, channels, merchants or
   users (`mix` values dropped, `below` went quiet, entropy falling).
5. **What does frustration look like?** Declines, fees, reversals, complaints,
   failed logins, chargebacks. These need a custom block: count them recent
   against prior, and days since the last one.
6. **What life or business events come first?** An address change, a loan paid
   off (a recurring outflow stops), a large one-off deposit, a change of plan.
7. **What moves everyone at once?** Holidays, a pricing change, a seasonal
   trough. Peers by cutoff remove it; the rhythm block's
   same-stretch-last-year column describes it per entity.

Then turn each answer into numbers. Patterns that travel well:

- **Against its own past, not against others**: recent over prior, latest
  period over the usual period, current silence over the usual gap. A raw count
  mixes "small" with "leaving".
- **Shares, not totals**: the share of events that are declines, the share of
  volume going to new counterparties.
- **Time since**: since the last salary, the last fee, the last login of the
  main user. NaN when it never happened.
- **Firsts and lasts**: the first time a new kind of event appears, what the
  last event was.
- **Concentration and its change**: one counterparty taking over the outflow.
- **Regularity broken**: a stream that came every 30 days and is now 45 days
  late.

Write each idea as a block in `features/custom_blocks.py` (the file explains
the contract and has a worked example), list it in `EXTRA_BLOCKS`, set
`custom_blocks: true`, and keep it only if it passes both checks in section 7.

## 6. Rules every feature follows

- **Only events strictly before the cutoff.** Read `history`, which
  `get_history_before_cutoff` has already cut. A feature built from the raw log
  will leak sooner or later. An event stamped exactly at the cutoff belongs to
  the outcome, not the features.
- **NaN means "could not be measured", never 0.** An entity with no prior
  activity has no recent-over-prior ratio; 0 would say it fell to nothing.
  Counts of nothing are 0; ratios of nothing are NaN.
- **Every requested row comes back**, in order, including entities with no
  history at all.
- **One vocabulary for every table built from one log.** Top values and codes
  come from `get_feature_vocabulary`. Tables built in pieces (fit rows now, score
  rows next month) must share it, or column `share__<value>` means different
  values in different tables.
- **The same settings for fit rows and score rows.** Build them in one call
  where you can.
- **No label in a feature, not even indirectly.** Target encoding, "how many
  others in this segment left", or a feature tuned until the score rose on the
  rows you will be judged on, all carry the label in.
- **The cutoff's calendar position only when fit and score cutoffs cover the
  same dates.** Otherwise the model learns "late cutoffs look like X" and the
  score rows fall outside everything it saw.
- **Peers are computed over the table you pass in.** Build the fit and score
  rows in one table so "the median entity at this cutoff" is the same population
  for both.

## 7. Check a block

Two checks decide whether a block stays.

**It reads no future.** `get_columns_that_read_the_future` rebuilds sampled
rows from a log cut at their cutoff and lists every column that changed.
`build_feature_table.py` runs it and writes `leak_check.json`; anything other
than an empty list is a bug to fix before going on.

**It earns its columns.** `get_block_contributions(block_names,
get_metrics_for_columns)` measures each block two ways with a scorer you pass
in:

- *left out*: all blocks minus all blocks without this one. Does the full table
  need it? Blocks that repeat each other all read near zero here.
- *over the core*: the activity block plus this block, minus activity alone.
  Does it carry signal of its own?

Zero on both: delete it. A gain over the core but none when left out: real
signal another block also carries, so keep one of them. A gain on both: keep it.

Measure on rows you are allowed to choose on, never on the rows you will be
judged on:

- *Labelled entities*: cross-validation grouped by entity (every snapshot of an
  entity in the same fold).
- *Snapshots*: replay a past cutoff. Fit on the cutoffs whose outcome window
  had ended by then, score the replayed cutoff. Choose on one replay and confirm
  on a later one before trusting a choice.

**Decide with the model you will ship.** Tree models and Nori disagree about
blocks: a block that lifts gradient-boosted trees can leave Nori flat or make
it worse, because trees pick the few columns they need and ignore the rest,
while Nori conditions on all of them. A tree screen is fine for finding
candidates; the decision for a Nori table is made with Nori.

### Prune with Nori

Leave each block family out once and score with Nori, using the helpers in
`features/nori_scoring.py`. Families group a block's per-column variants
(`mix: channel` and `mix: merchant_group` are one family, `mix`), which keeps
the number of Nori calls small. Use the context rule you chose in section 8,
and score a fixed random subset of a few thousand replayed rows so each call
takes seconds:

```python
import numpy as np
from nori_scoring import get_nori_replay_metrics  # import before torch

families = np.array([block_of_column[name].split(":")[0] for name in feature_columns])
matrix = table[feature_columns].to_numpy(np.float32)
labels = table["label"].to_numpy(float)
cutoff_of_row = table["cutoff"].to_numpy()
settings = dict(replay_cutoff=choose_cutoff, horizon_days=90, rule=chosen_rule,
                device="cuda:0", limit_gb=24, scored_row_limit=4000, seed=0)
with_all = get_nori_replay_metrics(matrix, labels, cutoff_of_row, **settings)
for family in sorted(set(families)):
    without = get_nori_replay_metrics(matrix[:, families != family], labels, cutoff_of_row, **settings)
    print(family, round(without["roc_auc"] - with_all["roc_auc"], 4), round(without["pr_auc"] - with_all["pr_auc"], 4))
```

On a few thousand scored rows, a change under about 0.002 ROC AUC or 0.005
PR AUC is noise. Drop the families whose removal raises both metrics, with at
least one of them up by more than its noise level; if none qualifies, keep the
full table and spend the time on section 8 instead. Otherwise score the pruned
table and the full one on the check replay (every scored row), and keep the
pruned table only if it is ahead on both metrics there and clear of the noise
on at least one. When the loop is too slow for
your time budget, run it with `row_limit` at half the memory limit and
`scored_row_limit` near 3,000; the full-size comparison on the check replay
still decides. A table with fewer columns also lets more labelled rows into the
context, which section 8 measures separately.

For one row per entity, `get_nori_cross_validation_metrics(matrix, labels,
groups, ...)` does the same with folds grouped by entity: decide on `seed=0`,
then score both the pruned and the full table on fresh splits (`seed=1, 2,
3`), which play the part of the check replay.

When several event subsets are defined, the `subset` family repeats the
activity, decay and rhythm columns once per subset and can double the table's
width. It is often the first family worth testing for removal.

A tree scorer for the contribution test, for labelled entities:

```python
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier


def get_metrics_for_columns(column_positions):
    """Return out-of-fold ROC AUC and PR AUC of a model that sees only these columns."""
    scores = np.zeros(len(labels))
    for fit_rows, held_out_rows in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(matrix, labels, groups):
        model = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, n_jobs=8)
        model.fit(matrix[fit_rows][:, column_positions], labels[fit_rows])
        scores[held_out_rows] = model.predict_proba(matrix[held_out_rows][:, column_positions])[:, 1]
    return {"roc_auc": roc_auc_score(labels, scores), "pr_auc": average_precision_score(labels, scores)}
```

For snapshots, the same function replays one past cutoff instead
(`cutoff_of_row` is the table's `cutoff` column as a numpy array):

```python
def get_replay_metrics_for_columns(column_positions, replay_cutoff=chosen_replay_cutoff, horizon_days=60):
    """Return ROC AUC and PR AUC at one replayed cutoff, fitting only on cutoffs whose outcome had ended by then."""
    is_scored = cutoff_of_row == replay_cutoff
    is_fit = cutoff_of_row + np.timedelta64(horizon_days, "D") <= replay_cutoff
    model = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, n_jobs=8)
    model.fit(matrix[is_fit][:, column_positions], labels[is_fit])
    scores = model.predict_proba(matrix[is_scored][:, column_positions])[:, 1]
    return {"roc_auc": roc_auc_score(labels[is_scored], scores), "pr_auc": average_precision_score(labels[is_scored], scores)}
```

`get_uninformative_columns` lists constant and repeated columns; drop them
before fitting anything.

## 8. Feeding the table to Nori

The table goes into Nori as it is: NaN is allowed, nothing needs scaling, and
category and attribute codes are plain numbers. A few things are particular to
an in-context model:

- **Width costs context.** Nori holds the fit rows in memory as rows × columns,
  so every column you add shrinks how many fit rows fit on a GPU. Drop constant
  and repeated columns and blocks that measure zero rather than keeping
  everything.
- **No one-hot encoding.** The mix block already gives a share column per top
  value; a code per high-cardinality value is better as a level below.
- **A yes/no outcome is a regression on 0/1.** The prediction ranks entities by
  risk; read it as a ranking, not a calibrated probability.
- **Two views.** Nori on the library table and Nori on a short hand-written
  table (section 5), with each row's ranks averaged, is cheap to measure on the
  same replay and sometimes edges out either alone.

### Which labelled rows Nori reads

Snapshots mint far more labelled rows than one Nori call holds: every eligible
entity at every past cutoff. A tree model wants all of them. Nori conditions on
the rows you give it, and rows from cutoffs unlike the one being scored can
make it worse, so both which rows and how many are choices to measure.

`get_context_row_positions` offers three rules:

- `newest cutoffs`: whole cutoffs from the newest backwards. The labelled rows
  closest in time to the scored ones.
- `newest and same season last year`: half the rows from the cutoffs about a
  year before the scored cutoff, the rest from the newest. The scored rows'
  outcome window covers particular weeks of the year (a holiday quarter, a
  summer lull, a fiscal year end); the labelled rows whose window covered the
  same weeks a year earlier are the closest examples of how entities behave
  then. Needs a year of cutoffs before the scored one, and cutoffs that go back
  that far.
- `random over all cutoffs`: every past cutoff equally.

Compare the three on the choose replay with `get_nori_replay_metrics(...,
rule=...)`, and compare context sizes too (`row_limit` at the memory limit, at
half and at a quarter of it): more rows from further back is not always better.
Confirm the winner on the check replay, then score the real cutoff with the
same rule and size, applied to the real cutoff (`score_cutoff`). Build the
snapshots backwards from the cutoff you score
(`get_snapshot_cutoffs(score_cutoff, snapshot_count, spacing_days=30)`), so the
scored rows and the labelled rows come from one table, and reach back more
than a year and a horizon, so the same-season rule has rows at the real cutoff
and at the replays.

**Width or rows.** The memory limit holds a fixed number of cells, so the
table's width sets how many labelled rows Nori reads: half the columns, twice
the rows. When the labelled rows far outnumber what fits, a narrow table that
reads many more rows can beat a wide one that reads few, and the only way to
know is to compare them at the same memory limit, each with as many rows as it
allows. Good narrow tables to try: the families that say how active an entity
is and how its last days looked (`activity`, `last active day`), then those
plus what kind of events it has (`mix`, `attributes`). More rows also reach
further back in time, so run this comparison with the context rule you chose.

With one row per entity (fixed labelled entities, no snapshots) the rules have
nothing to choose between: every labelled row is as close to the scored ones
as any other. Get all of them into the context. If they do not fit at the
table's width, drop columns (the pruned families first, then the constant and
repeated ones) before you drop labelled rows.

### Averaging over column halves

When every labelled row is already in the context, width cannot buy rows, and
each extra column adds a little noise to Nori's comparison of rows. Averaging
Nori over several random halves of the columns cuts that noise:
`get_nori_bagged_scores(fit_matrix, fit_labels, score_matrix, bag_count=8)`
returns the mean rank over 8 calls, each on half the columns. Pruning (section
7) removes the same noise by dropping whole families, so the two mostly
substitute: when pruning dropped nothing and the table still has a couple of
hundred columns or more, score it with bags, and measure the estimate the same
way (`bag_count=8` in `get_nori_cross_validation_metrics`); on a table already
pruned, bags change little. Do not bag a narrow table: each half loses columns
the model needs. With snapshots, the width-or-rows comparison already decides
how much width to keep; bag there only if it wins on *choose* and holds on
*check*. Eight bags take about four times as long as one call on every
column.

### Staying inside a GPU memory limit

Nori sizes its work against the whole card, so on a card other jobs share it
will take more than its share unless you cap it. One pass costs roughly 20 GB
per million table cells, where cells = (labelled rows + scored rows in the
pass) × columns. `nori_scoring.py` does the arithmetic and the capping:

```python
import numpy as np
from nori_scoring import get_context_row_positions, get_fit_row_limit, get_nori_scores  # before torch

row_limit = get_fit_row_limit(column_count=matrix.shape[1], limit_gb=24)
is_fit = cutoff_of_row + np.timedelta64(horizon_days, "D") <= score_cutoff
context = get_context_row_positions(cutoff_of_row, is_fit, row_limit, rule=chosen_rule, score_cutoff=score_cutoff)
scores = get_nori_scores(matrix[context], labels[context], score_matrix, device="cuda:0", limit_gb=24)
```

`get_nori_scores` caps the process at `limit_gb` (past it the run fails with an
out-of-memory error instead of pushing a neighbour off the card), scores in
passes sized to the memory the labelled rows leave, and refuses more labelled
rows than fit. Every `predict` call reads the whole context again, so time
grows with the number of passes: a context at the row limit leaves room for
small passes only, and a context at half the limit scores several times
faster. Import `nori_scoring` before anything imports torch,
so its allocator setting takes effect. If a run still hits the cap, pass a
smaller `limit_gb` than the real limit. On a machine without network access,
set `HF_HUB_OFFLINE=1` so loading the cached weights does not try to reach the
Hugging Face Hub.

## 9. Quick start

The library needs only what `synthefy-nori` already installs (numpy, pandas,
pyarrow, pyyaml, scikit-learn, scipy). The tree scorer in section 7 also needs
`xgboost`.

Copy the folder next to the data (without the read-only mode a skill install
may carry), edit the config, build:

```bash
cp -r --no-preserve=mode <skill path>/features ./attrition_features
cd attrition_features
python build_feature_table.py --config feature_config.yaml
```

It writes `features_out/feature_table.parquet` (the entity, `cutoff`, then
every feature), `block_of_column.json`, `feature_summary.json` (columns per
block, constant and repeated columns, share missing per column) and
`leak_check.json`. Read the summary before modelling: a block whose columns are
nearly all missing is mapped wrong.

From Python:

```python
import sys

import pandas as pd

sys.path.insert(0, "attrition_features")
from event_features import (
    EventLogSchema, EventSubset, FeatureSettings, get_block_of_each_column, get_feature_blocks,
    get_rows_of_entities_active_before, get_snapshot_cutoffs,
)

schema = EventLogSchema(
    entity="account_id", timestamp="posted_at", signed_columns=("signed_amount",),
    category_columns=("transaction_type", "channel"), levels_below=("authorized_user_id", "counterparty_id"),
    levels_above=("relationship_id",), recurring_stream_columns=("counterparty_id",),
    event_subsets=(EventSubset("payroll_in", "transaction_type", ("PAYROLL_CREDIT",)),),
)
settings = FeatureSettings(horizon_days=60)
cutoffs = get_snapshot_cutoffs(pd.Timestamp("2026-10-01"), snapshot_count=9, spacing_days=30)
rows = get_rows_of_entities_active_before(events, schema, cutoffs, eligibility_days=90)
blocks = get_feature_blocks(events, rows, schema, settings)
table = pd.concat(list(blocks.values()), axis=1).reset_index()
block_of_column = get_block_of_each_column(blocks)
```

Then join your labels on (entity, `cutoff`).

### A full pass, in order

For snapshots:

1. Frame (section 1), map the columns (section 2), set the windows to the
   history you have (section 3, "Choosing settings").
2. Build one table: cutoffs backwards from the cutoff you score, reaching more
   than a year and a horizon back, every eligible entity at each. Label the
   cutoffs whose whole horizon is in the data: the snapshots within one horizon
   of the scored cutoff have no label yet (with 30-day spacing and a 60-day
   horizon, the two newest before it). Read `feature_summary.json` and
   `leak_check.json`.
3. Pick two replays: the newest labelled cutoff (*check*) and the one before it
   (*choose*). Each replay is fitted only on cutoffs whose horizon had ended by
   then. Time one Nori call on *choose* before planning the rest: steps 4 and
   5 take about fifteen calls on *choose*, and step 6 two calls that score
   every row, each several times slower than a *choose* call. If that does not
   fit your time budget, run steps 4 and 5 with `scored_row_limit` near 3,000,
   and step 5 also with `row_limit` at half the chosen size. Step 6 always
   runs at full size.
4. On *choose*, with the full table: the three context rules at the row limit
   (section 8). Then, with the best rule, width against rows: the full table at
   half its row limit, and two narrow tables at their own, larger row limits,
   `activity` + `last active day`, then those plus `mix` and `attributes`
   (section 8, "Width or rows"). About six Nori calls. Keep the best table and
   context size.
5. On *choose*, with that table and context: leave each block family out once
   (section 7, "Prune with Nori"). One call per family.
6. On *check*, every scored row: the table you kept and the full table, each
   with its chosen context. Keep the better one. Its numbers here are your
   accuracy estimate: nothing was chosen on this replay except that last pick.
7. Look at the label rate across your cutoffs. If it moves with the season
   (the same months of each year look alike), also replay the cutoff one year
   before the one you score, with the kept table and context: PR AUC follows
   the outcome rate, and entities that come back every year at the same time
   look lost in the off-season. Report both replays and where you expect the
   real cutoff to fall between them. If instead the rate drifts across the
   whole log, the newest replay is the best guide; say that PR AUC will follow
   the rate wherever it goes next. ROC AUC moves much less than PR AUC with
   the rate. A replay a year back also has less history behind it: its
   features see fewer months and its context holds fewer, younger cutoffs, so
   it understates what the model does today. Read it for the direction the
   rate pushes PR AUC, not as a level.
8. Score the real cutoff with the kept table, rule and context size. Before
   writing scores, check that the rows at the scored cutoff are exactly the
   entities you were asked to score: an entity the eligibility rule dropped
   (no event in the lookback) still needs a score, and is usually the most
   likely to be lost.

For one row per entity (fixed labelled entities, no snapshots), steps 3 to 6
become grouped cross-validation with `get_nori_cross_validation_metrics`, and
every labelled row goes into the context when it fits. Make every choice on
one fold split (`seed=0`), then measure the kept table on fresh splits
(`seed=1, 2, 3`) for the estimate: that plays the part of the *check* replay.
If the kept table is wide, score and measure it with column halves (section
8, "Averaging over column halves").

## 10. Pitfalls

- **The outcome window runs past the end of the data.** An entity "went
  silent" because the log ended. Only label cutoffs whose whole horizon is in
  the data.
- **Snapshots of one entity on both sides of a split.** The model recognizes the
  entity, not the behaviour. Group folds by entity.
- **Features from the raw log in a custom block.** It reads the outcome. Use
  `history`; run the leak check.
- **0 for "no prior activity".** It tells the model the entity collapsed.
- **A vocabulary per table.** Shares stop lining up between fit and score rows.
- **Timestamps parsed per file or in mixed time zones.** Events land on the
  wrong side of the cutoff. Parse once, in one zone; `timestamp_format: mixed`
  handles mixed text formats.
- **Duplicated events** (the same posting twice) inflate counts. Remove rows
  only when the source says they are double postings (a repeated transaction
  id). With date-only timestamps, two identical rows are often two real
  purchases on one day; keep them.
- **A level above that is really a cohort.** The join explodes; use peers.
- **Choosing blocks on the scored rows.** The choice will not hold next month.
- **Too many columns for the model's memory.** Drop blocks that measure zero
  before adding more fit rows.
- **A rows table with duplicate (entity, cutoff) pairs** is rejected; dedupe it.
- **Copying the folder from a read-only skill install** keeps mode 0444 on the
  copies, and later writes to them fail. Use `cp --no-preserve=mode`.

## 11. Files

| File | What it is |
|---|---|
| `features/event_features.py` | the library: schema, settings, every block, row builders, `get_feature_blocks` and `get_feature_table` |
| `features/feature_checks.py` | the leak check, the block-contribution test, constant and repeated columns |
| `features/nori_scoring.py` | Nori under a GPU memory cap; which labelled rows it reads; averaging over column halves; replay and grouped cross-validation metrics |
| `features/custom_blocks.py` | where your own blocks go; the contract and a worked example |
| `features/build_feature_table.py` | builds, checks and describes a table from a YAML config |
| `features/feature_config.yaml` | an annotated config for a bank transaction log with levels below and above |
