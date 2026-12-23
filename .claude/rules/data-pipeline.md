---
paths:
  - "fplbrain/sources.py"
  - "fplbrain/ingest.py"
  - "fplbrain/schema.sql"
  - "scripts/refresh.py"
  - "tests/test_sources_season_gating.py"
  - "tests/test_projection_freshness.py"
  - "tests/test_validation_reporting.py"
---

# Data pipeline: sources, ingest, schema

## The fallback chain (`sources.py`)

`fantasy.premierleague.com` is 403 from most agent sandboxes and CI egress allowlists;
`raw.githubusercontent.com` is not. Every fetch tries **live API → vaastav GitHub mirror
→ alt mirror → local cache** and returns a `Fetched` dataclass carrying `.path`
("live"/"github"/"cache") so downstream code can report staleness. Keep this shape when
adding a source — don't add a fetch that can only succeed on the live path.

**The live API is current-season-only, and every live call is gated on
`_is_current(season)`.** `bootstrap-static` and `/fixtures/` take no season parameter
and have no historical mode; calling them while loading 2024-25 returns current-season
rows that then get written stamped with the wrong season. History must always come from
the mirror, which is season-addressable. This was a real bug that failed *upward* — the
crosswalk match rate rose to a perfect 1.0 because the current player list was matching
itself, which looks better than the correct value. `tests/test_sources_season_gating.py`
monkeypatches a reachable API and asserts `bootstrap-static` is never requested for a
historical season; keep that test passing.

Cache writes record their true origin in a `.provenance` sidecar next to the CSV, so a
mirror-sourced file can never be reported as `live` on a later read. Use `_write_cache`
with its `path_label` rather than writing cache files directly.

**The mirror can lag the live season by weeks** — in 2026-27 it published GW1 and nothing
for three weeks. `ingest.fill_gameweeks_from_live()` fills finished gameweeks the mirror
lacks from `event/{gw}/live/`. It runs *after* `load_gameweeks`, so the mirror stays
preferred and wins as soon as it publishes; if the live API is down it fills nothing and
the database keeps what the mirror had. Live rows are one per player per gameweek (a
double gameweek gets one row of totals), and `value`/`selected`/transfers/`fpl_xp` stay
NULL rather than being backfilled from today's snapshot, which would leak.

## Database contract (`schema.sql`)

Designed so the agent can answer most questions with one readable SQL query: one wide
fact table (`player_gw`), small dimensions (`players`, `teams`, `fixtures`), plus four
views (`v_season_totals`, `v_defcon_rate`, `v_form6`, `v_latest_projections`).

- **`element` is season-scoped and reassigned every season. `code` is stable — join
  cross-season on `code`, never `element`.** `merged_gw.csv` lacks `code`, so ingest
  backfills it from that season's `players_raw.csv`.
- `schema.sql` has two halves, and the split is load-bearing. `teams`, `players`,
  `fixtures`, and `player_gw` are `DROP TABLE IF EXISTS` — derived data that ingest
  fully rebuilds. `projections`, `runs`, `squad_state` and `news_claims` are
  `CREATE TABLE IF NOT EXISTS` and must never be dropped: `squad_state` is user data,
  `projections` accumulates so you can audit the model for drift, and `news_claims` is
  the evidence the news scout is scored on. `init_schema()`
  runs on every ingest, so moving a table across that line silently destroys data.
- `v_latest_projections` resolves its run by joining **through `projections`**, so it can
  only ever land on a run that actually has projection rows. Do not "simplify" it back to
  `(SELECT run_id FROM runs ORDER BY created_at DESC LIMIT 1)`: `runs` holds both
  `ingest-*` and `proj-*` rows, and an ingest run has no projections, so that form
  silently empties the view whenever an ingest lands last — which was every call to
  `refresh_data()`. Measured 3,540 rows → 0. The join is also deliberately not a filter
  on `notes='projection'`, because that label is a string set in one place and can drift.
  Costs ~285 ms against 1.29M projection rows (a simulated season of daily runs), so the
  subquery is not worth optimising. `tests/test_projection_freshness.py` guards all of it.
