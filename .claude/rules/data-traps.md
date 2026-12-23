---
paths:
  - "fplbrain/ingest.py"
  - "fplbrain/models.py"
  - "fplbrain/backtest.py"
  - "fplbrain/schema.sql"
  - "analysis/**"
---

# Data traps encoded in the code: don't "fix" them

These are documented in module docstrings; the same three recur across `models.py`,
`backtest.py`, and `ingest.py`:

1. **No defensive stats before 2025-26.** `tackles`, `recoveries`, and
   `clearances_blocks_interceptions` are 100% NULL for all of 2024-25 (the DefCon rule
   didn't exist). Pooling that season with `fillna(0)` halves every DefCon estimate.
   `defcon_model()` filters on `defensive_contribution IS NOT NULL` rather than trusting
   the caller's season list — keep that filter. `validate()` reports this absence under
   `data_availability`, **not** `anomalies`: a column that is 100% null is absent by
   design, and filing it as a fault made the agent open every session reporting corrupt
   data on correct data. Partial nulls (`0 < nulls < total`) *are* an anomaly — that
   means a truncated load. The case is derived from the null count against the row count,
   never from a hardcoded season, so a new stat in a future season classifies itself.
2. **`defensive_contribution` is an action count, not points.** It is already the
   position-correct metric (CBIT for DEF, CBIRT for MID/FWD). Threshold it at
   `models.DEFCON_THRESHOLD` (10 DEF / 12 MID / 12 FWD); a non-zero value does not mean
   the player scored the +2.
3. **`merged_gw.csv` contains genuine duplicate rows.** Ingest dedupes on the PK and
   records the count in `_DUPES`, surfaced by `validate()`. Don't switch to a plain
   `to_sql` — it fails on the primary key.

**`ingest.check_season_distinctness()` is an assertion, not a report.** It fails if two
seasons have identical or >97%-overlapping player sets, or if a season with `player_gw`
rows has zero finished fixtures. `run(strict=True)` — the default — raises rather than
returning a corrupted database; `--no-strict` downgrades it to a log line. It keys off
`player_gw` deliberately, because a season that hasn't kicked off legitimately has no
finished fixtures and must not be flagged.

**FPL's own projections leak the future.** `players.ep_next` and `player_gw.fpl_xp` are
benchmark-only, never model inputs. `backtest.detect_leakage()` rejects any predictor
that is either sparsely populated (<50% of gameweeks) or assigns exact zeros to
non-playing players at a rate far above playing ones, and `report()` marks it EXCLUDED.
New benchmarks get the same scrutiny automatically.

**The backtest must stay strictly no-look-ahead.** `_*_as_of()` helpers rebuild every
feature from rows before the target gameweek. They deliberately skip `players.status`
and the `players` per-90 columns — those are end-of-season snapshots. That makes the
backtest slightly pessimistic vs the live model, which is the correct direction.
