# CLAUDE.md

An autonomous Fantasy Premier League analyst: data pipeline → SQLite → expected-points
model → MILP squad optimiser → MCP server exposing tools to Claude. Python 3.10+
(CI pins 3.12). No packaging config: run everything as `python -m fplbrain.<module>`
from the repo root. The objective is **overall rank** (agreed 11 Oct 2026).

## Commands

```bash
make install     # pip install -r requirements.txt
make ingest      # ETL 3 seasons -> data/fpl.db (~30s). Required before anything else.
make refresh     # ingest + fit models + persist projections; exits non-zero on validation failure
make squad       # print an optimal 15
make serve       # run the MCP server on stdio
make test        # pytest tests/ -q
make backtest    # walk-forward eval of 2025-26
make clean       # rm -rf data/cache data/fpl.db
```

Single test: `python -m pytest tests/test_constraints.py::test_budget -q`

`tests/test_constraints.py` connects to a literal `data/fpl.db` and refits the full
model, so run `make ingest` first or every test in it errors. Every other test file is
self-contained and runs anywhere.

The underlying CLIs take more flags than the Makefile uses:

```bash
python -m fplbrain.ingest   --db data/fpl.db --current 2026-27 --history 2024-25 2025-26 [--no-strict]
python scripts/refresh.py   --db data/fpl.db --season 2026-27 --horizon 6 --start-gw 0   # 0 = next GW whose deadline has not passed
python -m fplbrain.backtest --db data/fpl.db --season 2025-26 --history 2024-25 --start-gw 8 --end-gw 38 --out report.json
python -m fplbrain.sources  # connectivity probe: run this first in any new environment
python -m fplbrain.entry --id <FPL team id> [--save]   # real squad -> squad_state
```

| Variable | Default | Note |
|---|---|---|
| `FPLBRAIN_DB` | `data/fpl.db` | |
| `FPLBRAIN_SEASON` | `2026-27` | Also decides which season may use the live API. If it disagrees with `ingest --current`, everything falls back to the mirror: safe but staler |
| `FPLBRAIN_CACHE` | `./data/cache` | |
| `FPLBRAIN_ALLOW_LIVE` | `1` | `0` skips live-API attempts, which is faster in a sandbox where they will 403 |
| `FPLBRAIN_ENTRY_ID` | none | The manager's FPL team id. Set it in the MCP server's env, never in the repo. Optional: `sync_squad()` reuses the entry the last sync recorded |

To reproduce a CI failure: a worktree of `origin/main`, a fresh Python 3.12 venv
resolving `requirements.txt`, then refresh → tests → export.

## Rules that hold everywhere

- **The repository is public.** The FPL team id, the squad and anything under `data/`
  are never committed. CI versions `exports/` only.
- **Turn the git hooks on once per clone:** `git config core.hooksPath .githooks`. Don't
  bypass them; they exist because CI was red for 17 days unnoticed and `data/` was once
  committed.
- **Join seasons on `code`, never on `element`.** `element` is reassigned every season.
- **A number depends on where it was made.** Most sandboxes get a 403 from
  `fantasy.premierleague.com` and fall back to a mirror; CI reaches the live API. Say
  which source a number came from (`status()`, `exports/run_metadata.json`).
- **Historical seasons come from the mirror only.** The live API has no historical mode
  and silently returns current-season rows.
- **FPL's own projections leak the future.** `players.ep_next` and `player_gw.fpl_xp` are
  benchmarks, never model inputs. The backtest uses no look-ahead.
- **The squad comes from `sync_squad()`, not from typed names.** Resolve player names only
  through `_resolve_player` / `_resolve_players`: two players are called Palmer.
- **Never drop `projections`, `runs`, `squad_state` or `news_claims`.** They are user data
  and the audit trail; ingest rebuilds everything else.
- **Validated model constants** (`MINUTES_PRIOR_K`, `GOAL_RIDGE_LAMBDA`, `XG_WEIGHT`,
  `ATTACK_FIXTURE_ALPHA`) change only by re-running their `analysis/validate_*.py`.
- **Changing an MCP tool's name, signature or numbers?** Update `prompts/AGENT.md` in the
  same change.

## Detailed rules, by area

These files load by themselves when Claude reads a matching file. They hold the reasons,
the past incidents and the tests that guard them. Open the file you are about to change
with Read first: an edit made with `sed` or a script does not load its rules.

| Before changing | Read |
|---|---|
| `sources.py`, `ingest.py`, `schema.sql`, `refresh.py` | `.claude/rules/data-pipeline.md`, `.claude/rules/data-traps.md` |
| `models.py`, `backtest.py`, `analysis/` | `.claude/rules/models.md`, `.claude/rules/data-traps.md` |
| `optimize.py`, `requirements.txt` | `.claude/rules/optimiser.md` |
| `mcp_server.py`, `entry.py`, `scorecard.py`, `prompts/AGENT.md` | `.claude/rules/mcp-server.md` |
| Workflows, hooks, `scripts/`, `news.py`, the skill and the scout | `.claude/rules/automation.md` |

The weekly procedure is the `/deadline-brief` skill.

## How much to check

- **Small change** (text, a script, one function): run the tests for what you changed, once.
  The pre-commit hook runs the suite when Python, tests or requirements are staged, so
  don't run it again by hand.
- **Model, optimiser, schema or season logic:** check as much as you need, including the
  matching validation script or the backtest. These failures look like good numbers.
- Make reversible choices yourself and say which assumption you made. Ask only when a
  choice can't be undone or only the owner can know the answer.
- Do what was asked. List other useful work at the end and leave it alone.
