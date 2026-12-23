---
paths:
  - "fplbrain/mcp_server.py"
  - "fplbrain/entry.py"
  - "fplbrain/scorecard.py"
  - "prompts/AGENT.md"
  - "tests/test_mcp_state.py"
  - "tests/test_player_lookup.py"
  - "tests/test_scorecard.py"
  - "tests/test_entry.py"
---

# MCP server, squad state and scorecard

`mcp_server.py` imports `entry`, `models`, `news`, `optimize` and `scorecard`, never
`sources`. Rules any new tool must follow:

1. **Never return a raw API payload.** bootstrap-static is 1–3 MB and will eat the
   context window. Aggregate first, return a small markdown table via `_md()`.
2. Every tool caps its own row count; `_md()` is honest about truncation.
3. `run_sql` is SELECT/WITH-only with a keyword blocklist and an injected LIMIT.
4. Return provenance where relevant so the agent can state how stale an answer is.
5. **Resolve player names only through `_resolve_player` / `_resolve_players`.** Never
   reintroduce `web_name.str.contains(...).iloc[0]`: two players are named `Palmer` in
   2026-27, so that pattern picks one silently and returns a plausible squad optimised
   around the wrong player. The helper makes exact matches beat substrings (`Raya` vs
   `Rayan`), accepts a bare number as an element id, raises with every candidate listed
   rather than a count, reports *all* bad names in a list instead of the first, rejects
   duplicates, and takes `expect=15` so a dropped name can't hand the solver a short
   squad. Guarded by `tests/test_player_lookup.py`.

**The squad comes from the API, not from typed names.** `sync_squad()` (via
`fplbrain/entry.py`) reads picks, bank, transfers and chips from public endpoints
and saves `squad_state` for the next gameweek; with no names, `plan_transfers` and
`chip_advice` use that row, selling prices included. Two numbers are DERIVED and
labelled so: selling price (half of a rise kept, rounded down) and free transfers
(replayed from history; Wildcard/Free Hit weeks keep saved ones). Hand-typed squads
carried the wrong backup keeper for five weeks and a bank £0.6m too high. A sync
keeps notes already saved for that gameweek — they are what decisions get scored by.

**`scorecard.py` is the one test nothing here could be tuned to.** It scores only
projections *persisted before* each deadline (local `runs`, and CI's Friday exports
from git history) against what happened, next to a naive "points so far" baseline,
with a bootstrap over (team, gameweek) clusters. `spearman_start` — among players
who actually started — isolates the points model from minutes and is the open
question: on GW1-5 2026-27 it is undecided, while the whole measured edge comes from
predicting who plays. Every run records `code_version` and the model constants in
`runs.provenance`, so a score can be attributed to the model that made it. Keep the
deadline filter strict: `tests/test_scorecard.py` plants a perfect run made an hour
after a deadline and fails if it is ever scored.

**Planning starts at `models.next_gameweek()`**: the first gameweek whose deadline
(first kickoff − 90 min) has not passed. "Lowest gameweek with an unfinished
fixture" returned a locked week every weekend. `plan_transfers`' headline is the
solver's gain over rolling — the number the −4 policy in `prompts/AGENT.md` is
judged by — not the sum of raw per-player xP, which counted benched players'
replacements in full (+16.80 printed for a plan worth +7.0).

Projections are cached in-process in `_PROJ`, keyed on `(start_gw, n_gw)`;
`refresh_data()` invalidates it. **`refresh_data()` must ingest *and* project *and*
persist** — ingest alone leaves persisted projections stale while `_PROJ` is fresh, so
the view-backed tools (`run_sql`) and the in-process tools (`top_players`) disagree, and
only the former looks broken. It takes ~23s, which is acceptable interactively. The server imports `FastMCP`/`MCPServer` under both SDK
1.x and 2.0 names — preserve that try/except when touching the import.

## Agent contract

`prompts/AGENT.md` is the operating instruction pasted into Claude Projects alongside
the MCP server: call `status()` first, never state a number that wasn't just retrieved,
separate Data / Model / Judgement, and the chip and transfer thresholds (e.g. recommend
a −4 hit only above +6 xP horizon gain, not +4). If you change tool names, signatures,
or the numbers those policies key on, update that file in the same change.
