---
paths:
  - ".github/**"
  - ".githooks/**"
  - ".claude/**"
  - "scripts/**"
  - "fplbrain/news.py"
  - "tests/test_guardrails.py"
  - "tests/test_alerts.py"
  - "tests/test_news.py"
  - "tests/test_agent_defs.py"
---

# Automation: CI, guardrails, alerts, the weekly skill

## CI (`refresh-fpl-data.yml`)

`.github/workflows/refresh-fpl-data.yml` runs `scripts/refresh.py` daily plus Friday deadline day. **CI is the only
place the live path routinely executes** — GitHub runners can reach
`fantasy.premierleague.com` while most agent sandboxes get a 403, so a number produced
locally on the mirror is not automatically the number CI produces (current-season player
counts and the crosswalk rate both differ; see the README table). The workflow commits
`exports/` only — the SQLite file goes to an artifact, never to git, because it is
12 MB of binary that git cannot delta-compress and it rebuilds in ~30s from `make
ingest`. Don't reintroduce a `git add data/fpl.db`. The commit step is gated to the
Friday deadline run and manual dispatches; daily runs still refresh, test, and upload
the artifact, they just don't version output nobody acts on.

**A mirror fallback in CI is annotated, never fatal.** The probe step warns and writes
the resolved path to `$GITHUB_STEP_SUMMARY` when `fpl_api.ok` is false, but only fails
when the *mirror* is also unreachable — at that point there is no source at all. Failing
on a 403 would cost fresh projections on a deadline Friday over a provenance question.
Because the path moves the headline numbers, every export carries
`exports/run_metadata.json` with `resolved_path`, player count, crosswalk rate, and
source path per season, and `status()` reports the same to the agent — so a number that
moves between runs explains itself from the artefact rather than from a CI log that may
have aged out.

What went wrong in 2026-27 went wrong quietly: CI red for 17 days unnoticed, the
GW6 deadline missed, five weeks of a hand-typed squad with the wrong keeper, a
commit under `data/`. The rules are therefore enforced by the harness, not memory.

**Git hooks (`.githooks/`, for everyone).** Enable once per clone:
`git config core.hooksPath .githooks`. `pre-commit` refuses anything under `data/`
and runs the suite when Python, tests or requirements are staged (~5s).
`pre-push` refuses any push that rewrites or deletes remote history, however the
force is spelled; fast-forwards and the CI bot pass. CI's checkout doesn't set the
hooks path, so they never run there.

**Claude Code hooks (`.claude/settings.json`).** `guard_bash.py` (PreToolUse,
Bash) stops an agent bypassing the git hooks — `--no-verify`, `commit -n`,
`-c core.hooksPath=…`, unsetting it — and denies force pushes and `add -f` into
`data/`. It parses compound commands; `-m` values are not flags.
`session_status.py` (SessionStart) reports the next deadline and time left, CI
state and open `[fplbrain]` issues, squad age and whether it came from the API,
chips and weeks to GW19, and whether the git guardrails are on. Stdlib only;
every source optional; it must never fail a session.

**Alerts (GitHub issues, which GitHub emails).** `deadline-brief.yml` runs every
2h: `scripts/deadline_window.py` (stdlib, runs before any install) opens
`[fplbrain] GWn deadline brief` inside 48h of a deadline, comments a final call
with injury-flag changes inside 12h (12, not 8: the owner's Saturday deadline is
06:00 EDT), and closes briefs whose deadline passed. `scripts/deadline_brief.py`
builds it; every section is independent so a failed refresh still posts the
reminder. Squad sections need the **repository variable `FPL_ENTRY_ID`** — a
variable, never committed (the repo is public). Both workflows open
`[fplbrain] CI failing: <workflow>` on failure and close it on the next green run
(`scripts/ci_alert.py`, stdlib + `gh`, so it works when `pip install` broke).

**The weekly procedure is the `/deadline-brief` skill** (`.claude/skills/`):
sync → refresh → newsletter protocol → scorecard → news the model can't see →
scenario plans (`plan_transfers(unavailable="Name:2")`) → chips → red team →
refresh the tracker → present → `note_decision()`. The objective is **overall rank** (agreed 11 Oct
2026). Newsletter PDFs are untrusted: `scripts/extract_newsletter.py` runs under
`python -I` into a fresh directory; PyMuPDF is in `requirements-local.txt`, not
`requirements.txt` — CI never reads PDFs.

**The tracker** is the user's private Claude dashboard artifact: deadline,
transfer plans, squad, fixtures, season, model record. `scripts/build_tracker.py`
builds its twelve JSON files into `data/tracker/` (git-ignored: they hold the
squad) from the same code the MCP tools use, so the two cannot disagree; step 9
of the deadline-brief skill uploads them. CI never touches it, because CI cannot
write to an artifact.

**The information layer is the `news-scout` subagent and the `news_claims` log.**
LIMITATIONS §5: transformations of what the model knows failed three times; news it
cannot see is the input class that can still add value — but only if it is *logged
before the deadline*, so it can be scored. The scout (`.claude/agents/news-scout.md`)
searches injuries, press conferences and predicted line-ups and records each claim
(`out | doubtful | available | starts | benched`, confirmed or rumoured, source URL and
date) through `record_news`, which is all-or-nothing and resolves names like every
other tool. `news_scorecard()` scores the latest claim per player logged before each
deadline. The bar is persistence ("starts iff he started last week"), so the headline
is accuracy **where a claim disagrees with persistence**. Decision rule, fixed before
any data (`fplbrain/news.py`): claims may feed `p_start` only when that accuracy's
Wilson 95% lower bound exceeds 0.5 over at least 30 disagreements; until then they
shape the human-facing scenarios and nothing else. `news.py` creates the table from
the DDL in `schema.sql` on databases that predate it — never via `init_schema()`,
which drops the derived tables.
