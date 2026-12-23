---
paths:
  - "fplbrain/optimize.py"
  - "requirements.txt"
  - "tests/test_solver.py"
  - "tests/test_constraints.py"
  - "tests/test_chip_xi.py"
  - "tests/test_transfer_pairs.py"
---

# Optimiser conventions (`optimize.py`)

Constants at the top encode the FPL rules (`SQUAD_LIMITS`, `XI_MIN`/`XI_MAX`,
`MAX_PER_CLUB`, `HIT_COST`). Both entry points share `_prep()`, which time-decays the
horizon at `0.86^n` so the solver doesn't over-commit to GW+5 projections.

**Every solve goes through `_solve()`, and every integer read through `_val()`.**
`_solve` tries CBC and falls back to HiGHS (`gapRel=0`) when CBC cannot execute:
PuLP 3.x ships macOS CBC as x86_64 only, which fails with `OSError` errno 86 on
Apple Silicon without Rosetta, and PuLP 4.0 stopped bundling CBC entirely. Don't
trust `pulp.listSolvers(onlyAvailable=True)` — it reports CBC as available because
the file exists. `_val` rounds; never read a variable with `int(var.value())`,
because a solver may return a binary as 0.9999999 within tolerance and `int()`
truncates it, which returned a 14-man squad with status `Optimal` and a −4 plan
reporting zero hits. CBC returns exact integers in practice, so CI never showed it.
`tests/test_solver.py` guards both. The same incident is why `requirements.txt`
caps every major version: CI installs fresh on each run, so `pulp>=2.7` took
PuLP 4.0 three hours after release and every daily run failed for 17 days.

Two deliberate non-obvious defaults: `bench_weight=0.12` (bench counts at 12% of xP —
setting it to 0 produces the fragile 4.0m non-playing bench) and `min_bench_start=0.30`
(every squad member must be a usable substitute). `transfer_plan()` prices each transfer
beyond the free ones at −4 inside the objective and lets the solver decide, so "is this
hit worth it" is answered against the true alternative of rolling.

**Any per-gameweek XI must come from `best_legal_xi()`, never `head(11)` by points.**
The top 11 by points is not generally fieldable — it produced XIs with no goalkeeper,
who was then counted on the bench, corrupting `bench_boost_gain`. `best_legal_xi` is
exact (best of the eight legal formations, top-n within each position). The MILP entry
points already choose formation correctly via `XI_MIN`/`XI_MAX`; they commit to one XI
for the whole horizon, which measured at only +0.48 xP over five weeks on a real squad —
conditional on fixture diversity, so re-check around doubles and blanks.
