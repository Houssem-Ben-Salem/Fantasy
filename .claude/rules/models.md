---
paths:
  - "fplbrain/models.py"
  - "fplbrain/backtest.py"
  - "analysis/**"
  - "tests/test_*model*.py"
  - "tests/test_goal_ridge.py"
  - "tests/test_xg_ratings.py"
  - "tests/test_attack_fixture.py"
---

# Modelling conventions (`models.py`)

Four components feed one `exp_points`: goals (Dixon-Coles with time decay,
ξ=0.0018/day), minutes, DefCon, attacking returns. Everything is shrunk toward
positional priors — per-90 rates on small samples are the classic path to a bad
transfer. `PRIOR_STRENGTH = 450.0` minutes for attacking rates; a 12-start beta prior
for DefCon, keyed on the player's **current** position (11 players were reclassified for
2026/27, so old raw numbers mislead).

Scoring constants (`GOAL_POINTS`, `CS_POINTS`, `DEFCON_POINTS`, `DEFCON_THRESHOLD`) live
at the top of `models.py` and are the single source of truth — `backtest.py` imports
`DEFCON_THRESHOLD` from there rather than redefining it.

Minutes is the weakest component and everything downstream inherits its error. Players
with no history get `p_start = 0.35`, which is a guess.

**`minutes_model` has one code path, not a pre-season/in-season branch.** The
current-season window is blended with the previous season as a Beta prior worth
`MINUTES_PRIOR_K = 0.75` matches; with no current-season games it reduces exactly to the
prior. Do not reintroduce a switch on the first current-season row: that made every
`p_start` exactly 0 or 1 after one gameweek and discarded last season (92% of players,
85 misclassified). k is validated out-of-sample in `analysis/validate_minutes_prior.py`;
change it only by re-running that, and `analysis/check_minutes_collapse.py` guards it.

**Dixon-Coles team ratings are shrunk** with `GOAL_RIDGE_LAMBDA = 2.0`, and
`fit_goal_model` rates every current-season team, so a promoted club with no results sits
at league average instead of `expected_goals`' weakest-observed fallback. Without the
penalty a thin club's rating walks to the ±3 bound, and the optimiser then *hunts* it —
four £4.0m Hull defenders once projected above Haaland. The bound disguises divergence
rather than preventing it. Known cost, recorded in the constant's comment: this form
lowers league-wide predicted goals as λ grows, so re-check level bias before raising it.
Validated in `analysis/validate_goal_ridge.py`; guarded by
`analysis/check_team_rating_bounds.py`.

**Team ratings learn from xG as well as goals.** `DixonColes.fit` maximises
`(1 − XG_WEIGHT) × goals log-likelihood + XG_WEIGHT × quasi-Poisson log-likelihood of team xG`
(0.75; team xG summed from `player_gw.expected_goals` by `MATCHES_WITH_XG_SQL`, which
`fit_goal_model` and `backtest._goal_model_as_of` share — keep them on one definition).
Goals alone rated 2026-27 Hull the second-best defence on 4 conceded from 7.40 xG
against. Validated on held-out *goals*, not xG; the per-match gain replicated
(+0.018, +0.020) without either stage clearing 95% alone, and agreement with
Pinnacle's lines rose in both weeks tested (GW5 xG corr 0.780 → 0.894, GW6
0.782 → 0.833). `XG_WEIGHT = 0` reproduces the goals-only fit exactly
(`tests/test_xg_ratings.py`). A match without xG is fitted on its goals. Note for
tests: dataclass defaults are bound when the class is created, so changing
`models.XG_WEIGHT` at runtime does not change `DixonColes()`; pass `xg_weight=`.

**Attacking returns are scaled by the fixture.** `exp_goals` and `exp_assists` are
`xg90 * mins_frac * attack_multiplier(...) ** ATTACK_FIXTURE_ALPHA` (0.75), where the
multiplier is the team's Dixon-Coles expected goals in this fixture over its average
fixture — exactly 1 across a balanced schedule, so it moves goals between fixtures
without creating any (alpha < 1 costs −0.39% through Jensen, measured). Until October
2026 the module docstring claimed this while the code was fixture-blind: every
attacker projected the same against every defence, while the same fit moved the
other side's clean-sheet odds. Validated in `analysis/validate_attack_fixture.py`
(scored on goals and assists given *actual* minutes, so minutes error cannot leak
in); neither stage excludes zero once bootstrapped over fixtures, and the constant's
comment says so. Setting it to 0 reproduces the old model exactly. Bonus is not
scaled — that was not tested. `tests/test_attack_fixture.py` guards it.
