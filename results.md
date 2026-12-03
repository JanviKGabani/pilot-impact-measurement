# Results log

Every number below is written by the code (`python run_all.py`). Do not edit by hand.

<!-- BEGIN summary -->
## Executive summary: measuring the impact of a customer care pilot

**Question.** When Reservations pilots a change (for example, a new agent tool) with some agents or at some centers, how should we measure its true effect on average handle time (AHT), and how sure can we be?

**How it was tested.** *Part 1* simulates a network of 40 contact centers over 52 weeks, with a pilot at 10 centers from week 30 and a built-in **-5%** effect on AHT. Because the true effect is known (**-34.22 sec** at the pilot centers, **-30.63 sec** in the agent-level A/B test), every method can be graded against it. *Part 2* runs each method on a well-known public dataset and checks the result against the published paper.

### Bottom line

1. **Randomize when possible, and add CUPED.** A 200-agent A/B test estimated -33.00 sec (95% CI [-52.27, -13.74]). Adjusting for each agent's own pre-period AHT (CUPED) gave -30.22 sec with a **64.4% narrower** CI (variance reduction 87.3%). Agents per arm needed for 80% power drop from **81 to 12**.
2. **If the pilot centers were chosen rather than randomized, use difference-in-differences and check it.** DiD estimated **-34.58 sec** against a truth of -34.22 (error -0.36 sec). The checks passed: pre-trend p = 0.426, randomization-inference p = 0.0002.
3. **Never use a naive comparison.** Pilot vs. other centers after launch gives **+53.94 sec**: the wrong sign, because the pilot centers were slower to begin with. A before/after comparison (-31.51 sec) landed close only because the other centers happened to change little over the same weeks (+3.07 sec); with no control group, it cannot tell you that.
4. **Synthetic control is for a single pilot center, and only if that center looks like the others.** For C02: -39.52 sec vs. truth -32.25, placebo p = 0.0323. Across all 10 pilot centers, the mean absolute error is 15.71 sec for the 6 centers inside the donors' AHT range and 42.74 sec for the 4 outside it.

### Part 1 scoreboard: estimates vs. the known truth

| method | design | estimate (sec) | 95% CI | truth (sec) | error (sec) |
|---|---|---|---|---|---|
| A/B t-test (Welch) | Randomized, 200 agents | -33.0 | [-52.27, -13.74] | -30.63 | -2.37 |
| CUPED | Randomized + pre-period covariate | -30.22 | [-37.08, -23.36] | -30.63 | 0.41 |
| Diff-in-diff (TWFE, center-clustered SE) | Non-random, 10 of 40 centers | -34.58 | [-43.87, -25.30] | -34.22 | -0.36 |
| Synthetic control | Non-random, 1 center | -39.52 | - | -32.25 | -7.27 |
| Naive: pilot vs other after launch | Non-random, no adjustment | 53.94 | - | -34.22 | 88.16 |
| Naive: pilot before vs after | Non-random, no control group | -31.51 | - | -34.22 | 2.71 |

### Part 2: the same methods on real data, checked against the published results

| study (public data) | method | this project | check vs published |
|---|---|---|---|
| Cookie Cats mobile game (Step 7) | A/B test + bootstrap | 7-day retention -0.82 pp, CI [-1.33, -0.31], p = 0.0016 | 4 of 4 retention rates identical |
| Card & Krueger 1994, NJ minimum wage (Step 8) | Difference-in-differences | +2.75 FTE per store (SE 1.34) | 13 of 15 Table 3 and 2 of 2 Table 4 estimates match to 2 dp |
| California Prop 99, Abadie et al. 2010 (Step 9) | Synthetic control | -19.0 packs per person per year (-23.9%), placebo p = 1/39 | donor weights within 0.004; same placebo p (1/39) |

### Recommendation for a Reservations pilot

- **Can agents be randomized?** Run an A/B test with CUPED on pre-period AHT. Size it with a power analysis first, and check the sample ratio: Cookie Cats shows why, with a 90,189-player split whose sample-ratio check gives p = 0.0086.
- **Pilot at chosen centers, many comparison centers?** Use difference-in-differences with center and week fixed effects and center-clustered SEs. Show the event-study plot, a pre-trend test and placebo launch dates before trusting it.
- **One pilot center?** Use synthetic control, report its pre-period fit and the placebo rank p-value, and do not trust it when the center is outside the range of the comparison centers.
- **Always** fix the metric and analysis before looking at results, and report a confidence interval, not only a p-value.

### Caveats

- Part 1 is simulated. Real contact-center data adds problems the simulation leaves out: shifts in call mix, spillover between pilot and comparison centers, and agents still learning the tool.
- The non-randomized methods rest on assumptions that can be checked but never proven (parallel trends for DiD, a good pre-period fit for synthetic control).
- Cookie Cats: the 1-day retention difference (-0.59 pp, p = 0.0744) is not significant at 5%. The intended split between versions is not documented, so the sample-ratio result is a flag to investigate, not proof of a problem.

*Every number here is read from files written by Steps 1-9; see the step sections below for details.*
<!-- END summary -->

<!-- BEGIN step01 -->
## Step 1 - Simulated data (seed 2026)

**Ground truth built into the simulation** (known only because we simulated it):
- Tool effect on AHT: **-5%** for every treated agent-week.
- Center pilot, true ATT: **-34.22 sec** (-5.0%) per treated center-week; mean counterfactual AHT 684.42 sec.
- Center pilot, true CSAT effect (via shorter calls): 1.36 percentage points.
- A/B test, true average effect: **-30.63 sec** (-5%).

**Table sizes**

| tbl | n_rows |
|---|---|
| centers | 40 |
| agents | 1641 |
| agent_weekly | 81041 |
| center_weekly | 2080 |
| ab_agents | 200 |
| ab_agent_weekly | 1527 |

**Network summary (full year)**

| centers | agents | total_calls | aht_sec | csat_pct |
|---|---|---|---|---|
| 40 | 1641 | 11592241 | 613.6 | 79.1 |

**Pilot centers were not a random pick** (pre-period, weeks 1-29):

| pilot | centers | avg_center_week_aht_sec | avg_csat_pct |
|---|---|---|---|
| False | 30 | 593.2 | 80.0 |
| True | 10 | 681.7 | 75.5 |

**Raw 2x2 (center-week mean AHT, seconds)**

| pilot | pre_aht_sec | post_aht_sec | change_sec |
|---|---|---|---|
| False | 593.2 | 596.3 | 3.1 |
| True | 681.7 | 650.2 | -31.5 |

**A/B randomization balance**

| group | agents | avg_tenure_months | avg_pre_aht_sec |
|---|---|---|---|
| control | 100 | 33.2 | 616.2 |
| treatment | 100 | 35.3 | 613.0 |

Chart: `outputs/figures/01_weekly_aht_trend.png`
<!-- END step01 -->

<!-- BEGIN step02 -->
## Step 2 - A/B test (agent-level randomization)

Design: 100 treatment vs 100 control agents, randomized; outcome = each agent's call-weighted AHT, weeks 22-25.

**Balance (pre-period, before the tool):** AHT 613.0s vs 616.2s (p = 0.762); tenure 35.3 vs 33.2 months (p = 0.635).

**Result (Welch t-test):**
- Treatment mean 580.8s, control mean 613.8s
- Effect **-33.00s (-5.38%)**, 95% CI **[-52.27, -13.74]s** ([-8.52%, -2.24%]), SE 9.77s
- t = -3.378, p = **0.0009**; permutation-test p = 0.0007 (10,000 shuffles)
- True effect -30.63s; inside the CI: **True**

**Power (5% reduction = 30.7s, observed SD 69.1s, Cohen's d 0.444):**
- Power of this design (100/arm): **87.8%**
- Agents per arm needed for 80% power: **81**
- Minimum detectable effect at 80% power with current n: 27.5s (4.5%)

| method | estimate_sec | se_sec | ci95_low | ci95_high | ci95_width | p_value | true_effect_sec | truth_in_ci |
|---|---|---|---|---|---|---|---|---|
| A/B t-test (Welch) | -33.0 | 9.77 | -52.27 | -13.74 | 38.54 | 0.0008804658561062174 | -30.63 | True |

Chart: `outputs/figures/02_ab_test.png`
<!-- END step02 -->

<!-- BEGIN step03 -->
## Step 3 - CUPED (covariate = each agent's pre-period AHT, weeks 18-21)

- Correlation of pre- and test-period AHT: rho = **0.913** (rho^2 = 83.4%); within-group rho = 0.934 (rho^2 = 87.3%); theta = 0.8802; agents missing pre-period data: 0
- Within-group SD: 69.1s -> 24.6s, **variance reduction 87.3%**
- CUPED effect **-30.22s**, 95% CI **[-37.08, -23.36]s**, SE 3.48s, p = 1.42e-15
- vs. t-test -33.00s, CI [-52.27, -13.74]s: CI width 38.54s -> 13.72s (**64.4% narrower**)
- OLS cross-check (Y ~ treat + centered pre-AHT, HC1 SE): -30.23s, SE 3.49s, CI [-37.07, -23.39]
- Power for a 5% effect at 100/arm: 87.8% -> **>99.9%**; agents per arm for 80% power: 81 -> **12**; MDE 27.5s -> 9.8s
- True effect -30.63s

| method | estimate_sec | se_sec | ci95_low | ci95_high | ci95_width | p_value | true_effect_sec | truth_in_ci |
|---|---|---|---|---|---|---|---|---|
| A/B t-test (Step 2) | -33.0 | 9.77 | -52.27 | -13.74 | 38.54 | 0.0008804658561062174 | -30.63 | True |
| CUPED | -30.22 | 3.48 | -37.08 | -23.36 | 13.72 | 1.4184635799904857e-15 | -30.63 | True |

Chart: `outputs/figures/03_cuped.png`
<!-- END step03 -->

<!-- BEGIN step04 -->
## Step 4 - Difference-in-differences (10 pilot vs 30 other centers, launch week 30)

**2x2 table (mean center-week AHT, s):**

| pilot_before | pilot_after | other_before | other_after | did_sec |
|---|---|---|---|---|
| 681.71 | 650.2 | 593.18 | 596.26 | -34.58 |

- Naive post-launch gap (pilot - other): 53.94s; naive before/after at pilot centers: -31.51s (both biased)
- **DiD (center + week FE, center-clustered SE): -34.58s**, SE 4.74s, 95% CI **[-43.87, -25.30]s**, p = 2.92e-13
- Log-AHT model: **-5.08%** (95% CI [-6.43%, -3.71%])
- Randomization inference (5,000 random sets of 10 centers): permutation **p = 0.0002**
- True effect -34.22s (-5.0%); inside CI: **True**

**Parallel-trends checks:**
- Event study: pre-launch coefficients range -16.80 to 8.13s; 0 of 28 individually significant at 5%
- Differential pre-trend slope: 0.197s/week (SE 0.248), **p = 0.426**
- Permutation test of the pre-launch gap path (5,000 random 10-center groups): **p = 0.730**
- Not used: clustered joint Wald test of all 28 pre-launch coefficients (chi2 = 321.58, p = 1.24e-51); it wrongly rejected for **40 of 40** random fake pilot groups, so it is unreliable with 40 clusters
- Placebo tests (pre-launch data only):

| fake_start_week | estimate | se | ci_low | ci_high | p_value |
|---|---|---|---|---|---|
| 15 | 3.728 | 3.804 | -3.728 | 11.184 | 0.327 |
| 20 | 2.002 | 3.691 | -5.233 | 9.236 | 0.588 |
| 25 | -0.309 | 3.217 | -6.615 | 5.997 | 0.923 |

| method | estimate_sec | se_sec | ci95_low | ci95_high | ci95_width | p_value | true_effect_sec | truth_in_ci |
|---|---|---|---|---|---|---|---|---|
| Diff-in-diff (TWFE, center-clustered SE) | -34.58 | 4.74 | -43.87 | -25.3 | 18.58 | 2.917954400631139e-13 | -34.22 | True |

Chart: `outputs/figures/04_did.png`
<!-- END step04 -->

<!-- BEGIN step05 -->
## Step 5 - Synthetic control (one pilot center)

- Donor pool: 30 non-pilot centers (pre-launch mean AHT 521.8-697.9s). Pilot centers outside that range cannot be matched: C09, C11, C12, C35.
- Main case, chosen by a fixed rule (first pilot center by ID inside the donor range): **C02**
- Donor weights > 1%: C20 0.241, C21 0.219, C28 0.165, C03 0.132, C07 0.127, C13 0.072, C01 0.037
- Pre-launch fit RMSPE: 11.73s
- **Effect: -39.52s (-6.06%)**; true effect at C02: **-32.25s**
- Placebo test (post/pre RMSPE ratio): rank 1 of 31, **p = 0.0323** (minimum possible 0.0323)
- Post-gap size test (|mean post-launch gap| vs the 28 placebos with pre-RMSPE <= 5x C02's): p = 0.2069

**All 10 pilot centers** (mean absolute error vs truth: 15.71s inside donor range, 42.74s outside):

| center | pre_mean_aht | inside_donor_range | pre_rmspe | sc_effect_sec | true_effect_sec | error_sec |
|---|---|---|---|---|---|---|
| C02 | 644.9 | True | 11.73 | -39.52 | -32.25 | -7.27 |
| C04 | 567.1 | True | 28.78 | -59.6 | -28.24 | -31.36 |
| C06 | 688.1 | True | 20.6 | -18.02 | -35.1 | 17.08 |
| C09 | 703.3 | False | 23.5 | -40.13 | -34.65 | -5.48 |
| C11 | 745.0 | False | 56.45 | -4.38 | -36.67 | 32.29 |
| C12 | 772.4 | False | 78.54 | 46.14 | -39.33 | 85.47 |
| C16 | 653.5 | True | 15.27 | -45.42 | -32.29 | -13.13 |
| C35 | 749.3 | False | 59.58 | 10.28 | -37.44 | 47.72 |
| C37 | 666.7 | True | 16.47 | -28.63 | -33.38 | 4.75 |
| C38 | 627.0 | True | 13.6 | -12.17 | -32.84 | 20.67 |

| method | estimate_sec | se_sec | ci95_low | ci95_high | ci95_width | p_value | true_effect_sec | truth_in_ci |
|---|---|---|---|---|---|---|---|---|
| Synthetic control (C02 only) | -39.52 | None | None | None | None | 0.0323 | -32.25 | None |

Chart: `outputs/figures/05_synthetic_control.png`
<!-- END step05 -->

<!-- BEGIN step06 -->
## Step 6 - All methods vs. the true effect

Each method is graded against the true effect for the units it measures (A/B and CUPED: the 200 randomized agents; DiD and naive: the 10 pilot centers; synthetic control: center C02). Synthetic control has no CI; its p-value is the placebo rank test. Naive rows are what you'd conclude without a causal method.

| method | design | effect_for | estimate_sec | ci95_low | ci95_high | ci95_width | p_value | true_effect_sec | error_sec | error_pct_of_truth | truth_in_ci |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A/B t-test (Welch) | Randomized, 200 agents | Agents | -33.0 | -52.27 | -13.74 | 38.54 | 8.80e-04 | -30.63 | -2.37 | -7.7 | True |
| CUPED | Randomized + pre-period covariate | Agents | -30.22 | -37.08 | -23.36 | 13.72 | 1.42e-15 | -30.63 | 0.41 | 1.3 | True |
| Diff-in-diff (TWFE, center-clustered SE) | Non-random, 10 of 40 centers | Pilot centers | -34.58 | -43.87 | -25.3 | 18.58 | 2.92e-13 | -34.22 | -0.36 | -1.1 | True |
| Synthetic control | Non-random, 1 center | One center | -39.52 |  |  |  | 0.0323 | -32.25 | -7.27 | -22.5 |  |
| Naive: pilot vs other after launch | Non-random, no adjustment | Pilot centers | 53.94 |  |  |  |  | -34.22 | 88.16 | 257.6 |  |
| Naive: pilot before vs after | Non-random, no control group | Pilot centers | -31.51 |  |  |  |  | -34.22 | 2.71 | 7.9 |  |

Why is the naive before/after close here? It ignores what happened to everyone else over the same weeks. The other centers changed by only +3.07s, so the omission was small this time; DiD subtracts it explicitly. With a stronger season or a network-wide event it would be badly off, and it gives no way to tell.

**Which method when**

| Situation | Use | Why |
|---|---|---|
| You can randomize who gets the change (agents, customers, calls) | **A/B test** | Randomization makes the groups comparable, so a simple difference is causal |
| Randomized, and you have the same metric from before the test | **A/B test + CUPED** | Same unbiased answer with a much narrower CI, or the same CI with far fewer units |
| Not randomized; several units treated, many untreated; data before and after | **Difference-in-differences** | Removes fixed differences between groups and shared shocks; check parallel trends |
| Not randomized; one or a few units treated (one center, one region) | **Synthetic control** | Builds a weighted clone from untreated units; needs a donor pool that brackets the treated unit |
| Not randomized and no comparison group | Be very careful | A before/after change mixes the effect with seasonality and everything else that changed |


Chart: `outputs/figures/06_method_comparison.png`
<!-- END step06 -->

<!-- BEGIN step07 -->
## Step 7 - A/B test on real data: Cookie Cats

Data: 90,189 players randomized to gate_30 (control) or gate_40. Source: DataCamp project "Mobile Games A/B Testing with Cookie Cats" (file verified by SHA-256; see README).

- Sample ratio check: 44,700 vs 45,489 (49.56% / 50.44%), chi-square **p = 0.0086**. If a 50/50 split was intended, this is a sample ratio mismatch: assignment or logging may have dropped some players unevenly, which can bias the comparison. The intended split is not documented, so this is a caveat to investigate, not proof of a problem.
- **1-day retention:** 44.82% vs 44.23%, difference **-0.59 pp**, z-test CI [-1.24, 0.06], p = **0.0744**; bootstrap CI [-1.23, 0.06]; P(gate_30 better) = 0.9612
- **7-day retention:** 19.02% vs 18.20%, difference **-0.82 pp**, z-test CI [-1.33, -0.31], p = **0.0016**; bootstrap CI [-1.33, -0.31]; P(gate_30 better) = 0.9994

| metric | gate_30 | gate_40 | diff_pp | z_ci95 | z_p_value | bootstrap_ci95 | P_gate30_better |
|---|---|---|---|---|---|---|---|
| retention_1 | 44.82 | 44.23 | -0.59 | [-1.24, 0.06] | 0.0744 | [-1.23, 0.06] | 0.9612 |
| retention_7 | 19.02 | 18.2 | -0.82 | [-1.33, -0.31] | 0.0016 | [-1.33, -0.31] | 0.9994 |

**Compared with the published analysis** (published conclusion: "Do not move the gate from level 30 to level 40"). Retention rates match exactly. The published bootstrap probabilities come from one unseeded run of 500 resamples, so they carry Monte Carlo error of about 0.008 (day 1); re-running the same method with a fixed seed gives 0.964 vs published 0.946.

| quantity | published | this_project |
|---|---|---|
| 1-day retention gate_30 | 0.4482 | 0.4482 |
| 1-day retention gate_40 | 0.4423 | 0.4423 |
| P(gate_30 better), 500 whole-data resamples | 0.946 | 0.964 |
| P(gate_30 better), 10,000 within-group resamples | - | 0.9612 |
| 7-day retention gate_30 | 0.1902 | 0.1902 |
| 7-day retention gate_40 | 0.1820 | 0.1820 |
| P(gate_30 better), 500 whole-data resamples | 1.000 | 1.000 |
| P(gate_30 better), 10,000 within-group resamples | - | 0.9994 |

Chart: `outputs/figures/07_cookie_cats_bootstrap.png`
<!-- END step07 -->

<!-- BEGIN step08 -->
## Step 8 - Difference-in-differences on real data: Card & Krueger (1994)

Data: 410 fast-food stores (331 NJ, 79 PA), official file from David Card's website (verified by SHA-256). FTE = full-time + managers + 0.5 x part-time.

- **DiD (Table 3, row 3): +2.75 FTE per store** (SE 1.31), i.e. 13.5% of NJ's initial employment. Positive: NJ employment rose relative to PA, the opposite of the predicted job loss.
- Panel regression (store + wave FE, store-clustered SE, 384 balanced stores): 2.75 FTE, 95% CI [0.13, 5.37], p = 0.0397
- Table 4 regression, NJ dummy (357 stores): 2.33 (SE 1.19); with chain + ownership controls 2.30 (SE 1.20)
- **Matching the published Table 3 to 2 decimals: estimates 13 of 15, standard errors 11 of 15.** Not matching: row 2 NJ-PA: published -0.14 (1.07), ours -0.14 (1.08); row 3 PA: published -2.16 (1.25), ours -2.17 (1.22); row 3 NJ: published 0.59 (0.54), ours 0.59 (0.47); row 3 NJ-PA: published 2.76 (1.36), ours 2.75 (1.31).
- About row 3: the paper does not say how its row 3 standard errors were computed. Ours account for the same stores appearing in both waves (Var = V1/n1 + V2/n2 - 2 Cov n12/(n1 n2)). Our unrounded PA change is -2.1656 and our unrounded DiD is 2.7536.

**Table 3: this project vs. published** (estimate (SE)):

| row | label | column | published | this_project | estimate_match | se_match |
|---|---|---|---|---|---|---|
| 1 | FTE before, all available | PA | 23.33 (1.35) | 23.33 (1.35) | True | True |
| 1 | FTE before, all available | NJ | 20.44 (0.51) | 20.44 (0.51) | True | True |
| 1 | FTE before, all available | NJ-PA | -2.89 (1.44) | -2.89 (1.44) | True | True |
| 2 | FTE after, all available | PA | 21.17 (0.94) | 21.17 (0.94) | True | True |
| 2 | FTE after, all available | NJ | 21.03 (0.52) | 21.03 (0.52) | True | True |
| 2 | FTE after, all available | NJ-PA | -0.14 (1.07) | -0.14 (1.08) | True | False |
| 3 | Change in mean FTE (row 2 - row 1) | PA | -2.16 (1.25) | -2.17 (1.22) | False | False |
| 3 | Change in mean FTE (row 2 - row 1) | NJ | 0.59 (0.54) | 0.59 (0.47) | True | False |
| 3 | Change in mean FTE (row 2 - row 1) | NJ-PA | 2.76 (1.36) | 2.75 (1.31) | False | False |
| 4 | Change in mean FTE, balanced sample | PA | -2.28 (1.25) | -2.28 (1.25) | True | True |
| 4 | Change in mean FTE, balanced sample | NJ | 0.47 (0.48) | 0.47 (0.48) | True | True |
| 4 | Change in mean FTE, balanced sample | NJ-PA | 2.75 (1.34) | 2.75 (1.34) | True | True |
| 5 | Change, temporarily closed set to 0 | PA | -2.28 (1.25) | -2.28 (1.25) | True | True |
| 5 | Change, temporarily closed set to 0 | NJ | 0.23 (0.49) | 0.23 (0.49) | True | True |
| 5 | Change, temporarily closed set to 0 | NJ-PA | 2.51 (1.35) | 2.51 (1.35) | True | True |

**Table 4: this project vs. published:**

| model | published | this_project | estimate_match | se_match |
|---|---|---|---|---|
| (i) no controls | 2.33 (1.19) | 2.33 (1.19) | True | True |
| (ii) chain + ownership | 2.30 (1.20) | 2.30 (1.20) | True | True |

Chart: `outputs/figures/08_card_krueger_did.png`
<!-- END step08 -->

<!-- BEGIN step09 -->
## Step 9 - Synthetic control on real data: California Proposition 99

Data: 39 states x 31 years (1970-2000), cigarette packs sold per person; California plus 38 donor states without a large tobacco program (verified by SHA-256). Method as in Abadie, Diamond & Hainmueller (2010): 7 predictors, state weights W nested inside predictor importances V chosen to fit 1970-1988 sales.

- **Effect: -19.0 packs per person per year on average over 1989-2000 (-23.9%), -25.7 packs in 2000** (published: almost -20, about -25%, about -26)
- Pre-1989 fit: MSPE 3.08 (published: about 3)
- **Placebo test: California's post/pre MSPE ratio is 129.0, rank 1 of 39, p = 0.026** (published: about 130, 1/39 = 0.026)
- Robustness (weights fit on the 1970-1988 sales path only): average gap -19.5, gap in 2000 -26.6; weights Utah 0.394, Montana 0.232, Nevada 0.205, Connecticut 0.109, New Hampshire 0.045, Colorado 0.015

**State weights: this project vs. published (Table 2):**

| state | published | this_project |
|---|---|---|
| Utah | 0.334 | 0.335 |
| Nevada | 0.234 | 0.236 |
| Montana | 0.199 | 0.202 |
| Colorado | 0.164 | 0.16 |
| Connecticut | 0.069 | 0.068 |

**Predictor balance: this project vs. published (Table 1):**

| predictor | CA_published | CA_ours | synthetic_published | synthetic_ours | avg38_published | avg38_ours |
|---|---|---|---|---|---|---|
| ln_income | 10.08 | 10.08 | 9.86 | 9.86 | 9.86 | 9.83 |
| pct_age_15_24 | 17.4 | 17.35 | 17.4 | 17.35 | 17.29 | 17.25 |
| retail_price | 89.42 | 89.42 | 89.41 | 89.42 | 87.27 | 87.27 |
| beer | 24.28 | 24.28 | 24.2 | 24.22 | 23.75 | 23.66 |
| cigsale_1988 | 90.1 | 90.1 | 91.62 | 91.65 | 114.2 | 113.82 |
| cigsale_1980 | 120.2 | 120.2 | 120.43 | 120.47 | 136.58 | 138.09 |
| cigsale_1975 | 127.1 | 127.1 | 126.99 | 127.1 | 132.81 | 136.93 |

**Effect and inference: this project vs. published:**

| quantity | published | this_project |
|---|---|---|
| Gap in 2000 (packs per person) | about -26 packs | -25.7 |
| Average gap 1989-2000 | almost -20 packs | -19.0 |
| Average gap as % of synthetic | approximately -25% | -23.9% |
| California pre-1989 MSPE | about 3 | 3.08 |
| Median donor pre-1989 MSPE | about 6 | 6.80 |
| Worst pre-1989 fit | New Hampshire, MSPE 3437 | New Hampshire, MSPE 3437 |
| California post/pre MSPE ratio | about 130 | 129.0 |
| Placebo p-value (ratio rank / 39) | 1/39 = 0.026 | 1/39 = 0.026 |
| Placebos kept at 20x MSPE cutoff | 34 | 34 |
| Placebos kept at 5x cutoff | 29 | 28 |
| Placebos kept at 2x cutoff | 19 | 17 |
| 2x cutoff: California's rank (most negative avg gap) | 5% (California's gap is the most negative of 20) | 1 of 18 (p = 0.056) |

Charts: `outputs/figures/09_prop99_synth.png`, `outputs/figures/09_prop99_placebos.png`
<!-- END step09 -->
