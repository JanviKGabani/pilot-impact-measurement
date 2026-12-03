# Measuring Pilot Impact in Customer Care
### A/B testing, CUPED, difference-in-differences and synthetic control

When a contact center pilots a change, such as a new agent tool, a script or a routing rule, someone has to answer: *did it work, by how much, and how sure are we?* This project answers that question four ways and checks each answer twice:

1. **Against a known truth.** A simulated airline reservations network (40 centers, 52 weeks) has a pilot at 10 centers with a built-in −5% effect on average handle time (AHT). Because the true effect is known, every method can be graded on how close it gets.
2. **Against published research.** Each method is re-run on a well-known public dataset, and the result is compared, number by number, with the published paper.

**Live dashboard:** https://janvi-pilot-impact.streamlit.app (it may take about 30 seconds to wake up if nobody has visited recently).

Every number in this README and in [`results.md`](results.md) is written by the code. Nothing is typed in by hand.

> The contact-center data is **simulated**. It is not real company data. The three public datasets are cited [below](#data-sources).

---

## Results at a glance

<!-- BEGIN readme_results -->
**Part 1: simulated network, true effect known** (-5% AHT: -34.22 sec at the pilot centers, -30.63 sec in the agent A/B test)

| method | estimate (sec) | 95% CI | true effect (sec) | error (sec) |
|---|---|---|---|---|
| A/B t-test (Welch) | -33.00 | [-52.27, -13.74] | -30.63 | -2.37 |
| CUPED | -30.22 | [-37.08, -23.36] | -30.63 | +0.41 |
| Diff-in-diff (TWFE, center-clustered SE) | -34.58 | [-43.87, -25.30] | -34.22 | -0.36 |
| Synthetic control | -39.52 | - | -32.25 | -7.27 |
| Naive: pilot vs other after launch | +53.94 | - | -34.22 | +88.16 |
| Naive: pilot before vs after | -31.51 | - | -34.22 | +2.71 |

- **CUPED** made the confidence interval 64.4% narrower and cut the agents needed per arm for 80% power from 81 to 12.
- **The naive post-launch comparison gets the sign wrong**: the pilot centers had higher AHT before the pilot started.

![Method comparison](outputs/figures/06_method_comparison.png)

**Part 2: the same methods on public data**

| Study | Method | This project | vs. published |
|---|---|---|---|
| Cookie Cats mobile game | A/B test + bootstrap | 7-day retention -0.82 pp, 95% CI [-1.33, -0.31], p = 0.0016 | 4 of 4 retention rates identical |
| Card & Krueger (1994), NJ minimum wage | Difference-in-differences | +2.75 FTE per store (SE 1.34) | 13 of 15 Table 3 and 2 of 2 Table 4 estimates match to 2 dp |
| California Prop 99 (Abadie et al. 2010) | Synthetic control | -19.0 packs per person per year (-23.9%), placebo p = 1/39 | donor weights within 0.004; same placebo p |
<!-- END readme_results -->

The one-page executive summary is at the top of [`results.md`](results.md). Each step's full output follows it.

---

## The methods in plain language

| Method | When to use it | The idea | Check before trusting it |
|---|---|---|---|
| **A/B test** (Step 2) | You can randomly assign agents to get the change | Randomization makes the two groups alike apart from the change, so the difference in means is the effect | Power analysis before; sample-ratio check after |
| **CUPED** (Step 3) | A/B test plus pre-period data on the same agents | Subtract the part of each agent's AHT that their own past AHT predicts. Same estimate, much less noise | Correlation between pre- and test-period AHT |
| **Difference-in-differences** (Step 4) | The pilot centers were chosen, not randomized, and there are many comparison centers | (Pilot after − before) − (others after − before): the comparison centers' change stands in for what the pilot centers would have done anyway | Parallel pre-trends (event study), placebo launch dates, randomization inference |
| **Synthetic control** (Step 5) | One pilot unit and no good single comparison | Build a weighted blend of comparison units that tracks the pilot unit before launch; after launch the gap is the effect | Pre-period fit; placebo runs on every comparison unit; the unit must lie inside the comparison units' range |

---

## Project structure

```
pilot-impact-measurement/
├── pilot_impact_colab.ipynb   # the whole project in one notebook (built by tools/build_notebook.py)
├── run_all.py                 # runs every step:  python run_all.py   or   python run_all.py --step 4
├── streamlit_app.py           # optional dashboard (Step 11)
├── results.md                 # every key number, written by the code
├── requirements.txt
├── src/
│   ├── config.py              # paths, random seed (2026), simulation settings
│   ├── simulate.py            # the simulated contact-center network
│   ├── db.py                  # DuckDB helpers (named SQL queries)
│   ├── stats_utils.py         # Welch t-test, power analysis, permutation test
│   ├── public_data.py         # downloads + SHA-256 checks for the public datasets
│   ├── results_log.py         # writes results.md / README sections and key_numbers.json
│   └── step01_data.py … step12_readme.py   # one module per step, each with run()
├── sql/                       # all SQL used by the steps (DuckDB)
├── tools/build_notebook.py    # rebuilds the Colab notebook from the files above
└── outputs/
    ├── figures/               # every chart (PNG)
    └── tables/                # every result table (CSV) + key_numbers.json
```

| Step | What it does |
|---|---|
| 1 | Simulate 40 centers × 52 weeks (agents, calls, AHT, CSAT), save CSVs, load into DuckDB |
| 2 | Agent-level A/B test: Welch t-test, 95% CI, permutation test, power and sample size |
| 3 | CUPED with each agent's pre-period AHT |
| 4 | Difference-in-differences: center + week fixed effects, center-clustered SEs, event study, pre-trend tests, placebo dates |
| 5 | Synthetic control for one pilot center, with placebo inference |
| 6 | All methods vs. the true effect (plus two naive comparisons) |
| 7 | Cookie Cats mobile game A/B test, bootstrap CI, vs. published |
| 8 | Card & Krueger (1994) minimum wage DiD, vs. published Tables 3 and 4 |
| 9 | California Proposition 99 synthetic control (Abadie et al. 2010), vs. published |
| 10 | One-page executive summary at the top of `results.md` |
| 11 | Streamlit dashboard (optional; started with `streamlit run streamlit_app.py`, not by run_all) |
| 12 | Fills in this README's results tables |

---

## How to run it

**Google Colab (no setup).** Open [`pilot_impact_colab.ipynb`](pilot_impact_colab.ipynb) in Colab and run the cells top to bottom. The first cell mounts Google Drive so the outputs are saved. Each step has a "What you should see" note to check against.

**Locally (Python 3.10+):**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_all.py              # all steps, under a minute once the datasets are downloaded
python run_all.py --step 8     # one step
streamlit run streamlit_app.py # optional dashboard, after run_all
```

The three public datasets download automatically on first use and are checked against SHA-256 hashes. A file that doesn't match is rejected. If a download fails, the error message says where to get the file by hand and where to save it.

**Reproducibility:** fixed random seed (2026); the dataset hashes are recorded in `src/public_data.py`; rerunning gives the same `results.md`. The notebook is generated from the repository files (`python tools/build_notebook.py`), so the two cannot drift apart.

---

## Data sources

| Dataset | Used in | Source | Notes |
|---|---|---|---|
| Simulated contact-center network | Steps 1–6 | Generated by `src/simulate.py` | 40 centers, 52 weeks, true effect −5% AHT from week 30 at 10 pilot centers |
| Cookie Cats A/B test (90,189 players) | Step 7 | [Kaggle: Mobile Games A/B Testing](https://www.kaggle.com/datasets/yufengsui/mobile-games-ab-testing); downloaded from a [GitHub copy](https://github.com/robguilarr/ab_testing_cookie_cats) of the DataCamp project file | Game by Tactile Entertainment. Published comparison: DataCamp project "Mobile Games A/B Testing with Cookie Cats"; the project page has been retired, so numbers are from [a GitHub copy of the project notebook](https://github.com/veeralakrishna/DataCamp-Project-Solutions-Python/blob/master/Mobile%20Games%20A/B%20Testing%20with%20Cookie%20Cats/notebook.ipynb) |
| NJ–PA fast-food survey (410 stores) | Step 8 | [David Card's data page](https://davidcard.berkeley.edu/data_sets.html) (`njmin.zip`; [readme](https://davidcard.berkeley.edu/readme/njmin-readme.txt)) | Card, D. & Krueger, A. B. (1994). Minimum Wages and Employment: A Case Study of the Fast-Food Industry in New Jersey and Pennsylvania. *American Economic Review* 84(4), 772–793. [NBER w4509](https://www.nber.org/papers/w4509) |
| State cigarette sales 1970–2000 (39 states) | Step 9 | Copy distributed with [SyntheticControlMethods](https://github.com/OscarEngelbrektson/SyntheticControlMethods) (`examples/datasets/smoking_data.csv`) | Abadie, A., Diamond, A. & Hainmueller, J. (2010). Synthetic Control Methods for Comparative Case Studies: Estimating the Effect of California's Tobacco Control Program. *JASA* 105(490), 493–505. Sales data originally from Orzechowski & Walker |

The raw public files aren't stored in this repository (see `.gitignore`); the code downloads them.

---

## Comparison with the published results

<!-- BEGIN readme_published -->
**Cookie Cats** (DataCamp project; `outputs/tables/07_cookie_cats_vs_published.csv`)

| quantity | published | this_project |
|---|---|---|
| 1-day retention gate_30 | 0.4482 | 0.4482 |
| 1-day retention gate_40 | 0.4423 | 0.4423 |
| P(gate_30 better), 500 whole-data resamples | 0.946 | 0.964 |
| P(gate_30 better), 10,000 within-group resamples | - | 0.9612 |
| 7-day retention gate_30 | 0.1902 | 0.1902 |
| 7-day retention gate_40 | 0.1820 | 0.182 |
| P(gate_30 better), 500 whole-data resamples | 1.000 | 1.0 |
| P(gate_30 better), 10,000 within-group resamples | - | 0.9994 |

The published bootstrap probabilities come from one unseeded run of 500 resamples, so they vary from run to run. Re-running that method with a fixed seed gives 0.964 vs. the published 0.946 for day 1. With 500 resamples, the Monte Carlo SE of such a probability is about 0.0083, so the gap is 2.2 Monte Carlo SEs.

**Card & Krueger (1994)**, NJ minus PA, estimate (SE), from Table 3 (`outputs/tables/08_*.csv`)

| row | label | published | this_project |
|---|---|---|---|
| 1 | FTE before, all available | -2.89 (1.44) | -2.89 (1.44) |
| 2 | FTE after, all available | -0.14 (1.07) | -0.14 (1.08) |
| 3 | Change in mean FTE (row 2 - row 1) | 2.76 (1.36) | 2.75 (1.31) |
| 4 | Change in mean FTE, balanced sample | 2.75 (1.34) | 2.75 (1.34) |
| 5 | Change, temporarily closed set to 0 | 2.51 (1.35) | 2.51 (1.35) |

Table 4, change in FTE regressed on a New Jersey dummy:

| model | published | this_project |
|---|---|---|
| (i) no controls | 2.33 (1.19) | 2.33 (1.19) |
| (ii) chain + ownership | 2.30 (1.20) | 2.30 (1.20) |

**Abadie, Diamond & Hainmueller (2010)**, Table 2 state weights (`outputs/tables/09_*.csv`)

| state | published | this_project |
|---|---|---|
| Utah | 0.334 | 0.335 |
| Nevada | 0.234 | 0.236 |
| Montana | 0.199 | 0.202 |
| Colorado | 0.164 | 0.16 |
| Connecticut | 0.069 | 0.068 |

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
<!-- END readme_published -->

---

## Limitations

- **Simulated data is cleaner than real data.** The simulation has no shifts in call mix, no spillover between pilot and comparison centers, and no learning curve as agents get used to the tool. All of these can bias real estimates.
- **The non-randomized methods rest on assumptions** that can be checked but never proven: parallel trends for DiD, and a good pre-period fit inside the comparison units' range for synthetic control. Step 5 shows synthetic control going wrong for pilot centers outside that range.
- **Card & Krueger:** the two-wave design can't test pre-trends at all. Some row 3 standard errors differ from the paper because the paper doesn't say how it computed them.
- **Cookie Cats:** the sample-ratio check flags an uneven split. The intended split isn't documented, so this is a caveat, not proof of a problem.
- **Synthetic control inference** is a placebo rank, not a sampling-based p-value; with 39 states the smallest possible value is 1/39.

## References

- Deng, A., Xu, Y., Kohavi, R. & Walker, T. (2013). Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data (CUPED). *WSDM*.
- Card, D. & Krueger, A. B. (1994). *American Economic Review* 84(4), 772–793.
- Abadie, A., Diamond, A. & Hainmueller, J. (2010). *Journal of the American Statistical Association* 105(490), 493–505.
- Bertrand, M., Duflo, E. & Mullainathan, S. (2004). How Much Should We Trust Differences-in-Differences Estimates? *Quarterly Journal of Economics* 119(1), 249–275.
