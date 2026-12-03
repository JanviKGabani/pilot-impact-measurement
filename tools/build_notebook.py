"""
Build the Colab notebook from the real project files, so the notebook and the repo never drift.

    python tools/build_notebook.py   ->  pilot_impact_colab.ipynb
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip()}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip()}


def writefile(rel_path, intro):
    body = (ROOT / rel_path).read_text()
    return [md(intro), code(f"%%writefile {rel_path}\n{body}")]


cells = [
    md("""
# Measuring Pilot Impact in Customer Care
**A/B testing, CUPED, difference-in-differences and synthetic control**

Business question: *a new agent tool was piloted in some Reservations contact centers. Did it reduce average handle time (AHT), and by how much?*

How this notebook works: each `%%writefile` cell saves one file of the project (Python modules in `src/`, SQL in `sql/`). The "Run" cells then run the project. Run the cells **top to bottom**.

Contents: Part 1 (simulated, true effect known): Steps 1-6. Part 2 (public data, compared with published results): Steps 7-9. Part 3: executive summary (Step 10), optional dashboard (Step 11), README (Step 12).
"""),
    md("""
## Setup
This mounts Google Drive so the project survives Colab restarts, installs DuckDB, and creates the folders.
"""),
    code("""
from google.colab import drive
drive.mount('/content/drive')

!pip install -q duckdb
!mkdir -p /content/drive/MyDrive/pilot-impact-measurement/src /content/drive/MyDrive/pilot-impact-measurement/sql
%cd /content/drive/MyDrive/pilot-impact-measurement
"""),
    md("# Shared project code\nThese files are used by every step. Run these cells once per session."),
    *writefile("src/config.py", "### `src/config.py`: all settings in one place\nIncludes the random seed and the **true effect** (−5% AHT) built into the simulation."),
    md("### `src/__init__.py`: makes `src` a Python package"),
    code("%%writefile src/__init__.py\n# package marker"),
    *writefile("src/db.py", "### `src/db.py`: DuckDB helpers"),
    *writefile("src/results_log.py", "### `src/results_log.py`: writes the numbers into `results.md` automatically"),
    *writefile("src/stats_utils.py", "### `src/stats_utils.py`: reusable statistics\nWelch t-test with a confidence interval, power and sample size, and a permutation test."),
    *writefile("run_all.py", "### `run_all.py`: the single entry point\n`python run_all.py` runs every step built so far; `--step N` runs one step."),

    md("# Step 1: Simulate the contact-center pilot (true effect known)"),
    *writefile("src/simulate.py", "### `src/simulate.py`: the data simulator\nThis builds 40 centers × 52 weeks of agent-level data, with the pilot at 10 non-randomly chosen centers from week 30. It also builds a separate randomized agent-level test, 100 vs 100 agents. The true effect is saved to `ground_truth.json` and kept out of the analysis tables."),
    *writefile("sql/01_load.sql", "### `sql/01_load.sql`: load the CSVs into DuckDB\nThis also builds the `center_weekly` view, with AHT weighted by call count, which is how contact centers report it."),
    *writefile("sql/02_checks.sql", "### `sql/02_checks.sql`: SQL sanity checks\nEach query is labelled `-- name: ...` so Python can run them one at a time."),
    *writefile("src/step01_data.py", "### `src/step01_data.py`: the Step 1 pipeline\nSimulate, load into DuckDB, run the checks, draw the chart, and log the numbers."),
    md("## Run Step 1"),
    code("!python run_all.py --step 1"),
    md("""
**What you should see (seed 2026):** 40 centers, 1,641 agents, 81,041 agent-week rows, network AHT 613.6 sec.
Before launch, pilot centers averaged 681.7 sec vs 593.2 sec at the other centers, so they were not a random pick.
The true effects are −34.22 sec for the center pilot and −30.63 sec for the A/B test (both −5%).
"""),
    code("""
from IPython.display import Image, display
import json
display(Image('outputs/figures/01_weekly_aht_trend.png', width=800))
print(json.dumps(json.load(open('data/sim/ground_truth.json')), indent=2))
"""),
    md("### Explore the data with SQL\nChange the query and rerun it."),
    code("""
import duckdb
con = duckdb.connect('data/contact_center.duckdb', read_only=True)
df = con.sql(\"\"\"
    SELECT center_id, region, pilot, week, calls,
           ROUND(aht_sec, 1) AS aht_sec, ROUND(csat, 3) AS csat
    FROM center_weekly
    WHERE center_id = 'C02'
    ORDER BY week
    LIMIT 10
\"\"\").df()
con.close()
df
"""),

    md("""
# Step 2: A/B test (agent-level randomization)
200 agents were randomly split: 100 got the new tool and 100 did not. We compare their average handle time in the test period (weeks 22–25).
Because a coin flip decided who got the tool, the two groups are alike in every way except the tool. So the difference in AHT is the tool's effect.
"""),
    *writefile("sql/03_ab_test.sql", "### `sql/03_ab_test.sql`: one row per agent\nThis gives each agent's AHT before the test and during it. We analyze at the agent level because that's the unit we randomized."),
    *writefile("src/step02_ab_test.py", "### `src/step02_ab_test.py`: the A/B analysis\nBalance check, then a Welch t-test with a 95% CI and p-value, a permutation test as a cross-check, a power and sample-size calculation, and a comparison with the true effect."),
    md("## Run Step 2"),
    code("!python run_all.py --step 2"),
    md("""
**What you should see:** effect −33.00 sec (−5.38%), 95% CI [−52.27, −13.74] sec, p = 0.0009. The true effect is −30.63 sec, and it lies inside the CI.
Power to detect a 5% drop with 100 agents per arm: 87.8%. For 80% power you'd need 81 agents per arm.
"""),
    code("display(Image('outputs/figures/02_ab_test.png', width=900))"),

    md("""
# Step 3: CUPED (variance reduction)
This is the same A/B test, but each agent's own AHT from *before* the test is used to remove noise.
Slow agents were slow before the test too, so subtracting what their past predicts leaves a much cleaner comparison.
"""),
    *writefile("src/step03_cuped.py", "### `src/step03_cuped.py`: CUPED\n`Y_cuped = Y − θ·(X − mean X)`, where X is pre-period AHT and θ = cov(Y, X) / var(X). It then reruns the t-test on Y_cuped, compares the variance and CI width with Step 2, and cross-checks with a regression."),
    md("## Run Step 3"),
    code("!python run_all.py --step 3"),
    md("""
**What you should see:** within-group correlation of before vs during AHT is 0.934, and variance drops **87.3%**.
CUPED effect **−30.22 sec**, 95% CI **[−37.08, −23.36]**, which is **64.4% narrower** than Step 2. The true effect (−30.63 sec) is inside it.
For 80% power you'd need **12** agents per arm instead of 81.
"""),
    code("display(Image('outputs/figures/03_cuped.png', width=900))"),

    md("""
# Step 4: Difference-in-differences
The tool went live at 10 pilot centers in week 30, and those centers were **not** picked at random: they were slower to begin with.
So comparing pilot centers with the others after launch is unfair. Diff-in-diff compares **changes** instead: how much the pilot centers improved, minus how much the other centers changed over the same weeks.
"""),
    *writefile("sql/04_did.sql", "### `sql/04_did.sql`: the center-week panel and the classic 2×2 table"),
    *writefile("src/step04_did.py", "### `src/step04_did.py`: the DiD analysis\nA regression with center and week fixed effects and center-clustered SEs, plus an event study and parallel-trends checks (pre-trend slope, permutation test, placebo launch dates). It also runs randomization inference on the estimate itself."),
    md("## Run Step 4"),
    code("!python run_all.py --step 4"),
    md("""
**What you should see:** DiD **−34.58 sec** (−5.08%), 95% CI [−43.87, −25.30], against a true −34.22 sec, which is inside the CI. Randomization-inference p = 0.0002.
The naive post-launch comparison says pilot centers are **53.94 sec slower**, which is completely wrong, because they started slower.
Parallel trends: pre-trend slope p = 0.426, permutation test p = 0.730, and placebo launch dates give +3.7, +2.0 and −0.3 sec (all near 0).
"""),
    code("display(Image('outputs/figures/04_did.png', width=950))"),

    md("""
# Step 5: Synthetic control (one pilot center)
Diff-in-diff needs many treated units. When you want the effect at **one** site, synthetic control builds a "clone" of that site: a weighted mix of non-pilot centers that tracks its handle time week by week **before** launch.
After launch, the clone shows what would have happened without the tool, and the gap is the effect. To judge whether the gap is real, we pretend each of the 30 non-pilot centers got the tool (placebo tests) and see whether the real gap stands out.
"""),
    *writefile("src/step05_synth.py", "### `src/step05_synth.py`: synthetic control\nWeights are ≥ 0 and sum to 1, fitted on weeks 1–29. It runs 30 placebo centers for inference, and repeats the method for all 10 pilot centers to show where it works and where it can't."),
    md("## Run Step 5"),
    code("!python run_all.py --step 5"),
    md("""
**What you should see:** C02 effect **−39.52 sec** (−6.06%) vs a true **−32.25 sec**. The placebo ratio test gives rank 1 of 31, **p = 0.0323**, the smallest p possible with 31 units.
Four pilot centers (C09, C11, C12, C35) were slower than every non-pilot center before launch, so no synthetic clone can match them. Their average error is 42.74 sec, vs 15.71 sec for the six centers that can be matched.
"""),
    code("display(Image('outputs/figures/05_synthetic_control.png', width=950))"),

    md("""
# Step 6: All methods vs. the true effect
Because the data is simulated, we know the right answer and can grade every method. Each method is graded against the true effect for the units it measures.
This step also adds the two **naive** comparisons a business might make without a causal method, to show what goes wrong. It reads the tables saved by Steps 2–5, so run those first.
"""),
    *writefile("src/step06_compare.py", "### `src/step06_compare.py`: one comparison table, one chart, and a which-method-when guide"),
    md("## Run Step 6"),
    code("!python run_all.py --step 6"),
    md("""
**What you should see:** errors vs truth of A/B −2.37 sec, CUPED +0.41, DiD −0.36, synthetic control −7.27, and the naive post-launch comparison **+88.16 sec** (it says the tool made calls *slower*).
A/B, CUPED and DiD all contain the truth in their 95% CI.
"""),
    code("display(Image('outputs/figures/06_method_comparison.png', width=850))"),

    md("""
# Part 2: Real public data
# Step 7: A/B test on Cookie Cats (mobile game)
90,189 players were randomly assigned to have the game's first "gate" at level 30 (gate_30, control) or level 40 (gate_40). Did moving it change 1-day and 7-day retention?
The dataset **downloads automatically** from a public GitHub copy of the DataCamp project file, and is checked with a SHA-256 hash. If the download fails, the error message says exactly where to get it by hand (Kaggle: https://www.kaggle.com/datasets/yufengsui/mobile-games-ab-testing).
"""),
    *writefile("src/public_data.py", "### `src/public_data.py`: download and verify the public datasets\nIt tries each mirror in turn and accepts a file only if its SHA-256 hash matches."),
    *writefile("sql/05_cookie_cats.sql", "### `sql/05_cookie_cats.sql`: load the CSV into DuckDB and summarize by version"),
    *writefile("src/step07_cookie_cats.py", "### `src/step07_cookie_cats.py`: the analysis\nSample-ratio check, two-proportion z-test, a 10,000-resample bootstrap CI, and the published 500-resample method re-run with a fixed seed."),
    md("## Run Step 7"),
    code("!python run_all.py --step 7"),
    md("""
**What you should see:** retention matches the published numbers exactly: 1-day 44.82% vs 44.23%, 7-day 19.02% vs 18.20%.
The 1-day difference is −0.59 pp (CI [−1.24, 0.06], p = 0.0744), which is **not significant**. The 7-day difference is **−0.82 pp** (CI [−1.33, −0.31], p = 0.0016).
The sample-ratio check gives p = 0.0086, so the split isn't exactly 50/50. That's a caveat the published analysis doesn't mention.
"""),
    code("display(Image('outputs/figures/07_cookie_cats_bootstrap.png', width=900))"),

    md("""
# Step 8: Difference-in-differences on Card & Krueger (1994)
On April 1, 1992 New Jersey raised its minimum wage from $4.25 to $5.05 and Pennsylvania did not. Card & Krueger surveyed 410 fast-food restaurants in both states before and after. Did NJ lose jobs relative to PA?
The data **downloads automatically** from David Card's website (`njmin.zip`, checked with a SHA-256 hash). If that fails, get it from https://davidcard.berkeley.edu/data_sets.html (link "Minimum wage study: New Jersey-Pennsylvania") and save it as `data/public/card_krueger/njmin.zip`.
(`src/public_data.py`, written in Step 7, already contains this dataset.)
"""),
    *writefile("sql/06_card_krueger.sql", "### `sql/06_card_krueger.sql`: Table 3 means and the Table 4 sample, in SQL"),
    *writefile("src/step08_card_krueger.py", "### `src/step08_card_krueger.py`: the analysis\nReproduces Table 3 (rows 1-5) and Table 4 (columns i-ii), compares each number with the paper, and runs the same DiD as a store-panel regression."),
    md("## Run Step 8"),
    code("!python run_all.py --step 8"),
    md("""
**What you should see:** 410 stores (331 NJ, 79 PA). The difference-in-differences is **+2.75 FTE per store** (balanced sample, SE 1.34): NJ employment rose relative to PA rather than falling.
13 of 15 Table 3 estimates and both Table 4 estimates (2.33 and 2.30, n = 357) match the paper to 2 decimals. The differences are in row 3: PA −2.17 vs published −2.16, and DiD 2.75 vs published 2.76.
The panel regression gives 2.75, 95% CI [0.13, 5.37], p = 0.0397.
"""),
    code("display(Image('outputs/figures/08_card_krueger_did.png', width=800))"),

    md("""
# Step 9: Synthetic control on California's Proposition 99 (Abadie, Diamond & Hainmueller 2010)
In November 1988 California passed Proposition 99: a 25-cent cigarette tax plus an anti-smoking program. Only one state was treated, so we build a **synthetic California**, a weighted average of 38 states without large tobacco programs that matches California before 1989.
The data **downloads automatically** (`smoking_data.csv`, 39 states, 1970-2000, checked with a SHA-256 hash). If that fails, get it from https://github.com/OscarEngelbrektson/SyntheticControlMethods (`examples/datasets/smoking_data.csv`) and save it as `data/public/prop99/smoking_data.csv`.
"""),
    *writefile("src/public_data.py", "### `src/public_data.py` (updated): now also lists the Prop 99 dataset"),
    *writefile("sql/07_prop99.sql", "### `sql/07_prop99.sql`: load the panel and compute the paper's seven predictors in SQL"),
    *writefile("src/step09_prop99.py", "### `src/step09_prop99.py`: the analysis\nNested synthetic control (state weights W inside predictor importances V), effect estimates, and 38 placebo runs, each compared with the paper."),
    md("## Run Step 9 (about 30 seconds: it runs the full method 39 times)"),
    code("!python run_all.py --step 9"),
    md("""
**What you should see:** weights Utah 0.335, Nevada 0.236, Montana 0.202, Colorado 0.160, Connecticut 0.068 (published: 0.334, 0.234, 0.199, 0.164, 0.069).
The effect is **-19.0 packs per person per year on average over 1989-2000 (-23.9%)** and -25.7 packs in 2000 (published: almost -20, about -25%, about -26).
California's post/pre MSPE ratio is 129.0, the largest of all 39 states, so **p = 1/39 = 0.026**, the same as the paper.
"""),
    code("display(Image('outputs/figures/09_prop99_synth.png', width=850))"),
    code("display(Image('outputs/figures/09_prop99_placebos.png', width=850))"),

    md("""
# Step 10: One-page executive summary
This step does no new analysis. It reads the numbers Steps 1-9 saved (`outputs/tables/*.csv` and `outputs/tables/key_numbers.json`) and writes a one-page summary at the **top** of `results.md`, so no number is ever typed by hand.
"""),
    *writefile("src/step10_summary.py", "### `src/step10_summary.py`: build the executive summary from saved outputs"),
    md("## Run Step 10"),
    code("!python run_all.py --step 10"),
    code("""
from IPython.display import Markdown
text = open('results.md').read()
display(Markdown(text[text.index('<!-- BEGIN summary -->'):text.index('<!-- END summary -->')]))
"""),

    md("""
# Step 11 (optional): Streamlit dashboard
An interactive view of the project: summary tiles, the method scoreboard, a pilot explorer (pilot vs. other centers week by week), a **power planner** (how many agents an A/B test needs, with and without CUPED), and the real-data checks.
It does no new analysis: it reads what Steps 1-10 saved, so run those first.
"""),
    *writefile("streamlit_app.py", "### `streamlit_app.py`: the dashboard"),
    md("""
## Open the dashboard in Colab
The next two cells start the app in the background and open it through **Colab's own port proxy** (no third-party tunnel; only you can open the link).
On your own computer, run `streamlit run streamlit_app.py` instead.
"""),
    code("""
!pip -q install streamlit
!nohup streamlit run streamlit_app.py --server.port 8501 --server.headless true --browser.gatherUsageStats false > streamlit.log 2>&1 &
import time; time.sleep(8)
!tail -5 streamlit.log
"""),
    code("""
from google.colab.output import serve_kernel_port_as_window
serve_kernel_port_as_window(8501)   # click the link this prints
"""),
    md("To stop the dashboard: `!pkill -f 'streamlit run'`"),

    md("""
# Step 12: README
The README is written by hand except for its two results tables, which this step fills from the saved outputs (same files as Step 10). It also cites every dataset and the published papers.
"""),
    *writefile("README.md", "### `README.md`: project overview, how to run it, data sources, comparison with the published results"),
    *writefile("src/step12_readme.py", "### `src/step12_readme.py`: fill the README's results tables"),
    md("## Run Step 12"),
    code("!python run_all.py --step 12"),
    code("""
from IPython.display import Markdown
display(Markdown(open('README.md').read()))
"""),

    md("# results.md (written by the code)"),
    code("""
from IPython.display import Markdown
display(Markdown(open('results.md').read()))
"""),
]

nb = {
    "cells": cells,
    "metadata": {"colab": {"provenance": []},
                 "kernelspec": {"name": "python3", "display_name": "Python 3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 0,
}
out = ROOT / "pilot_impact_colab.ipynb"
out.write_text(json.dumps(nb, indent=1))
print(f"wrote {out.name} with {len(cells)} cells")
