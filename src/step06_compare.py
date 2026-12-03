"""
Step 6 - Compare every method against the true effect built into the simulation.

Reads the summary tables written by steps 2-5 (so it must run after them), adds the two naive
comparisons a business might make without a causal method, and puts everything in one table.

Each method answers a slightly different question (its "estimand"), so each is graded against
its own true value:
  - A/B and CUPED: average effect over the 200 randomized agents       (truth -30.63s)
  - Diff-in-diff and naive: average effect at the 10 pilot centers       (truth -34.22s)
  - Synthetic control: effect at one pilot center, C02                   (truth -32.25s)
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from . import db
from .results_log import df_to_md, update_section

TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
GOOD, BAD = "#257de0", "#f47230"

DESIGN = {
    "A/B t-test (Welch)": ("Randomized, 200 agents", "Agents"),
    "CUPED": ("Randomized + pre-period covariate", "Agents"),
    "Diff-in-diff (TWFE, center-clustered SE)": ("Non-random, 10 of 40 centers", "Pilot centers"),
    "Synthetic control": ("Non-random, 1 center", "One center"),
    "Naive: pilot vs other after launch": ("Non-random, no adjustment", "Pilot centers"),
    "Naive: pilot before vs after": ("Non-random, no control group", "Pilot centers"),
}

GUIDE = """
| Situation | Use | Why |
|---|---|---|
| You can randomize who gets the change (agents, customers, calls) | **A/B test** | Randomization makes the groups comparable, so a simple difference is causal |
| Randomized, and you have the same metric from before the test | **A/B test + CUPED** | Same unbiased answer with a much narrower CI, or the same CI with far fewer units |
| Not randomized; several units treated, many untreated; data before and after | **Difference-in-differences** | Removes fixed differences between groups and shared shocks; check parallel trends |
| Not randomized; one or a few units treated (one center, one region) | **Synthetic control** | Builds a weighted clone from untreated units; needs a donor pool that brackets the treated unit |
| Not randomized and no comparison group | Be very careful | A before/after change mixes the effect with seasonality and everything else that changed |
"""


def load_tables() -> pd.DataFrame:
    """Summary rows saved by steps 2-5 (A/B appears in both 02 and 03; keep one copy)."""
    files = ["02_ab_test.csv", "03_cuped.csv", "04_did.csv", "05_synth.csv"]
    missing = [f for f in files if not (C.TABLE_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(f"Run steps 2-5 first; missing {missing}")
    df = pd.concat([pd.read_csv(C.TABLE_DIR / f) for f in files], ignore_index=True)
    df = df[df.method != "A/B t-test (Step 2)"]             # duplicate of the Step 2 row
    df["method"] = df.method.str.replace(r"Synthetic control \(.*\)", "Synthetic control", regex=True)
    return df


def naive_rows(truth_sec: float) -> pd.DataFrame:
    """What you'd conclude without a causal method (from the SQL 2x2 table)."""
    t = db.run_named("04_did.sql", "did_2x2").iloc[0]
    rows = [("Naive: pilot vs other after launch", t.pilot_after - t.other_after),
            ("Naive: pilot before vs after", t.pilot_after - t.pilot_before)]
    return pd.DataFrame([{"method": m, "estimate_sec": round(float(v), 2), "true_effect_sec": truth_sec}
                         for m, v in rows])


def plot_comparison(tab: pd.DataFrame) -> str:
    """Error of each method (estimate - its own true effect) with its 95% CI where one exists."""
    d = tab.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    for i, r in d.iterrows():
        err = r.estimate_sec - r.true_effect_sec
        color = BAD if r.method.startswith("Naive") else GOOD
        if pd.notna(r.ci95_low):
            ax.hlines(i, r.ci95_low - r.true_effect_sec, r.ci95_high - r.true_effect_sec, color=color, lw=2)
        ax.plot(err, i, "o", color=color, ms=7)
        ax.annotate(f"{err:+.1f}s", (err, i), xytext=(0, 9), textcoords="offset points", ha="center",
                    fontsize=8.5, color=TEXT, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    ax.axvline(0, color=TEXT, lw=1, ls="--")
    ax.annotate("= true effect", (0, len(d) - 0.45), xytext=(4, 0), textcoords="offset points", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(d)), d.method.str.replace(" (TWFE, center-clustered SE)", "", regex=False))
    ax.set_ylim(-0.6, len(d) - 0.2)
    ax.set_xlabel("Estimate minus true effect (seconds); bars = 95% CI", color=MUTED)
    ax.set_title("How far is each method from the truth?", loc="left", fontsize=11, color=TEXT)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED)
    fig.tight_layout()
    path = C.FIG_DIR / "06_method_comparison.png"
    fig.savefig(path)
    plt.close(fig)
    return path.relative_to(C.ROOT).as_posix()


def run() -> dict:
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    truth = json.loads((C.SIM_DIR / "ground_truth.json").read_text())

    tab = pd.concat([load_tables(), naive_rows(truth["center_pilot"]["att_sec"])], ignore_index=True)
    t22 = db.run_named("04_did.sql", "did_2x2").iloc[0]
    control_change = float(t22.other_after - t22.other_before)   # what the before/after comparison ignores
    tab["design"] = tab.method.map(lambda m: DESIGN[m][0])
    tab["effect_for"] = tab.method.map(lambda m: DESIGN[m][1])
    tab["error_sec"] = (tab.estimate_sec - tab.true_effect_sec).round(2)
    tab["error_pct_of_truth"] = (100 * tab.error_sec / tab.true_effect_sec.abs()).round(1)
    order = list(DESIGN)
    tab = tab.set_index("method").loc[order].reset_index()
    cols = ["method", "design", "effect_for", "estimate_sec", "ci95_low", "ci95_high", "ci95_width",
            "p_value", "true_effect_sec", "error_sec", "error_pct_of_truth", "truth_in_ci"]
    tab = tab[cols]
    tab.to_csv(C.TABLE_DIR / "06_method_comparison.csv", index=False)
    fig = plot_comparison(tab)

    show = tab.copy()
    show["p_value"] = show.p_value.map(lambda p: "" if pd.isna(p) else (f"{p:.2e}" if p < 0.001 else f"{p:.4f}"))
    show = show.fillna("")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(show.to_string(index=False))
    print(f"\nThe naive before/after misses only what happened to everyone else meanwhile: the other centers "
          f"changed by {control_change:+.2f}s over the same weeks. Here that was small; DiD subtracts it.")
    print(f"\nFigure: {fig}")

    update_section("step06", f"""
## Step 6 - All methods vs. the true effect

Each method is graded against the true effect for the units it measures (A/B and CUPED: the 200 randomized agents; DiD and naive: the 10 pilot centers; synthetic control: center C02). Synthetic control has no CI; its p-value is the placebo rank test. Naive rows are what you'd conclude without a causal method.

{df_to_md(show)}

Why is the naive before/after close here? It ignores what happened to everyone else over the same weeks. The other centers changed by only {control_change:+.2f}s, so the omission was small this time; DiD subtracts it explicitly. With a stronger season or a network-wide event it would be badly off, and it gives no way to tell.

**Which method when**
{GUIDE}

Chart: `{fig}`
""")
    return {"table": tab}


if __name__ == "__main__":
    run()
