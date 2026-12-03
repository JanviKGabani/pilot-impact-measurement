"""
Step 1 - Simulate the data, load it into DuckDB, run SQL sanity checks, draw the trend chart,
and log the key numbers to results.md.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # render to file (works headless and in Colab)
import matplotlib.pyplot as plt

from . import config as C
from . import db, simulate
from .results_log import df_to_md, update_section

CHECKS = "02_checks.sql"
PILOT_COLOR, CONTROL_COLOR = "#257de0", "#f47230"   # categorical slots 1-2 (validated palette)
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def plot_weekly_trend(trend) -> str:
    """Weekly mean center AHT, pilot vs non-pilot, with the go-live week marked."""
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=150)
    for pilot, color, label in [(True, PILOT_COLOR, "Pilot centers (10)"),
                                (False, CONTROL_COLOR, "Other centers (30)")]:
        d = trend[trend.pilot == pilot]
        ax.plot(d.week, d.aht_sec, color=color, lw=2, label=label)
        ax.annotate(label, (d.week.iloc[-1], d.aht_sec.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", color=TEXT, fontsize=9)
    ax.axvline(C.PILOT_START_WEEK - 0.5, color=MUTED, lw=1, ls="--")
    ax.text(C.PILOT_START_WEEK - 0.3, ax.get_ylim()[1], "Tool goes live (week 30)",
            va="top", ha="left", color=MUTED, fontsize=9)
    ax.set_title("Average handle time by week: pilot vs. other centers", loc="left", color=TEXT, fontsize=12)
    ax.set_xlabel("Week of year", color=MUTED)
    ax.set_ylabel("Average handle time (seconds)", color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, loc="upper left")
    ax.set_xlim(1, C.N_WEEKS + 9)  # room for direct labels
    ax.set_xticks([1, 10, 20, 30, 40, 52])
    fig.tight_layout()
    path = C.FIG_DIR / "01_weekly_aht_trend.png"
    fig.savefig(path)
    plt.close(fig)
    return path.relative_to(C.ROOT).as_posix()


def run() -> dict:
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)

    truth = simulate.run()            # 1) simulate -> CSVs + ground_truth.json
    db.build_database()               # 2) CSVs -> DuckDB tables + center_weekly view

    # 3) SQL sanity checks
    out = {name: db.run_named(CHECKS, name)
           for name in ["row_counts", "network_summary", "pilot_vs_rest_baseline", "naive_2x2", "ab_balance"]}
    fig = plot_weekly_trend(db.run_named(CHECKS, "weekly_trend"))

    for name, df in out.items():
        print(f"\n== {name} ==\n{df.to_string(index=False)}")
    print(f"\nFigure: {fig}")

    # 4) results.md
    cp = truth["center_pilot"]
    update_section("step01", f"""
## Step 1 - Simulated data (seed {C.SEED})

**Ground truth built into the simulation** (known only because we simulated it):
- Tool effect on AHT: **{truth['true_effect_pct']:.0f}%** for every treated agent-week.
- Center pilot, true ATT: **{cp['att_sec']} sec** ({cp['att_pct']}%) per treated center-week; mean counterfactual AHT {cp['mean_counterfactual_aht_sec']} sec.
- Center pilot, true CSAT effect (via shorter calls): {cp['csat_att_pp']} percentage points.
- A/B test, true average effect: **{truth['ab_test']['ate_sec']} sec** ({truth['ab_test']['ate_pct']:.0f}%).

**Table sizes**

{df_to_md(out['row_counts'])}

**Network summary (full year)**

{df_to_md(out['network_summary'])}

**Pilot centers were not a random pick** (pre-period, weeks 1-29):

{df_to_md(out['pilot_vs_rest_baseline'])}

**Raw 2x2 (center-week mean AHT, seconds)**

{df_to_md(out['naive_2x2'])}

**A/B randomization balance**

{df_to_md(out['ab_balance'])}

Chart: `{fig}`
""")
    return {"truth": truth, **out}


if __name__ == "__main__":
    run()
