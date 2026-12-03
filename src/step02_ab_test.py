"""
Step 2 - A/B test on the agent-level randomized experiment.

Design: 200 agents, randomly split 100 treatment / 100 control. Treatment agents use the new tool
in the test period (weeks 22-25). Outcome = each agent's call-weighted AHT in the test period.

What this step reports:
  1. Balance check - pre-period AHT and tenure by group (randomization should make them similar)
  2. Effect, 95% CI and p-value from Welch's two-sample t-test (and a permutation test as a check)
  3. Power and sample size: how likely this design was to detect a 5% effect, how many agents a
     test would need, and the smallest effect this test could reliably detect
  4. Comparison with the true effect built into the simulation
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
from .results_log import df_to_md, save_key_numbers, update_section
from .stats_utils import permutation_test, pooled_sd, power_analysis, welch_test

SQL = "03_ab_test.sql"
T_COLOR, C_COLOR = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
N_PERM = 10_000


def load_agent_outcomes() -> pd.DataFrame:
    """One row per agent (from SQL). Agents with no test-period calls can't be measured."""
    df = db.run_named(SQL, "agent_outcomes")
    missing = df.test_aht_sec.isna().sum()
    if missing:
        print(f"Note: {missing} agent(s) had no test-period calls and are excluded.")
    return df.dropna(subset=["test_aht_sec"]).reset_index(drop=True)


def plot_ab(df: pd.DataFrame, res, truth_sec: float) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150, gridspec_kw={"width_ratios": [1.3, 1]})
    rng = np.random.default_rng(C.SEED)  # jitter only, for display

    # Left: every agent's test-period AHT, with the group mean.
    for i, (grp, color) in enumerate([("control", C_COLOR), ("treatment", T_COLOR)]):
        y = df.loc[df.group == grp, "test_aht_sec"].to_numpy()
        ax1.scatter(i + rng.uniform(-0.18, 0.18, len(y)), y, s=12, color=color, alpha=0.55, lw=0)
        ax1.hlines(y.mean(), i - 0.3, i + 0.3, color=TEXT, lw=2)
        ax1.annotate(f"mean {y.mean():.1f}s", (i + 0.32, y.mean()), va="center", fontsize=9, color=TEXT)
    ax1.set_xticks([0, 1], ["Control (no tool)", "Treatment (tool)"])
    ax1.set_xlim(-0.5, 1.9)
    ax1.set_ylabel("Agent AHT in test period (seconds)", color=MUTED)
    ax1.set_title("Each dot is one agent", loc="left", fontsize=11, color=TEXT)

    # Right: the estimated difference with its 95% CI vs. zero and vs. the true effect.
    ax2.errorbar([res.diff], [0], xerr=[[res.diff - res.ci_low], [res.ci_high - res.diff]],
                 fmt="o", color=T_COLOR, ms=8, capsize=5, lw=2)
    ax2.axvline(0, color=MUTED, lw=1)
    ax2.axvline(truth_sec, color=TEXT, lw=1, ls="--")
    ax2.annotate(f"Estimate {res.diff:.1f}s\n95% CI [{res.ci_low:.1f}, {res.ci_high:.1f}]",
                 (res.diff, 0), xytext=(0, 14), textcoords="offset points", ha="center", fontsize=9, color=TEXT,
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    ax2.annotate(f"True effect {truth_sec:.1f}s ", (truth_sec, -0.8), ha="right", fontsize=9, color=TEXT)
    ax2.annotate("No effect", (0, -0.8), ha="center", fontsize=9, color=MUTED)
    ax2.set_ylim(-1, 1)
    ax2.set_yticks([])
    lo, hi = min(res.ci_low, truth_sec), max(res.ci_high, 0)
    pad = (hi - lo) * 0.35
    ax2.set_xlim(lo - pad, hi + pad)
    ax2.set_xlabel("Treatment minus control (seconds)", color=MUTED)
    ax2.set_title("Estimated effect of the tool", loc="left", fontsize=11, color=TEXT)

    for ax in (ax1, ax2):
        ax.grid(axis="y" if ax is ax1 else "x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED)
    fig.tight_layout()
    path = C.FIG_DIR / "02_ab_test.png"
    fig.savefig(path)
    plt.close(fig)
    return path.relative_to(C.ROOT).as_posix()


def run() -> dict:
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    truth = json.loads((C.SIM_DIR / "ground_truth.json").read_text())["ab_test"]

    df = load_agent_outcomes()
    t = df[df.group == "treatment"]
    c = df[df.group == "control"]

    # 1) Balance: before the tool existed, the groups should look alike.
    bal_pre = welch_test(t.pre_aht_sec.dropna(), c.pre_aht_sec.dropna())
    bal_ten = welch_test(t.tenure_months, c.tenure_months)

    # 2) The A/B test itself.
    res = welch_test(t.test_aht_sec, c.test_aht_sec)
    pct, pct_lo, pct_hi = (100 * x / res.mean_control for x in (res.diff, res.ci_low, res.ci_high))
    p_perm = permutation_test(t.test_aht_sec, c.test_aht_sec, N_PERM, np.random.default_rng(C.SEED))

    # 3) Power / sample size for detecting a 5% reduction, using the SD we observe in this data.
    sd = pooled_sd(t.test_aht_sec, c.test_aht_sec)
    effect_5pct = abs(C.TRUE_AHT_EFFECT) * res.mean_control
    pw = power_analysis(effect_5pct, sd, n_per_arm=min(res.n_treatment, res.n_control))

    covered = res.ci_low <= truth["ate_sec"] <= res.ci_high
    fig = plot_ab(df, res, truth["ate_sec"])

    summary = pd.DataFrame([{
        "method": "A/B t-test (Welch)", "estimate_sec": round(res.diff, 2), "se_sec": round(res.se, 2),
        "ci95_low": round(res.ci_low, 2), "ci95_high": round(res.ci_high, 2),
        "ci95_width": round(res.ci_high - res.ci_low, 2), "p_value": res.p_value,
        "true_effect_sec": truth["ate_sec"], "truth_in_ci": covered,
    }])
    summary.to_csv(C.TABLE_DIR / "02_ab_test.csv", index=False)

    # ---------------- print
    print("\n== SQL group summary ==")
    print(db.run_named(SQL, "group_summary").to_string(index=False))
    print("\n== Balance check (pre-period, before the tool) ==")
    print(f"Pre-period AHT: treatment {bal_pre.mean_treatment:.1f}s vs control {bal_pre.mean_control:.1f}s, "
          f"diff {bal_pre.diff:.1f}s, p = {bal_pre.p_value:.3f}")
    print(f"Tenure: treatment {bal_ten.mean_treatment:.1f} vs control {bal_ten.mean_control:.1f} months, "
          f"p = {bal_ten.p_value:.3f}")
    print("\n== A/B test result (test period) ==")
    print(f"Treatment mean {res.mean_treatment:.1f}s (n={res.n_treatment}), control mean {res.mean_control:.1f}s (n={res.n_control})")
    print(f"Effect: {res.diff:.2f}s ({pct:.2f}%), 95% CI [{res.ci_low:.2f}, {res.ci_high:.2f}]s "
          f"([{pct_lo:.2f}%, {pct_hi:.2f}%])")
    print(f"Welch t = {res.t_stat:.3f}, df = {res.df:.1f}, p = {res.p_value:.4f}; permutation p = {p_perm:.4f} ({N_PERM:,} shuffles)")
    print("\n== Power / sample size (for a 5% = {:.1f}s reduction, SD = {:.1f}s) ==".format(effect_5pct, sd))
    print(f"Cohen's d = {pw['cohens_d']:.3f}; power with {res.n_treatment}/arm = {pw['power']:.1%}")
    print(f"Agents per arm for 80% power = {pw['n_per_arm_needed']}; MDE at 80% power with current n = {pw['mde']:.1f}s "
          f"({100 * pw['mde'] / res.mean_control:.1f}%)")
    print(f"\nTrue effect (simulation): {truth['ate_sec']}s -> inside the 95% CI? {covered}")
    print(f"Figure: {fig}")

    # ---------------- results.md
    save_key_numbers("step02", {"power": pw["power"], "n_per_arm": min(res.n_treatment, res.n_control),
                                "n_per_arm_needed": int(pw["n_per_arm_needed"]), "mde_sec": pw["mde"],
                                "p_perm": p_perm, "sd_sec": sd, "mean_control_sec": res.mean_control})
    update_section("step02", f"""
## Step 2 - A/B test (agent-level randomization)

Design: {res.n_treatment} treatment vs {res.n_control} control agents, randomized; outcome = each agent's call-weighted AHT, weeks {C.AB_TEST_WEEKS[0]}-{C.AB_TEST_WEEKS[1]}.

**Balance (pre-period, before the tool):** AHT {bal_pre.mean_treatment:.1f}s vs {bal_pre.mean_control:.1f}s (p = {bal_pre.p_value:.3f}); tenure {bal_ten.mean_treatment:.1f} vs {bal_ten.mean_control:.1f} months (p = {bal_ten.p_value:.3f}).

**Result (Welch t-test):**
- Treatment mean {res.mean_treatment:.1f}s, control mean {res.mean_control:.1f}s
- Effect **{res.diff:.2f}s ({pct:.2f}%)**, 95% CI **[{res.ci_low:.2f}, {res.ci_high:.2f}]s** ([{pct_lo:.2f}%, {pct_hi:.2f}%]), SE {res.se:.2f}s
- t = {res.t_stat:.3f}, p = **{res.p_value:.4f}**; permutation-test p = {p_perm:.4f} ({N_PERM:,} shuffles)
- True effect {truth['ate_sec']}s; inside the CI: **{covered}**

**Power (5% reduction = {effect_5pct:.1f}s, observed SD {sd:.1f}s, Cohen's d {pw['cohens_d']:.3f}):**
- Power of this design ({res.n_treatment}/arm): **{pw['power']:.1%}**
- Agents per arm needed for 80% power: **{pw['n_per_arm_needed']}**
- Minimum detectable effect at 80% power with current n: {pw['mde']:.1f}s ({100 * pw['mde'] / res.mean_control:.1f}%)

{df_to_md(summary)}

Chart: `{fig}`
""")
    return {"result": res, "power": pw, "p_perm": p_perm, "summary": summary}


if __name__ == "__main__":
    run()
