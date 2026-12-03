"""
Step 4 - Difference-in-differences: 10 pilot centers vs 30 other centers, before vs after week 30.

The pilot centers were NOT chosen at random (they were slower to begin with), so comparing pilot
vs other centers after launch is biased. DiD removes that by comparing CHANGES:

    effect = (pilot after - pilot before) - (other after - other before)

Regression version (two-way fixed effects):
    AHT[c, w] = alpha[c] + gamma[w] + beta * treated[c, w] + error
      alpha[c]  center fixed effects  -> absorb permanent differences between centers
      gamma[w]  week fixed effects    -> absorb seasonality and shocks shared by everyone
      beta      the DiD estimate of the tool's effect
Standard errors are clustered by center, because weeks from the same center are correlated.

Checks on the key assumption (parallel trends: without the tool, pilot and other centers would
have moved in parallel):
  1. Plot pre-period trends.
  2. Event study: an effect estimate for every week relative to launch. Pre-launch estimates should be ~0.
  3. Differential pre-trend test: does the pilot-minus-other gap drift over weeks 1-29? (one slope)
  4. Permutation test of the pre-launch path: is the pilot group's pre-launch gap path more unusual
     than that of random groups of 10 centers? (A clustered joint Wald test of all 28 pre-launch
     coefficients is NOT used: with 28 restrictions and 40 clusters it rejects almost always, even
     for random fake groups - we checked.)
  5. Placebo: pretend the tool launched earlier (using only pre-launch data). We should find ~0.
Plus randomization inference for the DiD estimate itself: reassign "pilot" to random sets of
10 centers many times; how often is the fake DiD as large as the real one?
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from . import config as CFG  # not "C": patsy formulas use C(...) for categorical variables
from . import db
from .results_log import df_to_md, save_key_numbers, update_section

SQL = "04_did.sql"
PILOT_COLOR, CONTROL_COLOR = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
PLACEBO_WEEKS = [15, 20, 25]
N_PERM = 5_000
N_WALD_CHECK = 40   # random fake pilot groups used to check the clustered joint Wald test


def load_panel() -> pd.DataFrame:
    df = db.run_named(SQL, "panel")
    df["treated"] = df.treated.astype(int)
    df["pilot"] = df.pilot.astype(bool)
    return df


def twfe(df: pd.DataFrame, y: str, treat_col: str = "treated"):
    """Two-way fixed-effects DiD with center-clustered standard errors."""
    model = smf.ols(f"{y} ~ {treat_col} + C(center_id) + C(week)", data=df)
    return model.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df.center_id)[0]})


def summarize(fit, term: str) -> dict:
    ci = fit.conf_int().loc[term]
    return {"estimate": float(fit.params[term]), "se": float(fit.bse[term]),
            "ci_low": float(ci[0]), "ci_high": float(ci[1]), "p_value": float(fit.pvalues[term])}


def event_study(df: pd.DataFrame):
    """One coefficient per week relative to launch (week 29 = reference, set to 0)."""
    d = df.copy()
    d["rel"] = d.week - CFG.PILOT_START_WEEK
    rels = sorted(r for r in d.rel.unique() if r != -1)
    names = []
    for r in rels:
        name = f"ev_m{-r}" if r < 0 else f"ev_p{r}"
        d[name] = ((d.rel == r) & d.pilot).astype(int)
        names.append((r, name))
    formula = "aht_sec ~ " + " + ".join(n for _, n in names) + " + C(center_id) + C(week)"
    fit = smf.ols(formula, data=d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.center_id)[0]})
    ci = fit.conf_int()
    coefs = pd.DataFrame([{"rel_week": r, "estimate": fit.params[n], "ci_low": ci.loc[n, 0], "ci_high": ci.loc[n, 1]}
                          for r, n in names])
    coefs = pd.concat([coefs, pd.DataFrame([{"rel_week": -1, "estimate": 0.0, "ci_low": 0.0, "ci_high": 0.0}])])
    coefs = coefs.sort_values("rel_week", ignore_index=True)
    # Joint Wald test: are all pre-launch coefficients zero?
    pre_names = [n for r, n in names if r < -1]
    wald = fit.wald_test(" , ".join(f"{n} = 0" for n in pre_names), scalar=True)
    return coefs, float(wald.statistic), float(wald.pvalue), len(pre_names)


def linear_pretrend(df: pd.DataFrame) -> dict:
    """Pre-launch weeks only: AHT ~ pilot x (week - 29) + center FE + week FE.
    A slope of ~0 means the pilot-minus-other gap was not drifting before launch."""
    pre = df[df.week < CFG.PILOT_START_WEEK].copy()
    pre["pilot_x_week"] = pre.pilot.astype(int) * (pre.week - (CFG.PILOT_START_WEEK - 1))
    return summarize(twfe(pre, "aht_sec", "pilot_x_week"), "pilot_x_week")


def _matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Center x week AHT matrix (the panel is balanced: 40 x 52), pilot flags, week numbers."""
    m = df.pivot(index="center_id", columns="week", values="aht_sec")
    pilot = df.groupby("center_id").pilot.first().reindex(m.index).to_numpy()
    return m.to_numpy(), pilot, m.columns.to_numpy()


def _did_2x2(Y, pilot, weeks):
    post = weeks >= CFG.PILOT_START_WEEK
    g = lambda rows, cols: Y[np.ix_(rows, cols)].mean()
    return (g(pilot, post) - g(pilot, ~post)) - (g(~pilot, post) - g(~pilot, ~post))


def _pre_path_stat(Y, pilot, weeks):
    """Sum of squared pre-launch gaps (pilot - other, relative to week 29), after removing each
    center's own pre-launch mean. Large = the pilot group's pre-launch path wanders a lot."""
    pre = weeks < CFG.PILOT_START_WEEK
    Yp = Y[:, pre] - Y[:, pre].mean(axis=1, keepdims=True)
    gap = Yp[pilot].mean(axis=0) - Yp[~pilot].mean(axis=0)
    return float(np.sum((gap[:-1] - gap[-1]) ** 2))


def permutation_tests(df: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Randomization inference: reassign 'pilot' to random sets of 10 centers N_PERM times."""
    Y, pilot, weeks = _matrix(df)
    obs_did, obs_pre = _did_2x2(Y, pilot, weeks), _pre_path_stat(Y, pilot, weeks)
    k, n = int(pilot.sum()), len(pilot)
    did_draws, pre_draws = np.empty(N_PERM), np.empty(N_PERM)
    for i in range(N_PERM):
        fake = np.zeros(n, bool)
        fake[rng.choice(n, k, replace=False)] = True
        did_draws[i], pre_draws[i] = _did_2x2(Y, fake, weeks), _pre_path_stat(Y, fake, weeks)
    return {
        "did_2x2": obs_did,
        "did_perm_p": float((np.sum(np.abs(did_draws) >= abs(obs_did)) + 1) / (N_PERM + 1)),
        "pre_path_stat": obs_pre,
        "pre_path_perm_p": float((np.sum(pre_draws >= obs_pre) + 1) / (N_PERM + 1)),
    }


def wald_false_rejection_rate(df: pd.DataFrame, rng: np.random.Generator) -> int:
    """Run the clustered joint Wald pre-trend test on random fake pilot groups (where trends are
    parallel by construction) and count how often it wrongly rejects at 5%."""
    centers = df.center_id.unique()
    rejections = 0
    for _ in range(N_WALD_CHECK):
        fake = set(rng.choice(centers, CFG.N_PILOT_CENTERS, replace=False))
        _, _, p, _ = event_study(df.assign(pilot=df.center_id.isin(fake)))
        rejections += p < 0.05
    return int(rejections)


def placebo(df: pd.DataFrame, fake_week: int) -> dict:
    """Use only pre-launch weeks and pretend the tool started at `fake_week`."""
    pre = df[df.week < CFG.PILOT_START_WEEK].copy()
    pre["fake_treated"] = (pre.pilot & (pre.week >= fake_week)).astype(int)
    return {"fake_start_week": fake_week, **summarize(twfe(pre, "aht_sec", "fake_treated"), "fake_treated")}


def plot_did(df: pd.DataFrame, coefs: pd.DataFrame, est: dict, truth_sec: float) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)

    # Left: each group's AHT relative to its own pre-period average -> parallel lines before week 30?
    weekly = df.groupby(["week", "pilot"]).aht_sec.mean().unstack()
    pre_mean = weekly[weekly.index < CFG.PILOT_START_WEEK].mean()
    dev = weekly - pre_mean
    for pilot, color, label in [(True, PILOT_COLOR, "Pilot centers"), (False, CONTROL_COLOR, "Other centers")]:
        ax1.plot(dev.index, dev[pilot], color=color, lw=2, label=label)
        ax1.annotate(label, (dev.index[-1], dev[pilot].iloc[-1]), xytext=(5, 0), textcoords="offset points",
                     va="center", fontsize=9, color=TEXT)
    ax1.axvline(CFG.PILOT_START_WEEK - 0.5, color=MUTED, lw=1, ls="--")
    ax1.axhline(0, color=MUTED, lw=0.8)
    ax1.set_xlim(1, CFG.N_WEEKS + 12)
    ax1.set_xticks([1, 10, 20, 30, 40, 52])
    ax1.set_xlabel("Week of year", color=MUTED)
    ax1.set_ylabel("AHT minus own pre-period average (s)", color=MUTED)
    ax1.set_title("Trends move together before launch", loc="left", fontsize=11, color=TEXT)
    ax1.legend(frameon=False, loc="lower left")

    # Right: event study.
    pre, post = coefs[coefs.rel_week < 0], coefs[coefs.rel_week >= 0]
    for part, color in [(pre, MUTED), (post, PILOT_COLOR)]:
        ax2.vlines(part.rel_week, part.ci_low, part.ci_high, color=color, lw=1.2, alpha=0.7)
        ax2.plot(part.rel_week, part.estimate, "o", color=color, ms=4)
    ax2.axhline(0, color=MUTED, lw=0.8)
    ax2.axhline(truth_sec, color=TEXT, lw=1, ls="--")
    ax2.annotate(f"True effect {truth_sec:.1f}s", (coefs.rel_week.min(), truth_sec), xytext=(0, -14),
                 textcoords="offset points", ha="left", fontsize=9, color=TEXT,
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    ax2.axvline(-0.5, color=MUTED, lw=1, ls="--")
    ax2.set_xlabel("Weeks relative to launch (0 = week 30; week 29 = reference)", color=MUTED)
    ax2.set_ylabel("Effect on AHT (s), 95% CI", color=MUTED)
    ax2.set_title(f"Event study (DiD estimate {est['estimate']:.1f}s)", loc="left", fontsize=11, color=TEXT)

    for ax in (ax1, ax2):
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED)
    fig.tight_layout()
    path = CFG.FIG_DIR / "04_did.png"
    fig.savefig(path)
    plt.close(fig)
    return path.relative_to(CFG.ROOT).as_posix()


def run() -> dict:
    CFG.FIG_DIR.mkdir(parents=True, exist_ok=True)
    CFG.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    truth = json.loads((CFG.SIM_DIR / "ground_truth.json").read_text())["center_pilot"]

    df = load_panel()
    two_by_two = db.run_named(SQL, "did_2x2").round(2)

    # Naive comparisons (what you'd get without DiD) - for contrast.
    post = df[df.week >= CFG.PILOT_START_WEEK]
    naive_post_gap = post[post.pilot].aht_sec.mean() - post[~post.pilot].aht_sec.mean()
    naive_before_after = (df[df.pilot & (df.week >= CFG.PILOT_START_WEEK)].aht_sec.mean()
                          - df[df.pilot & (df.week < CFG.PILOT_START_WEEK)].aht_sec.mean())

    # Main estimate (seconds) and the same model on log AHT (-> percent effect).
    est = summarize(twfe(df, "aht_sec"), "treated")
    est_log = summarize(twfe(df, "log_aht"), "treated")
    pct = {k: 100 * (np.exp(est_log[k]) - 1) for k in ["estimate", "ci_low", "ci_high"]}

    coefs, wald_stat, wald_p, n_pre = event_study(df)
    trend = linear_pretrend(df)
    perm = permutation_tests(df, np.random.default_rng(CFG.SEED))
    wald_false = wald_false_rejection_rate(df, np.random.default_rng(CFG.SEED + 1))
    placebos = pd.DataFrame([placebo(df, w) for w in PLACEBO_WEEKS])
    covered = est["ci_low"] <= truth["att_sec"] <= est["ci_high"]

    fig = plot_did(df, coefs, est, truth["att_sec"])
    coefs.round(3).to_csv(CFG.TABLE_DIR / "04_event_study.csv", index=False)
    placebos.round(4).to_csv(CFG.TABLE_DIR / "04_placebo.csv", index=False)
    summary = pd.DataFrame([{
        "method": "Diff-in-diff (TWFE, center-clustered SE)", "estimate_sec": round(est["estimate"], 2),
        "se_sec": round(est["se"], 2), "ci95_low": round(est["ci_low"], 2), "ci95_high": round(est["ci_high"], 2),
        "ci95_width": round(est["ci_high"] - est["ci_low"], 2), "p_value": est["p_value"],
        "true_effect_sec": truth["att_sec"], "truth_in_ci": covered,
    }])
    summary.to_csv(CFG.TABLE_DIR / "04_did.csv", index=False)

    # ---------------- print
    print("== 2x2 table (SQL), mean center-week AHT in seconds ==")
    print(two_by_two.to_string(index=False))
    print(f"\nNaive: pilot vs other AFTER launch = {naive_post_gap:.2f}s (biased: pilot centers were slower to begin with)")
    print(f"Naive: pilot centers after vs before = {naive_before_after:.2f}s (biased: ignores seasonality)")
    print(f"\n== DiD regression (center + week fixed effects, SE clustered by center; {df.center_id.nunique()} clusters) ==")
    print(f"Effect {est['estimate']:.2f}s, SE {est['se']:.2f}, 95% CI [{est['ci_low']:.2f}, {est['ci_high']:.2f}], p = {est['p_value']:.2e}")
    print(f"Log model: {pct['estimate']:.2f}% (95% CI [{pct['ci_low']:.2f}%, {pct['ci_high']:.2f}%])")
    print(f"True effect {truth['att_sec']}s ({truth['att_pct']}%); inside CI? {covered}")
    print(f"Randomization inference ({N_PERM:,} random sets of {CFG.N_PILOT_CENTERS} 'pilot' centers): "
          f"2x2 DiD {perm['did_2x2']:.2f}s, permutation p = {perm['did_perm_p']:.4f}")
    pre_c = coefs[coefs.rel_week < -1]
    n_sig = int(((pre_c.ci_low > 0) | (pre_c.ci_high < 0)).sum())
    print(f"\n== Parallel trends ==")
    print(f"Event study: pre-launch coefficients range {pre_c.estimate.min():.2f} to {pre_c.estimate.max():.2f}s; "
          f"{n_sig} of {len(pre_c)} individually significant at 5%")
    print(f"Differential pre-trend slope: {trend['estimate']:.3f}s/week, SE {trend['se']:.3f}, p = {trend['p_value']:.3f}")
    print(f"Permutation test of the pre-launch gap path: p = {perm['pre_path_perm_p']:.3f}")
    print(f"(Not used: clustered joint Wald test of all {n_pre} pre-launch coefficients gives chi2 = {wald_stat:.2f}, "
          f"p = {wald_p:.3g}, but it wrongly rejected for {wald_false} of {N_WALD_CHECK} random fake pilot groups, "
          f"so it is unreliable with {df.center_id.nunique()} clusters.)")
    print("\n== Placebo tests (pre-launch data only, fake start week) ==")
    print(placebos.round(3).to_string(index=False))
    print(f"\nFigure: {fig}")

    # ---------------- results.md
    save_key_numbers("step04", {"ri_p": perm["did_perm_p"], "pretrend_slope_p": trend["p_value"],
                                "pre_path_perm_p": perm["pre_path_perm_p"]})
    update_section("step04", f"""
## Step 4 - Difference-in-differences (10 pilot vs 30 other centers, launch week {CFG.PILOT_START_WEEK})

**2x2 table (mean center-week AHT, s):**

{df_to_md(two_by_two)}

- Naive post-launch gap (pilot - other): {naive_post_gap:.2f}s; naive before/after at pilot centers: {naive_before_after:.2f}s (both biased)
- **DiD (center + week FE, center-clustered SE): {est['estimate']:.2f}s**, SE {est['se']:.2f}s, 95% CI **[{est['ci_low']:.2f}, {est['ci_high']:.2f}]s**, p = {est['p_value']:.2e}
- Log-AHT model: **{pct['estimate']:.2f}%** (95% CI [{pct['ci_low']:.2f}%, {pct['ci_high']:.2f}%])
- Randomization inference ({N_PERM:,} random sets of {CFG.N_PILOT_CENTERS} centers): permutation **p = {perm['did_perm_p']:.4f}**
- True effect {truth['att_sec']}s ({truth['att_pct']}%); inside CI: **{covered}**

**Parallel-trends checks:**
- Event study: pre-launch coefficients range {pre_c.estimate.min():.2f} to {pre_c.estimate.max():.2f}s; {n_sig} of {len(pre_c)} individually significant at 5%
- Differential pre-trend slope: {trend['estimate']:.3f}s/week (SE {trend['se']:.3f}), **p = {trend['p_value']:.3f}**
- Permutation test of the pre-launch gap path ({N_PERM:,} random 10-center groups): **p = {perm['pre_path_perm_p']:.3f}**
- Not used: clustered joint Wald test of all {n_pre} pre-launch coefficients (chi2 = {wald_stat:.2f}, p = {wald_p:.3g}); it wrongly rejected for **{wald_false} of {N_WALD_CHECK}** random fake pilot groups, so it is unreliable with {df.center_id.nunique()} clusters
- Placebo tests (pre-launch data only):

{df_to_md(placebos.round(3))}

{df_to_md(summary)}

Chart: `{fig}`
""")
    return {"did": est, "pct": pct, "placebos": placebos, "trend": trend, "perm": perm, "summary": summary}


if __name__ == "__main__":
    run()
