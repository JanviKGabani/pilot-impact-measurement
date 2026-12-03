"""
Step 3 - CUPED (Controlled-experiment Using Pre-Experiment Data) on the same A/B test.

Idea: much of the spread in agents' test-period AHT is just "who the agent is" - slow agents were
slow before the test too. CUPED subtracts the part of each agent's outcome that their own
pre-period AHT predicts, leaving less noise around the same treatment effect.

    Y_cuped = Y - theta * (X - mean(X))
    theta   = cov(Y, X) / var(X)      (X = pre-period AHT, Y = test-period AHT; pooled over both groups)

Because X was measured BEFORE treatment, it cannot be affected by the tool, and because of
randomization mean(X) is the same in both groups in expectation - so the estimate stays unbiased
while its variance falls by a factor of about (1 - rho^2), where rho = corr(X, Y).

Cross-check: the same estimate comes out of OLS  Y ~ treatment + (X - mean X)  with robust SEs.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from . import config as C
from .results_log import df_to_md, save_key_numbers, update_section
from .stats_utils import pooled_sd, power_analysis, welch_test
from .step02_ab_test import load_agent_outcomes

T_COLOR, C_COLOR = "#257de0", "#f47230"


def fmt_power(p: float) -> str:
    """Avoid printing a rounded '100.0%': power is never exactly 1."""
    return ">99.9%" if p > 0.999 else f"{p:.1%}"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def cuped_adjust(y: pd.Series, x: pd.Series) -> tuple[pd.Series, float]:
    """Return the CUPED-adjusted outcome and theta. Missing pre-period values get the mean of X
    (their adjustment is then zero, i.e. they are left as-is)."""
    x = x.fillna(x.mean())
    theta = np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1)
    return y - theta * (x - x.mean()), float(theta)


def plot_cuped(df, raw, cup, truth_sec, rho) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150, gridspec_kw={"width_ratios": [1, 1.2]})

    # Left: pre-period AHT predicts test-period AHT very well -> that's the noise CUPED removes.
    for grp, color, label in [("control", C_COLOR, "Control"), ("treatment", T_COLOR, "Treatment")]:
        d = df[df.group == grp]
        ax1.scatter(d.pre_aht_sec, d.test_aht_sec, s=12, color=color, alpha=0.6, lw=0, label=label)
    ax1.set_xlabel("Agent AHT before the test (seconds)", color=MUTED)
    ax1.set_ylabel("Agent AHT during the test (seconds)", color=MUTED)
    ax1.set_title(f"Pre-period AHT predicts test AHT (r = {rho:.2f})", loc="left", fontsize=11, color=TEXT)
    ax1.legend(frameon=False, loc="upper left")

    # Right: same effect, much narrower interval.
    rows = [(1, "t-test (Step 2)", raw), (0, "CUPED", cup)]
    for y, label, r in rows:
        ax2.errorbar([r.diff], [y], xerr=[[r.diff - r.ci_low], [r.ci_high - r.diff]],
                     fmt="o", color=T_COLOR, ms=8, capsize=5, lw=2)
        ax2.annotate(f"{r.diff:.1f}s  [{r.ci_low:.1f}, {r.ci_high:.1f}]", (r.diff, y), xytext=(0, 12),
                     textcoords="offset points", ha="center", fontsize=9, color=TEXT,
                     bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    ax2.axvline(0, color=MUTED, lw=1)
    ax2.axvline(truth_sec, color=TEXT, lw=1, ls="--")
    ax2.annotate(f"True effect {truth_sec:.1f}s ", (truth_sec, -0.6), ha="right", fontsize=9, color=TEXT)
    ax2.set_yticks([1, 0], ["t-test\n(Step 2)", "CUPED"])
    ax2.set_ylim(-0.8, 1.6)
    lo, hi = min(raw.ci_low, truth_sec), max(raw.ci_high, 0)
    pad = (hi - lo) * 0.25
    ax2.set_xlim(lo - pad, hi + pad)
    ax2.set_xlabel("Treatment minus control (seconds), 95% CI", color=MUTED)
    ax2.set_title("Same estimate, narrower interval", loc="left", fontsize=11, color=TEXT)

    for ax in (ax1, ax2):
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED)
    fig.tight_layout()
    path = C.FIG_DIR / "03_cuped.png"
    fig.savefig(path)
    plt.close(fig)
    return path.relative_to(C.ROOT).as_posix()


def run() -> dict:
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    truth = json.loads((C.SIM_DIR / "ground_truth.json").read_text())["ab_test"]

    df = load_agent_outcomes()
    n_missing_pre = int(df.pre_aht_sec.isna().sum())
    df["y_cuped"], theta = cuped_adjust(df.test_aht_sec, df.pre_aht_sec)
    rho = float(df[["pre_aht_sec", "test_aht_sec"]].dropna().corr().iloc[0, 1])

    # Within-group correlation (removes the treatment gap itself, which dilutes the pooled rho).
    dm = df[["pre_aht_sec", "test_aht_sec"]] - df.groupby("group")[["pre_aht_sec", "test_aht_sec"]].transform("mean")
    rho_within = float(dm.dropna().corr().iloc[0, 1])

    t, c = df[df.group == "treatment"], df[df.group == "control"]
    raw = welch_test(t.test_aht_sec, c.test_aht_sec)     # Step 2 result, recomputed
    cup = welch_test(t.y_cuped, c.y_cuped)

    # Variance reduction: spread of the outcome within groups, before vs after the adjustment.
    sd_raw, sd_cup = pooled_sd(t.test_aht_sec, c.test_aht_sec), pooled_sd(t.y_cuped, c.y_cuped)
    var_reduction = 1 - (sd_cup / sd_raw) ** 2
    se_ratio = cup.se / raw.se
    ci_width_raw, ci_width_cup = raw.ci_high - raw.ci_low, cup.ci_high - cup.ci_low

    # Regression cross-check: Y ~ treatment + centered pre-period AHT, heteroskedasticity-robust SE.
    reg_df = df.assign(treat=(df.group == "treatment").astype(int),
                       x_c=df.pre_aht_sec.fillna(df.pre_aht_sec.mean()) - df.pre_aht_sec.mean())
    ols = smf.ols("test_aht_sec ~ treat + x_c", data=reg_df).fit(cov_type="HC1")
    ols_ci = ols.conf_int().loc["treat"]

    # Power with CUPED: same 5% effect, but the (smaller) CUPED-adjusted SD.
    effect_5pct = abs(C.TRUE_AHT_EFFECT) * raw.mean_control
    n = min(raw.n_treatment, raw.n_control)
    pw_raw, pw_cup = power_analysis(effect_5pct, sd_raw, n), power_analysis(effect_5pct, sd_cup, n)

    summary = pd.DataFrame([
        {"method": "A/B t-test (Step 2)", "estimate_sec": round(raw.diff, 2), "se_sec": round(raw.se, 2),
         "ci95_low": round(raw.ci_low, 2), "ci95_high": round(raw.ci_high, 2), "ci95_width": round(ci_width_raw, 2),
         "p_value": raw.p_value, "true_effect_sec": truth["ate_sec"],
         "truth_in_ci": raw.ci_low <= truth["ate_sec"] <= raw.ci_high},
        {"method": "CUPED", "estimate_sec": round(cup.diff, 2), "se_sec": round(cup.se, 2),
         "ci95_low": round(cup.ci_low, 2), "ci95_high": round(cup.ci_high, 2), "ci95_width": round(ci_width_cup, 2),
         "p_value": cup.p_value, "true_effect_sec": truth["ate_sec"],
         "truth_in_ci": cup.ci_low <= truth["ate_sec"] <= cup.ci_high},
    ])
    summary.to_csv(C.TABLE_DIR / "03_cuped.csv", index=False)
    fig = plot_cuped(df, raw, cup, truth["ate_sec"], rho)

    # ---------------- print
    print(f"Agents: {len(df)} (missing pre-period AHT: {n_missing_pre})")
    print(f"Correlation pre vs test AHT: rho = {rho:.3f}  ->  expected variance reduction ~ rho^2 = {rho**2:.1%}")
    print(f"Within-group rho = {rho_within:.3f} (rho^2 = {rho_within**2:.1%}); theta = {theta:.4f}")
    print(f"\nOutcome SD within groups: raw {sd_raw:.1f}s -> CUPED {sd_cup:.1f}s; variance reduction {var_reduction:.1%}")
    print(f"\n{'':22}{'estimate':>10}{'SE':>8}{'95% CI':>22}{'width':>8}{'p':>12}")
    for name, r, w in [("t-test (Step 2)", raw, ci_width_raw), ("CUPED", cup, ci_width_cup)]:
        print(f"{name:22}{r.diff:10.2f}{r.se:8.2f}   [{r.ci_low:7.2f}, {r.ci_high:7.2f}]{w:8.2f}{r.p_value:12.2e}")
    print(f"\nSE ratio CUPED/raw = {se_ratio:.3f}; CI is {1 - ci_width_cup / ci_width_raw:.1%} narrower")
    print(f"OLS cross-check: treat = {ols.params['treat']:.2f}s, robust SE {ols.bse['treat']:.2f}, "
          f"95% CI [{ols_ci[0]:.2f}, {ols_ci[1]:.2f}]")
    print(f"\nPower for a 5% effect with {n}/arm: raw {fmt_power(pw_raw['power'])} -> CUPED {fmt_power(pw_cup['power'])}")
    print(f"Agents per arm for 80% power: raw {pw_raw['n_per_arm_needed']} -> CUPED {pw_cup['n_per_arm_needed']}")
    print(f"MDE at 80% power: raw {pw_raw['mde']:.1f}s -> CUPED {pw_cup['mde']:.1f}s")
    print(f"True effect {truth['ate_sec']}s; inside CUPED CI? {bool(summary.truth_in_ci.iloc[1])}")
    print(f"Figure: {fig}")

    # ---------------- results.md
    save_key_numbers("step03", {"rho_within": rho_within, "var_reduction": var_reduction,
                                "ci_narrower": 1 - ci_width_cup / ci_width_raw,
                                "n_needed_raw": int(pw_raw["n_per_arm_needed"]),
                                "n_needed_cuped": int(pw_cup["n_per_arm_needed"])})
    update_section("step03", f"""
## Step 3 - CUPED (covariate = each agent's pre-period AHT, weeks {C.AB_PRE_WEEKS[0]}-{C.AB_PRE_WEEKS[1]})

- Correlation of pre- and test-period AHT: rho = **{rho:.3f}** (rho^2 = {rho**2:.1%}); within-group rho = {rho_within:.3f} (rho^2 = {rho_within**2:.1%}); theta = {theta:.4f}; agents missing pre-period data: {n_missing_pre}
- Within-group SD: {sd_raw:.1f}s -> {sd_cup:.1f}s, **variance reduction {var_reduction:.1%}**
- CUPED effect **{cup.diff:.2f}s**, 95% CI **[{cup.ci_low:.2f}, {cup.ci_high:.2f}]s**, SE {cup.se:.2f}s, p = {cup.p_value:.2e}
- vs. t-test {raw.diff:.2f}s, CI [{raw.ci_low:.2f}, {raw.ci_high:.2f}]s: CI width {ci_width_raw:.2f}s -> {ci_width_cup:.2f}s (**{1 - ci_width_cup / ci_width_raw:.1%} narrower**)
- OLS cross-check (Y ~ treat + centered pre-AHT, HC1 SE): {ols.params['treat']:.2f}s, SE {ols.bse['treat']:.2f}s, CI [{ols_ci[0]:.2f}, {ols_ci[1]:.2f}]
- Power for a 5% effect at {n}/arm: {fmt_power(pw_raw['power'])} -> **{fmt_power(pw_cup['power'])}**; agents per arm for 80% power: {pw_raw['n_per_arm_needed']} -> **{pw_cup['n_per_arm_needed']}**; MDE {pw_raw['mde']:.1f}s -> {pw_cup['mde']:.1f}s
- True effect {truth['ate_sec']}s

{df_to_md(summary)}

Chart: `{fig}`
""")
    return {"raw": raw, "cuped": cup, "var_reduction": var_reduction, "summary": summary}


if __name__ == "__main__":
    run()
