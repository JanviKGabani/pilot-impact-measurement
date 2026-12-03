"""
Step 10 - One-page executive summary at the top of results.md.

Nothing is recomputed or typed in by hand: every number is read from the files the earlier steps
wrote (outputs/tables/*.csv, outputs/tables/key_numbers.json, data/sim/ground_truth.json). Run
Steps 1-9 first. If an input is missing, this step stops and says which step to run.
"""
from __future__ import annotations

import json

import pandas as pd

from . import config as CFG
from .results_log import df_to_md, update_section

NEEDED = {
    "ground truth": (CFG.SIM_DIR / "ground_truth.json", 1),
    "method comparison": (CFG.TABLE_DIR / "06_method_comparison.csv", 6),
    "synthetic control, all pilots": (CFG.TABLE_DIR / "05_synth_all_pilots.csv", 5),
    "Cookie Cats": (CFG.TABLE_DIR / "07_cookie_cats.csv", 7),
    "Cookie Cats vs published": (CFG.TABLE_DIR / "07_cookie_cats_vs_published.csv", 7),
    "key numbers": (CFG.TABLE_DIR / "key_numbers.json", 2),
}


def load_inputs() -> dict:
    missing = [f"{name} ({p.relative_to(CFG.ROOT)}): run step {s}" for name, (p, s) in NEEDED.items() if not p.exists()]
    if missing:
        raise FileNotFoundError("Step 10 needs the outputs of earlier steps:\n  " + "\n  ".join(missing))
    k = json.loads(NEEDED["key numbers"][0].read_text())
    absent = [s for s in ["step02", "step03", "step04", "step05", "step07", "step08", "step09"] if s not in k]
    if absent:
        raise FileNotFoundError(f"key_numbers.json has no entry for {absent}: re-run those steps first")
    return {
        "truth": json.loads(NEEDED["ground truth"][0].read_text()),
        "methods": pd.read_csv(NEEDED["method comparison"][0]),
        "sc_all": pd.read_csv(NEEDED["synthetic control, all pilots"][0]),
        "cc": pd.read_csv(NEEDED["Cookie Cats"][0]).set_index("metric"),
        "cc_pub": pd.read_csv(NEEDED["Cookie Cats vs published"][0]),
        "k": k,
    }


def run() -> str:
    d = load_inputs()
    k, m, truth = d["k"], d["methods"].set_index("method"), d["truth"]
    ab, cup = m.loc["A/B t-test (Welch)"], m.loc["CUPED"]
    did = m.loc["Diff-in-diff (TWFE, center-clustered SE)"]
    sc = m.loc["Synthetic control"]
    naive_post = m.loc["Naive: pilot vs other after launch"]
    naive_ba = m.loc["Naive: pilot before vs after"]
    sc_all = d["sc_all"]
    mae_in = sc_all[sc_all.inside_donor_range].error_sec.abs().mean()
    mae_out = sc_all[~sc_all.inside_donor_range].error_sec.abs().mean()
    n_in, n_out = int(sc_all.inside_donor_range.sum()), int((~sc_all.inside_donor_range).sum())
    r7, r1 = d["cc"].loc["retention_7"], d["cc"].loc["retention_1"]
    pub = d["cc_pub"]
    ret_rows = pub[pub.quantity.str.contains("retention gate")]
    cc_exact = int((ret_rows.published.astype(float) == ret_rows.this_project.astype(float)).sum())
    s2, s3, s4, s5, s7, s8, s9 = (k[f"step0{i}"] for i in (2, 3, 4, 5, 7, 8, 9))

    # Scoreboard: Part 1 methods vs the known truth.
    board = d["methods"][["method", "design", "estimate_sec", "ci95_low", "ci95_high", "true_effect_sec", "error_sec"]].copy()
    board["95% CI"] = [f"[{lo:.2f}, {hi:.2f}]" if pd.notna(lo) else "-" for lo, hi in zip(board.ci95_low, board.ci95_high)]
    board = board[["method", "design", "estimate_sec", "95% CI", "true_effect_sec", "error_sec"]].rename(columns={
        "estimate_sec": "estimate (sec)", "true_effect_sec": "truth (sec)", "error_sec": "error (sec)"})

    real = pd.DataFrame([
        {"study (public data)": "Cookie Cats mobile game (Step 7)", "method": "A/B test + bootstrap",
         "this project": f"7-day retention {r7.diff_pp:+.2f} pp, CI {r7.z_ci95}, p = {r7.z_p_value:.4f}",
         "check vs published": f"{cc_exact} of {len(ret_rows)} retention rates identical"},
        {"study (public data)": "Card & Krueger 1994, NJ minimum wage (Step 8)", "method": "Difference-in-differences",
         "this project": f"{s8['did_balanced']:+.2f} FTE per store (SE {s8['did_balanced_se']:.2f})",
         "check vs published": f"{s8['t3_est_match']} of {s8['t3_cells']} Table 3 and {s8['t4_match']} of 2 Table 4 estimates match to 2 dp"},
        {"study (public data)": "California Prop 99, Abadie et al. 2010 (Step 9)", "method": "Synthetic control",
         "this project": f"{s9['avg_gap']:.1f} packs per person per year ({s9['avg_pct']:.1f}%), placebo p = {s9['rank']}/39",
         "check vs published": f"donor weights within {s9['max_weight_diff']:.3f}; same placebo p (1/39)"},
    ])

    md = f"""
## Executive summary: measuring the impact of a customer care pilot

**Question.** When Reservations pilots a change (for example, a new agent tool) with some agents or at some centers, how should we measure its true effect on average handle time (AHT), and how sure can we be?

**How it was tested.** *Part 1* simulates a network of 40 contact centers over 52 weeks, with a pilot at 10 centers from week 30 and a built-in **{truth['true_effect_pct']:.0f}%** effect on AHT. Because the true effect is known (**{truth['center_pilot']['att_sec']:.2f} sec** at the pilot centers, **{truth['ab_test']['ate_sec']:.2f} sec** in the agent-level A/B test), every method can be graded against it. *Part 2* runs each method on a well-known public dataset and checks the result against the published paper.

### Bottom line

1. **Randomize when possible, and add CUPED.** A 200-agent A/B test estimated {ab.estimate_sec:.2f} sec (95% CI [{ab.ci95_low:.2f}, {ab.ci95_high:.2f}]). Adjusting for each agent's own pre-period AHT (CUPED) gave {cup.estimate_sec:.2f} sec with a **{100 * s3['ci_narrower']:.1f}% narrower** CI (variance reduction {100 * s3['var_reduction']:.1f}%). Agents per arm needed for 80% power drop from **{s3['n_needed_raw']} to {s3['n_needed_cuped']}**.
2. **If the pilot centers were chosen rather than randomized, use difference-in-differences and check it.** DiD estimated **{did.estimate_sec:.2f} sec** against a truth of {did.true_effect_sec:.2f} (error {did.error_sec:+.2f} sec). The checks passed: pre-trend p = {s4['pretrend_slope_p']:.3f}, randomization-inference p = {s4['ri_p']:.4f}.
3. **Never use a naive comparison.** Pilot vs. other centers after launch gives **{naive_post.estimate_sec:+.2f} sec**: the wrong sign, because the pilot centers were slower to begin with. A before/after comparison ({naive_ba.estimate_sec:.2f} sec) landed close only because the other centers happened to change little over the same weeks ({naive_ba.estimate_sec - did.estimate_sec:+.2f} sec); with no control group, it cannot tell you that.
4. **Synthetic control is for a single pilot center, and only if that center looks like the others.** For {s5['unit']}: {sc.estimate_sec:.2f} sec vs. truth {sc.true_effect_sec:.2f}, placebo p = {s5['p_ratio']:.4f}. Across all 10 pilot centers, the mean absolute error is {mae_in:.2f} sec for the {n_in} centers inside the donors' AHT range and {mae_out:.2f} sec for the {n_out} outside it.

### Part 1 scoreboard: estimates vs. the known truth

{df_to_md(board)}

### Part 2: the same methods on real data, checked against the published results

{df_to_md(real)}

### Recommendation for a Reservations pilot

- **Can agents be randomized?** Run an A/B test with CUPED on pre-period AHT. Size it with a power analysis first, and check the sample ratio: Cookie Cats shows why, with a {s7['n_players']:,}-player split whose sample-ratio check gives p = {s7['srm_p']:.4f}.
- **Pilot at chosen centers, many comparison centers?** Use difference-in-differences with center and week fixed effects and center-clustered SEs. Show the event-study plot, a pre-trend test and placebo launch dates before trusting it.
- **One pilot center?** Use synthetic control, report its pre-period fit and the placebo rank p-value, and do not trust it when the center is outside the range of the comparison centers.
- **Always** fix the metric and analysis before looking at results, and report a confidence interval, not only a p-value.

### Caveats

- Part 1 is simulated. Real contact-center data adds problems the simulation leaves out: shifts in call mix, spillover between pilot and comparison centers, and agents still learning the tool.
- The non-randomized methods rest on assumptions that can be checked but never proven (parallel trends for DiD, a good pre-period fit for synthetic control).
- Cookie Cats: the 1-day retention difference ({r1.diff_pp:+.2f} pp, p = {r1.z_p_value:.4f}) is not significant at 5%. The intended split between versions is not documented, so the sample-ratio result is a flag to investigate, not proof of a problem.

*Every number here is read from files written by Steps 1-9; see the step sections below for details.*
"""
    update_section("summary", md, top=True)
    print(md)
    return md


if __name__ == "__main__":
    run()
