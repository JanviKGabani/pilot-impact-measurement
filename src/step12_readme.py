"""
Step 12 - Fill the README's results tables from the saved outputs.

The README's prose is written by hand; the two tables between its <!-- BEGIN/END --> markers are
written here, from the same files the executive summary uses (Steps 1-10), so the README can never
show a number the code did not produce. Run Steps 1-9 first.
"""
from __future__ import annotations

import pandas as pd

from . import config as CFG
from .results_log import df_to_md, update_section
from .step10_summary import load_inputs

README = CFG.ROOT / "README.md"


def run() -> None:
    d = load_inputs()
    k, truth = d["k"], d["truth"]
    m = d["methods"]
    s8, s9 = k["step08"], k["step09"]
    r7 = d["cc"].loc["retention_7"]
    pub = d["cc_pub"]
    ret_rows = pub[pub.quantity.str.contains("retention gate")]
    cc_exact = int((ret_rows.published.astype(float) == ret_rows.this_project.astype(float)).sum())

    board = pd.DataFrame({
        "method": m.method,
        "estimate (sec)": m.estimate_sec.map(lambda v: f"{v:+.2f}"),
        "95% CI": [f"[{lo:.2f}, {hi:.2f}]" if pd.notna(lo) else "-" for lo, hi in zip(m.ci95_low, m.ci95_high)],
        "true effect (sec)": m.true_effect_sec.map(lambda v: f"{v:.2f}"),
        "error (sec)": m.error_sec.map(lambda v: f"{v:+.2f}"),
    })
    s3 = k["step03"]
    results = f"""
**Part 1: simulated network, true effect known** ({truth['true_effect_pct']:.0f}% AHT: {truth['center_pilot']['att_sec']:.2f} sec at the pilot centers, {truth['ab_test']['ate_sec']:.2f} sec in the agent A/B test)

{df_to_md(board)}

- **CUPED** made the confidence interval {100 * s3['ci_narrower']:.1f}% narrower and cut the agents needed per arm for 80% power from {s3['n_needed_raw']} to {s3['n_needed_cuped']}.
- **The naive post-launch comparison gets the sign wrong**: the pilot centers had higher AHT before the pilot started.

![Method comparison](outputs/figures/06_method_comparison.png)

**Part 2: the same methods on public data**

| Study | Method | This project | vs. published |
|---|---|---|---|
| Cookie Cats mobile game | A/B test + bootstrap | 7-day retention {r7.diff_pp:+.2f} pp, 95% CI {r7.z_ci95}, p = {r7.z_p_value:.4f} | {cc_exact} of {len(ret_rows)} retention rates identical |
| Card & Krueger (1994), NJ minimum wage | Difference-in-differences | {s8['did_balanced']:+.2f} FTE per store (SE {s8['did_balanced_se']:.2f}) | {s8['t3_est_match']} of {s8['t3_cells']} Table 3 and {s8['t4_match']} of 2 Table 4 estimates match to 2 dp |
| California Prop 99 (Abadie et al. 2010) | Synthetic control | {s9['avg_gap']:.1f} packs per person per year ({s9['avg_pct']:.1f}%), placebo p = {s9['rank']}/39 | donor weights within {s9['max_weight_diff']:.3f}; same placebo p |
"""
    update_section("readme_results", results, path=README)

    # Side-by-side with the papers, from the comparison tables each step saved.
    t = CFG.TABLE_DIR
    t3 = pd.read_csv(t / "08_card_krueger_table3_vs_published.csv", dtype=str)
    t4 = pd.read_csv(t / "08_card_krueger_table4_vs_published.csv", dtype=str)
    w = pd.read_csv(t / "09_prop99_weights.csv", dtype=str)
    p9 = pd.read_csv(t / "09_prop99_vs_published.csv", dtype=str)
    t3_did = t3[t3.column == "NJ-PA"][["row", "label", "published", "this_project"]]
    day1 = pub[pub.quantity.str.startswith("P(gate_30 better), 500")].iloc[0]
    p_pub, p_ours = float(day1.published), float(day1.this_project)
    mc_se = (p_ours * (1 - p_ours) / 500) ** 0.5
    gap_se = abs(p_ours - p_pub) / mc_se
    published = f"""
**Cookie Cats** (DataCamp project; `outputs/tables/07_cookie_cats_vs_published.csv`)

{df_to_md(pub)}

The published bootstrap probabilities come from one unseeded run of 500 resamples, so they vary from run to run. Re-running that method with a fixed seed gives {p_ours:.3f} vs. the published {p_pub:.3f} for day 1. With 500 resamples, the Monte Carlo SE of such a probability is about {mc_se:.4f}, so the gap is {gap_se:.1f} Monte Carlo SEs.

**Card & Krueger (1994)**, NJ minus PA, estimate (SE), from Table 3 (`outputs/tables/08_*.csv`)

{df_to_md(t3_did)}

Table 4, change in FTE regressed on a New Jersey dummy:

{df_to_md(t4[["model", "published", "this_project"]])}

**Abadie, Diamond & Hainmueller (2010)**, Table 2 state weights (`outputs/tables/09_*.csv`)

{df_to_md(w)}

{df_to_md(p9)}
"""
    update_section("readme_published", published, path=README)
    print(f"README.md updated: results at a glance ({len(board)} methods, 3 public studies) and published comparisons.")


if __name__ == "__main__":
    run()
