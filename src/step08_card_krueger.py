"""
Step 8 - Difference-in-differences on real data: Card & Krueger (1994), New Jersey minimum wage.

On April 1, 1992 New Jersey raised its minimum wage from $4.25 to $5.05; neighboring eastern
Pennsylvania did not. Card & Krueger surveyed ~410 fast-food restaurants (Burger King, KFC, Roy
Rogers, Wendy's) in both states before (Feb-Mar 1992) and after (Nov-Dec 1992). Standard economics
predicted job losses in New Jersey. Did they happen?

    DiD = (NJ after - NJ before) - (PA after - PA before)   in full-time-equivalent (FTE) workers

Reproduces from the official data (David Card's website):
  - Table 3, rows 1-5, columns (i)-(iii): means by state and the NJ-PA difference-in-differences
  - Table 4, columns (i)-(ii): regression of the change in FTE on a New Jersey dummy (357 stores)
and adds the store-panel regression form (store + wave fixed effects, store-clustered SE).

Published reference: Card, D. and Krueger, A. B. (1994), "Minimum Wages and Employment: A Case
Study of the Fast-Food Industry in New Jersey and Pennsylvania", American Economic Review 84(4),
772-793, Tables 3 and 4 (numbers transcribed below).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from . import config as CFG  # not "C": patsy formulas use C(...)
from . import db
from .public_data import fetch_member
from .results_log import df_to_md, save_key_numbers, update_section

SQL = "06_card_krueger.sql"
NJ_COLOR, PA_COLOR = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

# Codebook order of the 46 columns in public.dat.
COLUMNS = ("SHEET CHAIN CO_OWNED STATE SOUTHJ CENTRALJ NORTHJ PA1 PA2 SHORE NCALLS EMPFT EMPPT NMGRS WAGE_ST "
           "INCTIME FIRSTINC BONUS PCTAFF MEALS OPEN HRSOPEN PSODA PFRY PENTREE NREGS NREGS11 TYPE2 STATUS2 DATE2 "
           "NCALLS2 EMPFT2 EMPPT2 NMGRS2 WAGE_ST2 INCTIME2 FIRSTIN2 SPECIAL2 MEALS2 OPEN2R HRSOPEN2 PSODA2 PFRY2 "
           "PENTREE2 NREGS2 NREGS112").split()

# Card & Krueger (1994), Table 3 columns (i) PA, (ii) NJ, (iii) NJ-PA: (estimate, SE).
PUBLISHED_T3 = {
    1: {"PA": (23.33, 1.35), "NJ": (20.44, 0.51), "NJ-PA": (-2.89, 1.44)},
    2: {"PA": (21.17, 0.94), "NJ": (21.03, 0.52), "NJ-PA": (-0.14, 1.07)},
    3: {"PA": (-2.16, 1.25), "NJ": (0.59, 0.54), "NJ-PA": (2.76, 1.36)},
    4: {"PA": (-2.28, 1.25), "NJ": (0.47, 0.48), "NJ-PA": (2.75, 1.34)},
    5: {"PA": (-2.28, 1.25), "NJ": (0.23, 0.49), "NJ-PA": (2.51, 1.35)},
}
# Table 4: change in FTE on NJ dummy, 357 stores; (i) no controls, (ii) chain + ownership controls.
PUBLISHED_T4 = {"(i) no controls": (2.33, 1.19), "(ii) chain + ownership": (2.30, 1.20), "n": 357}


def load() -> pd.DataFrame:
    path = fetch_member("card_krueger", "public.dat")
    raw = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS, na_values=".")
    if raw.shape != (410, 46):
        raise ValueError(f"public.dat should have 410 rows x 46 columns, got {raw.shape}")
    d = pd.DataFrame({
        "sheet": raw.SHEET, "nj": raw.STATE.astype(int), "chain": raw.CHAIN, "co_owned": raw.CO_OWNED,
        "status2": raw.STATUS2, "wage_st": raw.WAGE_ST, "wage_st2": raw.WAGE_ST2,
        "fte1": raw.EMPFT + raw.NMGRS + 0.5 * raw.EMPPT,
        "fte2": raw.EMPFT2 + raw.NMGRS2 + 0.5 * raw.EMPPT2,
    })
    d["closed"] = (d.status2 == 3).astype(int)                     # closed permanently: fte2 already 0
    temp_closed = d.status2.isin([2, 4, 5])                          # renovation, highway, mall fire
    d["fte2_tc0"] = np.where(temp_closed, 0.0, d.fte2)
    with db.connect() as con:
        con.register("ck_df", d)
        con.execute("CREATE OR REPLACE TABLE ck AS SELECT * FROM ck_df")
    return d


def row3_se(d: pd.DataFrame, nj: int) -> float:
    """SE of (mean after - mean before) when the two means share most stores:
    Var = V1/n1 + V2/n2 - 2 * Cov12 * n12 / (n1 * n2), Cov12 from stores observed in both waves."""
    g = d[d.nj == nj]
    a, b = g.fte1.dropna(), g.fte2.dropna()
    both = g.dropna(subset=["fte1", "fte2"])
    cov = np.cov(both.fte1, both.fte2, ddof=1)[0, 1]
    var = a.var() / len(a) + b.var() / len(b) - 2 * cov * len(both) / (len(a) * len(b))
    return float(np.sqrt(var))


def table3(d: pd.DataFrame) -> pd.DataFrame:
    t = db.run_named(SQL, "table3")
    t[["est", "se", "n"]] = t[["est", "se", "n"]].astype(float)   # row 3's NULLs make these object dtype
    for nj in (0, 1):
        t.loc[(t.row_num == 3) & (t.nj == nj), "se"] = row3_se(d, nj)
    wide = t.pivot(index=["row_num", "row_label"], columns="nj", values=["est", "se", "n"])
    out = pd.DataFrame({
        "PA": wide[("est", 0)], "PA_se": wide[("se", 0)], "NJ": wide[("est", 1)], "NJ_se": wide[("se", 1)],
        "n_PA": wide[("n", 0)], "n_NJ": wide[("n", 1)],
    }).reset_index()
    out["NJ-PA"] = out.NJ - out.PA
    out["NJ-PA_se"] = np.sqrt(out.PA_se ** 2 + out.NJ_se ** 2)   # independent samples (two states)
    return out


def table4(sample: pd.DataFrame) -> dict:
    s = sample.assign(bk=(sample.chain == 1).astype(int), kfc=(sample.chain == 2).astype(int),
                      roys=(sample.chain == 3).astype(int))
    m1 = smf.ols("d_fte ~ nj", data=s).fit()
    m2 = smf.ols("d_fte ~ nj + bk + kfc + roys + co_owned", data=s).fit()
    return {"n": int(m1.nobs), "(i) no controls": (m1.params.nj, m1.bse.nj),
            "(ii) chain + ownership": (m2.params.nj, m2.bse.nj)}


def panel_did(d: pd.DataFrame) -> dict:
    """Same DiD as a regression on the store x wave panel: FTE ~ NJ x after + store FE + wave FE,
    SE clustered by store. On the balanced sample this equals Table 3 row 4.
    Store fixed effects are removed by demeaning within store (the "within" transformation) instead
    of 384 dummy columns: same coefficient, but the cluster small-sample correction no longer counts
    the absorbed dummies as parameters (counting them would inflate the SE by about sqrt(2) here)."""
    bal = d.dropna(subset=["fte1", "fte2"]).reset_index(drop=True)
    bal["store"] = np.arange(len(bal))       # row id (one sheet number appears twice in the raw data)
    long = pd.concat([bal.assign(after=0, fte=bal.fte1), bal.assign(after=1, fte=bal.fte2)])
    long["nj_after"] = long.nj * long.after
    cols = ["fte", "nj_after", "after"]
    dm = long[cols] - long.groupby("store")[cols].transform("mean")
    fit = smf.ols("fte ~ 0 + nj_after + after", data=dm).fit(
        cov_type="cluster", cov_kwds={"groups": long.store.to_numpy()})
    ci = fit.conf_int().loc["nj_after"]
    return {"estimate": float(fit.params.nj_after), "se": float(fit.bse.nj_after),
            "ci_low": float(ci[0]), "ci_high": float(ci[1]), "p_value": float(fit.pvalues.nj_after),
            "n_stores": len(bal)}


def plot_did(t3: pd.DataFrame) -> str:
    r1, r2 = t3[t3.row_num == 1].iloc[0], t3[t3.row_num == 2].iloc[0]
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=150)
    x = [0, 1]
    ax.plot(x, [r1.PA, r2.PA], "-o", color=PA_COLOR, lw=2, ms=7)
    ax.plot(x, [r1.NJ, r2.NJ], "-o", color=NJ_COLOR, lw=2, ms=7)
    ax.plot(x, [r1.NJ, r1.NJ + (r2.PA - r1.PA)], "--", color=NJ_COLOR, lw=1.5, alpha=0.7)
    ax.annotate("Pennsylvania", (1, r2.PA), xytext=(8, 4), textcoords="offset points", fontsize=9, color=TEXT)
    ax.annotate("New Jersey", (1, r2.NJ), xytext=(8, -4), textcoords="offset points", fontsize=9, color=TEXT)
    ax.annotate("New Jersey if it had\nfollowed Pennsylvania's trend", (1, r1.NJ + r2.PA - r1.PA), xytext=(8, -6),
                textcoords="offset points", fontsize=8.5, color=MUTED)
    did = (r2.NJ - r1.NJ) - (r2.PA - r1.PA)
    ax.annotate("", xy=(1.0, r2.NJ), xytext=(1.0, r1.NJ + r2.PA - r1.PA),
                arrowprops=dict(arrowstyle="<->", color=TEXT, lw=1))
    ax.annotate(f"DiD = {did:+.2f} FTE", (0.97, (r2.NJ + r1.NJ + r2.PA - r1.PA) / 2), ha="right", va="center",
                fontsize=9.5, color=TEXT, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    ax.set_xticks(x, ["Before\n(Feb-Mar 1992)", "After\n(Nov-Dec 1992)"])
    ax.set_xlim(-0.25, 1.75)
    ax.set_ylabel("FTE employment per store", color=MUTED)
    ax.set_title("Card & Krueger (1994): NJ raised its minimum wage, PA did not", loc="left", fontsize=11, color=TEXT)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED)
    fig.tight_layout()
    path = CFG.FIG_DIR / "08_card_krueger_did.png"
    fig.savefig(path)
    plt.close(fig)
    return path.relative_to(CFG.ROOT).as_posix()


def run() -> dict:
    CFG.FIG_DIR.mkdir(parents=True, exist_ok=True)
    CFG.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    d = load()
    t3 = table3(d)
    t4 = table4(db.run_named(SQL, "table4_sample"))
    panel = panel_did(d)
    fig = plot_did(t3)

    # Side-by-side with the published table.
    comp = []
    for _, r in t3.iterrows():
        pub = PUBLISHED_T3[int(r.row_num)]
        for col in ["PA", "NJ", "NJ-PA"]:
            comp.append({"row": int(r.row_num), "label": r.row_label, "column": col,
                         "published": f"{pub[col][0]:.2f} ({pub[col][1]:.2f})",
                         "this_project": f"{r[col]:.2f} ({r[col + '_se']:.2f})",
                         "estimate_match": round(r[col], 2) == pub[col][0],
                         "se_match": round(r[col + "_se"], 2) == pub[col][1]})
    comp = pd.DataFrame(comp)
    t4_comp = pd.DataFrame([
        {"model": k, "published": f"{v[0]:.2f} ({v[1]:.2f})",
         "this_project": f"{t4[k][0]:.2f} ({t4[k][1]:.2f})", "estimate_match": round(t4[k][0], 2) == v[0],
         "se_match": round(t4[k][1], 2) == v[1]}
        for k, v in PUBLISHED_T4.items() if k != "n"])
    comp.to_csv(CFG.TABLE_DIR / "08_card_krueger_table3_vs_published.csv", index=False)
    t4_comp.to_csv(CFG.TABLE_DIR / "08_card_krueger_table4_vs_published.csv", index=False)
    n_match, n_se_match = int(comp.estimate_match.sum()), int(comp.se_match.sum())
    misses = comp[~comp.estimate_match | ~comp.se_match]
    miss_txt = "; ".join(f"row {m.row} {m.column}: published {m.published}, ours {m.this_project}"
                         for m in misses.itertuples())

    # ---------------- print
    print(f"Stores: {len(d)} ({int((d.nj == 1).sum())} NJ, {int((d.nj == 0).sum())} PA); "
          f"second-interview status counts: {d.status2.value_counts().sort_index().to_dict()}")
    print("\n== Table 3 (estimate and SE), this project vs published ==")
    print(comp.to_string(index=False))
    print(f"\nMatching the paper to 2 decimals: estimates {n_match} of {len(comp)}, SEs {n_se_match} of {len(comp)}")
    print(f"Not matching: {miss_txt}")
    print(f"\n== Table 4 (change in FTE on NJ dummy), sample n = {t4['n']} (published {PUBLISHED_T4['n']}) ==")
    print(t4_comp.to_string(index=False))
    print(f"\nPanel regression (store + wave FE, store-clustered SE, {panel['n_stores']} balanced stores): "
          f"{panel['estimate']:.2f} FTE, SE {panel['se']:.2f}, 95% CI [{panel['ci_low']:.2f}, {panel['ci_high']:.2f}], "
          f"p = {panel['p_value']:.4f}")
    r3 = t3[t3.row_num == 3].iloc[0]
    print(f"DiD as % of NJ's initial FTE: {100 * r3['NJ-PA'] / t3[t3.row_num == 1].iloc[0].NJ:.1f}%")
    print(f"Figure: {fig}")

    # ---------------- results.md
    r1 = t3[t3.row_num == 1].iloc[0]
    r4 = t3[t3.row_num == 4].iloc[0]
    save_key_numbers("step08", {"n_stores": len(d), "did_row3": r3["NJ-PA"], "did_balanced": r4["NJ-PA"],
                                "did_balanced_se": r4["NJ-PA_se"], "did_pct": 100 * r3["NJ-PA"] / r1.NJ,
                                "panel_ci_low": panel["ci_low"], "panel_ci_high": panel["ci_high"],
                                "panel_p": panel["p_value"], "t3_est_match": n_match, "t3_cells": len(comp),
                                "t4_nj": t4["(i) no controls"][0], "t4_match": int(t4_comp.estimate_match.sum())})
    update_section("step08", f"""
## Step 8 - Difference-in-differences on real data: Card & Krueger (1994)

Data: {len(d)} fast-food stores ({int((d.nj == 1).sum())} NJ, {int((d.nj == 0).sum())} PA), official file from David Card's website (verified by SHA-256). FTE = full-time + managers + 0.5 x part-time.

- **DiD (Table 3, row 3): {r3['NJ-PA']:+.2f} FTE per store** (SE {r3['NJ-PA_se']:.2f}), i.e. {100 * r3['NJ-PA'] / r1.NJ:.1f}% of NJ's initial employment. Positive: NJ employment rose relative to PA, the opposite of the predicted job loss.
- Panel regression (store + wave FE, store-clustered SE, {panel['n_stores']} balanced stores): {panel['estimate']:.2f} FTE, 95% CI [{panel['ci_low']:.2f}, {panel['ci_high']:.2f}], p = {panel['p_value']:.4f}
- Table 4 regression, NJ dummy ({t4['n']} stores): {t4['(i) no controls'][0]:.2f} (SE {t4['(i) no controls'][1]:.2f}); with chain + ownership controls {t4['(ii) chain + ownership'][0]:.2f} (SE {t4['(ii) chain + ownership'][1]:.2f})
- **Matching the published Table 3 to 2 decimals: estimates {n_match} of {len(comp)}, standard errors {n_se_match} of {len(comp)}.** Not matching: {miss_txt}.
- About row 3: the paper does not say how its row 3 standard errors were computed. Ours account for the same stores appearing in both waves (Var = V1/n1 + V2/n2 - 2 Cov n12/(n1 n2)). Our unrounded PA change is -2.1656 and our unrounded DiD is 2.7536.

**Table 3: this project vs. published** (estimate (SE)):

{df_to_md(comp)}

**Table 4: this project vs. published:**

{df_to_md(t4_comp)}

Chart: `{fig}`
""")
    return {"table3": t3, "table4": t4, "panel": panel, "comparison": comp}


if __name__ == "__main__":
    run()
