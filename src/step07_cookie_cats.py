"""
Step 7 - A/B test on real data: Cookie Cats (mobile game by Tactile Entertainment).

Players who installed the game were randomly assigned to have the first "gate" (a forced wait or
purchase) at level 30 (gate_30, control) or level 40 (gate_40). Did moving the gate change 1-day and
7-day retention?

What this step reports, for each retention metric:
  - Sample ratio mismatch (SRM) check: did randomization split players as expected (50/50)?
  - Difference in retention (gate_40 - gate_30), with a two-proportion z-test CI and p-value
  - Bootstrap 95% CI (10,000 resamples within each group) and P(gate_30 retention > gate_40)
  - The published analysis's own method (500 resamples of the whole dataset), re-run with a fixed
    seed, to compare directly with its reported probabilities (0.946 for day 1, 1.0 for day 7)

Published reference: DataCamp project "Mobile Games A/B Testing with Cookie Cats"
(page now retired), numbers as printed in the project notebook. Copy of the notebook:
https://github.com/veeralakrishna/DataCamp-Project-Solutions-Python/blob/master/Mobile%20Games%20A/B%20Testing%20with%20Cookie%20Cats/notebook.ipynb
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from . import db
from .public_data import fetch
from .results_log import df_to_md, save_key_numbers, update_section

SQL = "05_cookie_cats.sql"
N_BOOT = 10_000
N_BOOT_PUBLISHED = 500
PUBLISHED = {  # as printed in the DataCamp project notebook
    "retention_1": {"gate_30": 0.448188, "gate_40": 0.442283, "p_gate30_better": 0.946},
    "retention_7": {"gate_30": 0.190201, "gate_40": 0.182000, "p_gate30_better": 1.0},
    "conclusion": "Do not move the gate from level 30 to level 40",
}
C30, C40 = "#f47230", "#257de0"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def load() -> pd.DataFrame:
    path = fetch("cookie_cats")
    with db.connect() as con:
        con.execute(db.load_named_queries(SQL)["load"].replace("{{PATH}}", path.as_posix()))
    return db.query("SELECT * FROM cookie_cats")


def two_prop_z(x30: int, n30: int, x40: int, n40: int) -> dict:
    """Difference gate_40 - gate_30 in retention, Wald CI, pooled-variance z-test p-value."""
    p30, p40 = x30 / n30, x40 / n40
    diff = p40 - p30
    se = np.sqrt(p30 * (1 - p30) / n30 + p40 * (1 - p40) / n40)
    pool = (x30 + x40) / (n30 + n40)
    z = diff / np.sqrt(pool * (1 - pool) * (1 / n30 + 1 / n40))
    return {"p30": p30, "p40": p40, "diff": diff, "ci_low": diff - 1.96 * se, "ci_high": diff + 1.96 * se,
            "z": float(z), "p_value": float(2 * stats.norm.sf(abs(z)))}


def bootstrap_within_groups(x30, n30, x40, n40, rng) -> np.ndarray:
    """Resample each group with replacement. For a 0/1 outcome, the count of 1s in a resample of
    size n is exactly Binomial(n, observed rate), so we draw that directly (fast and exact)."""
    b30 = rng.binomial(n30, x30 / n30, N_BOOT) / n30
    b40 = rng.binomial(n40, x40 / n40, N_BOOT) / n40
    return b40 - b30


def bootstrap_published_method(df: pd.DataFrame, col: str, rng) -> float:
    """The published notebook's method: resample the WHOLE dataset 500 times, compute each group's
    retention, and report the share of resamples where gate_30 > gate_40."""
    y = df[col].astype(int).to_numpy()
    g40 = (df.version == "gate_40").to_numpy()
    wins = 0
    for _ in range(N_BOOT_PUBLISHED):
        idx = rng.integers(0, len(y), len(y))
        yy, gg = y[idx], g40[idx]
        wins += yy[~gg].mean() > yy[gg].mean()
    return wins / N_BOOT_PUBLISHED


def plot_boot(boots: dict, results: dict) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150)
    for ax, (col, label) in zip(axes, [("retention_1", "1-day retention"), ("retention_7", "7-day retention")]):
        b = 100 * boots[col]
        r = results[col]
        ax.hist(b, bins=60, color=C40, alpha=0.85, edgecolor="white", linewidth=0.3)
        ax.axvline(0, color=TEXT, lw=1, ls="--")
        lo, hi = np.percentile(b, [2.5, 97.5])
        ax.axvspan(lo, hi, color=C40, alpha=0.08)
        ax.set_title(f"{label}: gate_40 - gate_30", loc="left", fontsize=11, color=TEXT)
        ax.set_xlabel("Difference in retention (percentage points)", color=MUTED)
        ax.annotate(f"{100 * r['diff']:+.2f} pp\n95% CI [{lo:.2f}, {hi:.2f}]\nP(gate_30 better) = {r['p_boot']:.3f}",
                    xy=(0.03, 0.95), xycoords="axes fraction", va="top", fontsize=9, color=TEXT,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none"))
        ax.set_yticks([])
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED)
    fig.suptitle(f"Cookie Cats: bootstrap distribution of the difference ({N_BOOT:,} resamples)",
                 x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout()
    path = C.FIG_DIR / "07_cookie_cats_bootstrap.png"
    fig.savefig(path)
    plt.close(fig)
    return path.relative_to(C.ROOT).as_posix()


def run() -> dict:
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = load()
    summary_sql = db.run_named(SQL, "group_summary")

    n30, n40 = int((df.version == "gate_30").sum()), int((df.version == "gate_40").sum())
    srm_p = float(stats.chisquare([n30, n40]).pvalue)       # expected 50/50 split

    rng = np.random.default_rng(C.SEED)
    results, boots = {}, {}
    for col in ["retention_1", "retention_7"]:
        x30 = int(df.loc[df.version == "gate_30", col].sum())
        x40 = int(df.loc[df.version == "gate_40", col].sum())
        r = two_prop_z(x30, n30, x40, n40)
        b = bootstrap_within_groups(x30, n30, x40, n40, rng)
        r.update({"boot_ci_low": float(np.percentile(b, 2.5)), "boot_ci_high": float(np.percentile(b, 97.5)),
                  "p_boot": float((b < 0).mean()),            # share of resamples where gate_30 is higher
                  "rel_pct": 100 * (r["p30"] - r["p40"]) / r["p40"],   # published notebook's % difference
                  "p_published_method": bootstrap_published_method(df, col, rng)})
        results[col], boots[col] = r, b

    comparison = pd.DataFrame([
        {"metric": m, "quantity": q, "published": pub, "this_project": ours}
        for m, lab in [("retention_1", "1-day"), ("retention_7", "7-day")]
        for q, pub, ours in [
            (f"{lab} retention gate_30", f"{PUBLISHED[m]['gate_30']:.4f}", f"{results[m]['p30']:.4f}"),
            (f"{lab} retention gate_40", f"{PUBLISHED[m]['gate_40']:.4f}", f"{results[m]['p40']:.4f}"),
            (f"P(gate_30 better), {N_BOOT_PUBLISHED} whole-data resamples", f"{PUBLISHED[m]['p_gate30_better']:.3f}",
             f"{results[m]['p_published_method']:.3f}"),
            (f"P(gate_30 better), {N_BOOT:,} within-group resamples", "-", f"{results[m]['p_boot']:.4f}"),
        ]
    ]).drop(columns="metric")
    comparison.to_csv(C.TABLE_DIR / "07_cookie_cats_vs_published.csv", index=False)
    fig = plot_boot(boots, results)

    table = pd.DataFrame([{
        "metric": col, "gate_30": round(100 * r["p30"], 2), "gate_40": round(100 * r["p40"], 2),
        "diff_pp": round(100 * r["diff"], 2), "z_ci95": f"[{100 * r['ci_low']:.2f}, {100 * r['ci_high']:.2f}]",
        "z_p_value": round(r["p_value"], 4),
        "bootstrap_ci95": f"[{100 * r['boot_ci_low']:.2f}, {100 * r['boot_ci_high']:.2f}]",
        "P_gate30_better": round(r["p_boot"], 4),
    } for col, r in results.items()])
    table.to_csv(C.TABLE_DIR / "07_cookie_cats.csv", index=False)

    # ---------------- print
    print("== SQL summary ==")
    print(summary_sql.to_string(index=False))
    print(f"\nSample ratio check: {n30:,} gate_30 vs {n40:,} gate_40 "
          f"({100 * n30 / (n30 + n40):.2f}% / {100 * n40 / (n30 + n40):.2f}%), chi-square p = {srm_p:.4f}")
    print("\n== Results (differences are gate_40 minus gate_30, in percentage points) ==")
    print(table.to_string(index=False))
    for col, r in results.items():
        print(f"{col}: relative difference (gate_30 - gate_40) / gate_40 = {r['rel_pct']:.2f}%")
    for col, r in results.items():
        se = np.sqrt(r["p_published_method"] * (1 - r["p_published_method"]) / N_BOOT_PUBLISHED)
        r["mc_se_published_method"] = float(se)
        pub = PUBLISHED[col]["p_gate30_better"]
        if se > 0:
            print(f"{col}: Monte Carlo SE of a {N_BOOT_PUBLISHED}-resample probability ~ {se:.4f}; published "
                  f"{pub:.3f} vs ours {r['p_published_method']:.3f} ({abs(pub - r['p_published_method']) / se:.1f} SE apart)")
        else:
            print(f"{col}: published {pub:.3f} vs ours {r['p_published_method']:.3f} "
                  f"(every one of the {N_BOOT_PUBLISHED} resamples favored gate_30)")
    print("\n== Compared with the published analysis ==")
    print(comparison.to_string(index=False))
    print(f"\nFigure: {fig}")

    # ---------------- results.md
    r1, r7 = results["retention_1"], results["retention_7"]
    save_key_numbers("step07", {"n_players": int(n30 + n40), "srm_p": srm_p})
    update_section("step07", f"""
## Step 7 - A/B test on real data: Cookie Cats

Data: {n30 + n40:,} players randomized to gate_30 (control) or gate_40. Source: DataCamp project "Mobile Games A/B Testing with Cookie Cats" (file verified by SHA-256; see README).

- Sample ratio check: {n30:,} vs {n40:,} ({100 * n30 / (n30 + n40):.2f}% / {100 * n40 / (n30 + n40):.2f}%), chi-square **p = {srm_p:.4f}**. If a 50/50 split was intended, this is a sample ratio mismatch: assignment or logging may have dropped some players unevenly, which can bias the comparison. The intended split is not documented, so this is a caveat to investigate, not proof of a problem.
- **1-day retention:** {100 * r1['p30']:.2f}% vs {100 * r1['p40']:.2f}%, difference **{100 * r1['diff']:+.2f} pp**, z-test CI [{100 * r1['ci_low']:.2f}, {100 * r1['ci_high']:.2f}], p = **{r1['p_value']:.4f}**; bootstrap CI [{100 * r1['boot_ci_low']:.2f}, {100 * r1['boot_ci_high']:.2f}]; P(gate_30 better) = {r1['p_boot']:.4f}
- **7-day retention:** {100 * r7['p30']:.2f}% vs {100 * r7['p40']:.2f}%, difference **{100 * r7['diff']:+.2f} pp**, z-test CI [{100 * r7['ci_low']:.2f}, {100 * r7['ci_high']:.2f}], p = **{r7['p_value']:.4f}**; bootstrap CI [{100 * r7['boot_ci_low']:.2f}, {100 * r7['boot_ci_high']:.2f}]; P(gate_30 better) = {r7['p_boot']:.4f}

{df_to_md(table)}

**Compared with the published analysis** (published conclusion: "{PUBLISHED['conclusion']}"). Retention rates match exactly. The published bootstrap probabilities come from one unseeded run of 500 resamples, so they carry Monte Carlo error of about {r1['mc_se_published_method']:.3f} (day 1); re-running the same method with a fixed seed gives {r1['p_published_method']:.3f} vs published {PUBLISHED['retention_1']['p_gate30_better']:.3f}.

{df_to_md(comparison)}

Chart: `{fig}`
""")
    return {"results": results, "srm_p": srm_p, "comparison": comparison}


if __name__ == "__main__":
    run()
