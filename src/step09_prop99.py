"""
Step 9 - Synthetic control on real data: California's Proposition 99 (Abadie, Diamond & Hainmueller 2010).

In November 1988 California passed Proposition 99: a 25-cent-per-pack cigarette tax plus an
anti-smoking program, starting January 1989. Only one state was "treated", and no single other state
looks like California, so we build a "synthetic California": a weighted average of the 38 states
that had no large tobacco program, chosen so that it matches California before 1989.

Method (as in the paper):
  - Seven predictors (Table 1): log income, % aged 15-24, retail price (all averaged 1980-88),
    beer per person (1984-88), and cigarette sales in 1988, 1980 and 1975.
  - Inner problem: state weights W (W >= 0, sum = 1) that make California's predictors and the
    weighted donors' predictors close, with predictor importances V.
  - Outer problem: choose V so that the resulting synthetic California tracks California's
    cigarette sales in every year 1970-1988 as closely as possible (smallest pre-period MSPE).
  - Effect = California minus synthetic California, 1989-2000.
  - Inference: re-run the whole method pretending each donor state was treated ("placebos"), and
    rank California's post/pre MSPE ratio among all 39 states.

Published reference: Abadie, A., Diamond, A. and Hainmueller, J. (2010), "Synthetic Control Methods for
Comparative Case Studies: Estimating the Effect of California's Tobacco Control Program", Journal of
the American Statistical Association 105(490), 493-505 (numbers transcribed below).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls

from . import config as CFG
from . import db
from .public_data import fetch
from .results_log import df_to_md, save_key_numbers, update_section
from .step05_synth import fit_weights

SQL = "07_prop99.sql"
TREATED, FIRST_YEAR_TREATED, LAST_PRE_YEAR = "California", 1989, 1988
CA_COLOR, SYN_COLOR = "#257de0", "#f47230"
TEXT, MUTED, GRID, PLACEBO = "#191919", "#666666", "#e6e6e6", "#c8c8c8"

# Abadie, Diamond & Hainmueller (2010).
PUBLISHED_WEIGHTS = {"Utah": 0.334, "Nevada": 0.234, "Montana": 0.199, "Colorado": 0.164, "Connecticut": 0.069}
PUBLISHED_TABLE1 = {  # California real, synthetic California, average of 38 controls
    "ln_income": (10.08, 9.86, 9.86), "pct_age_15_24": (17.40, 17.40, 17.29),
    "retail_price": (89.42, 89.41, 87.27), "beer": (24.28, 24.20, 23.75),
    "cigsale_1988": (90.10, 91.62, 114.20), "cigsale_1980": (120.20, 120.43, 136.58),
    "cigsale_1975": (127.10, 126.99, 132.81),
}
PUBLISHED = {
    "gap_2000": "about -26 packs", "avg_gap": "almost -20 packs", "avg_pct": "approximately -25%",
    "pre_mspe": "about 3", "median_donor_pre_mspe": "about 6", "worst_fit": "New Hampshire, MSPE 3437",
    "ratio": "about 130", "p_value": "1/39 = 0.026",
    "kept_20x": 34, "kept_5x": 29, "kept_2x": 19, "p_2x": "5% (California's gap is the most negative of 20)",
}


# ---------------------------------------------------------------- data
def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    path = fetch("prop99")
    with db.connect() as con:
        con.execute(db.load_named_queries(SQL)["load"].replace("{{PATH}}", path.as_posix()))
    panel = db.run_named(SQL, "panel").pivot(index="state", columns="year", values="cigsale")
    preds = db.run_named(SQL, "predictors").set_index("state")
    if panel.shape != (39, 31) or panel.isna().any().any():
        raise ValueError(f"expected 39 states x 31 years with no missing sales, got {panel.shape}")
    return panel, preds


# ---------------------------------------------------------------- estimator
def inner_weights(x1: np.ndarray, X0: np.ndarray, v: np.ndarray, penalty: float = 1e3) -> np.ndarray:
    """W minimizing (x1 - X0 W)' diag(v) (x1 - X0 W) subject to W >= 0 and sum(W) = 1. X0: predictors x donors.
    Solved as non-negative least squares with an extra heavily weighted row that enforces sum(W) = 1:
    same answer as the SLSQP solver of Step 5, about 200x faster, which matters because the outer search
    over V calls this thousands of times for each of the 39 states."""
    sv = np.sqrt(v)
    A = np.vstack([sv[:, None] * X0, penalty * np.ones(X0.shape[1])])
    w, _ = nnls(A, np.r_[sv * x1, penalty])
    return w / w.sum()


def synth_adh(panel: pd.DataFrame, preds: pd.DataFrame, treated: str, donors: list[str],
              n_starts: int = 20) -> dict:
    """Nested synthetic control (inner W, outer V) for one treated state."""
    years = panel.columns.to_numpy()
    pre = years <= LAST_PRE_YEAR
    X = preds.loc[[treated] + donors].to_numpy().T                    # predictors x units
    X = X / X.std(axis=1, ddof=1, keepdims=True)                     # put predictors on one scale
    x1, X0 = X[:, 0], X[:, 1:]
    z1 = panel.loc[treated].to_numpy()
    Z0 = panel.loc[donors].to_numpy().T                              # years x donors

    def weights_for(theta):
        v = np.exp(theta - theta.max())
        return inner_weights(x1, X0, v / v.sum())

    def loss(theta):
        return float(np.mean((z1[pre] - Z0[pre] @ weights_for(theta)) ** 2))

    # The outer problem has local optima, so search from several starting points (log-importances):
    # equal importance first, then seeded random draws. Each search starts from a wide simplex
    # (+2 in each direction); the default tiny simplex stalls immediately on this flat-ish surface.
    p = X.shape[0]
    rng = np.random.default_rng(CFG.SEED)
    starts = [np.zeros(p)] + [rng.normal(0, 2, p) for _ in range(n_starts - 1)]
    best = None
    for s0 in starts:
        simplex = np.vstack([s0] + [s0 + 2 * np.eye(p)[j] for j in range(p)])
        res = minimize(loss, s0, method="Nelder-Mead", options={
            "initial_simplex": simplex, "maxiter": 3000, "xatol": 1e-4, "fatol": 1e-8, "adaptive": True})
        if best is None or res.fun < best.fun:
            best = res
    w = weights_for(best.x)
    v = np.exp(best.x - best.x.max())
    synthetic = Z0 @ w
    gap = z1 - synthetic
    pre_mspe, post_mspe = float(np.mean(gap[pre] ** 2)), float(np.mean(gap[~pre] ** 2))
    return {"unit": treated, "weights": pd.Series(w, index=donors), "v": pd.Series(v / v.sum(), index=preds.columns),
            "years": years, "actual": z1, "synthetic": synthetic, "gap": gap,
            "pre_mspe": pre_mspe, "post_mspe": post_mspe, "ratio": post_mspe / pre_mspe}


# ---------------------------------------------------------------- charts
def _style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED)


def plot_paths(main: dict) -> str:
    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=150)
    y = main["years"]
    ax.plot(y, main["actual"], color=CA_COLOR, lw=2)
    ax.plot(y, main["synthetic"], color=SYN_COLOR, lw=2, ls="--")
    ax.axvline(LAST_PRE_YEAR, color=MUTED, lw=1, ls=":")
    ax.annotate("Proposition 99\npassed (Nov 1988)", (LAST_PRE_YEAR, 45), xytext=(-6, 0), textcoords="offset points",
                ha="right", fontsize=8.5, color=MUTED)
    ax.annotate("California", (2000, main["actual"][-1]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9, color=TEXT)
    ax.annotate("Synthetic California", (2000, main["synthetic"][-1]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9, color=TEXT)
    g = main["gap"][-1]
    ax.annotate("", xy=(2000, main["actual"][-1]), xytext=(2000, main["synthetic"][-1]),
                arrowprops=dict(arrowstyle="<->", color=TEXT, lw=1))
    ax.annotate(f"{g:+.1f} packs\nin 2000", (2000.4, (main["actual"][-1] + main["synthetic"][-1]) / 2), ha="left",
                va="center", fontsize=9, color=TEXT, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    ax.set_xlim(1969, 2006.5)
    ax.set_ylabel("Cigarette packs sold per person", color=MUTED)
    ax.set_title("California vs. synthetic California, 1970-2000", loc="left", fontsize=11, color=TEXT)
    _style(ax)
    fig.tight_layout()
    path = CFG.FIG_DIR / "09_prop99_synth.png"
    fig.savefig(path)
    plt.close(fig)
    return path.relative_to(CFG.ROOT).as_posix()


def plot_placebos(main: dict, placebos: list[dict], cutoff: float = 5.0) -> str:
    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=150)
    kept = [p for p in placebos if p["pre_mspe"] <= cutoff * main["pre_mspe"]]
    for p in kept:
        ax.plot(p["years"], p["gap"], color=PLACEBO, lw=1)
    ax.plot(main["years"], main["gap"], color=CA_COLOR, lw=2.2)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.axvline(LAST_PRE_YEAR, color=MUTED, lw=1, ls=":")
    ax.annotate("California", (2000, main["gap"][-1]), xytext=(6, 0), textcoords="offset points", va="center",
                fontsize=9, color=TEXT)
    ax.annotate(f"{len(kept)} placebo states\n(gray)", (2000, max(p["gap"][-1] for p in kept)), xytext=(6, 0),
                textcoords="offset points", va="center", fontsize=8.5, color=MUTED)
    ax.set_xlim(1969, 2005)
    ax.set_ylabel("Actual minus synthetic (packs per person)", color=MUTED)
    ax.set_title(f"Placebo test: gaps for states fit within {cutoff:.0f}x California's pre-1989 MSPE",
                 loc="left", fontsize=11, color=TEXT)
    _style(ax)
    fig.tight_layout()
    path = CFG.FIG_DIR / "09_prop99_placebos.png"
    fig.savefig(path)
    plt.close(fig)
    return path.relative_to(CFG.ROOT).as_posix()


# ---------------------------------------------------------------- run
def run() -> dict:
    CFG.FIG_DIR.mkdir(parents=True, exist_ok=True)
    CFG.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    panel, preds = load()
    states = panel.index.tolist()
    donors = [s for s in states if s != TREATED]
    years = panel.columns.to_numpy()
    post = years >= FIRST_YEAR_TREATED

    main = synth_adh(panel, preds, TREATED, donors)
    # Placebos: each donor state treated in turn, the other 37 donors as its pool (California excluded).
    placebos = [synth_adh(panel, preds, s, [d for d in donors if d != s]) for s in donors]

    # --- effect sizes
    gap_2000 = float(main["gap"][-1])
    avg_gap = float(main["gap"][post].mean())
    avg_pct = float(100 * avg_gap / main["synthetic"][post].mean())
    cum_gap = float(main["gap"][post].sum())

    # --- weights vs published
    w = main["weights"]
    wt = pd.DataFrame({"state": sorted(set(PUBLISHED_WEIGHTS) | set(w[w >= 0.001].index))})
    wt["published"] = wt.state.map(PUBLISHED_WEIGHTS).fillna(0.0)
    wt["this_project"] = wt.state.map(w).round(3)
    wt = wt.sort_values("this_project", ascending=False)
    wt.to_csv(CFG.TABLE_DIR / "09_prop99_weights.csv", index=False)

    # --- predictor balance (Table 1) vs published
    synth_pred = preds.loc[donors].T @ w
    t1 = pd.DataFrame({
        "predictor": preds.columns,
        "CA_published": [PUBLISHED_TABLE1[c][0] for c in preds.columns],
        "CA_ours": preds.loc[TREATED].round(2).values,
        "synthetic_published": [PUBLISHED_TABLE1[c][1] for c in preds.columns],
        "synthetic_ours": synth_pred.round(2).values,
        "avg38_published": [PUBLISHED_TABLE1[c][2] for c in preds.columns],
        "avg38_ours": preds.loc[donors].mean().round(2).values,
    })
    t1.to_csv(CFG.TABLE_DIR / "09_prop99_table1.csv", index=False)

    # --- inference
    all_runs = [main] + placebos
    ratios = pd.Series({r["unit"]: r["ratio"] for r in all_runs}).sort_values(ascending=False)
    rank = int(ratios.index.get_loc(TREATED)) + 1
    p_value = rank / len(ratios)
    donor_pre = pd.Series({p["unit"]: p["pre_mspe"] for p in placebos})
    cut = {}
    for k in (20, 5, 2):
        kept = [p for p in placebos if p["pre_mspe"] <= k * main["pre_mspe"]]
        gaps = pd.Series({p["unit"]: p["gap"][post].mean() for p in kept} | {TREATED: avg_gap}).sort_values()
        cut[k] = {"kept": len(kept), "ca_rank_most_negative": int(gaps.index.get_loc(TREATED)) + 1,
                  "p": (int(gaps.index.get_loc(TREATED)) + 1) / len(gaps)}
    ratio_tbl = ratios.rename("post_pre_mspe_ratio").reset_index().rename(columns={"index": "state"})
    ratio_tbl.to_csv(CFG.TABLE_DIR / "09_prop99_placebo_ratios.csv", index=False)

    # --- robustness: weights from the 1970-1988 sales path only (the Step 5 estimator)
    pre = years <= LAST_PRE_YEAR
    w_path = fit_weights(panel.loc[TREATED].to_numpy()[pre], panel.loc[donors].to_numpy().T[pre])
    gap_path = panel.loc[TREATED].to_numpy() - panel.loc[donors].to_numpy().T @ w_path
    w_path = pd.Series(w_path, index=donors)
    top_path = ", ".join(f"{s} {v:.3f}" for s, v in w_path[w_path >= 0.01].sort_values(ascending=False).items())

    fig1, fig2 = plot_paths(main), plot_placebos(main, placebos)
    summary = pd.DataFrame([
        {"quantity": "Gap in 2000 (packs per person)", "published": PUBLISHED["gap_2000"], "this_project": f"{gap_2000:.1f}"},
        {"quantity": "Average gap 1989-2000", "published": PUBLISHED["avg_gap"], "this_project": f"{avg_gap:.1f}"},
        {"quantity": "Average gap as % of synthetic", "published": PUBLISHED["avg_pct"], "this_project": f"{avg_pct:.1f}%"},
        {"quantity": "California pre-1989 MSPE", "published": PUBLISHED["pre_mspe"], "this_project": f"{main['pre_mspe']:.2f}"},
        {"quantity": "Median donor pre-1989 MSPE", "published": PUBLISHED["median_donor_pre_mspe"], "this_project": f"{donor_pre.median():.2f}"},
        {"quantity": "Worst pre-1989 fit", "published": PUBLISHED["worst_fit"], "this_project": f"{donor_pre.idxmax()}, MSPE {donor_pre.max():.0f}"},
        {"quantity": "California post/pre MSPE ratio", "published": PUBLISHED["ratio"], "this_project": f"{main['ratio']:.1f}"},
        {"quantity": "Placebo p-value (ratio rank / 39)", "published": PUBLISHED["p_value"], "this_project": f"{rank}/39 = {p_value:.3f}"},
        {"quantity": "Placebos kept at 20x MSPE cutoff", "published": str(PUBLISHED["kept_20x"]), "this_project": str(cut[20]["kept"])},
        {"quantity": "Placebos kept at 5x cutoff", "published": str(PUBLISHED["kept_5x"]), "this_project": str(cut[5]["kept"])},
        {"quantity": "Placebos kept at 2x cutoff", "published": str(PUBLISHED["kept_2x"]), "this_project": str(cut[2]["kept"])},
        {"quantity": "2x cutoff: California's rank (most negative avg gap)", "published": PUBLISHED["p_2x"],
         "this_project": f"{cut[2]['ca_rank_most_negative']} of {cut[2]['kept'] + 1} (p = {cut[2]['p']:.3f})"},
    ])
    summary.to_csv(CFG.TABLE_DIR / "09_prop99_vs_published.csv", index=False)
    v_txt = ", ".join(f"{k} {x:.3f}" for k, x in main["v"].sort_values(ascending=False).items())

    # ---------------- print
    print(f"Panel: {panel.shape[0]} states x {panel.shape[1]} years ({years.min()}-{years.max()}); donors: {len(donors)}")
    print("\n== State weights (Table 2) ==")
    print(wt.to_string(index=False))
    print(f"\nPredictor importances V: {v_txt}")
    print("\n== Predictor balance (Table 1) ==")
    print(t1.to_string(index=False))
    print("\n== Effect and inference vs published ==")
    print(summary.to_string(index=False))
    print(f"\nCumulative gap 1989-2000: {cum_gap:.1f} packs per person")
    print(f"Robustness, weights fit on the 1970-1988 sales path only: {top_path}; "
          f"pre-MSPE {np.mean(gap_path[pre] ** 2):.2f}; average gap 1989-2000 {gap_path[post].mean():.1f}; "
          f"gap in 2000 {gap_path[-1]:.1f}")
    print(f"Figures: {fig1}, {fig2}")

    # ---------------- results.md
    save_key_numbers("step09", {"avg_gap": avg_gap, "avg_pct": avg_pct, "gap_2000": gap_2000,
                                "pre_mspe": main["pre_mspe"], "ratio": main["ratio"], "rank": rank, "p_value": p_value,
                                "max_weight_diff": float((wt.this_project - wt.published).abs().max())})
    update_section("step09", f"""
## Step 9 - Synthetic control on real data: California Proposition 99

Data: {panel.shape[0]} states x {panel.shape[1]} years ({years.min()}-{years.max()}), cigarette packs sold per person; California plus 38 donor states without a large tobacco program (verified by SHA-256). Method as in Abadie, Diamond & Hainmueller (2010): 7 predictors, state weights W nested inside predictor importances V chosen to fit 1970-1988 sales.

- **Effect: {avg_gap:.1f} packs per person per year on average over 1989-2000 ({avg_pct:.1f}%), {gap_2000:.1f} packs in 2000** (published: almost -20, about -25%, about -26)
- Pre-1989 fit: MSPE {main['pre_mspe']:.2f} (published: about 3)
- **Placebo test: California's post/pre MSPE ratio is {main['ratio']:.1f}, rank {rank} of 39, p = {p_value:.3f}** (published: about 130, 1/39 = 0.026)
- Robustness (weights fit on the 1970-1988 sales path only): average gap {gap_path[post].mean():.1f}, gap in 2000 {gap_path[-1]:.1f}; weights {top_path}

**State weights: this project vs. published (Table 2):**

{df_to_md(wt)}

**Predictor balance: this project vs. published (Table 1):**

{df_to_md(t1)}

**Effect and inference: this project vs. published:**

{df_to_md(summary)}

Charts: `{fig1}`, `{fig2}`
""")
    return {"main": main, "placebos": placebos, "weights": wt, "table1": t1, "summary": summary}


if __name__ == "__main__":
    run()
