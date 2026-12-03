"""
Step 5 - Synthetic control for a single pilot center.

DiD needs many treated units and parallel trends. When a pilot runs at ONE site (or you want the
effect at one site), synthetic control builds a "clone" of that site out of non-pilot centers:

    synthetic AHT[w] = sum_j  weight_j * AHT_j[w]     weights >= 0, sum to 1

The weights are chosen so the clone tracks the pilot center's weekly AHT as closely as possible
BEFORE launch (weeks 1-29). After launch, the clone shows what would have happened without the
tool, and the gap (actual - synthetic) is the estimated effect.

Inference (no standard errors here): placebo tests. Pretend each of the 30 non-pilot centers got the
tool, build a clone for it from the other 29, and compare. If the real pilot's post/pre gap ratio
is extreme among all 31, the effect is unlikely to be chance. Smallest possible p = 1/31 = 0.032.

Which pilot center? Weights are non-negative and sum to 1, so a clone can never be slower than
the slowest donor. Pilot centers slower than every non-pilot center cannot be matched. The main
case is chosen by a rule fixed in advance: the first pilot center (by ID) whose pre-launch average
AHT lies inside the donors' range. All 10 pilot centers are also reported to show where SC fails.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import config as C
from . import db
from .results_log import df_to_md, save_key_numbers, update_section

PILOT_COLOR, SYNTH_COLOR = "#257de0", "#f47230"
TEXT, MUTED, GRID, PLACEBO = "#191919", "#666666", "#e6e6e6", "#c8c8c8"


def load_wide() -> tuple[pd.DataFrame, pd.Series]:
    """Center x week AHT matrix and the pilot flag per center."""
    cw = db.query("SELECT center_id, pilot, week, aht_sec FROM center_weekly")
    wide = cw.pivot(index="center_id", columns="week", values="aht_sec")
    pilot = cw.groupby("center_id").pilot.first().reindex(wide.index).astype(bool)
    return wide, pilot


def fit_weights(y_pre: np.ndarray, X_pre: np.ndarray) -> np.ndarray:
    """Minimize the squared pre-period gap subject to w >= 0 and sum(w) = 1."""
    k = X_pre.shape[1]
    objective = lambda w: np.sum((y_pre - X_pre @ w) ** 2)
    gradient = lambda w: -2 * X_pre.T @ (y_pre - X_pre @ w)
    res = minimize(objective, np.full(k, 1 / k), jac=gradient, method="SLSQP",
                   bounds=[(0, 1)] * k, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                   options={"ftol": 1e-12, "maxiter": 1000})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def synth(wide: pd.DataFrame, treated: str, donors: list[str]) -> dict:
    """Synthetic control for one unit. Returns weights, paths, gap, RMSPEs and the post-period effect."""
    weeks = wide.columns.to_numpy()
    pre = weeks < C.PILOT_START_WEEK
    y, X = wide.loc[treated].to_numpy(), wide.loc[donors].to_numpy().T   # X: weeks x donors
    w = fit_weights(y[pre], X[pre])
    synthetic = X @ w
    gap = y - synthetic
    pre_rmspe = float(np.sqrt(np.mean(gap[pre] ** 2)))
    post_rmspe = float(np.sqrt(np.mean(gap[~pre] ** 2)))
    return {
        "unit": treated, "weights": pd.Series(w, index=donors), "actual": y, "synthetic": synthetic,
        "gap": gap, "weeks": weeks, "pre_rmspe": pre_rmspe, "post_rmspe": post_rmspe,
        "ratio": post_rmspe / pre_rmspe, "effect_sec": float(gap[~pre].mean()),
        "effect_pct": float(100 * gap[~pre].mean() / synthetic[~pre].mean()),
    }


def choose_main_unit(wide: pd.DataFrame, pilot: pd.Series) -> tuple[str, pd.DataFrame]:
    """First pilot center (by ID) whose pre-launch mean AHT is inside the donors' min-max range."""
    pre_mean = wide.loc[:, wide.columns < C.PILOT_START_WEEK].mean(axis=1)
    lo, hi = pre_mean[~pilot].min(), pre_mean[~pilot].max()
    table = pd.DataFrame({"pre_mean_aht": pre_mean[pilot].round(1),
                          "inside_donor_range": pre_mean[pilot].between(lo, hi)})
    return table[table.inside_donor_range].index.sort_values()[0], table, (round(lo, 1), round(hi, 1))


def plot_synth(main: dict, placebos: list[dict], truth_sec: float) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
    wk = main["weeks"]

    ax1.plot(wk, main["actual"], color=PILOT_COLOR, lw=2, label=f"{main['unit']} (actual)")
    ax1.plot(wk, main["synthetic"], color=SYNTH_COLOR, lw=2, ls="--", label=f"Synthetic {main['unit']}")
    ax1.axvline(C.PILOT_START_WEEK - 0.5, color=MUTED, lw=1, ls="--")
    ax1.set_xticks([1, 10, 20, 30, 40, 52])
    ax1.set_xlabel("Week of year", color=MUTED)
    ax1.set_ylabel("Average handle time (s)", color=MUTED)
    ax1.set_title(f"{main['unit']} vs. its synthetic control", loc="left", fontsize=11, color=TEXT)
    ax1.legend(frameon=False, loc="lower left")

    for p in placebos:
        ax2.plot(wk, p["gap"], color=PLACEBO, lw=0.8)
    ax2.plot(wk, main["gap"], color=PILOT_COLOR, lw=2.2)
    ax2.axhline(0, color=MUTED, lw=0.8)
    ax2.axhline(truth_sec, color=TEXT, lw=1, ls=":")
    ax2.annotate(f"True effect at {main['unit']}: {truth_sec:.1f}s", (1, truth_sec), xytext=(0, -13),
                 textcoords="offset points", fontsize=9, color=TEXT,
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    ax2.annotate(f"{main['unit']}", (wk[-1], main["gap"][-1]), xytext=(5, 0), textcoords="offset points",
                 va="center", fontsize=9, color=TEXT)
    ax2.annotate("30 placebo centers", (wk[-1], max(p["gap"][-1] for p in placebos)), xytext=(5, 0),
                 textcoords="offset points", va="center", fontsize=9, color=MUTED)
    ax2.axvline(C.PILOT_START_WEEK - 0.5, color=MUTED, lw=1, ls="--")
    ax2.set_xlim(1, C.N_WEEKS + 14)
    ax2.set_xticks([1, 10, 20, 30, 40, 52])
    ax2.set_xlabel("Week of year", color=MUTED)
    ax2.set_ylabel("Actual minus synthetic AHT (s)", color=MUTED)
    ax2.set_title("Gap: pilot center vs. placebo centers", loc="left", fontsize=11, color=TEXT)

    for ax in (ax1, ax2):
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED)
    fig.tight_layout()
    path = C.FIG_DIR / "05_synthetic_control.png"
    fig.savefig(path)
    plt.close(fig)
    return path.relative_to(C.ROOT).as_posix()


def run() -> dict:
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    truth = json.loads((C.SIM_DIR / "ground_truth.json").read_text())["center_pilot"]["att_sec_by_pilot_center"]

    wide, pilot = load_wide()
    donors = sorted(wide.index[~pilot])
    unit, range_table, (lo, hi) = choose_main_unit(wide, pilot)

    # Main case.
    main = synth(wide, unit, donors)
    top_w = main["weights"][main["weights"] > 0.01].sort_values(ascending=False).round(3)

    # Placebo tests: each donor treated as if it were the pilot; its donors = the other 29.
    placebos = [synth(wide, d, [x for x in donors if x != d]) for d in donors]
    ratios = np.array([main["ratio"]] + [p["ratio"] for p in placebos])
    rank = int((ratios >= main["ratio"]).sum())          # 1 = most extreme
    p_ratio = rank / len(ratios)
    # Second test: size of the post-launch gap itself, only among placebos that fit about as well as
    # the pilot (pre-RMSPE <= 5x the pilot's), so badly fitted placebos don't inflate the comparison.
    good = [p for p in placebos if p["pre_rmspe"] <= 5 * main["pre_rmspe"]]
    gaps_post = np.array([np.abs(p["effect_sec"]) for p in good])
    p_effect_filtered = (1 + int((gaps_post >= abs(main["effect_sec"])).sum())) / (1 + len(good))

    # Every pilot center, to show where synthetic control works and where it cannot.
    all_rows = []
    for c in sorted(wide.index[pilot]):
        r = synth(wide, c, donors)
        all_rows.append({"center": c, "pre_mean_aht": range_table.loc[c, "pre_mean_aht"],
                         "inside_donor_range": bool(range_table.loc[c, "inside_donor_range"]),
                         "pre_rmspe": round(r["pre_rmspe"], 2), "sc_effect_sec": round(r["effect_sec"], 2),
                         "true_effect_sec": truth[c], "error_sec": round(r["effect_sec"] - truth[c], 2)})
    all_pilots = pd.DataFrame(all_rows)
    inside, outside = all_pilots[all_pilots.inside_donor_range], all_pilots[~all_pilots.inside_donor_range]

    fig = plot_synth(main, placebos, truth[unit])
    all_pilots.to_csv(C.TABLE_DIR / "05_synth_all_pilots.csv", index=False)
    pd.DataFrame([{"unit": p["unit"], "pre_rmspe": p["pre_rmspe"], "post_rmspe": p["post_rmspe"],
                   "ratio": p["ratio"], "effect_sec": p["effect_sec"]} for p in [main] + placebos]
                 ).round(3).to_csv(C.TABLE_DIR / "05_synth_placebos.csv", index=False)
    summary = pd.DataFrame([{
        "method": f"Synthetic control ({unit} only)", "estimate_sec": round(main["effect_sec"], 2),
        "se_sec": None, "ci95_low": None, "ci95_high": None, "ci95_width": None,
        "p_value": round(p_ratio, 4), "true_effect_sec": truth[unit], "truth_in_ci": None,
    }])
    summary.to_csv(C.TABLE_DIR / "05_synth.csv", index=False)

    # ---------------- print
    print(f"Donor pool: {len(donors)} non-pilot centers; their pre-launch mean AHT ranges {lo} to {hi}s")
    print("Pilot centers' pre-launch mean AHT and whether a synthetic control can match it:")
    print(range_table.to_string())
    print(f"\nMain case (rule: first pilot center by ID inside the donor range): {unit}")
    print(f"Weights > 1%:\n{top_w.to_string()}")
    print(f"\nPre-launch fit: RMSPE {main['pre_rmspe']:.2f}s")
    print(f"Effect (mean post-launch gap): {main['effect_sec']:.2f}s ({main['effect_pct']:.2f}%); "
          f"true effect at {unit}: {truth[unit]}s")
    print(f"\nPlacebo test: {unit}'s post/pre RMSPE ratio = {main['ratio']:.2f}, rank {rank} of {len(ratios)} "
          f"-> p = {p_ratio:.4f} (minimum possible {1 / len(ratios):.4f})")
    print(f"Post-gap size test (|mean post-launch gap|, only the {len(good)} of {len(placebos)} placebos with "
          f"pre-RMSPE <= 5x {unit}'s): p = {p_effect_filtered:.4f}")
    print("\nAll 10 pilot centers:")
    print(all_pilots.to_string(index=False))
    print(f"\nMean absolute error vs truth: inside donor range {inside.error_sec.abs().mean():.2f}s "
          f"(n={len(inside)}); outside {outside.error_sec.abs().mean():.2f}s (n={len(outside)})")
    print(f"Figure: {fig}")

    # ---------------- results.md
    save_key_numbers("step05", {"unit": main["unit"], "p_ratio": p_ratio, "pre_rmspe": main["pre_rmspe"]})
    update_section("step05", f"""
## Step 5 - Synthetic control (one pilot center)

- Donor pool: {len(donors)} non-pilot centers (pre-launch mean AHT {lo}-{hi}s). Pilot centers outside that range cannot be matched: {', '.join(outside.center)}.
- Main case, chosen by a fixed rule (first pilot center by ID inside the donor range): **{unit}**
- Donor weights > 1%: {', '.join(f'{k} {v:.3f}' for k, v in top_w.items())}
- Pre-launch fit RMSPE: {main['pre_rmspe']:.2f}s
- **Effect: {main['effect_sec']:.2f}s ({main['effect_pct']:.2f}%)**; true effect at {unit}: **{truth[unit]}s**
- Placebo test (post/pre RMSPE ratio): rank {rank} of {len(ratios)}, **p = {p_ratio:.4f}** (minimum possible {1 / len(ratios):.4f})
- Post-gap size test (|mean post-launch gap| vs the {len(good)} placebos with pre-RMSPE <= 5x {unit}'s): p = {p_effect_filtered:.4f}

**All 10 pilot centers** (mean absolute error vs truth: {inside.error_sec.abs().mean():.2f}s inside donor range, {outside.error_sec.abs().mean():.2f}s outside):

{df_to_md(all_pilots)}

{df_to_md(summary)}

Chart: `{fig}`
""")
    return {"main": main, "p_ratio": p_ratio, "all_pilots": all_pilots, "summary": summary}


if __name__ == "__main__":
    run()
