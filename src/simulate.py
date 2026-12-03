"""
Step 1 - Simulate a Reservations contact-center network where we KNOW the true pilot effect.

Two datasets come out of one data-generating process (same seasonality, same noise structure):

1. Center rollout panel (used for difference-in-differences and synthetic control)
   40 centers x 52 weeks, agent-week rows. A new agent tool goes live at 10 pilot centers in
   week 30 and cuts every treated agent's handle time by exactly 5%. The pilot centers are NOT
   chosen at random: centers with higher baseline AHT are more likely to be picked (as a real
   business would do), so a naive pilot-vs-rest comparison is biased.

2. Agent-level randomized test (used for the A/B test and CUPED)
   A separate pool of 200 agents (think: a virtual / work-from-home team outside the 40 centers)
   randomly split 100/100. Weeks 18-21 are the pre-period, weeks 22-25 the test period, during
   which treatment agents use the tool (same -5% effect).

Model (log scale, so the tool effect is a clean percentage):
    log AHT = log(base) + center level + center trend + agent skill + seasonality
              + network shock + region shock + center-week shock + agent-week noise
              + log(1 - 0.05) * treated

Counterfactual AHT (what would have happened without the tool) is known only because this is a
simulation. It is written to a separate ground-truth file, never into the analysis tables.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C

REGIONS = ["East", "Central", "West"]


# ------------------------------------------------------------------ building blocks
def seasonality(weeks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (log-AHT seasonal offset, call-volume multiplier) for each week.

    - Summer travel peak (around weeks 22-34) brings more and harder calls (rebooking, changes).
    - Holiday / winter-storm weeks (47-52, plus week 1) bring irregular-operations spikes.
    """
    summer = np.sin(2 * np.pi * (weeks - 15) / 52)
    holiday = np.isin(weeks, [1, 47, 48, 51, 52]).astype(float)
    log_aht = 0.04 * summer + 0.05 * holiday
    volume = 1.0 + 0.15 * summer + 0.20 * holiday
    return log_aht, volume


def make_centers(rng: np.random.Generator) -> pd.DataFrame:
    """One row per center: region, size, persistent level, drift, CSAT baseline, pilot flag."""
    n = C.N_CENTERS
    centers = pd.DataFrame({
        "center_id": [f"C{i:02d}" for i in range(1, n + 1)],
        "region": rng.choice(REGIONS, size=n),
        "n_agents": rng.integers(C.AGENTS_PER_CENTER[0], C.AGENTS_PER_CENTER[1] + 1, size=n),
        "center_level": rng.normal(0, C.SD_CENTER_LEVEL, size=n),
        "center_trend": rng.normal(0, C.SD_CENTER_TREND, size=n),
        "center_csat": rng.normal(0, 0.25, size=n),
    })
    # Non-random pilot selection: higher-AHT centers are more likely to be chosen.
    # Selection depends on the *level*, not the trend, so parallel trends holds by construction.
    z = (centers.center_level - centers.center_level.mean()) / centers.center_level.std()
    weights = np.exp(0.8 * z.to_numpy())
    pilot_idx = rng.choice(n, size=C.N_PILOT_CENTERS, replace=False, p=weights / weights.sum())
    centers["pilot"] = False
    centers.loc[pilot_idx, "pilot"] = True
    return centers


def make_agents(n_per_group: pd.Series, prefix: str, rng: np.random.Generator) -> pd.DataFrame:
    """Agents with tenure; longer tenure -> faster calls. `n_per_group` maps group id -> headcount."""
    group_ids = np.repeat(n_per_group.index.to_numpy(), n_per_group.to_numpy())
    n = len(group_ids)
    tenure = np.clip(rng.lognormal(np.log(24), 0.8, size=n), 1, 240).round(0)
    log_tenure_z = (np.log(tenure) - np.log(tenure).mean()) / np.log(tenure).std()
    return pd.DataFrame({
        "agent_id": [f"{prefix}{i:04d}" for i in range(1, n + 1)],
        "group_id": group_ids,
        "tenure_months": tenure.astype(int),
        "agent_effect": C.TENURE_EFFECT * log_tenure_z + rng.normal(0, C.SD_AGENT, size=n),
        "agent_csat": rng.normal(0, 0.30, size=n),
    })


def network_week_shocks(rng: np.random.Generator) -> pd.DataFrame:
    """Shocks shared by everyone in a week (network) and by everyone in a region-week."""
    weeks = np.arange(1, C.N_WEEKS + 1)
    common = pd.DataFrame({"week": weeks, "shock_common": rng.normal(0, C.SD_WEEK_COMMON, len(weeks))})
    region = pd.DataFrame(
        [(r, w) for r in REGIONS for w in weeks], columns=["region", "week"]
    )
    region["shock_region"] = rng.normal(0, C.SD_REGION_WEEK, len(region))
    return common, region


def draw_calls_and_csat(df: pd.DataFrame, log_aht_cf: np.ndarray, treated: np.ndarray,
                        volume: np.ndarray, csat_base: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    """Turn latent log-AHT into observed calls, AHT, and CSAT survey counts."""
    n = len(df)
    log_aht = log_aht_cf + np.log1p(C.TRUE_AHT_EFFECT) * treated
    # Faster agents take a few more calls; volume follows seasonality.
    calls = rng.poisson(C.BASE_CALLS_PER_AGENT_WEEK * volume * np.exp(-0.5 * df.agent_effect.to_numpy()))
    calls = np.where(rng.random(n) < C.ABSENCE_RATE, 0, calls)
    # CSAT: share of surveyed customers who are satisfied (top-2-box); longer calls -> lower CSAT.
    def csat_prob(la):
        logit = 1.4 + csat_base + C.CSAT_AHT_SLOPE * (la - np.log(C.BASE_AHT_SEC))
        return 1 / (1 + np.exp(-logit))
    p, p_cf = csat_prob(log_aht), csat_prob(log_aht_cf)
    surveys = rng.binomial(calls, C.SURVEY_RATE)
    satisfied = rng.binomial(surveys, p)

    out = df.copy()
    out["calls"] = calls
    out["aht_sec"] = np.exp(log_aht).round(1)
    out["csat_surveys"] = surveys
    out["csat_satisfied"] = satisfied
    # ground truth columns (split off before saving the analysis table)
    out["_aht_cf"] = np.exp(log_aht_cf)
    out["_csat_p"] = p
    out["_csat_p_cf"] = p_cf
    return out


# ------------------------------------------------------------------ dataset 1: center rollout
def simulate_center_panel(rng: np.random.Generator):
    centers = make_centers(rng)
    agents = make_agents(centers.set_index("center_id").n_agents, "A", rng).rename(columns={"group_id": "center_id"})
    common, region = network_week_shocks(rng)

    weeks = pd.DataFrame({"week": np.arange(1, C.N_WEEKS + 1)})
    season_aht, volume = seasonality(weeks.week.to_numpy())
    weeks["season_aht"], weeks["volume"] = season_aht, volume

    # center-week shocks
    cw = centers[["center_id"]].merge(weeks[["week"]], how="cross")
    cw["shock_center"] = rng.normal(0, C.SD_CENTER_WEEK, len(cw))

    df = (agents.merge(weeks, how="cross")
                .merge(centers, on="center_id")
                .merge(common, on="week")
                .merge(region, on=["region", "week"])
                .merge(cw, on=["center_id", "week"])
                .sort_values(["center_id", "agent_id", "week"], ignore_index=True))

    log_aht_cf = (np.log(C.BASE_AHT_SEC) + df.center_level + df.center_trend * (df.week - 26)
                  + df.agent_effect + df.season_aht + df.shock_common + df.shock_region
                  + df.shock_center + rng.normal(0, C.SD_AGENT_WEEK, len(df))).to_numpy()
    treated = (df.pilot & (df.week >= C.PILOT_START_WEEK)).to_numpy().astype(float)
    df = draw_calls_and_csat(df, log_aht_cf, treated, df.volume.to_numpy(),
                             (df.center_csat + df.agent_csat).to_numpy(), rng)
    df["treated"] = treated.astype(bool)
    df = df[df.calls > 0].reset_index(drop=True)  # absent agent-weeks have no calls -> no row
    df["week_start"] = pd.Timestamp(C.FIRST_WEEK_START) + pd.to_timedelta((df.week - 1) * 7, unit="D")
    return centers, agents, df


# ------------------------------------------------------------------ dataset 2: agent-level randomized test
def randomize(agent_ids: pd.Series, rng: np.random.Generator) -> pd.Series:
    """Complete randomization: shuffle agents, first half -> treatment. Exactly 50/50."""
    order = rng.permutation(len(agent_ids))
    group = np.where(order < len(agent_ids) // 2, "treatment", "control")
    return pd.Series(group, index=agent_ids.index)


def simulate_ab_test(rng: np.random.Generator):
    pool = make_agents(pd.Series([C.AB_N_AGENTS], index=["VIRTUAL"]), "V", rng).drop(columns="group_id")
    pool["group"] = randomize(pool.agent_id, rng)

    lo, hi = C.AB_PRE_WEEKS[0], C.AB_TEST_WEEKS[1]
    weeks = pd.DataFrame({"week": np.arange(lo, hi + 1)})
    weeks["season_aht"], weeks["volume"] = seasonality(weeks.week.to_numpy())
    weeks["shock_common"] = rng.normal(0, C.SD_WEEK_COMMON, len(weeks))
    weeks["period"] = np.where(weeks.week <= C.AB_PRE_WEEKS[1], "pre", "test")

    df = pool.merge(weeks, how="cross").sort_values(["agent_id", "week"], ignore_index=True)
    log_aht_cf = (np.log(C.BASE_AHT_SEC) + df.agent_effect + df.season_aht + df.shock_common
                  + rng.normal(0, C.SD_AGENT_WEEK, len(df))).to_numpy()
    treated = ((df.group == "treatment") & (df.period == "test")).to_numpy().astype(float)
    df = draw_calls_and_csat(df, log_aht_cf, treated, df.volume.to_numpy(), df.agent_csat.to_numpy(), rng)
    df = df[df.calls > 0].reset_index(drop=True)
    return pool, df


# ------------------------------------------------------------------ ground truth
def ground_truth(panel: pd.DataFrame, ab: pd.DataFrame) -> dict:
    """True effects, computed from the counterfactual columns that only a simulation has."""
    # Center-week AHT (call-weighted), actual vs counterfactual, for treated center-weeks.
    tr = panel[panel.treated].assign(ht=lambda d: d.calls * d.aht_sec, ht_cf=lambda d: d.calls * d._aht_cf)
    cw = tr.groupby(["center_id", "week"]).agg(ht=("ht", "sum"), ht_cf=("ht_cf", "sum"), calls=("calls", "sum"))
    cw["aht"], cw["aht_cf"] = cw.ht / cw.calls, cw.ht_cf / cw.calls
    per_center = (cw.aht - cw.aht_cf).groupby("center_id").mean().round(2).to_dict()

    # Agent-level A/B truth: each agent's test-period AHT with vs without the tool.
    t = ab[ab.period == "test"].assign(ht=lambda d: d.calls * d.aht_sec, ht_cf=lambda d: d.calls * d._aht_cf)
    ag = t.groupby(["agent_id", "group"]).agg(ht=("ht", "sum"), ht_cf=("ht_cf", "sum"), calls=("calls", "sum"))
    y0 = ag.ht_cf / ag.calls                      # potential outcome without tool, every agent
    ab_ate_sec = float(((1 + C.TRUE_AHT_EFFECT) * y0 - y0).mean())

    return {
        "true_effect_pct": C.TRUE_AHT_EFFECT * 100,
        "center_pilot": {
            "estimand": "ATT: avg over treated center-weeks of (actual - counterfactual) call-weighted AHT",
            "att_sec": round(float((cw.aht - cw.aht_cf).mean()), 2),
            "att_pct": round(float((cw.aht / cw.aht_cf - 1).mean() * 100), 2),
            "mean_counterfactual_aht_sec": round(float(cw.aht_cf.mean()), 2),
            "att_sec_by_pilot_center": per_center,
            "csat_att_pp": round(float((tr._csat_p - tr._csat_p_cf).mean() * 100), 2),
        },
        "ab_test": {
            "estimand": "SATE: avg over all 200 agents of (AHT with tool - AHT without), test period",
            "ate_sec": round(ab_ate_sec, 2),
            "ate_pct": C.TRUE_AHT_EFFECT * 100,
        },
    }


# ------------------------------------------------------------------ entry point
TRUTH_COLS = ["_aht_cf", "_csat_p", "_csat_p_cf"]


def run() -> dict:
    """Simulate everything, write CSVs + ground_truth.json, return the truth dict."""
    rng = np.random.default_rng(C.SEED)
    C.SIM_DIR.mkdir(parents=True, exist_ok=True)

    centers, agents, panel = simulate_center_panel(rng)
    pool, ab = simulate_ab_test(rng)
    truth = ground_truth(panel, ab)

    # Analysis tables: only what a real data warehouse would contain (no latent effects, no truth).
    centers[["center_id", "region", "n_agents", "pilot"]].to_csv(C.SIM_DIR / "centers.csv", index=False)
    agents[["agent_id", "center_id", "tenure_months"]].to_csv(C.SIM_DIR / "agents.csv", index=False)
    panel[["agent_id", "center_id", "week", "week_start", "calls", "aht_sec",
           "csat_surveys", "csat_satisfied", "treated"]].to_csv(C.SIM_DIR / "agent_weekly.csv", index=False)
    pool[["agent_id", "tenure_months", "group"]].to_csv(C.SIM_DIR / "ab_agents.csv", index=False)
    ab[["agent_id", "group", "week", "period", "calls", "aht_sec",
        "csat_surveys", "csat_satisfied"]].to_csv(C.SIM_DIR / "ab_agent_weekly.csv", index=False)

    with open(C.SIM_DIR / "ground_truth.json", "w") as f:
        json.dump(truth, f, indent=2)
    return truth


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
