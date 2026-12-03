"""
Step 11 (optional) - Streamlit dashboard for the project.

Run (after `python run_all.py`):   streamlit run streamlit_app.py
Hosted copy: https://janvi-pilot-impact.streamlit.app (rebuilds the simulated data on first start)

The dashboard does no analysis of its own. It shows the outputs Steps 1-10 saved (tables, figures,
key_numbers.json, results.md) and the simulated DuckDB database. The one live calculation is
the power planner, which uses the same power function as Steps 2-3.
"""
from __future__ import annotations

import json

import altair as alt
import duckdb
import numpy as np
import pandas as pd
import streamlit as st

from src import config as CFG
from src.stats_utils import power_analysis, two_sided_power

BLUE, ORANGE, TEXT, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
T = CFG.TABLE_DIR

st.set_page_config(page_title="Measuring pilot impact", layout="wide")


# ---------------------------------------------------------------- data (cached)
@st.cache_resource
def ensure_simulated_data() -> None:
    """The simulated data and DuckDB file are not stored in the repository (.gitignore). On a fresh
    copy, such as the hosted Streamlit Cloud app, rebuild them with Step 1: fixed seed, about a second,
    and it reproduces exactly the committed results."""
    if not (CFG.DB_PATH.exists() and (CFG.SIM_DIR / "ground_truth.json").exists()):
        from src import step01_data
        with st.spinner("First start: rebuilding the simulated data (about a second)..."):
            step01_data.run()


@st.cache_data
def load_outputs() -> dict:
    need = [T / "key_numbers.json", T / "06_method_comparison.csv", CFG.RESULTS_MD, CFG.DB_PATH,
            CFG.SIM_DIR / "ground_truth.json"]
    missing = [p.relative_to(CFG.ROOT).as_posix() for p in need if not p.exists()]
    if missing:
        return {"missing": missing}
    text = CFG.RESULTS_MD.read_text()
    a, b = "<!-- BEGIN summary -->", "<!-- END summary -->"
    return {
        "k": json.loads((T / "key_numbers.json").read_text()),
        "truth": json.loads((CFG.SIM_DIR / "ground_truth.json").read_text()),
        "methods": pd.read_csv(T / "06_method_comparison.csv"),
        "summary_md": text[text.index(a) + len(a):text.index(b)] if a in text else "",
    }


@st.cache_data
def center_weekly() -> pd.DataFrame:
    with duckdb.connect(str(CFG.DB_PATH), read_only=True) as con:
        return con.execute("SELECT center_id, pilot, week, aht_sec, csat, calls FROM center_weekly").df()


def chart_style(ch: alt.Chart) -> alt.Chart:
    return (ch.configure_axis(gridColor=GRID, domainColor=MUTED, labelColor=MUTED, titleColor=MUTED, tickColor=MUTED)
              .configure_view(stroke=None)
              .configure_legend(labelColor=TEXT, titleColor=MUTED, orient="top"))


def figure(name: str, caption: str = "") -> None:
    p = CFG.FIG_DIR / name
    if p.exists():
        st.image(str(p), caption=caption or None, width="stretch")
    else:
        st.info(f"{name} not found: run the step that makes it.")


def table(name: str) -> None:
    p = T / name
    if p.exists():
        st.dataframe(pd.read_csv(p, dtype=str), hide_index=True, width="stretch")   # show values as saved
    else:
        st.info(f"{name} not found: run the step that makes it.")


ensure_simulated_data()
data = load_outputs()
st.title("Measuring pilot impact in customer care")
st.caption("A/B testing, CUPED, difference-in-differences and synthetic control: graded against a known truth "
           "on simulated data, then checked against published results on public data.")
if "missing" in data:
    st.error("Run `python run_all.py` first. Missing: " + ", ".join(data["missing"]))
    st.stop()

k, truth, methods = data["k"], data["truth"], data["methods"].set_index("method")
tab_sum, tab_board, tab_explore, tab_power, tab_real = st.tabs(
    ["Summary", "Method scoreboard", "Pilot explorer", "Power planner", "Real-data checks"])

# ---------------------------------------------------------------- Summary
with tab_sum:
    did = methods.loc["Diff-in-diff (TWFE, center-clustered SE)"]
    naive = methods.loc["Naive: pilot vs other after launch"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("True pilot effect (simulated)", f"{truth['center_pilot']['att_sec']:.2f} sec",
              help="Built into the simulation: -5% AHT at the 10 pilot centers from week 30")
    c2.metric("Diff-in-diff estimate", f"{did.estimate_sec:.2f} sec", f"error {did.error_sec:+.2f} sec",
              delta_color="off", delta_arrow="off")
    c3.metric("CUPED: narrower CI", f"{100 * k['step03']['ci_narrower']:.1f}%",
              f"{k['step03']['n_needed_raw']} -> {k['step03']['n_needed_cuped']} agents per arm", delta_color="off", delta_arrow="off")
    c4.metric("Naive comparison", f"{naive.estimate_sec:+.2f} sec", "wrong sign", delta_color="off", delta_arrow="off")
    st.markdown(data["summary_md"])

# ---------------------------------------------------------------- Method scoreboard
with tab_board:
    st.subheader("Each method's estimate vs. the true effect")
    show_naive = st.toggle("Include the naive comparisons", value=False,
                           help="The naive post-launch gap (+54 sec) stretches the scale a lot")
    m = data["methods"].copy()
    if not show_naive:
        m = m[~m.method.str.startswith("Naive")]
    m["label"] = m.method.str.replace(" (TWFE, center-clustered SE)", "", regex=False)
    m["CI"] = [f"[{lo:.2f}, {hi:.2f}]" if pd.notna(lo) else "none" for lo, hi in zip(m.ci95_low, m.ci95_high)]
    order = m.label.tolist()
    y = alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=260))
    tips = [alt.Tooltip("method:N"), alt.Tooltip("design:N"), alt.Tooltip("estimate_sec:Q", title="estimate (sec)"),
            alt.Tooltip("CI:N", title="95% CI"), alt.Tooltip("true_effect_sec:Q", title="truth (sec)"),
            alt.Tooltip("error_sec:Q", title="error (sec)")]
    base = alt.Chart(m)
    ci = base.mark_rule(color=BLUE, strokeWidth=2).encode(y=y, x=alt.X("ci95_low:Q"), x2="ci95_high:Q", tooltip=tips)
    est = base.mark_circle(color=BLUE, size=110, opacity=1).encode(
        y=y, x=alt.X("estimate_sec:Q", title="Effect on AHT (sec)"), tooltip=tips)
    tru = base.mark_tick(color=ORANGE, thickness=3, size=22).encode(y=y, x="true_effect_sec:Q", tooltip=tips)
    st.altair_chart(chart_style((ci + est + tru).properties(height=60 * len(m) + 40)), width="stretch")
    st.caption("Blue dot = estimate, blue line = 95% CI, orange tick = true effect. "
               "A/B and CUPED target the agent-level truth; the other methods target the pilot-center truth.")
    st.dataframe(data["methods"].drop(columns=["p_value"]), hide_index=True, width="stretch")

# ---------------------------------------------------------------- Pilot explorer
with tab_explore:
    cw = center_weekly()
    left, right = st.columns([1, 3])
    with left:
        metric = st.radio("Metric", ["AHT (sec)", "CSAT (% satisfied)"])
        col = "aht_sec" if metric.startswith("AHT") else "csat"
        centers = sorted(cw.center_id.unique())
        pilots = sorted(cw[cw.pilot].center_id.unique())
        pick = st.selectbox("Highlight a center", ["(none)"] + centers,
                            help=f"Pilot centers: {', '.join(pilots)}")
        index_it = st.toggle("Show change vs. each group's pre-launch average", value=False,
                             help="Removes the level gap so you can see the parallel-trends idea")
    g = cw.assign(group=np.where(cw.pilot, "Pilot centers (10)", "Other centers (30)"))
    avg = g.groupby(["group", "week"], as_index=False)[col].mean()
    if col == "csat":
        avg[col] *= 100
    if index_it:
        pre_mean = avg[avg.week < CFG.PILOT_START_WEEK].groupby("group")[col].mean()
        avg[col] = avg[col] - avg.group.map(pre_mean)
    ytitle = ("Change vs. pre-launch average, " if index_it else "") + metric
    lines = alt.Chart(avg).mark_line(strokeWidth=2).encode(
        x=alt.X("week:Q", title="Week"), y=alt.Y(f"{col}:Q", title=ytitle, scale=alt.Scale(zero=False)),
        color=alt.Color("group:N", scale=alt.Scale(domain=["Pilot centers (10)", "Other centers (30)"],
                                                   range=[BLUE, ORANGE]), title=None),
        tooltip=["group:N", "week:Q", alt.Tooltip(f"{col}:Q", format=".2f", title=metric)])
    pts = lines.mark_circle(size=60, opacity=0).encode(opacity=alt.value(0))   # wider hover targets
    launch = alt.Chart(pd.DataFrame({"week": [CFG.PILOT_START_WEEK - 0.5]})).mark_rule(
        color=MUTED, strokeDash=[4, 4]).encode(x="week:Q")
    layers = lines + pts + launch
    if pick != "(none)" and not index_it:
        one = cw[cw.center_id == pick].assign(v=lambda d: d[col] * (100 if col == "csat" else 1))
        layers += alt.Chart(one).mark_line(color=TEXT, strokeWidth=1.2, strokeDash=[2, 2]).encode(
            x="week:Q", y="v:Q", tooltip=["center_id:N", "week:Q", alt.Tooltip("v:Q", format=".2f", title=metric)])
    with right:
        st.altair_chart(chart_style(layers.properties(height=420)), width="stretch")
        st.caption(f"Dashed vertical line = pilot launch (week {CFG.PILOT_START_WEEK}). "
                   + ("Dotted black line = the highlighted center." if pick != "(none)" and not index_it else ""))

# ---------------------------------------------------------------- Power planner
with tab_power:
    st.subheader("How many agents does an A/B test need?")
    st.caption("Same power formula as Steps 2-3. Defaults come from the simulated A/B test.")
    s2, s3 = k["step02"], k["step03"]
    a, b, c = st.columns(3)
    effect_pct = a.slider("Expected effect on AHT (%)", 1.0, 15.0, 5.0, 0.5)
    baseline = a.number_input("Baseline AHT (sec)", 100.0, 3000.0, round(s2["mean_control_sec"], 1))
    sd = b.number_input("SD of agent AHT (sec)", 1.0, 1000.0, round(s2["sd_sec"], 1))
    n = b.slider("Agents per arm", 5, 500, int(s2["n_per_arm"]))
    rho = c.slider("CUPED: correlation with pre-period AHT", 0.0, 0.99, round(s3["rho_within"], 2), 0.01)
    alpha = c.select_slider("Significance level", [0.01, 0.05, 0.10], value=0.05)
    effect = effect_pct / 100 * baseline
    sd_cuped = sd * np.sqrt(1 - rho ** 2)
    raw, cup = power_analysis(effect, sd, n, alpha), power_analysis(effect, sd_cuped, n, alpha)
    fmt_pw = lambda p: ">99.9%" if p >= 0.999 else f"{p:.1%}"     # power is never exactly 100%
    m1, m2, m3 = st.columns(3)
    m1.metric("Power: plain t-test", fmt_pw(raw["power"]), help=f"Chance of p < {alpha} if the effect is {effect:.1f} sec")
    m1.metric("Power: with CUPED", fmt_pw(cup["power"]))
    m2.metric("Agents per arm for 80% power", f"{raw['n_per_arm_needed']}", help="Plain t-test")
    m2.metric("... with CUPED", f"{cup['n_per_arm_needed']}")
    m3.metric("Smallest detectable effect (80% power)", f"{raw['mde']:.1f} sec")
    m3.metric("... with CUPED", f"{cup['mde']:.1f} sec")
    grid = np.unique(np.linspace(5, 500, 100).astype(int))
    curve = pd.DataFrame([{"agents per arm": int(x), "design": lab, "power": two_sided_power(effect / s, int(x), alpha)}
                          for x in grid for lab, s in [("Plain t-test", sd), ("With CUPED", sd_cuped)]])
    pc = alt.Chart(curve).mark_line(strokeWidth=2).encode(
        x=alt.X("agents per arm:Q"), y=alt.Y("power:Q", title="Power", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("design:N", scale=alt.Scale(domain=["Plain t-test", "With CUPED"], range=[ORANGE, BLUE]), title=None),
        tooltip=["design:N", "agents per arm:Q", alt.Tooltip("power:Q", format=".1%")])
    target = alt.Chart(pd.DataFrame({"p": [0.8]})).mark_rule(color=MUTED, strokeDash=[4, 4]).encode(y="p:Q")
    now = alt.Chart(pd.DataFrame({"n": [n]})).mark_rule(color=TEXT, strokeWidth=1).encode(x="n:Q")
    st.altair_chart(chart_style((pc + target + now).properties(height=360)), width="stretch")
    st.caption("Dashed line = 80% power target; solid vertical line = the agents per arm chosen above.")

# ---------------------------------------------------------------- Real-data checks
with tab_real:
    s7, s8, s9 = k["step07"], k["step08"], k["step09"]
    st.markdown("Each method run on a well-known public dataset and compared with the published result.")
    with st.expander("Cookie Cats mobile game: A/B test with bootstrap (Step 7)", expanded=True):
        st.markdown(f"{s7['n_players']:,} players. Sample-ratio check p = {s7['srm_p']:.4f}.")
        table("07_cookie_cats.csv")
        table("07_cookie_cats_vs_published.csv")
        figure("07_cookie_cats_bootstrap.png")
    with st.expander("Card & Krueger (1994), New Jersey minimum wage: difference-in-differences (Step 8)"):
        st.markdown(f"DiD **{s8['did_balanced']:+.2f} FTE per store** (SE {s8['did_balanced_se']:.2f}); "
                    f"{s8['t3_est_match']} of {s8['t3_cells']} Table 3 estimates match the paper to 2 decimals.")
        figure("08_card_krueger_did.png")
        table("08_card_krueger_table3_vs_published.csv")
        table("08_card_krueger_table4_vs_published.csv")
    with st.expander("California Proposition 99 (Abadie et al. 2010): synthetic control (Step 9)"):
        st.markdown(f"Average effect 1989-2000 **{s9['avg_gap']:.1f} packs per person per year** "
                    f"({s9['avg_pct']:.1f}%); placebo p = {s9['rank']}/39.")
        figure("09_prop99_synth.png")
        figure("09_prop99_placebos.png")
        table("09_prop99_weights.csv")
        table("09_prop99_vs_published.csv")
