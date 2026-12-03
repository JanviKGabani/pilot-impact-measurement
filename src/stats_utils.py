"""Reusable statistics: two-sample comparison with a CI, power / sample size, permutation test."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats
from statsmodels.stats.power import TTestIndPower


@dataclass
class TwoSampleResult:
    mean_treatment: float
    mean_control: float
    diff: float            # treatment - control
    se: float
    df: float
    ci_low: float
    ci_high: float
    t_stat: float
    p_value: float
    n_treatment: int
    n_control: int

    def as_dict(self) -> dict:
        return asdict(self)


def welch_test(treatment: np.ndarray, control: np.ndarray, alpha: float = 0.05) -> TwoSampleResult:
    """Welch's two-sample t-test (does not assume equal variances) with a (1-alpha) CI.

    diff = mean(T) - mean(C);  SE = sqrt(var_T/n_T + var_C/n_C)
    df from the Welch-Satterthwaite formula; CI = diff +/- t_crit * SE.
    """
    t, c = np.asarray(treatment, float), np.asarray(control, float)
    nt, nc = len(t), len(c)
    vt, vc = t.var(ddof=1) / nt, c.var(ddof=1) / nc
    se = np.sqrt(vt + vc)
    df = (vt + vc) ** 2 / (vt**2 / (nt - 1) + vc**2 / (nc - 1))
    diff = t.mean() - c.mean()
    t_crit = stats.t.ppf(1 - alpha / 2, df)
    res = stats.ttest_ind(t, c, equal_var=False)   # same t and p as the manual formula
    return TwoSampleResult(t.mean(), c.mean(), diff, se, df, diff - t_crit * se, diff + t_crit * se,
                           float(res.statistic), float(res.pvalue), nt, nc)


def pooled_sd(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2)))


def two_sided_power(d: float, n_per_arm: int, alpha: float = 0.05) -> float:
    """Power of a two-sided, equal-n two-sample t-test, from the noncentral t distribution.

    Some SciPy versions return NaN for the noncentral t when power is extremely close to 1
    (this happened in Colab), so fall back to the normal approximation in that case.
    """
    df = 2 * n_per_arm - 2
    nc = d * np.sqrt(n_per_arm / 2)                  # noncentrality parameter
    t_crit = stats.t.ppf(1 - alpha / 2, df)
    power = stats.nct.sf(t_crit, df, nc) + stats.nct.cdf(-t_crit, df, nc)
    if not np.isfinite(power):
        z = stats.norm.ppf(1 - alpha / 2)
        power = stats.norm.sf(z - nc) + stats.norm.cdf(-z - nc)
    return float(power)


def power_analysis(effect_abs: float, sd: float, n_per_arm: int, alpha: float = 0.05, target_power: float = 0.80) -> dict:
    """Design-based power for a two-sided two-sample t-test.

    - power: chance of a significant result if the true effect is `effect_abs`, with n_per_arm per group
    - n_per_arm_needed: agents per group needed to reach `target_power` for that effect
    - mde: minimum detectable effect (same units as sd) at `target_power` with the current n
    """
    d = abs(effect_abs) / sd                         # standardized effect (Cohen's d)
    analysis = TTestIndPower()
    power = two_sided_power(d, n_per_arm, alpha)
    n_needed = analysis.solve_power(effect_size=d, power=target_power, alpha=alpha, ratio=1.0, alternative="two-sided")
    d_mde = analysis.solve_power(nobs1=n_per_arm, power=target_power, alpha=alpha, ratio=1.0, alternative="two-sided")
    return {"cohens_d": d, "power": float(power), "n_per_arm_needed": int(np.ceil(n_needed)),
            "mde": float(d_mde * sd), "alpha": alpha, "target_power": target_power}


def permutation_test(treatment: np.ndarray, control: np.ndarray, n_perm: int, rng: np.random.Generator) -> float:
    """Randomization inference: re-shuffle the group labels many times and ask how often a
    difference at least as large as the observed one appears by chance alone. Two-sided p-value."""
    t, c = np.asarray(treatment, float), np.asarray(control, float)
    pooled, nt = np.concatenate([t, c]), len(t)
    observed = t.mean() - c.mean()
    diffs = np.empty(n_perm)
    for i in range(n_perm):
        perm = rng.permutation(pooled)
        diffs[i] = perm[:nt].mean() - perm[nt:].mean()
    return float((np.sum(np.abs(diffs) >= abs(observed)) + 1) / (n_perm + 1))
