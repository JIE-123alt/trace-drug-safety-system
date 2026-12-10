"""Classical disproportionality statistics: the baselines TRACE must beat.

All four work on the same 2x2 table per drug-event pair:

                 event    not event
    drug           a          b
    not drug       c          d

Formulas and thresholds follow the standard references; check each against
the methodological review you fetch before you cite it (see README):

* PRR (Evans et al. 2001): (a/(a+b)) / (c/(c+d)); signal if PRR >= 2,
  Yates chi-square >= 4 and a >= 3.
* ROR (van Puijenbroek et al. 2002): (a*d)/(b*c) with a 95% CI on the log
  scale; signal if the lower bound > 1 (and a >= 3 here, for parity).
* BCPNN information component (Bate et al. 1998; shrinkage and credibility
  interval approximation from Noren et al. 2013):
  IC = log2((a + 0.5) / (E + 0.5)), E = (a+b)(a+c)/N, signal if IC025 > 0.
* MGPS empirical Bayes geometric mean (DuMouchel 1999): fit a two-gamma
  prior to all pairs, report EBGM and its 5th percentile EB05; signal if
  EB05 >= 2.

Every score here is deterministic: the same counts always give the same
numbers. The agent gets these as tools; it never recomputes them itself.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, special, stats


def two_by_two(df: pd.DataFrame) -> tuple[np.ndarray, ...]:
    a = df["a"].to_numpy(float)
    b = df["n_drug"].to_numpy(float) - a
    c = df["n_event"].to_numpy(float) - a
    d = df["N"].to_numpy(float) - a - b - c
    if (np.minimum.reduce([a, b, c, d]) < 0).any():
        raise ValueError("Inconsistent counts: a cell of the 2x2 table is negative")
    return a, b, c, d


def prr(df: pd.DataFrame) -> pd.DataFrame:
    a, b, c, d = two_by_two(df)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = (a / (a + b)) / (c / (c + d))
        n = a + b + c + d
        # Yates-corrected chi-square for the 2x2 table
        chi2 = n * (np.abs(a * d - b * c) - n / 2) ** 2 / ((a + b) * (c + d) * (a + c) * (b + d))
    chi2 = np.where(np.abs(a * d - b * c) <= n / 2, 0.0, chi2)
    signal = (value >= 2) & (chi2 >= 4) & (a >= 3)
    return pd.DataFrame({"prr": value, "prr_chi2": chi2, "prr_signal": signal}, index=df.index)


def ror(df: pd.DataFrame, z: float = 1.96) -> pd.DataFrame:
    a, b, c, d = two_by_two(df)
    # Haldane correction only where a cell is zero, so finite values are unchanged.
    zero = (a == 0) | (b == 0) | (c == 0) | (d == 0)
    a2, b2, c2, d2 = (np.where(zero, x + 0.5, x) for x in (a, b, c, d))
    log_ror = np.log(a2 * d2 / (b2 * c2))
    se = np.sqrt(1 / a2 + 1 / b2 + 1 / c2 + 1 / d2)
    lower = np.exp(log_ror - z * se)
    return pd.DataFrame({
        "ror": np.exp(log_ror), "ror_lower": lower, "ror_upper": np.exp(log_ror + z * se),
        "ror_signal": (lower > 1) & (a >= 3),
    }, index=df.index)


def bcpnn(df: pd.DataFrame) -> pd.DataFrame:
    a, b, c, d = two_by_two(df)
    n = a + b + c + d
    expected = (a + b) * (a + c) / n
    ic = np.log2((a + 0.5) / (expected + 0.5))
    # Noren et al. 2013 closed-form approximation of the 2.5% credibility bound
    ic025 = ic - 3.3 * (a + 0.5) ** -0.5 - 2.0 * (a + 0.5) ** -1.5
    return pd.DataFrame({"ic": ic, "ic025": ic025, "expected": expected, "ic_signal": ic025 > 0}, index=df.index)


# ---------------------------------------------------------------- MGPS / EBGM
@dataclass
class GammaMixturePrior:
    alpha1: float
    beta1: float
    alpha2: float
    beta2: float
    p: float

    def as_dict(self) -> dict[str, float]:
        return dict(alpha1=self.alpha1, beta1=self.beta1, alpha2=self.alpha2, beta2=self.beta2, p=self.p)


def _log_negbin(n, e, alpha, beta):
    """log P(N = n) when N ~ Poisson(lambda * e), lambda ~ Gamma(alpha, rate=beta)."""
    return (special.gammaln(alpha + n) - special.gammaln(alpha) - special.gammaln(n + 1)
            + alpha * np.log(beta / (beta + e)) + n * np.log(e / (beta + e)))


def fit_mgps_prior(n: np.ndarray, e: np.ndarray,
                   start=(0.2, 0.1, 2.0, 4.0, 1 / 3)) -> GammaMixturePrior:
    """Fit the two-gamma mixture prior by maximum likelihood.

    Only pairs with n >= 1 are observed in the count table, so the
    likelihood is truncated at zero, as in DuMouchel (1999)."""
    n = np.asarray(n, float)
    e = np.asarray(e, float)

    def negll(theta):
        a1, b1, a2, b2 = np.exp(theta[:4])
        p = special.expit(theta[4])
        l1 = _log_negbin(n, e, a1, b1)
        l2 = _log_negbin(n, e, a2, b2)
        z1 = _log_negbin(0, e, a1, b1)
        z2 = _log_negbin(0, e, a2, b2)
        log_f = np.logaddexp(np.log(p) + l1, np.log1p(-p) + l2)
        log_f0 = np.logaddexp(np.log(p) + z1, np.log1p(-p) + z2)
        return -np.sum(log_f - np.log1p(-np.exp(np.minimum(log_f0, -1e-12))))

    x0 = np.r_[np.log(start[:4]), special.logit(start[4])]
    res = optimize.minimize(negll, x0, method="Nelder-Mead",
                            options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-6})
    res = optimize.minimize(negll, res.x, method="L-BFGS-B")
    a1, b1, a2, b2 = np.exp(res.x[:4])
    return GammaMixturePrior(a1, b1, a2, b2, float(special.expit(res.x[4])))


def ebgm(df: pd.DataFrame, prior: GammaMixturePrior | None = None,
         quantile: float = 0.05) -> tuple[pd.DataFrame, GammaMixturePrior]:
    """EBGM and EB05 for every pair. Fits the prior on df unless one is given
    (pass the prior fitted at an earlier cutoff to keep runs comparable)."""
    a, b, c, d = two_by_two(df)
    n_tot = a + b + c + d
    e = (a + b) * (a + c) / n_tot
    if prior is None:
        prior = fit_mgps_prior(a, e)
    pr = prior
    l1 = np.log(pr.p) + _log_negbin(a, e, pr.alpha1, pr.beta1)
    l2 = np.log1p(-pr.p) + _log_negbin(a, e, pr.alpha2, pr.beta2)
    q = np.exp(l1 - np.logaddexp(l1, l2))  # posterior weight of component 1
    s1a, s1b = pr.alpha1 + a, pr.beta1 + e
    s2a, s2b = pr.alpha2 + a, pr.beta2 + e
    e_log = q * (special.digamma(s1a) - np.log(s1b)) + (1 - q) * (special.digamma(s2a) - np.log(s2b))
    gm = np.exp(e_log)

    # 5th percentile of the two-gamma posterior mixture, by vectorised bisection.
    def cdf(x):
        return q * stats.gamma.cdf(x, s1a, scale=1 / s1b) + (1 - q) * stats.gamma.cdf(x, s2a, scale=1 / s2b)

    lo = np.full_like(gm, 1e-8)
    hi = np.maximum(gm, 1.0) * 10
    while (cdf(hi) < quantile).any():
        hi = np.where(cdf(hi) < quantile, hi * 10, hi)
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        below = cdf(mid) < quantile
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    eb05 = np.sqrt(lo * hi)
    out = pd.DataFrame({"ebgm": gm, "eb05": eb05, "eb_signal": eb05 >= 2}, index=df.index)
    return out, prior


SCORE_COLUMNS = {
    # method -> (ranking column, signal column). Ranking uses the conservative
    # bound where one exists, which is how these methods are usually ranked.
    "prr": ("prr_rank", "prr_signal"),
    "ror": ("ror_lower", "ror_signal"),
    "bcpnn": ("ic025", "ic_signal"),
    "ebgm": ("eb05", "eb_signal"),
}


def score_all(counts: pd.DataFrame, prior: GammaMixturePrior | None = None
              ) -> tuple[pd.DataFrame, GammaMixturePrior]:
    eb, prior = ebgm(counts, prior)
    out = pd.concat([counts, prr(counts), ror(counts), bcpnn(counts), eb], axis=1)
    # PRR ranking: pairs below a = 3 cannot signal under Evans, so they rank last.
    out["prr_rank"] = np.where(out["a"] >= 3, out["prr"], -np.inf)
    return out, prior
