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

from dataclasses import dataclass, field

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
    diagnostics: dict = field(default_factory=dict, compare=False)

    def as_dict(self) -> dict:
        return dict(alpha1=self.alpha1, beta1=self.beta1, alpha2=self.alpha2, beta2=self.beta2, p=self.p,
                    **self.diagnostics)

    @property
    def at_boundary(self) -> bool:
        """True when one component has collapsed (shape near 0 or weight near
        0 or 1). With zero-truncated counts the likelihood can peak there:
        the collapsed component becomes a log-series shape that absorbs the
        excess of single-report pairs. Report it and check sensitivity."""
        return min(self.alpha1, self.alpha2) < 1e-3 or not (1e-3 < self.p < 1 - 1e-3)


def _log_negbin(n, e, alpha, beta):
    """log P(N = n) when N ~ Poisson(lambda * e), lambda ~ Gamma(alpha, rate=beta)."""
    return (special.gammaln(alpha + n) - special.gammaln(alpha) - special.gammaln(n + 1)
            + alpha * np.log(beta / (beta + e)) + n * np.log(e / (beta + e)))


def squash(n: np.ndarray, e: np.ndarray, bin_size: int = 50, keep_pts: int = 100
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Data squashing for the prior fit (DuMouchel et al. 2001; the same
    scheme as openEBGM::squashData). Within each count n, the keep_pts
    pairs with the largest expected count stay as they are and the rest are
    averaged in bins of bin_size consecutive expected counts, each weighted
    by its size. The prior is then fitted on far fewer points; EBGM and EB05
    are still computed for every pair. Returns (n, e, weight)."""
    n = np.asarray(n, float)
    e = np.asarray(e, float)
    order = np.lexsort((e, n))
    n, e = n[order], e[order]
    cuts = np.flatnonzero(np.diff(n)) + 1
    out_n, out_e, out_w = [], [], []
    for s, t in zip(np.r_[0, cuts], np.r_[cuts, len(n)]):
        en = e[s:t]
        if len(en) <= keep_pts:
            out_n.append(np.full(len(en), n[s])); out_e.append(en); out_w.append(np.ones(len(en)))
            continue
        rest, raw = en[:-keep_pts], en[-keep_pts:]
        idx = np.arange(len(rest)) // bin_size
        w = np.bincount(idx).astype(float)
        out_n += [np.full(len(w), n[s]), np.full(keep_pts, n[s])]
        out_e += [np.bincount(idx, weights=rest) / w, raw]
        out_w += [w, np.ones(keep_pts)]
    return np.concatenate(out_n), np.concatenate(out_e), np.concatenate(out_w)


_STARTS = ((0.2, 0.1, 2.0, 4.0, 1 / 3),   # TRACE default
           (0.2, 0.06, 1.4, 1.8, 0.1),    # DuMouchel (1999) FDA estimates
           (1e-3, 1.0, 0.5, 0.5, 0.9))    # near the log-series boundary
FREE_FIT = ((1e-8, 1e4), (1e-6, 1 - 1e-6))  # box for the free fit (keeps the optimiser finite)
BOUNDED_FIT = ((0.05, 100.0), (0.01, 0.99))  # sensitivity fit, away from the boundary
COARSE_SQUASH = (50, 100)  # (bin_size, keep_pts): fast, finds the basins
FINE_SQUASH = (5, 200)     # close to the full-data likelihood; used to choose and polish


def _negll(n, e, w):
    def f(theta):
        a1, b1, a2, b2 = np.exp(theta[:4])
        p = special.expit(theta[4])
        log_f = np.logaddexp(np.log(p) + _log_negbin(n, e, a1, b1), np.log1p(-p) + _log_negbin(n, e, a2, b2))
        log_f0 = np.logaddexp(np.log(p) + _log_negbin(0, e, a1, b1), np.log1p(-p) + _log_negbin(0, e, a2, b2))
        return -np.sum(w * (log_f - np.log1p(-np.exp(np.minimum(log_f0, -1e-12)))))
    return f


def _box(bounds):
    (lo, hi), (plo, phi) = bounds
    return [(np.log(lo), np.log(hi))] * 4 + [(special.logit(plo), special.logit(phi))]


def fit_mgps_prior(n: np.ndarray, e: np.ndarray, starts=_STARTS, use_squash: bool = True,
                   bounds: tuple[tuple[float, float], tuple[float, float]] = FREE_FIT,
                   polish: int = 2) -> GammaMixturePrior:
    """Fit the two-gamma mixture prior by maximum likelihood.

    Only pairs with n >= 1 are in the count table, so the likelihood is
    truncated at zero, as in DuMouchel (1999). Two stages:

    1. From each start, L-BFGS-B on coarsely squashed data (DuMouchel et al.
       2001). This is fast and finds the basins.
    2. The `polish` best candidates, ranked on finely squashed data, are
       refined on that fine squash and the best is kept.

    Stage 2 matters: on 650k-pair synthetic tables, coarse squashing alone
    picked the wrong optimum (full-data -log L worse by about 270), while
    the fine squash stays within about 10 of a full-data fit at a fifth of
    its cost. `bounds` = ((shape/rate min, max), (p min, max)) is the box;
    pass BOUNDED_FIT for the sensitivity check run when the free fit lands
    on a boundary."""
    n = np.asarray(n, float)
    e = np.asarray(e, float)
    box = _box(bounds)
    lo, hi = np.array(box).T
    if use_squash:
        coarse, fine = squash(n, e, *COARSE_SQUASH), squash(n, e, *FINE_SQUASH)
    else:
        coarse = fine = (n, e, np.ones(len(n)))
    g, h = _negll(*coarse), _negll(*fine)
    cands = []
    for st in starts:
        x0 = np.clip(np.r_[np.log(st[:4]), special.logit(st[4])], lo, hi)
        cands.append(optimize.minimize(g, x0, method="L-BFGS-B", bounds=box).x)
    cands.sort(key=h)
    best = min((optimize.minimize(h, x, method="L-BFGS-B", bounds=box, options={"maxiter": 200})
                for x in cands[:max(1, polish)]), key=lambda r: r.fun)
    a1, b1, a2, b2 = np.exp(best.x[:4])
    return GammaMixturePrior(a1, b1, a2, b2, float(special.expit(best.x[4])),
                             {"neg_log_lik": float(best.fun), "fit_points": int(len(fine[0])),
                              "pairs": int(len(n)), "constrained": bounds != FREE_FIT})


def ebgm(df: pd.DataFrame, prior: GammaMixturePrior | None = None,
         quantile: float = 0.05, sensitivity: bool = True) -> tuple[pd.DataFrame, GammaMixturePrior]:
    """EBGM and EB05 for every pair. Fits the prior on df unless one is given
    (pass the prior fitted at an earlier cutoff to keep runs comparable).
    If the fitted prior sits on a boundary and `sensitivity` is on, a second
    fit inside BOUNDED_FIT is run and the Spearman correlation of the two EB05
    rankings is stored in the prior's diagnostics."""
    a, b, c, d = two_by_two(df)
    n_tot = a + b + c + d
    e = (a + b) * (a + c) / n_tot
    if prior is None:
        prior = fit_mgps_prior(a, e)
        if sensitivity and prior.at_boundary:
            # Sensitivity: refit away from the boundary and compare EB05 ranks.
            alt = fit_mgps_prior(a, e, bounds=BOUNDED_FIT)
            r = stats.spearmanr(_eb05(a, e, prior), _eb05(a, e, alt)).statistic
            prior.diagnostics.update(at_boundary=True, bounded_fit=alt.as_dict(), eb05_spearman_vs_bounded=float(r))
    gm, eb05 = _posterior(a, e, prior, quantile)
    out = pd.DataFrame({"ebgm": gm, "eb05": eb05, "eb_signal": eb05 >= 2}, index=df.index)
    return out, prior



def _eb05(a, e, prior):
    return _posterior(np.asarray(a, float), np.asarray(e, float), prior, 0.05)[1]


def _posterior(a, e, pr: GammaMixturePrior, quantile: float):
    """EBGM (geometric mean of the posterior) and its lower quantile."""
    l1 = np.log(pr.p) + _log_negbin(a, e, pr.alpha1, pr.beta1)
    l2 = np.log1p(-pr.p) + _log_negbin(a, e, pr.alpha2, pr.beta2)
    q = np.exp(l1 - np.logaddexp(l1, l2))  # posterior weight of component 1
    s1a, s1b = pr.alpha1 + a, pr.beta1 + e
    s2a, s2b = pr.alpha2 + a, pr.beta2 + e
    e_log = q * (special.digamma(s1a) - np.log(s1b)) + (1 - q) * (special.digamma(s2a) - np.log(s2b))
    gm = np.exp(e_log)

    return gm, _mixture_quantile(q, s1a, s1b, s2a, s2b, quantile)


def _mixture_quantile(q, s1a, s1b, s2a, s2b, quantile, tol=1e-12, max_iter=60):
    """Quantile of q*Gamma(s1a, rate s1b) + (1-q)*Gamma(s2a, rate s2b).

    It lies between the two components' own quantiles (exact, from
    gammaincinv). Safeguarded Newton on log x inside that bracket: a Newton
    step that leaves the bracket is replaced by a bisection step, so every
    element converges. Only unconverged elements are updated each round."""
    q, s1a, s1b, s2a, s2b = np.broadcast_arrays(*(np.asarray(v, float) for v in (q, s1a, s1b, s2a, s2b)))
    tiny = np.finfo(float).tiny
    k1 = np.maximum(special.gammaincinv(s1a, quantile) / s1b, tiny)
    k2 = np.maximum(special.gammaincinv(s2a, quantile) / s2b, tiny)
    lo, hi = np.log(np.minimum(k1, k2)), np.log(np.maximum(k1, k2))
    u = np.log(q * k1 + (1 - q) * k2)
    act = np.flatnonzero(hi - lo > tol)
    for _ in range(max_iter):
        if act.size == 0:
            break
        qa, a1, b1, a2, b2, ua = q[act], s1a[act], s1b[act], s2a[act], s2b[act], u[act]
        x = np.exp(ua)
        g = qa * special.gammainc(a1, x * b1) + (1 - qa) * special.gammainc(a2, x * b2) - quantile
        la = np.where(g < 0, ua, lo[act])
        ha = np.where(g > 0, ua, hi[act])
        # d/du of the CDF at x = e^u is x * pdf(x).
        dg = (qa * np.exp(a1 * np.log(x * b1) - x * b1 - special.gammaln(a1))
              + (1 - qa) * np.exp(a2 * np.log(x * b2) - x * b2 - special.gammaln(a2)))
        with np.errstate(divide="ignore", invalid="ignore"):
            step = ua - g / dg
        bad = ~np.isfinite(step) | (step <= la) | (step >= ha)
        new = np.where(bad, (la + ha) / 2, step)
        done = (np.abs(g) < tol) | (ha - la < tol) | (np.abs(new - ua) < tol)
        u[act] = np.where(np.abs(g) < tol, ua, new)
        lo[act], hi[act] = la, ha
        act = act[~done]
    return np.exp(u)


SCORE_COLUMNS = {
    # method -> (ranking column, signal column). Ranking uses the conservative
    # bound where one exists, which is how these methods are usually ranked.
    "prr": ("prr_rank", "prr_signal"),
    "ror": ("ror_lower", "ror_signal"),
    "bcpnn": ("ic025", "ic_signal"),
    "ebgm": ("eb05", "eb_signal"),
}


def score_all(counts: pd.DataFrame, prior: GammaMixturePrior | None = None,
              sensitivity: bool = True) -> tuple[pd.DataFrame, GammaMixturePrior]:
    eb, prior = ebgm(counts, prior, sensitivity=sensitivity)
    out = pd.concat([counts, prr(counts), ror(counts), bcpnn(counts), eb], axis=1)
    # PRR ranking: pairs below a = 3 cannot signal under Evans, so they rank last.
    out["prr_rank"] = np.where(out["a"] >= 3, out["prr"], -np.inf)
    return out, prior
