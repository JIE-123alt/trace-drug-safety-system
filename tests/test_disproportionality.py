import math

import numpy as np
import pandas as pd
import pytest

from trace_pv import disproportionality as dp


@pytest.fixture
def table():
    # a=10, b=90, c=100, d=9800 -> N=10000
    return pd.DataFrame({"a": [10], "n_drug": [100], "n_event": [110], "N": [10000]})


def test_prr_by_hand(table):
    r = dp.prr(table).iloc[0]
    assert r["prr"] == pytest.approx((10 / 100) / (100 / 9900))
    assert bool(r["prr_signal"])


def test_ror_and_ci_by_hand(table):
    r = dp.ror(table).iloc[0]
    assert r["ror"] == pytest.approx(10 * 9800 / (90 * 100))
    se = math.sqrt(1 / 10 + 1 / 90 + 1 / 100 + 1 / 9800)
    assert r["ror_lower"] == pytest.approx(math.exp(math.log(10 * 9800 / 9000) - 1.96 * se))


def test_bcpnn_by_hand(table):
    r = dp.bcpnn(table).iloc[0]
    e = 100 * 110 / 10000
    assert r["ic"] == pytest.approx(math.log2(10.5 / (e + 0.5)))
    assert r["ic025"] < r["ic"]


def test_negative_cells_are_rejected():
    bad = pd.DataFrame({"a": [5], "n_drug": [3], "n_event": [10], "N": [100]})
    with pytest.raises(ValueError):
        dp.prr(bad)


def simulated_counts(n_pairs=4000, seed=1):
    rng = np.random.default_rng(seed)
    e = rng.gamma(0.5, 2.0, n_pairs)
    true_rr = np.where(rng.random(n_pairs) < 0.1, rng.gamma(8, 0.5, n_pairs), rng.gamma(20, 0.05, n_pairs))
    a = rng.poisson(true_rr * e)
    keep = a > 0
    return a[keep], e[keep]


def test_ebgm_shrinks_small_counts_and_trusts_large_ones():
    a, e = simulated_counts()
    prior = dp.fit_mgps_prior(a, e)
    assert 0 < prior.p < 1
    N = 10_000_000
    # Three pairs with the same raw ratio of 50 but more and more data:
    # E = n_drug * n_event / N = 0.1, 1 and 100.
    rows = pd.DataFrame({"a": [5, 50, 5000], "n_drug": [1000, 10_000, 100_000],
                         "n_event": [1000, 1000, 10_000], "N": [N, N, N]})
    out, _ = dp.ebgm(rows, prior)
    g = out["ebgm"].to_numpy()
    assert (g > 1).all() and (g < 50).all()      # shrunk towards 1, never past the raw ratio
    assert g[0] < g[1] < g[2]                    # more evidence, less shrinkage
    assert g[2] > 0.75 * 50
    assert (out["eb05"] < out["ebgm"]).all()


def test_score_all_columns_present():
    a, e = simulated_counts(800)
    N = 1_000_000
    n_drug = np.full(len(a), 2000)
    n_event = np.maximum(np.round(e * N / 2000).astype(int), a)
    df = pd.DataFrame({"a": a, "n_drug": np.maximum(n_drug, a), "n_event": n_event, "N": N})
    out, prior = dp.score_all(df)
    for col, sig in dp.SCORE_COLUMNS.values():
        assert col in out and sig in out
    assert np.isneginf(out.loc[out["a"] < 3, "prr_rank"]).all()


def test_mixture_quantile_matches_root_finding():
    from scipy import optimize, special, stats
    rng = np.random.default_rng(7)
    q = np.r_[0.0, 1.0, 1e-20, 1 - 1e-12, rng.random(40)]
    s1a = np.r_[1.0, 2.0, 5e3, 1.0, rng.gamma(1, 50, 40) + 1]
    s2a = np.r_[3.0, 1e4, 2.0, 40.0, rng.gamma(1, 50, 40) + 1]
    s1b, s2b = rng.gamma(2, 1, q.size) + 0.01, rng.gamma(2, 50, q.size) + 0.01
    got = dp._mixture_quantile(q, s1a, s1b, s2a, s2b, 0.05)
    for i in range(q.size):
        def f(x):
            return (q[i] * special.gammainc(s1a[i], x * s1b[i])
                    + (1 - q[i]) * special.gammainc(s2a[i], x * s2b[i]) - 0.05)
        want = optimize.brentq(f, 1e-12, 1e7, xtol=1e-14, rtol=1e-13)
        assert got[i] == pytest.approx(want, rel=1e-8)


def test_two_stage_fit_reaches_the_full_data_optimum():
    # Large enough that squashing actually merges points (many pairs per count).
    rng = np.random.default_rng(3)
    e = rng.gamma(0.6, 3.0, 60_000)
    lam = np.where(rng.random(e.size) < 0.85, rng.gamma(0.5, 2.0, e.size), rng.gamma(4.0, 1.0, e.size))
    a = rng.poisson(lam * e)
    a, e = a[a > 0].astype(float), e[a > 0]
    fast = dp.fit_mgps_prior(a, e)
    full = dp.fit_mgps_prior(a, e, use_squash=False)
    assert fast.diagnostics["fit_points"] < a.size / 2

    def full_negll(pr):
        theta = np.r_[np.log([pr.alpha1, pr.beta1, pr.alpha2, pr.beta2]), np.log(pr.p / (1 - pr.p))]
        return dp._negll(a, e, np.ones(a.size))(theta)
    assert full_negll(fast) - full_negll(full) < 2.0


def test_boundary_prior_triggers_sensitivity_fit(monkeypatch):
    a, e = simulated_counts(800)
    N = 1_000_000
    df = pd.DataFrame({"a": a, "n_drug": np.maximum(2000, a), "n_event": np.maximum(np.round(e * N / 2000), a), "N": N})
    calls = []

    def fake_fit(n, e, bounds=dp.FREE_FIT, **kw):
        calls.append(bounds)
        if bounds == dp.FREE_FIT:
            return dp.GammaMixturePrior(1e-8, 1e-3, 0.5, 0.6, 0.999999)
        return dp.GammaMixturePrior(0.2, 0.1, 2.0, 4.0, 0.3)
    monkeypatch.setattr(dp, "fit_mgps_prior", fake_fit)
    _, prior = dp.ebgm(df)
    assert calls == [dp.FREE_FIT, dp.BOUNDED_FIT]
    assert prior.at_boundary and -1 <= prior.diagnostics["eb05_spearman_vs_bounded"] <= 1
    calls.clear()
    _, prior = dp.ebgm(df, sensitivity=False)
    assert calls == [dp.FREE_FIT] and "eb05_spearman_vs_bounded" not in prior.diagnostics
