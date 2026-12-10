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
