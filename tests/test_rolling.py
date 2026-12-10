import numpy as np
import pandas as pd
import pytest

from trace_pv import rolling


def flags():
    d = pd.Timestamp
    rows = [
        # pair P flagged by PRR in 2019Q4 and by EBGM only in 2021Q4
        ("A", "p", d("2019-12-31"), True, True, True, False),
        ("A", "p", d("2021-12-31"), True, True, True, True),
        # pair Q flagged by everyone only after its label date
        ("A", "q", d("2022-06-30"), True, True, True, True),
        # pair R flagged early but never labelled
        ("A", "r", d("2019-03-31"), True, False, False, False),
    ]
    return pd.DataFrame(rows, columns=["drug_key", "event", "cutoff",
                                       "prr_signal", "ror_signal", "ic_signal", "eb_signal"])


def reference():
    d = pd.Timestamp
    return pd.DataFrame([
        ("A", "p", d("2021-06-30"), "post_approval"),
        ("A", "q", d("2021-06-30"), "post_approval"),
        ("A", "s", d("2021-01-31"), "post_approval"),   # never flagged
        ("A", "old", d("2015-01-01"), "post_approval"),  # before the window
    ], columns=["drug_key", "event", "date_added", "status"])


def test_first_flags_per_method():
    f = rolling.first_flags(flags()).set_index(["method", "event"])["first_flag_date"]
    assert f[("prr", "p")] == pd.Timestamp("2019-12-31")
    assert f[("ebgm", "p")] == pd.Timestamp("2021-12-31")
    assert ("ebgm", "r") not in f.index


def test_lead_time_summary():
    first = rolling.first_flags(flags())
    summary, detail = rolling.lead_time_summary(first, reference(), pd.Timestamp("2018-12-31"), pd.Timestamp("2023-12-31"))
    s = summary.set_index("method")
    assert s.loc["prr", "positives"] == 3
    assert s.loc["prr", "flagged_before_label"] == 1
    assert s.loc["prr", "median_lead_months"] == pytest.approx(547 / 30.44)
    assert s.loc["prr", "flagged_only_after_label"] == 1 and s.loc["prr", "never_flagged"] == 1
    assert s.loc["ebgm", "flagged_before_label"] == 0


def test_unconfirmed_burden_counts_unlabelled_flags():
    b = rolling.unconfirmed_flag_burden(rolling.first_flags(flags()), reference()).set_index("method")
    assert b.loc["prr", "flags"] == 3 and b.loc["prr", "never_labelled"] == 1


def test_runner_on_synthetic_quarters(tiny_aems, monkeypatch):
    from tests.test_aems import ingest_all
    from trace_pv.counts import build_drug_key_table
    import duckdb
    ingest_all(tiny_aems)
    keys = build_drug_key_table(tiny_aems / "interim", None, None, duckdb.connect())
    ref = reference().assign(drug_key="ATORVASTATIN")
    out = rolling.run(tiny_aems / "interim", "2020Q1", "2020Q2", keys, None, ref, 2, tiny_aems / "out",
                      progress=lambda *_: None)
    assert set(out["method"]) == {"prr", "ror", "bcpnn", "ebgm"}
    assert (tiny_aems / "out" / "lead_time_summary.csv").exists()
    again = rolling.run(tiny_aems / "interim", "2020Q1", "2020Q2", None, None, ref, 2, tiny_aems / "out",
                        from_saved=True, progress=lambda *_: None)
    pd.testing.assert_frame_equal(out, again)


def test_prior_is_refitted_on_schedule_and_never_from_later_data(tiny_aems, monkeypatch):
    from tests.test_aems import ingest_all
    from trace_pv.counts import build_drug_key_table
    from trace_pv import disproportionality as dp
    from trace_pv.aems import quarter_range
    import duckdb
    ingest_all(tiny_aems)
    keys = build_drug_key_table(tiny_aems / "interim", None, None, duckdb.connect())
    seen = []
    real = dp.fit_mgps_prior

    def spy(n, e, **kw):
        seen.append(int(np.sum(n)))
        return real(n, e, **kw)
    monkeypatch.setattr(dp, "fit_mgps_prior", spy)
    quarters = quarter_range("2020Q1", "2020Q2")
    for every, fits in [(1, 2), (4, 1)]:
        seen.clear()
        priors = []
        rolling.flags_by_cutoff(tiny_aems / "interim", quarters, keys, None, {"ATORVASTATIN"},
                                refit_every=every, priors=priors, progress=lambda *_: None)
        assert len(seen) == fits and len(priors) == fits
        assert priors[0]["fitted_at"] == str(quarters[0])


def test_summary_splits_left_censored_flags_and_reports_workload():
    from trace_pv.aems import quarter_range
    quarters = quarter_range("2020Q1", "2020Q4")
    first = pd.DataFrame({"drug_key": ["A", "A", "B"], "event": ["x", "y", "z"],
                          "first_flag_date": pd.to_datetime(["2020-03-31", "2020-09-30", "2020-06-30"]),
                          "method": ["prr"] * 3})
    ref = pd.DataFrame({"drug_key": ["A", "A"], "event": ["x", "y"], "status": ["post_approval"] * 2,
                        "date_added": pd.to_datetime(["2021-03-31", "2021-03-31"])})
    s, _ = rolling.summarise(first, ref, quarters, 1)
    r = s.set_index("method").loc["prr"]
    assert r["flagged_before_label"] == 2 and r["flagged_at_first_cutoff"] == 1
    assert r["flagged_before_label_after_first_cutoff"] == 1
    assert r["flags"] == 3 and r["flags_per_early_catch"] == 1.5
