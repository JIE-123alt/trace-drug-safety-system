"""Leakage checks for the learned ranker's features and training window.
(No model is trained here.)"""
import numpy as np
import pandas as pd
import pytest

from trace_pv import learned


def reference():
    rows = [  # drug, pt, hlt, soc, status, date_added, drug_first_label
        ("A", "rash", "Rashes", "Skin", "baseline", None, "2010-01-01"),
        ("A", "hepatitis", "Hepatitis", "Hepatobiliary", "post_approval", "2019-05-01", "2010-01-01"),
        ("B", "urticaria", "Rashes", "Skin", "post_approval", "2016-01-01", "2012-01-01"),
        ("B", "neutropenia", "Neutropenias", "Blood", "post_approval", "2022-01-01", "2012-01-01"),
    ]
    df = pd.DataFrame(rows, columns=["drug_key", "pt", "hlt", "soc", "status", "date_added", "drug_first_label"])
    for c in ("date_added", "drug_first_label"):
        df[c] = pd.to_datetime(df[c])
    return df


def candidates():
    rows = [  # drug, event, a, n_drug, n_event
        ("A", "urticaria", 5, 100, 50), ("A", "neutropenia", 4, 100, 80),
        ("B", "off label use", 30, 200, 900), ("Z", "urticaria", 3, 40, 50),
    ]
    df = pd.DataFrame(rows, columns=["drug_key", "event", "a", "n_drug", "n_event"])
    df["eb05"], df["ic025"], df["ror_lower"] = 1.5, 0.2, 1.1
    return df


def test_features_use_only_labels_dated_by_the_cutoff():
    f = learned.features(candidates(), reference(), pd.Timestamp("2020-12-31"))
    assert list(f.columns) == list(learned.FEATURES)
    # urticaria: on B's label since 2016, in the same HLT as A's rash
    assert f.loc[0, "term_ever_labelled"] == 1 and f.loc[0, "hlt_on_drug_label"] == 1
    assert f.loc[0, "log_soc_on_drug_label"] == pytest.approx(np.log1p(1))
    # neutropenia only reaches a label in 2022: nothing about it may show at the 2020 cutoff
    assert f.loc[1, "term_ever_labelled"] == 0 and f.loc[1, "log_term_labels"] == 0
    assert f.loc[1, "hlt_on_drug_label"] == 0 and f.loc[1, "log_soc_on_drug_label"] == 0
    later = learned.features(candidates(), reference(), pd.Timestamp("2022-06-30"))
    assert later.loc[1, "term_ever_labelled"] == 1


def test_recent_additions_window_and_drug_outside_eu():
    f = learned.features(candidates(), reference(), pd.Timestamp("2020-12-31"), recent_years=3)
    assert f.loc[0, "log_term_recent_additions"] == 0          # urticaria added 2016, outside 3 years
    g = learned.features(candidates(), reference(), pd.Timestamp("2020-12-31"), recent_years=6)
    assert g.loc[0, "log_term_recent_additions"] == pytest.approx(np.log1p(1))
    assert f.loc[3, list(learned.DRUG_LEVEL)].isna().all()    # drug Z is not in the EU dataset
    assert f.loc[0, "log_drug_years"] == pytest.approx(np.log1p((pd.Timestamp("2020-12-31") - pd.Timestamp("2010-01-01")).days / 365.25))


def test_training_window_must_end_by_the_cutoff_it_is_used_at():
    scored = candidates().assign(N=10_000)
    with pytest.raises(ValueError):
        learned.train_frame(scored, reference(), pd.Timestamp("2020-12-31"), 2, pd.Timestamp("2021-12-31"))
    rows, audit = learned.train_frame(scored, reference(), pd.Timestamp("2019-12-31"), 2, pd.Timestamp("2021-12-31"))
    assert audit["outcomes_until"] == "2021-12-30"  # 730 days, the convention build_eval_frame uses
    # B-neutropenia is labelled in 2022, after the window: it must stay in as a negative
    assert "label" in rows and rows["label"].sum() == 0
