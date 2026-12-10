import numpy as np
import pandas as pd
import pytest

from trace_pv import evaluate as ev


def ref():
    d = pd.Timestamp
    return pd.DataFrame([
        # drug A approved 2010; myalgia on label at approval; rash added 2021; cough added 2030 (late)
        ("A", "myalgia", d("2010-01-01"), "baseline", d("2010-01-01")),
        ("A", "rash", d("2021-06-01"), "post_approval", d("2010-01-01")),
        ("A", "cough", d("2030-01-01"), "post_approval", d("2010-01-01")),
        ("A", "old thing", d("2015-01-01"), "post_approval", d("2010-01-01")),
        # drug B first labelled after the cutoff -> not evaluable
        ("B", "rash", d("2022-01-01"), "baseline", d("2022-01-01")),
        # positive with no reports at all
        ("A", "alopecia", d("2021-01-01"), "post_approval", d("2010-01-01")),
    ], columns=["drug_key", "event", "date_added", "status", "drug_first_label"])


def counts():
    return pd.DataFrame({
        "drug_key": ["A", "A", "A", "A", "A", "B"],
        "event": ["myalgia", "rash", "cough", "old thing", "nausea", "rash"],
        "a": [50, 5, 3, 9, 4, 2], "score": [9, 8, 7, 6, 1, 5],
    })


def test_eval_frame_rules():
    f = ev.build_eval_frame(counts(), ref(), pd.Timestamp("2020-12-31"), horizon_years=2)
    got = dict(zip(f.candidates["event"], f.candidates["label"]))
    assert got == {"rash": 1, "nausea": 0}   # baseline, already-labelled, late and drug B removed
    assert f.audit["late_positives"] == 1
    assert f.audit["positives_with_zero_reports"] == 1  # alopecia


def test_ranking_metrics():
    labels = np.array([1, 0, 1, 0, 0])
    scores = np.array([5, 4, 3, 2, 1])
    m = ev.ranking_metrics(labels, scores, ks=(1, 3))
    assert m["recall@1"] == 0.5 and m["precision@3"] == pytest.approx(2 / 3)
    assert m["average_precision"] == pytest.approx((1 + 2 / 3) / 2)
    assert m["auroc"] == pytest.approx(5 / 6)


def test_calibration_perfect_and_bad():
    p = np.array([0.0, 0.0, 1.0, 1.0])
    assert ev.calibration(p, np.array([0, 0, 1, 1]))["ece"] == 0
    assert ev.calibration(p, np.array([1, 1, 0, 0]))["ece"] == 1


def test_risk_coverage_and_abstention():
    curve, aurc = ev.risk_coverage(np.array([0.9, 0.8, 0.2]), np.array([1, 1, 0]))
    assert curve["risk"].tolist() == [0, 0, pytest.approx(1 / 3)]
    eff = ev.abstention_effect(np.array([1, 0, 0, 1]), np.array([False, True, True, False]))
    assert eff["abstain_rate_unconfirmed"] == 1 and eff["abstain_rate_confirmed"] == 0
