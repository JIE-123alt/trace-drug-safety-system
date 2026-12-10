"""The learned ranker's model and command (training only on synthetic data)."""
import json

import numpy as np
import pandas as pd
import pytest

from trace_pv import cli, learned


def test_logistic_fit_recovers_known_effects_and_is_calibrated():
    rng = np.random.default_rng(0)
    n = 40_000
    X = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(2, 3, size=n), "x3": rng.normal(size=n)})
    eta = -4 + 1.2 * X["x1"] - 0.5 * (X["x2"] - 2) / 3
    y = rng.random(n) < 1 / (1 + np.exp(-eta))
    model = learned.fit(X, y.astype(int), l2=1.0)
    c = dict(zip(model.features, model.coef))
    assert c["x1"] == pytest.approx(1.2, abs=0.15)
    assert c["x2"] == pytest.approx(-0.5, abs=0.15)
    assert abs(c["x3"]) < 0.15
    p = model.predict(X)
    assert p.mean() == pytest.approx(y.mean(), rel=0.05)
    # missing values fall back to the training mean, i.e. a standardised 0
    Xm = X.head(3).copy()
    Xm.loc[:, "x2"] = np.nan
    expected = learned.special.expit(model.intercept + model.coef[0] * (Xm["x1"] - model.mean[0]) / model.scale[0]
                                      + model.coef[2] * (Xm["x3"] - model.mean[2]) / model.scale[2])
    assert np.allclose(model.predict(Xm), expected)
    d = model.as_dict()
    assert set(d["coef_per_sd"]) == {"x1", "x2", "x3"} and d["converged"]


def fake_reference(path):
    rows = [
        ("Lipitor", "Clinical Trial (Baseline)", "2000-01-01", "atorvastatin calcium", "Myalgia"),
        ("Lipitor", "Post-Approval Discovery", "2020-05-01", "atorvastatin", "Nausea"),          # training outcome
        ("Lipitor", "Post-Approval Discovery", "2020-08-01", "atorvastatin", "Erectile dysfunction"),
        ("Aldactone", "Clinical Trial (Baseline)", "2001-01-01", "spironolactone", "Hyperkalaemia"),
        ("Aldactone", "Post-Approval Discovery", "2020-09-01", "spironolactone", "Acute kidney injury"),
    ]
    df = pd.DataFrame(rows, columns=["Brand_Name", "Source", "Date Added", "inn", "MedDRA_PT_Term"])
    for col in ["Reference Date", "MedDRA_HLT_Term", "MedDRA_HLGT_Term", "MedDRA_Match_Method", "ATC_Level_5_Code"]:
        df[col] = None
    df["MedDRA_SOC_Term"] = "x"
    df.to_pickle(path)


def test_learned_command(tiny_aems, monkeypatch):
    monkeypatch.setenv("TRACE_DATA", str(tiny_aems))
    cli.main(["ingest"])
    fake_reference(tiny_aems / "ref.pkl")
    cli.main(["reference", "--eu", str(tiny_aems / "ref.pkl")])
    with pytest.raises(SystemExit):  # outcomes would run past the cutoff it is used at
        cli.main(["learned", "--train-cutoff", "2020-03-31", "--cutoff", "2020-06-30", "--horizon", "0.5"])
    args = ["learned", "--train-cutoff", "2020-03-31", "--cutoff", "2020-06-30", "--horizon", "0.25"]
    cli.main(args)
    out = tiny_aems / "processed" / "learned_validation_2020-03-31_2020-06-30_pt_h0.25"
    metrics = pd.read_csv(out / "metrics.csv")
    assert "learned" in set(metrics["method"])
    assert "learned" in set(pd.read_csv(out / "shortlist_coverage.csv")["method"])
    audit = json.loads((out / "audit.json").read_text())
    assert audit["split"] == "validation" and audit["train"]["positives"] == 1  # atorvastatin-nausea
    assert set(json.loads((out / "model.json").read_text())["learned"]["coef_per_sd"]) == set(learned.FEATURES)
    cand = pd.read_parquet(out / "scored_candidates.parquet")
    assert cand["learned"].between(0, 1).all()
    cli.main(args + ["--ablations"])  # validation can be rerun
    models = json.loads((out / "model.json").read_text())
    assert set(models) == set(learned.VARIANTS)
    assert set(models["learned_history_only"]["coef_per_sd"]) == set(learned.HISTORY_FEATURES)
    cov = pd.read_csv(out / "shortlist_coverage.csv")
    assert {"learned_history_only", "learned_reports_only"} <= set(cov["method"])
    assert "all" in set(cov["positives_scope"])
    cand = pd.read_parquet(out / "scored_candidates.parquet")
    assert cand["learned_history_only"].between(0, 1).all()
    lanes = pd.read_csv(out / "two_lane_shortlists.csv")
    assert set(lanes["new_kind_lane"]) == {0, 3, 5, 10} and "new_kind_term" in cand
    assert set(lanes["removed"]) == {"none", "non-reaction"}  # no INDI in the fixture: no indication rows
    audit = json.loads((out / "audit.json").read_text())
    assert audit["positives_on_non_reaction_terms"] == 0 and audit["indications_ingested"] is False
    assert "indication_term" in cand
    with pytest.raises(SystemExit):  # the agent needs the column it shortlists by
        cli.main(["agent", "--base", out.name, "--shortlist-score", "no_such_score", "--dry-run"])
    cli.main(["agent", "--base", out.name, "--shortlist-score", "learned", "--dry-run"])
    cli.main(["agent", "--base", out.name, "--shortlist-score", "learned", "--new-kind-lane", "3",
              "--drop-non-reaction", "--dry-run"])
    with pytest.raises(SystemExit):  # the indication filter needs INDI ingested
        cli.main(["agent", "--base", out.name, "--drop-indication-terms", "--dry-run"])
    from trace_pv import counts
    fake_ind = pd.DataFrame({"drug_key": ["ATORVASTATIN"], "indication": ["erectile dysfunction"],
                             "cases": [3], "share": [1.0]})
    monkeypatch.setattr(counts, "drug_indications", lambda *a, **k: fake_ind)
    cli.main(args)
    lanes = pd.read_csv(out / "two_lane_shortlists.csv")
    assert set(lanes["removed"]) == {"none", "non-reaction", "non-reaction + indication"}
    cand = pd.read_parquet(out / "scored_candidates.parquet").set_index(["drug_key", "event"])
    assert cand.loc[("ATORVASTATIN", "erectile dysfunction"), "indication_term"] == "erectile dysfunction"
    assert cand["indication_term"].notna().sum() == 1
    audit = json.loads((out / "audit.json").read_text())
    assert audit["positives_on_indication_terms"] == 1 and audit["indications_ingested"] is True
    cli.main(["agent", "--base", out.name, "--drop-indication-terms", "--dry-run"])
    cli.main(args + ["--split", "test"])
    with pytest.raises(SystemExit):  # a held-out set is scored once
        cli.main(args + ["--split", "test"])


def test_history_only_variant_ignores_report_counts():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(2000, len(learned.FEATURES))), columns=list(learned.FEATURES))
    y = (rng.random(2000) < 0.1).astype(int)
    model = learned.fit(X[list(learned.HISTORY_FEATURES)], y)
    shaken = X.copy()
    shaken[list(learned.REPORT_FEATURES)] *= 100
    assert np.array_equal(model.predict(X), model.predict(shaken))
    assert set(learned.REPORT_FEATURES).isdisjoint(learned.HISTORY_FEATURES)
    assert set(learned.REPORT_FEATURES) | set(learned.HISTORY_FEATURES) == set(learned.FEATURES)
