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


def test_learned_on_a_post_cutoff_folder(tiny_aems, tmp_path, monkeypatch):
    """Test 2 (RQ3): the EU-trained model applied to PRAC post-cutoff
    candidates; test split only, indications required, scored once."""
    from tests.test_prac import key_file
    from trace_pv import counts
    monkeypatch.setenv("TRACE_DATA", str(tiny_aems))
    cli.main(["ingest"])
    fake_reference(tiny_aems / "ref.pkl")
    cli.main(["reference", "--eu", str(tiny_aems / "ref.pkl")])
    cli.main(["postcutoff", "--cutoff", "2020-06-30", "--key", str(key_file(tmp_path))])
    args = ["learned", "--train-cutoff", "2020-03-31", "--horizon", "0.25", "--base", "postcutoff_2020-06-30_pi_update"]
    with pytest.raises(SystemExit):  # PRAC is a held-out set
        cli.main(args)
    out = tiny_aems / "processed" / "learned_test_2020-03-31_postcutoff_2020-06-30_pi_update"
    with pytest.raises(SystemExit):  # the frozen setup needs reported indications
        cli.main(args + ["--split", "test"])
    assert not out.exists()
    fake_ind = pd.DataFrame({"drug_key": ["SPIRONOLACTONE"], "indication": ["oedema"], "cases": [3], "share": [1.0]})
    monkeypatch.setattr(counts, "drug_indications", lambda *a, **k: fake_ind)
    cli.main(args + ["--split", "test"])
    audit = json.loads((out / "audit.json").read_text())
    base_meta = json.loads((tiny_aems / "processed" / "postcutoff_2020-06-30_pi_update" / "audit.json").read_text())
    assert audit["base"] == "postcutoff_2020-06-30_pi_update"
    assert audit["horizon_years"] == base_meta["horizon_years"] != 0.25  # the agent reads the PRAC window
    assert audit["train_horizon_years"] == 0.25 and audit["primary_shortlist"]["new_kind_lane"] == 3
    lanes = pd.read_csv(out / "two_lane_shortlists.csv")
    assert lanes["primary"].sum() == 1
    pos = pd.read_csv(out / "positives.csv")
    assert set(pos["event"]) == {"erectile dysfunction", "acute kidney injury"}
    assert {"rank_learned", "rank_ebgm", "on_primary_shortlist", "on_eb05_top20"} <= set(pos.columns)
    assert not pos["on_primary_shortlist"].any()  # tiny pairs have fewer than 3 reports, so no list holds them
    assert "drugs" in pd.read_csv(out / "metrics.csv")
    cli.main(["agent", "--base", out.name, "--shortlist-score", "learned", "--new-kind-lane", "3",
              "--drop-non-reaction", "--drop-indication-terms", "--dry-run"])
    with pytest.raises(SystemExit):  # scored once
        cli.main(args + ["--split", "test"])


def test_primary_picks_reads_the_removed_setting_not_the_class_lane():
    # Regression: after the class lane joined the primary tuple, the pool was looked
    # up by the class-lane slot (0), so positives.csv marked nothing as on the list.
    cand = pd.DataFrame({"drug_key": ["D"] * 4, "event": ["a", "b", "c", "d"], "a": [5] * 4,
                         "learned": [0.4, 0.3, 0.2, 0.1], "eb05": [1.0] * 4,
                         "new_kind_term": [False] * 4})
    pools = {"none": cand, "non-reaction + indication": cand[cand["event"] != "a"]}
    picked = cli.primary_picks(pools, ("learned", 3, 0, "non-reaction + indication"))
    assert picked == {("D", "b"), ("D", "c"), ("D", "d")}
    assert cli.primary_picks(pools, ("learned", 3, 0, "missing")) == set()
