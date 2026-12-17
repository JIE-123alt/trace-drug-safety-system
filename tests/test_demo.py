"""The viva demo page: built only from a run's saved files, citations checked
against the reports on file, abstentions kept apart, outcome stored for the
reveal switch."""
import json

import pandas as pd

from trace_pv import demo


def _run(tmp_path):
    base = tmp_path / "base"
    run = base / "agent_x"
    run.mkdir(parents=True)
    (base / "audit.json").write_text(json.dumps({"cutoff": "2020-12-31", "horizon_years": 2.0, "split": "validation"}))
    item = lambda e, c, ab=False, ids=(): {"event": e, "confidence": c, "abstain": ab,
                                           "abstain_reason": "too few reports" if ab else "",
                                           "evidence_case_ids": list(ids), "evidence_pmids": [],
                                           "statistics_used": [], "rationale": "r"}
    rows = [
        {"drug": "DRUGA", "mode": "full", "model": "m", "error": None, "usage": {"seconds": 120},
         "shortlist": ["Rash", "nausea", "headache"],
         "assessments": [item("rash", 0.2, ids=["1", "999"]), item("nausea", 0.8, ids=["2"]),
                         item("headache", 0.5, ab=True)]},
        {"drug": "DRUGA", "mode": "no_data", "model": "m", "error": None, "usage": {"seconds": 60},
         "shortlist": ["Rash", "nausea", "headache"],
         "assessments": [item("rash", 0.9), item("nausea", 0.1), item("headache", 0.3)]},
    ]
    (run / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    pd.DataFrame([{"method": "agent_full", "n": 3, "n_pos": 1, "auroc": 0.5, "average_precision": 0.33}]).to_csv(
        run / "metrics.csv", index=False)
    scored = pd.DataFrame({"drug_key": ["DRUGA"] * 3, "event": ["rash", "nausea", "headache"],
                           "a": [3, 5, 4], "n_drug": [100] * 3, "eb05": [1.0, 3.0, 2.0], "ebgm": [1.5, 4, 2.5],
                           "prr": [2, 5, 3], "ror_lower": [1.1, 2, 1.5], "ic025": [0.1, 1, 0.5],
                           "learned": [0.1, 0.01, 0.05],
                           "prr_signal": [True, True, False], "ror_signal": [True, True, True],
                           "ic_signal": [True, True, True], "eb_signal": [False, True, True],
                           "label": [1, 0, 0], "date_added": [pd.Timestamp("2021-06-01"), pd.NaT, pd.NaT]})
    return run, scored


def test_page_data_ranks_checks_and_reveals(tmp_path):
    run, scored = _run(tmp_path)
    records = pd.DataFrame({"drug_key": ["DRUGA", "DRUGA"], "event": ["rash", "nausea"], "caseid": ["1", "2"],
                            "init_fda_dt": ["20190105", "20200310"], "reporter_country": ["US", "GB"],
                            "occp_cod": ["MD", "CN"], "sex": ["F", "M"], "age": ["50", ""], "age_cod": ["YR", ""]})
    data = demo.build_demo_data(run, scored, records, pd.DataFrame({"drug_key": ["DRUGA"], "event": ["fatigue"]}))
    assert data["meta"]["cutoff"] == "2020-12-31" and data["cases_checked"]
    d = data["drugs"][0]
    full = d["modes"]["full"]
    assert [i["event"] for i in full["ranked"]] == ["nausea", "rash"]
    assert [i["event"] for i in full["abstained"]] == ["headache"]
    rash = next(i for i in full["ranked"] if i["event"] == "rash")
    assert [(c["caseid"], c["on_file"]) for c in rash["cited"]] == [("1", True), ("999", False)]
    assert rash["cited"][0]["received"] == "2019-01-05" and rash["cited"][0]["reporter"] == "physician"
    assert d["events"]["rash"]["outcome"] == {"labelled": True, "date": "2021-06-01"}
    assert d["events"]["nausea"]["outcome"]["labelled"] is False
    assert d["events"]["nausea"]["rank_eb05"] == 1 and d["events"]["rash"]["rank_learned"] == 1
    assert d["events"]["rash"]["signals"] == ["PRR (Evans)", "ROR lower>1", "IC025>0"]
    assert d["on_label"] == ["fatigue"] and d["n_harms"] == 1
    assert [i["event"] for i in d["modes"]["no_data"]["ranked"]] == ["rash", "headache", "nausea"]


def test_without_report_tables_citations_are_unchecked_not_guessed(tmp_path):
    run, scored = _run(tmp_path)
    data = demo.build_demo_data(run, scored, None)
    rash = next(i for i in data["drugs"][0]["modes"]["full"]["ranked"] if i["event"] == "rash")
    assert {c["on_file"] for c in rash["cited"]} == {None}


def test_html_is_self_contained_and_escapes_model_text(tmp_path):
    run, scored = _run(tmp_path)
    data = demo.build_demo_data(run, scored, None)
    data["drugs"][0]["modes"]["full"]["ranked"][0]["rationale"] = "</script><script>alert(1)</script>"
    path = demo.write_demo(run, data)
    html = path.read_text(encoding="utf-8")
    assert html.count("</script>") == 2  # only the page's own two script blocks
    assert "http://" not in html and "https://" not in html
