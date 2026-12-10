"""Whole pipeline on synthetic data: ingest -> reference -> baselines -> agent."""
import json

import pandas as pd

from tests.test_agent import FakeClient, assessment, msg, text
from trace_pv import agent as ag
from trace_pv import cli


def fake_reference(path):
    rows = [
        # ATORVASTATIN approved 2000: myalgia at approval; erectile dysfunction added 2021
        ("Lipitor", "Clinical Trial (Baseline)", "2000-01-01", "atorvastatin calcium", "Myalgia"),
        ("Lipitor", "Post-Approval Discovery", "2021-03-01", "atorvastatin", "Erectile dysfunction"),
        ("Aldactone", "Clinical Trial (Baseline)", "2001-01-01", "spironolactone", "Hyperkalaemia"),
        ("Aldactone", "Post-Approval Discovery", "2021-09-01", "spironolactone", "Acute kidney injury"),
    ]
    df = pd.DataFrame(rows, columns=["Brand_Name", "Source", "Date Added", "inn", "MedDRA_PT_Term"])
    for c in ["Reference Date", "MedDRA_HLT_Term", "MedDRA_HLGT_Term", "MedDRA_Match_Method", "ATC_Level_5_Code"]:
        df[c] = None
    df["MedDRA_SOC_Term"] = "x"
    df.to_pickle(path)


def test_pipeline_runs_end_to_end(tiny_aems, monkeypatch, capsys):
    monkeypatch.setenv("TRACE_DATA", str(tiny_aems))
    cli.main(["ingest"])
    fake_reference(tiny_aems / "ref.pkl")
    cli.main(["reference", "--eu", str(tiny_aems / "ref.pkl")])
    cli.main(["baselines", "--cutoff", "2020-12-31", "--horizon", "2"])
    base = tiny_aems / "processed" / "baselines_2020-12-31_pt_h2"
    cand = pd.read_parquet(base / "scored_candidates.parquet")
    got = dict(zip(zip(cand["drug_key"], cand["event"]), cand["label"]))
    assert got == {("ATORVASTATIN", "erectile dysfunction"): 1, ("ATORVASTATIN", "nausea"): 0,
                   ("SPIRONOLACTONE", "acute kidney injury"): 1}
    audit = json.loads((base / "audit.json").read_text())
    assert audit["removed_already_labelled"] == 1  # atorvastatin-myalgia

    # Tiny data has a < 3 everywhere, so lower the shortlist floor for the test.
    monkeypatch.setattr(ag, "shortlist", lambda scored, per_drug=20, **k: {
        d: g["event"].tolist() for d, g in scored.groupby("drug_key")})
    replies = []
    for mode in ("no_data", "full"):
        for drug, ev in (("ATORVASTATIN", "erectile dysfunction"), ("SPIRONOLACTONE", "acute kidney injury")):
            ids = ["100"] if mode == "full" and drug == "ATORVASTATIN" else []
            replies.append(msg([text({"assessments": [assessment(ev, 0.6, ids)]})], "end_turn"))
    # each review_drug call creates a client; share one script across calls
    shared = FakeClient(replies)
    monkeypatch.setattr(ag, "_client", lambda: shared)
    cli.main(["agent", "--cutoff", "2020-12-31", "--horizon", "2", "--max-drugs", "0"])
    run = base / "agent_claude-opus-5-5_medium"
    metrics = pd.read_csv(run / "metrics.csv")
    assert set(metrics["method"]) == {"agent_no_data", "agent_full", "eb05_same_shortlist"}
    report = json.loads((run / "report.json").read_text())
    assert report["runs"] == 4 and report["cited_ids_not_retrieved"] == 1  # nothing was retrieved by the fake
