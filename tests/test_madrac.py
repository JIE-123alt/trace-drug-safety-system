from pathlib import Path

import duckdb
import pandas as pd

from tests.test_aems import ingest_all
from trace_pv import madrac
from trace_pv.counts import build_drug_key_table

REPO = Path(__file__).resolve().parent.parent


def items_csv(tmp_path):
    p = tmp_path / "items.csv"
    p.write_text(
        "drug,event_text,event_pt,endorsement_date,conservative_cutoff,source,pt_checked\n"
        "atorvastatin,ED,Erectile dysfunction,2021-01-01,,test,no\n"
        "spironolactone,AKI,Acute kidney injury,,2020-03-31,test,no\n"
        "paracetamol,FDE,Fixed eruption,,2020-12-31,test,no\n"
        "atorvastatin,Rash,Rash,2021-01-01,,test,no\n"
    )
    return p


def test_cutoffs_are_day_before_endorsement_or_conservative(tmp_path):
    it = madrac.load_items(items_csv(tmp_path)).set_index(["drug", "event"])
    assert it.loc[("atorvastatin", "erectile dysfunction"), "cutoff"] == pd.Timestamp("2020-12-31")
    assert it.loc[("spironolactone", "acute kidney injury"), "cutoff_basis"] == "conservative"


def test_check_items_statuses(tiny_aems, tmp_path):
    ingest_all(tiny_aems)
    interim = tiny_aems / "interim"
    con = duckdb.connect()
    keys = build_drug_key_table(interim, None, None, con)
    eu = pd.DataFrame({"drug_key": ["ATORVASTATIN"], "event": ["erectile dysfunction"],
                       "date_added": [pd.Timestamp("2022-01-01")]})
    out = madrac.check_items(madrac.load_items(items_csv(tmp_path)), interim, keys, eu, con=con)
    out = out.set_index(["drug", "event"])
    ed = out.loc[("atorvastatin", "erectile dysfunction")]
    assert ed["status"] == "scored" and ed["a"] == 1 and ed["eu_label_status"] == "EU label after cutoff"
    assert not ed["on_agent_shortlist"]  # only one report
    # spironolactone's only report arrives in 2020Q2, after its conservative cutoff
    assert out.loc[("spironolactone", "acute kidney injury"), "status"] == "drug not found in reports"
    assert out.loc[("paracetamol", "fixed eruption"), "status"] == "drug not found in reports"
    assert out.loc[("atorvastatin", "rash"), "status"] == "no reports of this event"
    assert out.loc[("paracetamol", "fixed eruption"), "eu_label_status"] == "drug not in EU dataset"


def test_shipped_lists_load():
    sig = madrac.load_items(REPO / "data/reference/madrac_2024_signals.csv")
    iss = madrac.load_items(REPO / "data/reference/madrac_2024_safety_issues.csv")
    assert len(sig) == 6 and (sig["cutoff"] == pd.Timestamp("2023-12-31")).all()
    assert len(iss) == 26 and iss["cutoff"].min() == pd.Timestamp("2024-03-13")


def test_attach_agent():
    check = pd.DataFrame({"drug": ["atorvastatin"], "event": ["erectile dysfunction"]})
    a = pd.DataFrame({"drug_key": ["ATORVASTATIN"], "event": ["erectile dysfunction"], "mode": ["full"],
                      "confidence": [0.4], "abstain": [False], "rationale": ["x"]})
    assert madrac.attach_agent(check, a).loc[0, "confidence"] == 0.4
