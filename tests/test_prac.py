"""Post-cutoff PRAC answer key (RQ3): loading, PDF text parsing, evaluation frame."""
import json
from pathlib import Path

import numpy as np
import pytest
import pandas as pd

from tests.test_agent import FakeClient, assessment, msg, text
from trace_pv import agent as ag
from trace_pv import cli, prac

REPO = Path(__file__).resolve().parent.parent

KEY_CSV = (
    "# test key\n"
    "meeting,adoption_date,publication_date,epitt,substance,event_text,event_pt,tier,checked\n"
    "2021-03,2021-03-01,2021-04-01,1,atorvastatin,ED,Erectile dysfunction,pi_update,no\n"
    "2021-03,2021-03-01,2021-04-01,2,atorvastatin,Nausea,Nausea,assessment,no\n"
    "2021-06,2021-06-01,2021-07-01,3,spironolactone,AKI,Acute kidney injury,pi_update,no\n"
    "2021-06,2021-06-01,2021-07-01,4,aspirin,Nausea,Nausea,pi_update,no\n"
    "2020-06,2020-06-01,2020-07-01,5,spironolactone,Old,Hyperkalaemia,pi_update,no\n"
)


def key_file(tmp_path):
    p = tmp_path / "key.csv"
    p.write_text(KEY_CSV)
    return p


def test_load_prac_marks_target_tiers(tmp_path):
    k = prac.load_prac(key_file(tmp_path))
    assert len(k) == 5 and k["is_target"].sum() == 4
    assert k.loc[k["epitt"] == "1", "drug_key"].item() == "ATORVASTATIN"
    assert k.loc[k["epitt"] == "1", "event"].item() == "erectile dysfunction"
    both = prac.load_prac(key_file(tmp_path), tiers=("pi_update", "assessment"))
    assert both["is_target"].all()


SAMPLE_TEXT = """PRAC recommendations on signals adopted at the 8-11 June 2026 PRAC meeting
EMA/PRAC/124080/2026 Page 1/11
Contents
1. Recommendations for update of the product information
1.1. Darolutamide – Angioedema
Authorisation procedure Centralised
EPITT No 20237
PRAC rapporteur(s) Someone (SE)
Date of adoption 11 June 2026
Recommendation
Having considered the available evidence...
EMA/PRAC/124080/2026 Page 2/11
1.2. Iodinated contrast media: iobitridol; iodixanol – Fixed drug eruption
EPITT No: 20229
Date of adoption: 11 June 2026
2. Recommendations for submission of supplementary information
1.9. Not a section one item – Should be ignored
EPITT No 11111
"""


def test_parse_section1_text():
    df = prac.parse_section1_text(SAMPLE_TEXT)
    assert list(df["item"]) == ["1.1", "1.2"]
    assert list(df["epitt"]) == ["20237", "20229"]
    assert df.loc[0, "substances"] == "Darolutamide" and df.loc[0, "event_text"] == "Angioedema"
    assert df.loc[1, "event_text"] == "Fixed drug eruption"
    assert (df["adoption_date"] == pd.Timestamp("2026-06-11")).all()


WRAPPED_TEXT = """Contents
1. Recommendations for update of the product information .......... 3
1.1. Iodinated contrast media .......... 3
EMA/PRAC/124080/2026 Page 1/11
1. Recommendations for update of the product information
1.1. Iodinated contrast media2: iobitridol; iodixanol; iohexol; iomeprol;
iopamidol; iopromide; ioversol; ioxitalamic acid – Fixed drug
eruption
Authorisation procedure Non-centralised
EPITT No 20229
Date of adoption 11 June 2026
1.2. Valproate and related substances4 – Neurodevelopmental disorders
Authorisation procedure Non-centralised
EPITT No 20191
Date of adoption 11 June 2026
1.3. Levonorgestrel intrauterine device 13.5 mg – Increased risk of ectopic
pregnancy
EPITT No 20251
Date of adoption 9 July 2026
2. Recommendations for submission of supplementary information
"""


def test_parse_joins_wrapped_headings_and_drops_footnotes():
    df = prac.parse_section1_text(WRAPPED_TEXT).set_index("epitt")
    assert list(df.index) == ["20229", "20191", "20251"]  # table of contents skipped
    assert df.loc["20229", "substances"].startswith("Iodinated contrast media: iobitridol;")
    assert df.loc["20229", "substances"].endswith("ioxitalamic acid")
    assert df.loc["20229", "event_text"] == "Fixed drug eruption"
    assert df.loc["20191", "substances"] == "Valproate and related substances"
    assert df.loc["20251", "substances"] == "Levonorgestrel intrauterine device 13.5 mg"
    assert df.loc["20251", "event_text"] == "Increased risk of ectopic pregnancy"


def test_parse_without_section1_returns_empty():
    assert prac.parse_section1_text("nothing here").empty


def test_cross_check_flags_differences(tmp_path):
    key = prac.load_prac(key_file(tmp_path))
    parsed = pd.DataFrame({
        "epitt": ["1", "3", "99"],
        "substances": ["Atorvastatin", "Spironolactone", "Newdrug"],
        "event_text": ["ED", "AKI", "Rash"],
        "adoption_date": pd.to_datetime(["2021-03-01", "2021-06-02", "2021-06-01"]),
    })
    c = prac.cross_check(parsed, prac.read_key(key_file(tmp_path))).set_index("epitt")["check"]
    assert c["1"] == "in both"
    assert c["3"] == "adoption date differs"
    assert c["99"] == "parsed only: add to the CSV"
    assert c["4"] == "entered only: check the CSV"
    assert "2" not in c.index  # assessment tier is not in Section 1


def test_cross_check_lists_every_event_of_an_epitt():
    key = pd.DataFrame({"epitt": ["7", "7", "7", "7"], "substance": ["Bini", "Bini", "Enco", "Enco"],
                        "event_text": ["Neutropenia", "Febrile neutropenia", "Neutropenia", "Febrile neutropenia"],
                        "adoption_date": pd.to_datetime(["2026-10-29"] * 4), "tier": ["pi_update"] * 4})
    parsed = pd.DataFrame({"epitt": ["7"], "substances": ["Bini; Enco"], "event_text": ["Neutropenia"],
                           "adoption_date": pd.to_datetime(["2026-10-29"])})
    row = prac.cross_check(parsed, key).iloc[0]
    assert row["entered_event"] == "Neutropenia; Febrile neutropenia"
    assert row["entered_substances"] == "Bini; Enco" and row["check"] == "in both"


def scored_frame():
    rows = [("ATORVASTATIN", "erectile dysfunction", 5, 3.0), ("ATORVASTATIN", "nausea", 9, 2.0),
            ("ATORVASTATIN", "myalgia", 20, 4.0), ("ATORVASTATIN", "headache", 4, 1.0),
            ("SPIRONOLACTONE", "acute kidney injury", 3, 0.5), ("SPIRONOLACTONE", "rash", 6, 0.9),
            ("OTHERDRUG", "rash", 7, 5.0)]
    df = pd.DataFrame(rows, columns=["drug_key", "event", "a", "eb05"])
    df["prr_rank"] = np.where(df["a"] >= 3, df["eb05"], -np.inf)
    return df


def test_build_frame_labels_and_exclusions(tmp_path):
    key = prac.load_prac(key_file(tmp_path))
    eu = pd.DataFrame({"drug_key": ["ATORVASTATIN", "ATORVASTATIN"], "pt": ["myalgia", "erectile dysfunction"],
                       "date_added": pd.to_datetime(["2000-01-01", "2021-05-01"])})
    frame, audit = prac.build_frame(scored_frame(), key, pd.Timestamp("2020-12-31"), eu)
    got = dict(zip(zip(frame["drug_key"], frame["event"]), frame["label"]))
    assert got == {("ATORVASTATIN", "erectile dysfunction"): 1,  # EU label came later: still a positive
                   ("ATORVASTATIN", "headache"): 0,
                   ("SPIRONOLACTONE", "acute kidney injury"): 1, ("SPIRONOLACTONE", "rash"): 0}
    assert audit["removed_already_on_eu_label"] == 1        # myalgia
    assert audit["removed_other_tier_prac_items"] == 1      # atorvastatin-nausea, still under assessment
    assert audit["prac_rows_before_cutoff_ignored"] == 1
    assert audit["target_pairs_with_no_reports"] == ["ASPIRIN | nausea"]
    assert audit["drugs_not_in_eu_dataset"] == ["SPIRONOLACTONE"]
    assert frame.set_index("drug_key")["on_eu_dataset"].to_dict() == {"ATORVASTATIN": True, "SPIRONOLACTONE": False}


def test_build_frame_window_end(tmp_path):
    key = prac.load_prac(key_file(tmp_path))
    frame, audit = prac.build_frame(scored_frame(), key, pd.Timestamp("2020-12-31"), end=pd.Timestamp("2021-04-01"))
    assert set(frame["drug_key"]) == {"ATORVASTATIN"} and audit["window_end"] == "2021-03-01"


def test_per_target_ranks_counts_ties_against_method():
    f = pd.DataFrame({"drug_key": ["D"] * 4, "event": ["a", "b", "c", "d"], "a": [5, 5, 5, 1],
                      "label": [0, 1, 0, 0], "s1": [3.0, 2.0, 1.0, 0.0], "s2": [2.0, 2.0, 1.0, -np.inf]})
    r = prac.per_target_ranks(f, {"one": "s1", "two": "s2"}).iloc[0]
    assert r["rank_one"] == 2 and r["rank_two"] == 2 and r["events_for_drug"] == 4


def test_shipped_key_loads():
    path = REPO / "data/reference/prac_signals_2026.csv"
    raw = prac.read_key(path)
    k = prac.load_prac(path)
    assert len(k) == (raw["tier"] != "excluded").sum()  # every non-excluded row is scorable
    assert k["is_target"].sum() == 20
    assert (raw["adoption_date"] >= pd.Timestamp("2026-06-01")).all()
    dated = raw["publication_date"].notna()
    assert (raw.loc[dated, "publication_date"] > raw.loc[dated, "adoption_date"]).all()
    assert not k.duplicated(["drug_key", "event", "tier"]).any()
    assert (raw.loc[raw["tier"] == "excluded", "event_pt"] == "").all()


def test_excluded_rows_are_seen_but_not_scored(tmp_path):
    p = tmp_path / "k.csv"
    p.write_text(KEY_CSV.replace("# test key\n", "") +
                 "2026-06,2026-06-11,,20191,valproate,Paternal exposure,,excluded,no\n")
    assert "20191" not in set(prac.load_prac(p)["epitt"])
    parsed = pd.DataFrame({"epitt": ["20191"], "substances": ["Valproate"], "event_text": ["x"],
                           "adoption_date": [pd.Timestamp("2026-06-11")]})
    c = prac.cross_check(parsed, prac.read_key(p)).set_index("epitt")["check"]
    assert c["20191"] == "in both (excluded on purpose)"


def test_postcutoff_command_and_agent_on_it(tiny_aems, tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_DATA", str(tiny_aems))
    cli.main(["ingest"])
    cli.main(["postcutoff", "--cutoff", "2020-12-31", "--key", str(key_file(tmp_path))])
    base = tiny_aems / "processed" / "postcutoff_2020-12-31_pi_update"
    cand = pd.read_parquet(base / "scored_candidates.parquet")
    got = dict(zip(zip(cand["drug_key"], cand["event"]), cand["label"]))
    # no EU file loaded, so myalgia stays in as a known-harm negative
    assert got == {("ATORVASTATIN", "erectile dysfunction"): 1, ("ATORVASTATIN", "myalgia"): 0,
                   ("SPIRONOLACTONE", "acute kidney injury"): 1}
    audit = json.loads((base / "audit.json").read_text())
    assert audit["horizon_years"] == 0.42 and audit["target_pairs_with_no_reports"] == ["ASPIRIN | nausea"]
    ranks = pd.read_csv(base / "target_ranks.csv")
    assert set(ranks["event"]) == {"erectile dysfunction", "acute kidney injury"}

    monkeypatch.setattr(ag, "shortlist", lambda scored, per_drug=20, **k: {
        d: g["event"].tolist() for d, g in scored.groupby("drug_key")})
    replies = []
    for mode in ("no_data", "full"):
        replies.append(msg([text({"assessments": [assessment("erectile dysfunction", 0.7, []),
                                                   assessment("myalgia", 0.1, [])]})], "end_turn"))
        replies.append(msg([text({"assessments": [assessment("acute kidney injury", 0.5, [])]})], "end_turn"))
    shared = FakeClient(replies)
    monkeypatch.setattr(ag, "_client", lambda: shared)
    cli.main(["agent", "--base", base.name, "--max-drugs", "0"])
    run = base / "agent_claude-opus-5-5_medium"
    report = json.loads((run / "report.json").read_text())
    assert report["runs"] == 4 and report["targets_reviewed"] == 2
    tr = pd.read_csv(run / "target_ranks_full.csv").set_index("event")
    assert tr.loc["erectile dysfunction", "rank_agent"] == 1


def test_fresh_window_drops_items_prac_already_handled(tiny_aems, tmp_path, monkeypatch):
    """--from builds a fresh test set from later meetings only."""
    monkeypatch.setenv("TRACE_DATA", str(tiny_aems))
    cli.main(["ingest"])
    with pytest.raises(SystemExit):  # nothing adopted after the last meeting in the key
        cli.main(["postcutoff", "--cutoff", "2020-12-31", "--key", str(key_file(tmp_path)), "--from", "2021-12-31"])
    cli.main(["postcutoff", "--cutoff", "2020-12-31", "--key", str(key_file(tmp_path)), "--from", "2021-04-30"])
    base = tiny_aems / "processed" / "postcutoff_2020-12-31_pi_update_from-2021-04-30"
    cand = pd.read_parquet(base / "scored_candidates.parquet")
    got = dict(zip(zip(cand["drug_key"], cand["event"]), cand["label"]))
    # Only the June 2021 meeting counts: spironolactone AKI. Atorvastatin (March 2021) is out entirely.
    assert got == {("SPIRONOLACTONE", "acute kidney injury"): 1}
    audit = json.loads((base / "audit.json").read_text())
    assert audit["window_start"] == "2021-04-30"
