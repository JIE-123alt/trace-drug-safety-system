"""Reported indications (INDI) and the indication check on shortlists."""
import shutil

import duckdb
import pandas as pd
import pytest

from tests.conftest import demo, drug, indi, reac, write_quarter
from trace_pv import anatomy, cli
from trace_pv.counts import build_drug_key_table, drug_indications

KYM = ("KYMRIAH", "TISAGENLECLEUCEL")
LIS = ("LISINOPRIL 10MG", "LISINOPRIL")


@pytest.fixture
def indi_aems(tmp_path):
    """Six CAR-T cases and one lisinopril case. Case 4 gives an unknown
    indication; in case 6 lisinopril is concomitant and its hypertension
    indication belongs to drug_seq 2, not to the CAR-T; case 3's follow-up in
    Q2 changes its indication."""
    raw = tmp_path / "raw"
    raw.mkdir()
    q1_demo = [demo(i * 10 + 1, i, 1, "20210115") for i in range(1, 8)]
    q1_drug = [drug(i * 10 + 1, i, 1, "PS", *KYM) for i in range(1, 7)]
    q1_drug += [drug(61, 6, 2, "C", *LIS), drug(71, 7, 1, "PS", *LIS)]
    q1_reac = [reac(i * 10 + 1, i, "Cytokine release syndrome") for i in range(1, 8)]
    q1_indi = [indi(11, 1, 1, "B-cell type acute leukaemia"), indi(21, 2, 1, "B-cell type acute leukaemia"),
               indi(31, 3, 1, "B-cell type acute leukaemia"), indi(41, 4, 1, "Product used for unknown indication"),
               indi(51, 5, 1, "Diffuse large B-cell lymphoma"), indi(61, 6, 1, "B-cell type acute leukaemia"),
               indi(61, 6, 2, "Hypertension"), indi(71, 7, 1, "Hypertension")]
    write_quarter(raw / "faers_ascii_2021q1.zip", "21", 1, q1_demo, q1_drug, q1_reac, indi_rows=q1_indi)
    write_quarter(raw / "faers_ascii_2021q2.zip", "21", 2, [demo(32, 3, 2, "20210501", init="20210115")],
                  [drug(32, 3, 1, "PS", *KYM)], [reac(32, 3, "Cytokine release syndrome")],
                  indi_rows=[indi(32, 3, 1, "Acute lymphocytic leukaemia")])
    return tmp_path


def _indications(root, cutoff, **kw):
    cli.main(["ingest"])
    con = duckdb.connect()
    keys = build_drug_key_table(root / "interim", None, None, con)
    return drug_indications(root / "interim", cutoff, keys, con=con, **kw)


def test_drug_indications_follow_the_counting_rules(indi_aems, monkeypatch):
    monkeypatch.setenv("TRACE_DATA", str(indi_aems))
    ind = _indications(indi_aems, "20210331").set_index(["drug_key", "indication"])
    # Cases 1, 2, 3, 6 of the 5 CAR-T cases with a known indication (case 4 is unknown).
    assert ind.loc[("TISAGENLECLEUCEL", "b-cell type acute leukaemia"), "cases"] == 4
    assert ind.loc[("TISAGENLECLEUCEL", "b-cell type acute leukaemia"), "share"] == pytest.approx(0.8)
    assert ("TISAGENLECLEUCEL", "hypertension") not in ind.index    # drug_seq 2's indication
    assert ("TISAGENLECLEUCEL", "diffuse large b-cell lymphoma") not in ind.index  # one case < min_cases
    assert not any(i.startswith("product used") for _, i in ind.index)
    all_rows = _indications(indi_aems, "20210331", min_cases=1, min_share=0).set_index(["drug_key", "indication"])
    assert all_rows.loc[("LISINOPRIL", "hypertension"), "cases"] == 1  # case 6's lisinopril is concomitant
    later = _indications(indi_aems, "20211231").set_index(["drug_key", "indication"])
    assert later.loc[("TISAGENLECLEUCEL", "b-cell type acute leukaemia"), "cases"] == 3  # case 3 updated


def test_no_indi_table_gives_empty_frame(tiny_aems, monkeypatch):
    monkeypatch.setenv("TRACE_DATA", str(tiny_aems))
    assert _indications(tiny_aems, "20201231").empty


def test_ingest_tables_option_adds_indications_and_keeps_the_log(indi_aems, monkeypatch):
    monkeypatch.setenv("TRACE_DATA", str(indi_aems))
    cli.main(["ingest"])
    shutil.rmtree(indi_aems / "interim" / "indi")
    cli.main(["ingest", "--tables", "indi"])
    assert (indi_aems / "interim" / "indi" / "2021Q1.parquet").exists()
    log = pd.read_csv(indi_aems / "processed" / "ingest_log.csv").set_index("quarter")
    assert log.loc["2021Q1", "demo_rows"] == 7 and log.loc["2021Q1", "indi_rows"] == 8


def test_indication_terms_match_the_disease_and_its_course_only():
    cand = pd.DataFrame({"drug_key": ["T"] * 4 + ["L"] * 2 + ["O"],
                         "event": ["b-cell type acute leukaemia", "acute lymphocytic leukaemia recurrent",
                                   "immune effector cell-associated neurotoxicity syndrome", "lymphoma",
                                   "pulmonary hypertension", "hypertension", "pain in extremity"]})
    ind = pd.DataFrame({"drug_key": ["T", "T", "L", "O"],
                        "indication": ["b-cell type acute leukaemia", "acute lymphocytic leukaemia",
                                       "hypertension", "pain"]})
    hit = anatomy.indication_terms(cand, ind)
    assert hit.tolist()[:2] == ["b-cell type acute leukaemia", "acute lymphocytic leukaemia"]
    assert hit.iloc[[2, 3, 4, 6]].isna().all()  # a new harm, another disease, another organ, another symptom
    assert hit.iloc[5] == "hypertension"
    assert anatomy.indication_terms(cand, ind.iloc[0:0]).isna().all()


def test_both_filters_clear_the_lane_for_a_new_harm(indi_aems, monkeypatch):
    """The tisagenlecleucel case from the real validation run: the treated
    leukaemia and a product-quality term sat ahead of ICANS."""
    from trace_pv import agent as ag
    monkeypatch.setenv("TRACE_DATA", str(indi_aems))
    cli.main(["ingest"])
    keys = build_drug_key_table(indi_aems / "interim", None, None, duckdb.connect())
    ind = drug_indications(indi_aems / "interim", "20210331", keys)
    cand = pd.DataFrame({"drug_key": ["TISAGENLECLEUCEL"] * 3, "a": [9, 8, 7], "eb05": [9.0, 8.0, 7.0],
                         "event": ["b-cell type acute leukaemia", "out of specification test results",
                                   "immune effector cell-associated neurotoxicity syndrome"]})
    keep = cand[anatomy.indication_terms(cand, ind).isna() & anatomy.non_reaction_terms(cand["event"]).isna()]
    assert ag.shortlist(keep, per_drug=1)["TISAGENLECLEUCEL"] == ["immune effector cell-associated neurotoxicity syndrome"]
