import duckdb

from trace_pv.counts import build_drug_key_table, case_ids_for_pair, report_counts
from tests.test_aems import ingest_all


def test_counts_follow_the_documented_rules(tiny_aems):
    ingest_all(tiny_aems)
    interim = tiny_aems / "interim"
    con = duckdb.connect()
    keys = build_drug_key_table(interim, None, None, con)
    c = report_counts(interim, "20201231", keys, con=con).set_index(["drug_key", "event"])
    # Cases kept: 100 (v2), 200, 500. Case 300 deleted. Aspirin in 200 is concomitant.
    assert c.loc[("ATORVASTATIN", "myalgia"), "a"] == 2
    assert c.loc[("ATORVASTATIN", "erectile dysfunction"), "a"] == 1
    assert ("ASPIRIN", "nausea") not in c.index
    assert int(c["N"].iloc[0]) == 3
    assert c.loc[("ATORVASTATIN", "myalgia"), "n_event"] == 2


def test_cutoff_hides_later_follow_up(tiny_aems):
    ingest_all(tiny_aems)
    interim = tiny_aems / "interim"
    con = duckdb.connect()
    keys = build_drug_key_table(interim, None, None, con)
    c = report_counts(interim, "20200331", keys, con=con)
    assert "erectile dysfunction" not in set(c["event"])


def test_source_records_are_retrievable(tiny_aems):
    ingest_all(tiny_aems)
    interim = tiny_aems / "interim"
    con = duckdb.connect()
    keys = build_drug_key_table(interim, None, None, con)
    ids = case_ids_for_pair(interim, "20201231", keys, "ATORVASTATIN", "myalgia", con=con)
    assert sorted(ids["caseid"]) == ["100", "200"]
