"""Known-effects filter (SIDER 4.1) and shortlist coverage."""
import gzip
import json

import numpy as np
import pandas as pd

from tests.test_aems import ingest_all
from tests.test_prac import key_file
from trace_pv import cli, known_effects, madrac
from trace_pv.counts import build_drug_key_table


def write_sider(folder, gz=True):
    folder.mkdir(parents=True, exist_ok=True)
    se = "\n".join([
        "CID1\tCID01\tC1\tLLT\tC2\tMuscle pain",
        "CID1\tCID01\tC2\tPT\tC2\tMyalgia",
        "CID1\tCID01\tC3\tPT\tC3\tErectile dysfunction",
        "CID2\tCID02\tC4\tPT\tC4\tHyperkalaemia",
        "CID3\tCID03\tC5\tPT\tC5\tNausea",
    ]) + "\n"
    if gz:
        with gzip.open(folder / "meddra_all_se.tsv.gz", "wt") as fh:
            fh.write(se)
    else:
        (folder / "meddra_all_se.tsv").write_text(se)
    (folder / "drug_names.tsv").write_text("CID1\tatorvastatin\nCID2\tspironolactone\nCID3\tacetaminophen\n")


def test_load_sider_pt_level_with_aliases(tmp_path):
    write_sider(tmp_path / "s")
    pairs, audit = known_effects.load_sider(tmp_path / "s", {"ACETAMINOPHEN": "PARACETAMOL"})
    got = set(zip(pairs["drug_key"], pairs["event"]))
    assert got == {("ATORVASTATIN", "myalgia"), ("ATORVASTATIN", "erectile dysfunction"),
                   ("SPIRONOLACTONE", "hyperkalaemia"), ("PARACETAMOL", "nausea")}
    assert audit["sider_pairs"] == 4 and (pairs["known_since"] == known_effects.SIDER_RELEASE).all()
    plain, _ = known_effects.load_sider(write_sider(tmp_path / "p", gz=False) or tmp_path / "p")
    assert len(plain) == 4


def test_remove_known_lists_positives_known_elsewhere():
    cand = pd.DataFrame({"drug_key": ["A", "A", "B"], "event": ["x", "y", "z"], "label": [1, 0, 0]})
    known = pd.DataFrame({"drug_key": ["A", "B"], "event": ["x", "z"],
                          "known_since": pd.to_datetime(["2015-10-21", "2030-01-01"])})
    out, audit = known_effects.remove_known(cand, known, pd.Timestamp("2020-12-31"))
    assert list(out["event"]) == ["y", "z"]  # B-z only became known after the cutoff
    assert audit["known_effects_removed"] == 1 and audit["positives_known_elsewhere"] == ["A | x"]
    before, audit2 = known_effects.remove_known(cand, known, pd.Timestamp("2010-01-01"))
    assert len(before) == 3 and not audit2["known_effects_applied"]


def test_shortlist_coverage():
    f = pd.DataFrame({
        "drug_key": ["A"] * 4 + ["B"] * 3,
        "event": list("abcd") + list("efg"),
        "a": [5, 5, 5, 1, 9, 9, 9],
        "eb05": [3.0, 2.0, 2.0, 9.0, 1.0, 0.5, 0.2],
        "label": [0, 1, 0, 1, 0, 0, 1],
    })
    c = known_effects.shortlist_coverage(f, "eb05", ks=(1, 2, 3))
    # A-b ties with A-c at rank 2-3 (ties count against it); A-d has a<3; B-g is 3rd
    assert c["positives"] == 3 and c["positives_with_min_a"] == 2
    assert (c["in_top1"], c["in_top2"], c["in_top3"]) == (0, 0, 2)
    assert np.isclose(c["coverage_top3"], 2 / 3)


def test_madrac_known_columns(tiny_aems, tmp_path):
    ingest_all(tiny_aems)
    interim = tiny_aems / "interim"
    con = duckdb_con()
    keys = build_drug_key_table(interim, None, None, con)
    items = tmp_path / "items.csv"
    items.write_text("drug,event_text,event_pt,endorsement_date,conservative_cutoff,source,pt_checked\n"
                     "atorvastatin,ED,Erectile dysfunction,2021-01-01,,test,no\n"
                     "atorvastatin,Nausea,Nausea,2021-01-01,,test,no\n")
    known = pd.DataFrame({"drug_key": ["ATORVASTATIN"], "event": ["erectile dysfunction"],
                          "known_since": [pd.Timestamp("2015-10-21")]})
    out = madrac.check_items(madrac.load_items(items), interim, keys, con=con, known=known).set_index("event")
    assert bool(out.loc["erectile dysfunction", "known_elsewhere"]) is True
    assert pd.isna(out.loc["erectile dysfunction", "eb05_rank_unknown_only"])
    assert bool(out.loc["nausea", "known_elsewhere"]) is False
    assert out.loc["nausea", "events_unknown_only"] == 2  # myalgia, nausea (ED cleared)


def duckdb_con():
    import duckdb
    return duckdb.connect()


def test_postcutoff_with_known_filter(tiny_aems, tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_DATA", str(tiny_aems))
    cli.main(["ingest"])
    write_sider(tiny_aems / "reference" / "sider")
    cli.main(["known-effects"])
    cli.main(["postcutoff", "--cutoff", "2020-12-31", "--key", str(key_file(tmp_path)), "--known", "sider"])
    base = tiny_aems / "processed" / "postcutoff_2020-12-31_pi_update_known-sider"
    cand = pd.read_parquet(base / "scored_candidates.parquet")
    got = dict(zip(zip(cand["drug_key"], cand["event"]), cand["label"]))
    # myalgia (known) is gone, and so is the ED "positive": SIDER had it by 2015
    assert got == {("SPIRONOLACTONE", "acute kidney injury"): 1}
    audit = json.loads((base / "audit.json").read_text())
    assert audit["positives_known_elsewhere"] == ["ATORVASTATIN | erectile dysfunction"]
    cov = pd.read_csv(base / "shortlist_coverage.csv")
    assert set(cov["method"]) == {"prr", "ror", "bcpnn", "ebgm"} and (cov["positives"] == 1).all()
    (base / "shortlist_coverage.csv").unlink()
    cli.main(["coverage", "--base", base.name])
    assert (base / "shortlist_coverage.csv").exists()
