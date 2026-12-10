import json

import pandas as pd
import pytest

from trace_pv import anatomy, cli


def reference():
    rows = [  # drug, pt, soc, status, date_added, drug_first_label
        ("A", "rash", "Skin", "baseline", None, "2010-01-01"),
        ("A", "hepatitis", "Hepatobiliary", "post_approval", "2019-05-01", "2010-01-01"),
        ("B", "neutropenia", "Blood", "post_approval", "2022-01-01", "2015-01-01"),  # after the cutoff
        ("C", "nausea", "GI", "baseline", None, "2021-06-01"),                       # drug labelled after the cutoff
    ]
    df = pd.DataFrame(rows, columns=["drug_key", "pt", "soc", "status", "date_added", "drug_first_label"])
    for c in ("date_added", "drug_first_label"):
        df[c] = pd.to_datetime(df[c])
    return df


def candidates():
    rows = [  # drug, event, a, eb05, label
        ("A", "off label use", 50, 9.0, 0), ("A", "drug ineffective", 40, 8.0, 0),
        ("A", "hepatitis", 10, 3.0, 1), ("A", "rash", 6, 1.0, 0),
        ("B", "off label use", 30, 7.0, 0), ("B", "neutropenia", 8, 2.0, 1),
        ("B", "protein-losing gastroenteropathy", 5, 1.5, 1), ("B", "rash", 4, 1.2, 0),
    ]
    df = pd.DataFrame(rows, columns=["drug_key", "event", "a", "eb05", "label"])
    for col in ("ic025", "ror_lower", "prr_rank"):
        df[col] = df["eb05"]
    return df


def test_labelled_events_uses_only_labels_dated_by_the_cutoff():
    assert anatomy.labelled_events(reference(), pd.Timestamp("2020-12-31")) == {"rash", "hepatitis"}
    assert "neutropenia" in anatomy.labelled_events(reference(), pd.Timestamp("2022-06-30"))


def test_anatomy_counts_slots_by_term_type():
    ever = {"rash", "hepatitis", "neutropenia"}
    hier = reference()[["pt", "soc"]]
    summary, top = anatomy.anatomy(candidates(), ever, hier, k=2)
    by = summary[summary["split"].str.startswith("term")].set_index("group")
    assert by.loc[False, "top2_slots"] == 3   # off label use x2, drug ineffective
    assert by.loc[True, "top2_slots"] == 1    # neutropenia, 2nd for drug B
    assert by.loc[True, "positives_in_top2"] == 1 and by.loc[False, "positives_in_top2"] == 0
    assert by["share_of_slots"].sum() == pytest.approx(1.0)
    first = top.iloc[0]
    assert first["event"] == "off label use" and first["drugs_with_it_in_top"] == 2 and not first["ever_labelled"]


def test_coverage_if_restricted_counts_lost_positives():
    ever = {"rash", "hepatitis", "neutropenia"}
    out = anatomy.coverage_if_restricted(candidates(), ever, ks=(1, 2))
    assert out["positives"] == 3 and out["positives_lost_by_restriction"] == 1  # PLGE never labelled
    assert out["in_top1"] == 2 and out["coverage_top1"] == pytest.approx(2 / 3)


def test_anatomy_command(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_DATA", str(tmp_path))
    paths = cli.default_paths().ensure()
    ref = reference()
    ref.to_parquet(paths.reference / "eu_pairs.parquet", index=False)
    ref[["pt", "soc"]].assign(hlt=None, hlgt=None).to_parquet(paths.reference / "pt_hierarchy.parquet", index=False)
    base = paths.processed / "baselines_test"
    base.mkdir()
    candidates().to_parquet(base / "scored_candidates.parquet", index=False)
    (base / "audit.json").write_text(json.dumps({"cutoff": "2020-12-31"}))
    cli.main(["anatomy", "--base", "baselines_test", "--k", "2"])
    cov = pd.read_csv(base / "coverage_ever_labelled.csv")
    assert set(cov["eligible"]) == {"all terms", "ever-labelled terms only"}
    restricted = cov[(cov["method"] == "ebgm") & (cov["eligible"] == "ever-labelled terms only")].iloc[0]
    assert restricted["positives_lost_by_restriction"] == 2  # neutropenia only labelled after the cutoff, PLGE never
    assert (base / "shortlist_anatomy_top2.csv").exists() and (base / "shortlist_top_events_top2.csv").exists()


def test_new_kind_lane_and_list_coverage():
    from trace_pv import agent as ag
    df = pd.DataFrame({"drug_key": ["A"] * 6, "event": list("uvwxyz"), "a": [5] * 6,
                       "learned": [6, 5, 4, 3, 2, 1], "eb05": [1, 2, 3, 4, 5, 6],
                       "new_kind_term": [False, False, False, True, True, False],
                       "label": [0, 0, 1, 0, 1, 0]})
    assert ag.shortlist(df, 3, "learned") == {"A": ["u", "v", "w"]}
    assert ag.shortlist(df, 3, "learned", new_kind_lane=1) == {"A": ["u", "v", "y"]}  # y beats x on eb05
    assert ag.shortlist(df, 3, "learned", new_kind_lane=5) == {"A": ["u", "y", "x"]}  # spare lane slots go back
    c = anatomy.list_coverage(df, ag.shortlist(df, 3, "learned", new_kind_lane=1))
    assert (c["positives"], c["in_list"], c["new_kind_positives"], c["new_kind_in_list"]) == (2, 1, 1, 1)
    c0 = anatomy.list_coverage(df, ag.shortlist(df, 3, "learned"))
    assert c0["in_list"] == 1 and c0["new_kind_in_list"] == 0


def test_non_reaction_terms_are_flagged_and_real_reactions_kept():
    import csv
    import re
    rows = list(csv.reader(open(anatomy.NON_REACTION_FILE)))
    assert rows[0] == ["pattern", "category", "reason"] and all(len(r) == 3 for r in rows)
    for r in rows[1:]:
        re.compile(r[0])
    ev = pd.Series(["Off label use", "product dose omission issue", "treatment noncompliance", "drug ineffective",
                    "viral load increased", "death", "hospitalisation", "exposure during pregnancy",
                    "sudden death", "immune effector cell-associated neurotoxicity syndrome", "b-cell aplasia",
                    "overdose", "drug interaction", "rash", "mitochondrial toxicity"])
    cat = anatomy.non_reaction_terms(ev)
    assert cat.iloc[:8].notna().all()
    assert cat.iloc[8:].isna().all()
    assert cat.iloc[0] == "product use" and cat.iloc[3] == "lack of efficacy"
