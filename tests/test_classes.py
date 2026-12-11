"""Drug classes (ATC siblings): parsing, the Wikidata map and class features."""
import io
import json

import numpy as np
import pandas as pd
import pytest

from trace_pv import agent as ag
from trace_pv import classes, cli, learned


def test_atc_codes_are_parsed_from_messy_cells():
    assert classes.atc_codes("G03AC09, G03AC10") == ["G03AC09", "G03AC10"]
    assert classes.atc_codes("n02cd01") == ["N02CD01"]
    assert classes.atc_codes("N02CD") == ["N02CD"]
    assert classes.atc_codes(None) == [] and classes.atc_codes(float("nan")) == []
    assert classes.atc_codes("not a code 123") == []


def test_eu_dataset_codes_win_over_the_extra_map():
    ref = pd.DataFrame({"drug_key": ["PEMBROLIZUMAB", "PEMBROLIZUMAB"], "atc5": ["L01FF02", "L01FF02"]})
    extra = pd.DataFrame({"drug_key": ["PEMBROLIZUMAB", "PEMBROLIZUMAB", "IOHEXOL"],
                          "atc": ["L01XC18", "L01FF02", "V08AB02"], "source": "wikidata"})
    t = classes.atc_table(ref, extra)
    assert sorted(zip(t["drug_key"], t["atc"], t["source"])) == [
        ("IOHEXOL", "V08AB02", "wikidata"), ("PEMBROLIZUMAB", "L01FF02", "eu_dataset")]


def cgrp():
    atc = pd.DataFrame({"drug_key": ["ERENUMAB", "GALCANEZUMAB", "FREMANEZUMAB", "RIMEGEPANT"],
                        "atc": ["N02CD01", "N02CD02", "N02CD03", "N02CD06"], "source": "test"})
    pool = pd.DataFrame([("GALCANEZUMAB", "raynaud's phenomenon", 7, 1.2),
                         ("FREMANEZUMAB", "raynaud's phenomenon", 6, 0.8),
                         ("RIMEGEPANT", "raynaud's phenomenon", 2, 2.0),     # fewer than 3 reports
                         ("ERENUMAB", "raynaud's phenomenon", 22, 0.5),      # the drug itself never counts
                         ("GALCANEZUMAB", "headache", 50, -0.3)],            # not a signal
                        columns=["drug_key", "event", "a", "ic025"])
    cand = pd.DataFrame({"drug_key": ["ERENUMAB", "ERENUMAB", "OTHER"],
                         "event": ["raynaud's phenomenon", "headache", "raynaud's phenomenon"]}, index=[10, 11, 12])
    known = pd.DataFrame({"drug_key": ["FREMANEZUMAB"], "event": ["raynaud's phenomenon"]})
    return atc, pool, cand, known


def test_class_features_count_signalling_and_labelled_siblings():
    atc, pool, cand, known = cgrp()
    f = classes.class_features(cand, pool, atc, known)
    assert list(f.index) == [10, 11, 12]
    assert f.loc[10, "class_signal_drugs"] == 2      # galcanezumab and fremanezumab
    assert f.loc[10, "class_drugs"] == 3             # siblings with any reports
    assert f.loc[10, "class_labelled_drugs"] == 1    # fremanezumab's label
    assert f.loc[11, "class_signal_drugs"] == 0 and f.loc[11, "class_labelled_drugs"] == 0
    assert f.loc[12].isna().all()                    # no ATC code: unknown, not zero
    x = learned.features(cand.assign(**{c: f[c] for c in f}, a=5, eb05=2.0, ic025=0.1, ror_lower=2.0,
                                     n_event=100, n_drug=50), reference_stub(), pd.Timestamp("2025-12-31"))
    assert set(learned.CLASS_FEATURES) <= set(x.columns)
    assert x.loc[10, "class_signal_share"] == pytest.approx(2 / 3)
    assert np.isnan(x.loc[12, "class_signal_share"])


def reference_stub():
    return pd.DataFrame({"drug_key": ["ERENUMAB"], "event": ["headache"], "hlt": ["h"], "soc": ["s"],
                         "status": ["baseline"], "date_added": [pd.NaT],
                         "drug_first_label": [pd.Timestamp("2018-07-26")]})


def test_class_lane_follows_the_new_kind_lane():
    df = pd.DataFrame({"drug_key": ["A"] * 6, "event": list("uvwxyz"), "a": [5] * 6,
                       "eb05": [6, 5, 4, 3, 2, 1.0], "learned": [6, 5, 4, 3, 2, 1.0],
                       "new_kind_term": [False, False, False, False, True, False],
                       "class_lane": [False, True, False, False, True, True]})
    out = ag.shortlist(df, per_drug=4, score_col="learned", new_kind_lane=1, extra_lanes=(("class_lane", "eb05", 2),))
    assert out["A"] == ["u", "y", "v", "z"]  # y is in the new-kind lane already, so the class lane takes v and z
    assert ag.shortlist(df, per_drug=3, score_col="learned", extra_lanes=(("class_lane", "eb05", 1),))["A"] == ["u", "w", "v"]


def test_wikidata_map_and_fetch(tmp_path, monkeypatch):
    payload = {"results": {"bindings": [
        {"item": {"value": "http://www.wikidata.org/entity/Q1"}, "label": {"value": "iohexol"}, "atc": {"value": "V08AB02"}},
        {"item": {"value": "http://www.wikidata.org/entity/Q2"}, "label": {"value": "levonorgestrel and ethinylestradiol"},
         "atc": {"value": "G03AA07"}},
        {"item": {"value": "http://www.wikidata.org/entity/Q3"}, "label": {"value": "something"}, "atc": {"value": "bad"}}]}}
    monkeypatch.setattr(classes.urllib.request, "urlopen",
                        lambda req, timeout=0: io.BytesIO(json.dumps(payload).encode()))
    mapped, audit = classes.fetch_wikidata_atc(tmp_path)
    assert dict(zip(mapped["drug_key"], mapped["atc"])) == {"IOHEXOL": "V08AB02",
                                                            "ETHINYLESTRADIOL / LEVONORGESTREL": "G03AA07"}
    assert audit["rows"] == 3 and audit["drug_keys"] == 2
    table = classes.load_atc(None, tmp_path)
    assert set(table["source"]) == {"wikidata"} and len(table) == 2


def test_learned_with_class_features(tiny_aems, monkeypatch):
    from tests.test_learned_model import fake_reference
    monkeypatch.setenv("TRACE_DATA", str(tiny_aems))
    cli.main(["ingest"])
    fake_reference(tiny_aems / "ref.pkl")
    cli.main(["reference", "--eu", str(tiny_aems / "ref.pkl")])
    args = ["learned", "--train-cutoff", "2020-03-31", "--cutoff", "2020-06-30", "--horizon", "0.25", "--class-features"]
    with pytest.raises(SystemExit):  # no ATC codes anywhere yet
        cli.main(args)
    pd.DataFrame({"drug_key": ["ATORVASTATIN", "SPIRONOLACTONE", "ASPIRIN"], "atc": ["C10AA05", "C10AA99", "B01AC06"],
                  "name": "x", "wikidata": "Q", "source": "wikidata"}).to_csv(
        tiny_aems / "reference" / classes.WIKIDATA_FILE, index=False)
    cli.main(["atc"])
    cli.main(args)
    out = tiny_aems / "processed" / "learned_validation_2020-03-31_2020-06-30_pt_h0.25"
    assert "learned_class" in json.loads((out / "model.json").read_text())
    lanes = pd.read_csv(out / "two_lane_shortlists.csv")
    assert (lanes["class_lane"] == 3).any() and lanes["primary"].sum() == 0  # no INDI here, so no primary row
    audit = json.loads((out / "audit.json").read_text())
    assert audit["class"]["atc_drugs"] == 3 and audit["class"]["candidates_with_class"] > 0
    cand = pd.read_parquet(out / "scored_candidates.parquet")
    assert {"class_signal_drugs", "class_drugs", "class_lane", "learned_class"} <= set(cand.columns)
