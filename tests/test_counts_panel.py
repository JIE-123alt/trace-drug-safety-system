"""The one-pass panel must give exactly the counts report_counts gives at
every cutoff, on randomised data with follow-up versions, same-day
versions, deletions, non-suspect roles and unmapped drugs."""
import random

import duckdb
import pandas as pd
import pytest

from tests.conftest import DEMO_H, DRUG_H, REAC_H, demo, drug, reac, write_quarter
from tests.test_aems import ingest_all
from trace_pv.counts import build_drug_key_table, report_counts, report_counts_panel

DRUGS = [("LIPITOR", "ATORVASTATIN CALCIUM"), ("Aspirin", ""), ("ALDACTONE", "SPIRONOLACTONE"),
         ("XARELTO", "RIVAROXABAN"), ("MYSTERY HERB", ""), ("PRADAXA", "DABIGATRAN ETEXILATE")]
EVENTS = ["Myalgia", "Nausea", "Rash", "Acute kidney injury", "Headache", "Erectile dysfunction", " "]
ROLES = ["PS", "SS", "C", "I"]


def random_quarters(root, seed):
    rng = random.Random(seed)
    raw = root / "raw"
    raw.mkdir()
    quarters = [(2020, 1), (2020, 2), (2020, 3), (2020, 4)]
    days = {q: [f"{q[0]}{m:02d}{d:02d}" for m in range(3 * q[1] - 2, 3 * q[1] + 1) for d in (3, 15, 28)]
            for q in quarters}
    pid = 10_000
    case_versions = {}  # caseid -> number of versions so far
    deleted = set()
    for qi, q in enumerate(quarters):
        dem, dru, rea = [], [], []
        n_new, n_follow = 25, 10 if qi else 0
        cases = [rng.randrange(1, 10_000) for _ in range(n_new)]
        if case_versions:
            cases += rng.sample(sorted(case_versions), min(n_follow, len(case_versions)))
        for cid in cases:
            pid += rng.choice([1, 1, 1, 2])
            ver = case_versions.get(cid, 0) + 1
            case_versions[cid] = ver
            dt = rng.choice(days[q])
            dem.append(demo(pid, cid, ver, dt))
            if rng.random() < 0.1:  # a second version filed the same day
                pid += 1
                dem.append(demo(pid, cid, ver + 1, dt))
                case_versions[cid] = ver + 1
            for seq in range(1, rng.randint(1, 3) + 1):
                name, ai = rng.choice(DRUGS)
                dru.append(drug(pid, cid, seq, rng.choice(ROLES), name, ai))
            for ev in rng.sample(EVENTS, rng.randint(0, 3)):
                rea.append(reac(pid, cid, ev))
        dele = None
        if qi >= 2:
            dele = [str(c) for c in rng.sample(sorted(case_versions), 3)]
            deleted |= set(dele)
        write_quarter(raw / f"faers_ascii_{q[0]}q{q[1]}.zip", str(q[0])[2:], q[1], dem, dru, rea, dele)
    return root


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("targets", [None, {"ATORVASTATIN", "DABIGATRAN", "ASPIRIN"}])
def test_panel_matches_report_counts(tmp_path, seed, targets):
    root = random_quarters(tmp_path, seed)
    ingest_all(root)
    interim = root / "interim"
    con = duckdb.connect()
    keys = build_drug_key_table(interim, {"ATORVASTATIN", "SPIRONOLACTONE", "DABIGATRAN", "ASPIRIN"}, None, con)
    keys.loc[keys["key_source"] == "unmatched", "drug_key"] = ""  # some names never map
    cutoffs = ["20200215", "20200331", "20200615", "20200630", "20200930", "20201010", "20201231", "20191231"]
    panel = dict(report_counts_panel(interim, cutoffs, keys, target_drugs=targets, min_a=1, con=con))
    assert list(panel) == sorted(cutoffs)
    for cut in cutoffs:
        exact = report_counts(interim, cut, keys, target_drugs=targets, con=duckdb.connect())
        got = panel[cut]
        pd.testing.assert_frame_equal(got.reset_index(drop=True), exact.reset_index(drop=True),
                                      check_dtype=False, obj=f"cutoff {cut}")
    assert panel["20191231"].empty and not panel["20201231"].empty


def test_panel_with_event_map_and_min_a(tiny_aems):
    ingest_all(tiny_aems)
    interim = tiny_aems / "interim"
    con = duckdb.connect()
    keys = build_drug_key_table(interim, None, None, con)
    emap = pd.DataFrame({"pt": ["myalgia", "nausea", "erectile dysfunction"],
                         "event": ["musculoskeletal", "gastro", "reproductive"]})
    for min_a in (1, 2):
        panel = dict(report_counts_panel(interim, ["20200331", "20200630"], keys, emap, min_a=min_a, con=con))
        for cut, got in panel.items():
            exact = report_counts(interim, cut, keys, emap, min_a=min_a, con=duckdb.connect())
            pd.testing.assert_frame_equal(got.reset_index(drop=True), exact.reset_index(drop=True), check_dtype=False)
