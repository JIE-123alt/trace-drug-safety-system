from trace_pv import aems


def ingest_all(root):
    out = {}
    for z in sorted((root / "raw").glob("*.zip")):
        q = aems.Quarter.parse(z.stem.split("_")[-1])
        out[str(q)] = aems.ingest_quarter(z, q, root / "interim")
    return out


def test_quarter_parsing_and_range():
    assert str(aems.Quarter.parse("2024q4").next()) == "2025Q1"
    assert [str(q) for q in aems.quarter_range("2023Q3", "2024Q1")] == ["2023Q3", "2023Q4", "2024Q1"]
    assert aems.candidate_urls(aems.Quarter(2026, 3))[0].endswith("faers_ascii_2026q3.zip")


def test_ingest_reports_skipped_lines(tiny_aems):
    stats = ingest_all(tiny_aems)
    assert stats["2020Q1"]["demo_rows"] == 3
    assert stats["2020Q2"]["demo_skipped_lines"] == 1  # the malformed row is counted, not hidden
    assert stats["2020Q2"]["deleted_rows"] == 1


def test_dedup_keeps_latest_version_and_drops_deleted(tiny_aems):
    ingest_all(tiny_aems)
    cases = aems.dedup_cases(tiny_aems / "interim")
    assert set(cases["caseid"]) == {"100", "200", "500"}
    assert cases.set_index("caseid").loc["100", "primaryid"] == "1002"


def test_dedup_as_of_cutoff_uses_version_known_then(tiny_aems):
    ingest_all(tiny_aems)
    cases = aems.dedup_cases(tiny_aems / "interim", cutoff="20200331")
    assert cases.set_index("caseid").loc["100", "primaryid"] == "1001"
    assert "500" not in set(cases["caseid"])
