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


def test_ingest_accepts_reissued_table_name(tmp_path):
    """2018Q1 ships DEMO18Q1_new.txt; if both versions exist the re-issue wins."""
    import zipfile
    from tests.conftest import DEMO_H, DRUG_H, REAC_H, demo, drug, reac
    z = tmp_path / "faers_ascii_2018q1.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("ASCII/DEMO18Q1.txt", "\n".join([DEMO_H, demo(1, 1, 1, "20180101")]) + "\n")
        zf.writestr("ASCII/DEMO18Q1_new.txt", "\n".join([DEMO_H, demo(2, 2, 1, "20180102")]) + "\n")
        zf.writestr("ASCII/DRUG18Q1.txt", "\n".join([DRUG_H, drug(2, 2, 1, "PS", "ASPIRIN", "ASPIRIN")]) + "\n")
        zf.writestr("ASCII/REAC18Q1.txt", "\n".join([REAC_H, reac(2, 2, "Nausea")]) + "\n")
    stats = aems.ingest_quarter(z, aems.Quarter.parse("2018Q1"), tmp_path / "interim")
    assert stats["demo_rows"] == 1
    import pandas as pd
    assert pd.read_parquet(tmp_path / "interim" / "demo" / "2018Q1.parquet")["primaryid"].tolist() == ["2"]
