"""Download, read and de-duplicate FDA AEMS (formerly FAERS) quarterly files.

The FDA publishes one zip per quarter at
https://fis.fda.gov/extensions/fpd-qde-faers/fpd-qde-faers.html
Each zip holds dollar-separated text tables. TRACE needs three of them:

* DEMO: one row per case version (who, when, where)
* DRUG: the medicines on each report, with their role (PS primary suspect,
  SS secondary suspect, C concomitant, I interacting)
* REAC: the reactions on each report, as MedDRA preferred-term text

and the list of deleted cases that the FDA ships with recent quarters.

De-duplication follows the FDA's own advice for these files: one case can
appear in several versions, so keep the latest version of each CASEID
(highest FDA_DT, then highest PRIMARYID). TRACE adds one rule for time
splits: when evaluating at a cutoff date, keep the latest version that
existed *on that date*, so no later follow-up information leaks backwards.
"""
from __future__ import annotations

import io
import re
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd

BASE_URL = "https://fis.fda.gov/content/Exports/"

# Columns we keep from each table. Missing columns (older quarters) are filled
# with empty strings so every quarter has the same shape.
KEEP = {
    "demo": [
        "primaryid", "caseid", "caseversion", "i_f_code", "event_dt",
        "init_fda_dt", "fda_dt", "rept_cod", "age", "age_cod", "sex",
        "occp_cod", "reporter_country", "occr_country",
    ],
    "drug": ["primaryid", "caseid", "drug_seq", "role_cod", "drugname", "prod_ai", "route"],
    "reac": ["primaryid", "caseid", "pt"],
    "indi": ["primaryid", "caseid", "indi_drug_seq", "indi_pt"],
    "deleted": ["caseid"],
}
# Tables a quarter may lack: deleted-case lists only exist in recent quarters,
# and INDI (reported indications) is used only for the indication check.
OPTIONAL = {"deleted", "indi"}

_MEMBER_PATTERNS = {
    # FDA re-issued some tables with a suffix (2018Q1 ships DEMO18Q1_new.txt).
    "demo": re.compile(r"^DEMO\d{2}Q\d(_new)?\.TXT$", re.I),
    "drug": re.compile(r"^DRUG\d{2}Q\d(_new)?\.TXT$", re.I),
    "reac": re.compile(r"^REAC\d{2}Q\d(_new)?\.TXT$", re.I),
    "indi": re.compile(r"^INDI\d{2}Q\d(_new)?\.TXT$", re.I),
    "deleted": re.compile(r"^DELE.*\.TXT$", re.I),
}


@dataclass(frozen=True, order=True)
class Quarter:
    year: int
    q: int

    @classmethod
    def parse(cls, text: str) -> "Quarter":
        m = re.fullmatch(r"(\d{4})\s*[Qq]([1-4])", text.strip())
        if not m:
            raise ValueError(f"Quarter must look like 2024Q3, got {text!r}")
        return cls(int(m.group(1)), int(m.group(2)))

    def __str__(self) -> str:
        return f"{self.year}Q{self.q}"

    def next(self) -> "Quarter":
        return Quarter(self.year + (self.q == 4), 1 if self.q == 4 else self.q + 1)

    @property
    def end_date(self) -> str:
        """Last day of the quarter as YYYYMMDD, the format AEMS uses."""
        return f"{self.year}{['0331', '0630', '0930', '1231'][self.q - 1]}"


def quarter_range(start: str, end: str) -> list[Quarter]:
    a, b = Quarter.parse(start), Quarter.parse(end)
    if a < Quarter(2012, 4):
        raise ValueError("FAERS/AEMS ASCII files start at 2012Q4; older AERS files use a different layout.")
    out = []
    while a <= b:
        out.append(a)
        a = a.next()
    return out


def candidate_urls(qtr: Quarter) -> list[str]:
    """The FDA is inconsistent about upper/lower case 'q' in file names."""
    return [f"{BASE_URL}faers_ascii_{qtr.year}{c}{qtr.q}.zip" for c in ("q", "Q")]


def download_quarter(qtr: Quarter, raw_dir: Path, retries: int = 3) -> Path:
    """Download one quarter's zip into raw_dir. Skips files already present."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / f"faers_ascii_{qtr.year}q{qtr.q}.zip"
    if dest.exists() and zipfile.is_zipfile(dest):
        return dest
    last_err: Exception | None = None
    for url in candidate_urls(qtr):
        for attempt in range(retries):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "trace-pv research client"})
                with urllib.request.urlopen(req, timeout=120) as resp, open(dest.with_suffix(".part"), "wb") as fh:
                    while chunk := resp.read(1 << 20):
                        fh.write(chunk)
                dest.with_suffix(".part").rename(dest)
                if not zipfile.is_zipfile(dest):
                    dest.unlink()
                    raise IOError(f"{url} did not return a zip file")
                return dest
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code == 404:
                    break  # try the other spelling
                time.sleep(2 ** attempt)
            except (urllib.error.URLError, IOError, TimeoutError) as e:
                last_err = e
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Could not download {qtr}: {last_err}")


def _read_table(raw: bytes, kind: str) -> tuple[pd.DataFrame, int]:
    """Read one $-separated table. Returns the frame and the number of
    malformed lines that had to be skipped (reported, never hidden)."""
    text = raw.decode("latin-1")
    if kind == "deleted":
        # Deleted-case files are a bare list of CASEIDs, sometimes with no header.
        ids = [ln.strip().split("$")[0] for ln in text.splitlines() if ln.strip()]
        ids = [i for i in ids if i.isdigit()]
        return pd.DataFrame({"caseid": ids}), 0
    # pandas pads rows with too FEW fields instead of skipping them, so drop
    # those first (usually a record broken by an embedded line break).
    lines = text.splitlines()
    need = lines[0].count("$") if lines else 0
    n_lines = sum(1 for ln in lines[1:] if ln.strip())
    text = "\n".join([lines[0], *(ln for ln in lines[1:] if ln.count("$") >= need)]) if lines else ""
    df = pd.read_csv(
        io.StringIO(text), sep="$", dtype=str, quoting=3, keep_default_na=False,
        on_bad_lines="skip", engine="c",
    )
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns={"i_f_cod": "i_f_code"})  # renamed in 2014Q3
    for col in KEEP[kind]:
        if col not in df.columns:
            df[col] = ""
    df = df[KEEP[kind]].apply(lambda s: s.str.strip())
    return df, max(n_lines - len(df), 0)


def ingest_quarter(zip_path: Path, qtr: Quarter, interim_dir: Path,
                   kinds: tuple[str, ...] | None = None) -> dict[str, int]:
    """Convert one quarter's zip into parquet files (only `kinds` if given).
    Returns row counts and the number of skipped malformed lines per table,
    for the data-audit log."""
    stats: dict[str, int] = {}
    with zipfile.ZipFile(zip_path) as zf:
        members = {name.rsplit("/", 1)[-1]: name for name in zf.namelist()}
        for kind, pat in _MEMBER_PATTERNS.items():
            if kinds is not None and kind not in kinds:
                continue
            hits = [full for base, full in members.items() if pat.match(base)]
            reissued = [h for h in hits if "_new" in h.rsplit("/", 1)[-1].lower()]
            if kind != "deleted" and reissued:
                hits = reissued  # the corrected re-issue replaces the original table
            if not hits:
                if kind not in OPTIONAL:
                    raise FileNotFoundError(f"{zip_path.name}: no {kind.upper()} table")
                continue
            frames, skipped = [], 0
            for name in hits:
                df, s = _read_table(zf.read(name), kind)
                frames.append(df)
                skipped += s
            df = pd.concat(frames, ignore_index=True)
            df["quarter"] = str(qtr)
            out = interim_dir / kind / f"{qtr}.parquet"
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(out, index=False)
            stats[f"{kind}_rows"] = len(df)
            stats[f"{kind}_skipped_lines"] = skipped
    return stats


def latest_versions_sql(interim_dir: Path, cutoff: str | None = None) -> str:
    """SQL that returns one row per case: its latest version on or before the
    cutoff (YYYYMMDD), with FDA-deleted cases removed.

    Deletions are applied regardless of date: they mark invalid or duplicate
    cases, which is a data-quality fact, not safety information."""
    demo = (interim_dir / "demo" / "*.parquet").as_posix()
    deleted = interim_dir / "deleted"
    where = [f"fda_dt <= '{cutoff}'"] if cutoff else []
    where.append("fda_dt <> ''")
    if deleted.exists() and any(deleted.glob("*.parquet")):
        where.append(f"caseid NOT IN (SELECT caseid FROM read_parquet('{(deleted / '*.parquet').as_posix()}'))")
    return f"""
        SELECT * FROM read_parquet('{demo}')
        WHERE {' AND '.join(where)}
        QUALIFY row_number() OVER (
            PARTITION BY caseid
            ORDER BY fda_dt DESC, TRY_CAST(primaryid AS BIGINT) DESC
        ) = 1
    """


def dedup_cases(interim_dir: Path, cutoff: str | None = None,
                con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    con = con or duckdb.connect()
    return con.sql(latest_versions_sql(interim_dir, cutoff)).df()
