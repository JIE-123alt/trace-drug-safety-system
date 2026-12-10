"""Answer keys: when did regulators confirm each drug-harm pair?

1. EU time-indexed SmPC dataset (Kefala, Painter, Bukhari and Sessa;
   github.com/mauriziosessaku/UnionRegister_SmPCs_Database, data lock
   15 Dec 2025). One row per product x adverse event, with the date the event
   entered the label ("Date Added", the procedure closing date) and whether it
   was there at approval ("Clinical Trial (Baseline)") or added later
   ("Post-Approval Discovery"). The authors warn that the closing date is not
   the date a signal was first detected; detection usually comes months
   earlier, so lead times measured against it are generous to every method.

2. MADRAC endorsed signals (NPRA Malaysia, Pharmacovigilance Annual Report
   2024). Small, hand-entered CSV; see data/reference/madrac_2024_signals.csv.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .drugnames import clean_name

EU_COLUMNS = {
    "inn": "inn",
    "Brand_Name": "brand",
    "Source": "source",
    "Date Added": "date_added",
    "Reference Date": "reference_date",
    "MedDRA_PT_Term": "pt",
    "MedDRA_HLT_Term": "hlt",
    "MedDRA_HLGT_Term": "hlgt",
    "MedDRA_SOC_Term": "soc",
    "MedDRA_Match_Method": "match_method",
    "ATC_Level_5_Code": "atc5",
}


def load_eu_reference(path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load and clean the EU dataset. Returns (pairs, audit).

    pairs has one row per (drug_key, pt) with the FIRST date that pair
    appeared on any EU label for that ingredient, and whether that first
    appearance was at approval (baseline) or afterwards (post_approval).
    Taking the earliest date across brands matters for biosimilars and
    generics, whose own labels copy events the originator already carried.
    """
    if str(path).endswith((".pkl", ".pickle")):
        raw = pd.read_pickle(path)
    elif str(path).endswith(".parquet"):
        raw = pd.read_parquet(path)
    else:
        raw = pd.read_excel(path)
    df = raw.rename(columns=EU_COLUMNS)[list(EU_COLUMNS.values())].copy()
    audit = {"rows_in_file": len(df)}

    df["date_added"] = pd.to_datetime(df["date_added"], errors="coerce")
    audit["dropped_bad_date"] = int(df["date_added"].isna().sum())
    df = df[df["date_added"].notna()]

    audit["dropped_no_meddra_pt"] = int(df["pt"].isna().sum())
    df = df[df["pt"].notna()]

    df["drug_key"] = df["inn"].fillna("").map(clean_name)
    audit["dropped_no_inn"] = int((df["drug_key"] == "").sum())
    df = df[df["drug_key"] != ""]

    df["pt"] = df["pt"].str.strip().str.lower()
    for c in ("hlt", "hlgt", "soc"):
        df[c] = df[c].str.strip().str.lower()
    df["is_baseline"] = df["source"].str.contains("Baseline", case=False, na=False)

    df = df.sort_values(["drug_key", "pt", "date_added", "is_baseline"], ascending=[True, True, True, False])
    first = df.groupby(["drug_key", "pt"], as_index=False).first()
    first["status"] = first["is_baseline"].map({True: "baseline", False: "post_approval"})
    # First authorisation date of each ingredient = its earliest label date.
    first["drug_first_label"] = first.groupby("drug_key")["date_added"].transform("min")
    audit["pairs"] = len(first)
    audit["pairs_post_approval"] = int((first["status"] == "post_approval").sum())
    audit["ingredients"] = first["drug_key"].nunique()
    audit["latest_date_added"] = str(first["date_added"].max().date())
    cols = ["drug_key", "pt", "hlt", "hlgt", "soc", "date_added", "status",
            "drug_first_label", "brand", "atc5", "match_method"]
    return first[cols].reset_index(drop=True), audit


def pt_hierarchy(pairs: pd.DataFrame) -> pd.DataFrame:
    """PT -> HLT/HLGT/SOC as recorded in the EU dataset.

    This is the fallback when no MedDRA licence is available: it covers only
    PTs that appear on some EU label, and keeps one SOC per PT (the dataset
    authors note this may not be MedDRA's primary SOC)."""
    return (pairs[["pt", "hlt", "hlgt", "soc"]].dropna(subset=["pt"])
            .drop_duplicates("pt").reset_index(drop=True))


def load_madrac(path: Path) -> pd.DataFrame:
    """Load the hand-entered MADRAC list. Rows without an endorsement date are
    kept but flagged, because RQ4 needs a date to cut the data before it."""
    df = pd.read_csv(path, dtype=str, comment="#").fillna("")
    df["drug_key"] = df["drug"].map(clean_name)
    df["pt"] = df["event_pt"].str.strip().str.lower()
    df["endorsement_date"] = pd.to_datetime(df["endorsement_date"], errors="coerce")
    df["usable"] = df["endorsement_date"].notna() & (df["pt"] != "")
    return df
