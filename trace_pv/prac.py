"""Post-cutoff answer key from EMA PRAC signal recommendations (RQ3).

The EU label dataset ends in December 2025, before the model's training
cutoff, so a model could "find" those harms from memory. PRAC's monthly
recommendations from mid-2026 onward were published after that cutoff, so a
hit on them cannot come from having read about the decision.

Two caveats to state in the write-up:
* PRAC agendas name the signals under discussion a few weeks before the
  recommendation, and some signals start from published case reports. A
  model may have seen those. The July 2026 and later meetings are the
  cleanest; June 2026 sits on the boundary.
* The key is small (tens of pairs) and covers only drugs PRAC discussed, so
  it is scored per drug: where does each confirmed harm rank among that
  drug's other reported events? Report each case, not a single rate.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .drugnames import clean_name


def load_prac(path: Path, tiers: tuple[str, ...] = ("pi_update",)) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, comment="#").fillna("")
    df["drug_key"] = df["substance"].map(clean_name)
    df["event"] = df["event_pt"].str.strip().str.lower()
    for c in ("adoption_date", "publication_date"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df = df[(df["event"] != "") & df["adoption_date"].notna()]
    df["is_target"] = df["tier"].isin(tiers)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- PDF parser
_HEADING = re.compile(r"^\s*(1\.\d+)\.\s+(.+?)\s+[–—-]\s+(.+?)\s*$")
_EPITT = re.compile(r"EPITT\s*(?:No|no|number)\.?\s*:?\s*(\d{4,6})")
_ADOPTED = re.compile(r"Date of adoption\s*:?\s*(\d{1,2}\s+\w+\s+\d{4})")
_PAGE_FURNITURE = re.compile(r"^\s*(EMA/PRAC/\d+/\d{4}\s+)?Page\s+\d+/\d+\s*$", re.I)


def parse_section1_text(text: str) -> pd.DataFrame:
    """Section 1 items ("Recommendations for update of the product
    information") from the plain text of a PRAC signals document.

    Only Section 1 is parsed automatically: its items have fixed labels.
    Sections 2 and 3 are tables whose cells break across lines in text
    extraction, so enter those by hand and use this parser to check them."""
    lines = [ln for ln in text.splitlines() if not _PAGE_FURNITURE.match(ln)]
    start = next((i for i, ln in enumerate(lines)
                  if re.match(r"^\s*1\.\s+Recommendations for update of the product information", ln, re.I)), None)
    end = next((i for i, ln in enumerate(lines)
                if re.match(r"^\s*2\.\s+Recommendations for submission", ln, re.I)), len(lines))
    if start is None:
        return pd.DataFrame(columns=["item", "substances", "event_text", "epitt", "adoption_date"])
    items, cur = [], None
    for ln in lines[start + 1:end]:
        m = _HEADING.match(ln)
        if m:
            cur = {"item": m.group(1), "substances": m.group(2).strip(), "event_text": m.group(3).strip(),
                   "epitt": "", "adoption_date": ""}
            items.append(cur)
            continue
        if cur is None:
            continue
        if not cur["epitt"] and (e := _EPITT.search(ln)):
            cur["epitt"] = e.group(1)
        if not cur["adoption_date"] and (a := _ADOPTED.search(ln)):
            cur["adoption_date"] = a.group(1)
    df = pd.DataFrame(items, columns=["item", "substances", "event_text", "epitt", "adoption_date"])
    df["adoption_date"] = pd.to_datetime(df["adoption_date"], errors="coerce", format="mixed")
    return df


def parse_pdf(path: Path) -> pd.DataFrame:
    from pypdf import PdfReader  # optional dependency, only needed here
    text = "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    return parse_section1_text(text).assign(source_file=Path(path).name)


def cross_check(parsed: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    """Compare parsed Section 1 items with the hand-entered pi_update rows by
    EPITT number. Anything in only one of the two needs a human look."""
    p = parsed[["epitt", "substances", "event_text", "adoption_date"]].rename(
        columns={"adoption_date": "parsed_adoption"})
    k = (key[key["tier"] == "pi_update"].groupby("epitt", as_index=False)
         .agg(entered_substances=("substance", "; ".join), entered_event=("event_text", "first"),
              entered_adoption=("adoption_date", "first")))
    m = p.merge(k, on="epitt", how="outer", indicator=True)
    m["check"] = m["_merge"].astype(str).map({"both": "in both", "left_only": "parsed only: add to the CSV",
                                  "right_only": "entered only: check the CSV"})
    same_date = m["parsed_adoption"].eq(m["entered_adoption"])
    m.loc[(m["_merge"] == "both") & ~same_date, "check"] = "adoption date differs"
    return m.drop(columns="_merge")


# --------------------------------------------------------------- evaluation
def build_frame(scored: pd.DataFrame, prac: pd.DataFrame, cutoff: pd.Timestamp,
                eu_reference: pd.DataFrame | None = None,
                end: pd.Timestamp | None = None) -> tuple[pd.DataFrame, dict]:
    """Candidates = every reported event for drugs PRAC discussed between the
    cutoff and `end`, minus events already on the EU label at the cutoff.
    Label 1 = a target-tier PRAC recommendation adopted in that window.

    PRAC items outside the target tiers (for example a signal still under
    assessment when only PI updates count) are neither positive nor negative
    yet, so they are dropped from the candidates and counted in the audit.

    `on_eu_dataset` marks drugs the EU label dataset covers. For the others
    (nationally authorised medicines such as desogestrel) already-labelled
    events cannot be removed, so the baselines are partly ranking known
    harms. Report results for the two groups separately."""
    cutoff = pd.Timestamp(cutoff)
    window = prac["adoption_date"] > cutoff
    if end is not None:
        window &= prac["adoption_date"] <= pd.Timestamp(end)
    later = prac[window]
    audit = {"cutoff": str(cutoff.date()),
             "window_end": str(later["adoption_date"].max().date()) if len(later) else None,
             "prac_rows_in_window": int(len(later)), "target_pairs": int(later["is_target"].sum()),
             "prac_rows_before_cutoff_ignored": int((prac["adoption_date"] <= cutoff).sum())}
    cand = scored[scored["drug_key"].isin(set(later["drug_key"]))].copy()
    eu_drugs: set[str] = set()
    if eu_reference is not None:
        ref = eu_reference.rename(columns={"pt": "event"}) if "event" not in eu_reference else eu_reference
        eu_drugs = set(ref["drug_key"])
        known = ref[ref["date_added"] <= cutoff][["drug_key", "event"]].drop_duplicates().assign(_known=True)
        cand = cand.merge(known, on=["drug_key", "event"], how="left")
        is_known = cand["_known"].notna()
        audit["removed_already_on_eu_label"] = int(is_known.sum())
        cand = cand[~is_known].drop(columns="_known")
    cand["on_eu_dataset"] = cand["drug_key"].isin(eu_drugs)

    targets = (later[later["is_target"]][["drug_key", "event", "adoption_date", "tier", "epitt"]]
               .sort_values("adoption_date").drop_duplicates(["drug_key", "event"]))
    pending = later[~later["is_target"]][["drug_key", "event"]].drop_duplicates()
    pending = pending.merge(targets[["drug_key", "event"]], how="left", indicator=True)
    pending = pending[pending["_merge"] == "left_only"].drop(columns="_merge").assign(_pending=True)
    cand = cand.merge(pending, on=["drug_key", "event"], how="left")
    audit["removed_other_tier_prac_items"] = int(cand["_pending"].notna().sum())
    cand = cand[cand["_pending"].isna()].drop(columns="_pending")

    cand = cand.merge(targets, on=["drug_key", "event"], how="left")
    cand["label"] = cand["tier"].notna().astype(int)
    found = cand.loc[cand["label"] == 1, ["drug_key", "event"]]
    missing = targets.merge(found, how="left", indicator=True)
    missing = missing[missing["_merge"] == "left_only"]
    audit["target_pairs_with_reports"] = int(len(found))
    audit["target_pairs_with_no_reports"] = [f"{r.drug_key} | {r.event}" for r in missing.itertuples()]
    audit["drugs"] = int(cand["drug_key"].nunique())
    audit["drugs_not_in_eu_dataset"] = sorted(set(cand["drug_key"]) - eu_drugs)
    audit["candidates"] = int(len(cand))
    return cand.reset_index(drop=True), audit


def per_target_ranks(frame: pd.DataFrame, score_columns: dict[str, str]) -> pd.DataFrame:
    """For each confirmed pair, its rank among its own drug's candidate
    events under each method (1 = top). Ties count against the method."""
    rows = []
    for _, t in frame[frame["label"] == 1].iterrows():
        same = frame[frame["drug_key"] == t["drug_key"]]
        row = {"drug_key": t["drug_key"], "event": t["event"], "a": int(t["a"]),
               "adoption_date": t.get("adoption_date"), "events_for_drug": len(same),
               "on_eu_dataset": bool(t.get("on_eu_dataset", False))}
        for method, col in score_columns.items():
            s = same[col].replace([np.inf, -np.inf], np.nan).fillna(-1e18)
            v = s.loc[t.name] if t.name in s.index else np.nan
            row[f"rank_{method}"] = int((s >= v).sum()) if pd.notna(v) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
