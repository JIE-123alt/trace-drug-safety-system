"""Drug classes: is a harm showing up across a whole class of drugs?

On the PRAC post-cutoff set many new signals were class-wide (Raynaud's
phenomenon with four CGRP migraine drugs, fixed eruption with seven iodinated
contrast media, meningioma with progestogens). A ranker built on one drug's
own reports and label history does not see that pattern, but a reviewer
would: "the same reaction is turning up for this drug's siblings".

Classes are ATC groups (level 4 by default, e.g. N02CD = CGRP antagonists).
ATC codes come from the EU label dataset for centrally authorised medicines,
plus an open map from Wikidata (property P267, CC0) for the others. Every
count uses reports and labels up to the same cutoff, so nothing leaks.
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .drugnames import clean_name

# ATC code at level 3 (4 chars), 4 (5 chars) or 5 (7 chars), e.g. N02C, N02CD, N02CD01.
_ATC = re.compile(r"^[A-Z]\d{2}[A-Z](?:[A-Z](?:\d{2})?)?$")
LEVEL_CHARS = {1: 1, 2: 3, 3: 4, 4: 5, 5: 7}
CLASS_COLUMNS = ["class_signal_drugs", "class_drugs", "class_labelled_drugs"]

WIKIDATA_SPARQL = "https://query.wikidata.org/sparql"
WIKIDATA_QUERY = """SELECT ?item ?label ?atc WHERE {
  ?item wdt:P267 ?atc .
  ?item rdfs:label ?label .
  FILTER(LANG(?label) = "en")
}"""
WIKIDATA_FILE = "atc_wikidata.csv"


def atc_codes(text) -> list[str]:
    """All ATC codes in a cell such as "L01XC18" or "G03AC09, G03AC10"."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return []
    return [t for t in re.split(r"[^A-Z0-9]+", str(text).upper()) if _ATC.match(t)]


def atc_table(reference: pd.DataFrame | None = None, extra: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (drug_key, atc). EU label dataset codes win: a drug that
    has them takes no codes from the extra map (drug_key, atc), such as the
    Wikidata one, which often still lists pre-2022 codes (pembrolizumab under
    L01XC as well as L01FF) and would put a drug in two classes."""
    frames = []
    if reference is not None and "atc5" in reference:
        ref = reference[["drug_key", "atc5"]].dropna().drop_duplicates()
        frames.append(pd.DataFrame([(d, c) for d, t in zip(ref["drug_key"], ref["atc5"]) for c in atc_codes(t)],
                                   columns=["drug_key", "atc"]).assign(source="eu_dataset"))
    if extra is not None and len(extra):
        has_eu = set(frames[0]["drug_key"]) if frames else set()
        extra = extra[~extra["drug_key"].isin(has_eu)]
        frames.append(extra[["drug_key", "atc"]].assign(source=extra.get("source", "extra")))
    if not frames:
        return pd.DataFrame(columns=["drug_key", "atc", "source"])
    out = pd.concat(frames, ignore_index=True)
    out = out[(out["drug_key"] != "") & out["atc"].map(lambda c: bool(_ATC.match(str(c))))]
    return out.drop_duplicates(["drug_key", "atc"]).reset_index(drop=True)


def fetch_wikidata_atc(dest_dir: Path, retries: int = 3) -> tuple[pd.DataFrame, dict]:
    """Download every Wikidata item with an ATC code and an English label
    (CC0 data) and save it with the date it was fetched. The sandbox network
    may block query.wikidata.org; run this where it is reachable."""
    url = WIKIDATA_SPARQL + "?" + urllib.parse.urlencode({"query": WIKIDATA_QUERY, "format": "json"})
    req = urllib.request.Request(url, headers={"Accept": "application/sparql-results+json",
                                               "User-Agent": "trace-pv/0.1 (academic research prototype)"})
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                rows = json.load(r)["results"]["bindings"]
            break
        except Exception as e:  # network errors are reported after the last try
            last = e
            time.sleep(2 ** attempt)
    else:
        raise RuntimeError(f"Wikidata query failed: {last}")
    raw = pd.DataFrame({"wikidata": [b["item"]["value"].rsplit("/", 1)[-1] for b in rows],
                        "name": [b["label"]["value"] for b in rows],
                        "atc": [b["atc"]["value"].strip().upper() for b in rows]})
    mapped = wikidata_map(raw)
    dest_dir.mkdir(parents=True, exist_ok=True)
    mapped.to_csv(dest_dir / WIKIDATA_FILE, index=False)
    audit = {"fetched": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "rows": len(raw),
             "drug_keys": int(mapped["drug_key"].nunique()), "atc_codes": int(mapped["atc"].nunique()),
             "source": "Wikidata P267 (CC0) via " + WIKIDATA_SPARQL}
    (dest_dir / "atc_wikidata_audit.json").write_text(json.dumps(audit, indent=2))
    return mapped, audit


def wikidata_map(raw: pd.DataFrame) -> pd.DataFrame:
    """Wikidata rows (wikidata, name, atc) -> (drug_key, atc, name, wikidata),
    keyed with the same cleaning as AEMS drug names."""
    out = raw.assign(drug_key=raw["name"].map(clean_name))
    out = out[(out["drug_key"] != "") & out["atc"].map(lambda c: bool(_ATC.match(str(c))))]
    return out[["drug_key", "atc", "name", "wikidata"]].assign(source="wikidata").drop_duplicates(["drug_key", "atc"])


def load_atc(reference: pd.DataFrame | None, reference_dir: Path | None) -> pd.DataFrame:
    extra = None
    if reference_dir is not None and (reference_dir / WIKIDATA_FILE).exists():
        extra = pd.read_csv(reference_dir / WIKIDATA_FILE, dtype=str)
    return atc_table(reference, extra)


def class_features(cand: pd.DataFrame, pool: pd.DataFrame, atc: pd.DataFrame,
                   known: pd.DataFrame | None = None, level: int = 4,
                   min_a: int = 3, threshold: float = 0.0, score_col: str = "ic025") -> pd.DataFrame:
    """For each candidate (drug_key, event), same index as cand:

    class_signal_drugs   other drugs in the same ATC class(es) for which the
                         event is a signal in `pool` (a >= min_a and
                         score_col > threshold, at the same cutoff);
    class_drugs          other drugs of those classes with any pair in pool;
    class_labelled_drugs other drugs of those classes already carrying the
                         event on their EU label (`known`: drug_key, event,
                         dated on or before the cutoff).

    All three are NaN for a drug with no ATC code at this level. The pool
    should be wider than the candidates (siblings that are not in the EU
    dataset still count) and is usually scored with BCPNN, which needs no
    fitted prior."""
    chars = LEVEL_CHARS[level]
    member = atc[atc["atc"].str.len() >= chars].assign(cls=lambda f: f["atc"].str[:chars])
    member = member[["drug_key", "cls"]].drop_duplicates()
    pairs = cand[["drug_key", "event"]].drop_duplicates()
    pc = pairs.merge(member, on="drug_key")

    def siblings_with(table: pd.DataFrame) -> pd.Series:
        sib = table[["drug_key", "event"]].drop_duplicates().merge(member, on="drug_key")
        sib = sib.rename(columns={"drug_key": "other"})
        hit = pc.merge(sib, on=["cls", "event"])
        hit = hit[hit["other"] != hit["drug_key"]]
        return hit.groupby(["drug_key", "event"])["other"].nunique()

    sig = pool[(pool["a"] >= min_a) & (pool[score_col] > threshold)]
    present = member[member["drug_key"].isin(set(pool["drug_key"]))].rename(columns={"drug_key": "other"})
    dm = member.merge(present, on="cls")
    n_class = dm[dm["other"] != dm["drug_key"]].groupby("drug_key")["other"].nunique()

    out = pairs.set_index(["drug_key", "event"])
    out["class_signal_drugs"] = siblings_with(sig)
    out["class_labelled_drugs"] = siblings_with(known) if known is not None and len(known) else 0
    out = out.reset_index()
    out["class_drugs"] = out["drug_key"].map(n_class)
    has_class = out["drug_key"].isin(set(member["drug_key"]))
    for c in ("class_signal_drugs", "class_labelled_drugs", "class_drugs"):
        out[c] = out[c].fillna(0).astype(float).where(has_class)
    res = cand[["drug_key", "event"]].merge(out, on=["drug_key", "event"], how="left")
    res.index = cand.index
    return res[CLASS_COLUMNS]
