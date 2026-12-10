"""Side effects already known from other product labels, used to clear them
off the candidate list before ranking.

Why: the first real run showed that a drug's top-ranked events are mostly
harms already on its label. The EU dataset removes those for centrally
authorised medicines, but older generics (desogestrel, gemcitabine,
iodinated contrast agents, ...) are not in it, so their shortlists fill up
with known effects and the real new harms sit at rank 100-2,000.

Source: SIDER 4.1 (Kuhn et al., Nucleic Acids Res 2016;44:D1075,
http://sideeffects.embl.de), side effects text-mined from US and other
public labels and coded to MedDRA. It was frozen when released on
21 October 2015, so it cannot carry knowledge from after any cutoff later
than that date. That is what makes it safe for a time-split test, unlike a
current label, which would leak the answers. Check the licence on the
SIDER download page and cite the paper in the dissertation.

Limits to report:
* Drugs approved after 2015 (most biologics) are absent, but those are
  mostly centrally authorised and covered by the EU dataset.
* SIDER merges stereoisomers under one compound (esomeprazole may appear
  under omeprazole) and keeps only the first word of some names
  ("mefenamic" for mefenamic acid); US names differ (acetaminophen).
  Pass an alias file to map those to TRACE drug keys.
* A pair found in SIDER was on SOME label by 2015. If a regulator later
  "confirmed" it, it was known elsewhere first, so it is removed from both
  the candidates and the positives and listed in the audit, not scored.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

from .drugnames import clean_name

SIDER_RELEASE = pd.Timestamp("2015-10-21")
SIDER_FILES = {
    "meddra_all_se.tsv.gz": "http://sideeffects.embl.de/media/download/meddra_all_se.tsv.gz",
    "drug_names.tsv": "http://sideeffects.embl.de/media/download/drug_names.tsv",
}
_SE_COLS = ["flat_id", "stereo_id", "umls_label", "meddra_type", "umls_meddra", "meddra_name"]


def download_sider(dest: Path) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for name, url in SIDER_FILES.items():
        path = dest / name
        if not path.exists():
            urllib.request.urlretrieve(url, path)
        out.append(path)
    return out


def _find(folder: Path, stem: str) -> Path:
    for cand in (folder / f"{stem}.gz", folder / stem):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"{stem} not found in {folder}; run `known-effects --download` first")


def load_sider(folder: Path, aliases: dict[str, str] | None = None) -> tuple[pd.DataFrame, dict]:
    """(drug_key, event, source, known_since) pairs at MedDRA PT level."""
    se = pd.read_csv(_find(folder, "meddra_all_se.tsv"), sep="\t", header=None, names=_SE_COLS, dtype=str)
    names = pd.read_csv(_find(folder, "drug_names.tsv"), sep="\t", header=None, names=["flat_id", "drug"], dtype=str)
    pt = se[se["meddra_type"] == "PT"].merge(names, on="flat_id", how="inner")
    aliases = aliases or {}
    pt["drug_key"] = pt["drug"].map(clean_name).map(lambda k: aliases.get(k, k))
    pt["event"] = pt["meddra_name"].str.strip().str.lower()
    pairs = pt[["drug_key", "event"]].drop_duplicates().reset_index(drop=True)
    pairs["source"] = "SIDER 4.1"
    pairs["known_since"] = SIDER_RELEASE
    audit = {"sider_rows": len(se), "sider_pt_rows": int((se["meddra_type"] == "PT").sum()),
             "sider_pairs": len(pairs), "sider_drugs": int(pairs["drug_key"].nunique())}
    return pairs, audit


def remove_known(cand: pd.DataFrame, known: pd.DataFrame, cutoff: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """Drop candidate pairs that `known` lists as known on or before the
    cutoff. Positives among them are listed, not silently lost."""
    cutoff = pd.Timestamp(cutoff)
    k = known[known["known_since"] <= cutoff][["drug_key", "event"]].drop_duplicates().assign(_known=True)
    m = cand.merge(k, on=["drug_key", "event"], how="left")
    hit = m["_known"].notna()
    audit = {"known_effects_removed": int(hit.sum()),
             "drugs_with_known_effects": int(m.loc[hit, "drug_key"].nunique()),
             "known_effects_applied": bool(len(k))}
    if "label" in m:
        pos = m[hit & (m["label"] == 1)]
        audit["positives_known_elsewhere"] = [f"{r.drug_key} | {r.event}" for r in pos.itertuples()]
    return m[~hit].drop(columns="_known").reset_index(drop=True), audit


def shortlist_coverage(frame: pd.DataFrame, score_col: str = "eb05", ks=(20, 50, 100),
                       min_a: int = 3) -> dict:
    """Share of positives that land in their drug's top k by score_col among
    pairs with at least min_a reports: the ceiling on what an agent that only
    reviews the top k per drug can find. Ties count against the positive."""
    pos = frame[frame["label"] == 1]
    out = {"positives": int(len(pos)), "positives_with_min_a": int((pos["a"] >= min_a).sum())}
    elig = frame[frame["a"] >= min_a]
    s = elig[score_col].astype(float)
    rank = s.groupby(elig["drug_key"]).rank(ascending=False, method="max")
    pos_rank = rank[elig["label"] == 1]
    for k in ks:
        n = int((pos_rank <= k).sum())
        out[f"in_top{k}"] = n
        out[f"coverage_top{k}"] = n / len(pos) if len(pos) else float("nan")
    return out
