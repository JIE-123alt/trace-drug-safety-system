"""What fills each drug's shortlist?

The agent reviews only the top k events per drug by a baseline score, and on
real data few confirmed harms make that cut. This module shows what takes the
slots instead, so the next filter targets the actual cause rather than a guess.

The main split is whether an event term had ever been put on ANY EU label by
the cutoff. Terms such as "off label use" or "drug ineffective" are reported
constantly but are not adverse reactions, so no label ever lists them. Using
only labels dated on or before the cutoff keeps this free of leakage: it is
what a reviewer could have known on that day.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .known_effects import shortlist_coverage


def labelled_events(reference: pd.DataFrame, cutoff: pd.Timestamp) -> set[str]:
    """Event terms on any EU label dated on or before the cutoff. Rows that
    were on the label at approval count from the drug's first label date."""
    ref = reference.rename(columns={"pt": "event"}) if "event" not in reference else reference
    on_label = ref["date_added"].where(ref["status"] != "baseline", ref["drug_first_label"])
    on_label = on_label.fillna(ref["drug_first_label"])
    return set(ref.loc[on_label <= pd.Timestamp(cutoff), "event"].dropna())


def _ranked(cand: pd.DataFrame, score_col: str, min_a: int) -> pd.DataFrame:
    elig = cand[cand["a"] >= min_a].copy()
    # Same tie rule as shortlist_coverage: ties count against the pair.
    elig["rank"] = elig[score_col].astype(float).groupby(elig["drug_key"]).rank(ascending=False, method="max")
    return elig


def anatomy(cand: pd.DataFrame, ever: set[str], hierarchy: pd.DataFrame | None = None,
            score_col: str = "eb05", k: int = 20, min_a: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (summary, top_events).

    summary: one row per group (ever-labelled term or not, then per SOC where
    the term is on some EU label) with candidates, positives, top-k slots,
    positives in the top k and the positive rate of each.
    top_events: the terms that take the most drugs' top-k slots."""
    elig = _ranked(cand, score_col, min_a)
    elig["ever_labelled"] = elig["event"].isin(ever)
    soc = (hierarchy.set_index("pt")["soc"] if hierarchy is not None and len(hierarchy)
           else pd.Series(dtype=object))
    elig["soc"] = elig["event"].map(soc).fillna("(not on any EU label)")
    elig["in_top"] = elig["rank"] <= k

    def summarise(by: str, label: str) -> pd.DataFrame:
        g = elig.groupby(by)
        out = pd.DataFrame({
            "candidates": g.size(),
            "positives": g["label"].sum(),
            f"top{k}_slots": g["in_top"].sum(),
            f"positives_in_top{k}": g.apply(lambda d: int((d["in_top"] & (d["label"] == 1)).sum()),
                                           include_groups=False),
        })
        out["share_of_slots"] = out[f"top{k}_slots"] / max(int(elig["in_top"].sum()), 1)
        out["positive_rate"] = out["positives"] / out["candidates"]
        return out.reset_index().rename(columns={by: "group"}).assign(split=label)

    summary = pd.concat([summarise("ever_labelled", "term on any EU label by the cutoff"),
                         summarise("soc", "SOC")], ignore_index=True)
    summary = summary[["split", "group", "candidates", "positives", "positive_rate", f"top{k}_slots",
                       "share_of_slots", f"positives_in_top{k}"]]
    summary = summary.sort_values(["split", f"top{k}_slots"], ascending=[False, False]).reset_index(drop=True)

    top = elig[elig["in_top"]]
    top_events = (top.groupby("event")
                  .agg(drugs_with_it_in_top=("drug_key", "nunique"), positives=("label", "sum"),
                       ever_labelled=("ever_labelled", "first"), soc=("soc", "first"))
                  .sort_values("drugs_with_it_in_top", ascending=False).reset_index())
    return summary, top_events


def coverage_if_restricted(cand: pd.DataFrame, ever: set[str], score_col: str = "eb05",
                           ks=(20, 50, 100), min_a: int = 3) -> dict:
    """Shortlist coverage if only ever-labelled terms were eligible. The
    denominator stays all positives, so positives whose term had never been on
    a label count as lost."""
    total = int((cand["label"] == 1).sum())
    kept = cand[cand["event"].isin(ever)]
    out = shortlist_coverage(kept, score_col, ks, min_a)
    out["positives_lost_by_restriction"] = total - out["positives"]
    out["positives"] = total
    for k in ks:
        out[f"coverage_top{k}"] = out[f"in_top{k}"] / total if total else float("nan")
    return out


def list_coverage(frame: pd.DataFrame, lists: dict[str, list[str]], new_kind_col: str = "new_kind_term") -> dict:
    """How many positives a fixed per-drug shortlist contains, overall and
    split by whether the harm's term was new (on no EU label by the cutoff)."""
    on = pd.Series([(d, e) for d, es in lists.items() for e in es], dtype=object)
    picked = set(on)
    pos = frame[frame["label"] == 1]
    hit = pd.Series([(d, e) in picked for d, e in zip(pos["drug_key"], pos["event"])], index=pos.index, dtype=bool)
    new = pos[new_kind_col].astype(bool) if new_kind_col in pos else pd.Series(False, index=pos.index)
    return {"pairs_on_list": len(picked), "positives": int(len(pos)), "in_list": int(hit.sum()),
            "coverage": float(hit.mean()) if len(pos) else float("nan"),
            "new_kind_positives": int(new.sum()), "new_kind_in_list": int((hit & new).sum()),
            "new_kind_coverage": float(hit[new].mean()) if new.any() else float("nan")}


NON_REACTION_FILE = Path(__file__).resolve().parent.parent / "data" / "reference" / "non_reaction_terms.csv"


def non_reaction_terms(events: pd.Series, path: Path | None = None) -> pd.Series:
    """Category of each event term if it describes how the drug was used, a
    medication error, lack of effect, an exposure, an outcome or the course of
    the treated disease rather than a reaction; NaN otherwise.

    The patterns (data/reference/non_reaction_terms.csv) follow MedDRA's
    product-issue, medication-error and lack-of-effect concepts. Without a
    MedDRA licence they are text patterns, so they are listed with a reason
    each and should be quoted in the write-up."""
    table = pd.read_csv(path or NON_REACTION_FILE)
    uniq = pd.Series(pd.unique(events.astype(str).str.lower().str.strip()))
    cat = pd.Series(np.nan, index=uniq.index, dtype=object)
    with warnings.catch_warnings():  # the patterns use groups only for alternation
        warnings.simplefilter("ignore", UserWarning)
        for pattern, category in zip(table["pattern"], table["category"]):
            hit = cat.isna() & uniq.str.contains(pattern, regex=True)
            cat[hit] = category
    lookup = dict(zip(uniq, cat))
    return events.astype(str).str.lower().str.strip().map(lookup)


# Words that describe the course of a disease rather than a different disease:
# "acute lymphocytic leukaemia recurrent" is the treated leukaemia coming back.
COURSE_WORDS = frozenset({"recurrent", "recurrence", "relapsed", "relapse", "refractory", "aggravated",
                          "exacerbation", "flare", "worsening", "progression", "metastatic", "remission",
                          "in", "stage", "i", "ii", "iii", "iv"})


def _course_core(term: str) -> str:
    return " ".join(w for w in str(term).lower().split() if w not in COURSE_WORDS)


def indication_terms(cand: pd.DataFrame, indications: pd.DataFrame) -> pd.Series:
    """For each candidate (drug_key, event), the drug's own reported
    indication that the event term names, or NaN.

    A match is the same term once disease-course words are set aside on both
    sides (COURSE_WORDS), so "b-cell type acute leukaemia" and "acute
    lymphocytic leukaemia recurrent" match a leukaemia CAR-T, but "pulmonary
    hypertension" does not match an antihypertensive and "pain in extremity"
    does not match an analgesic. Such pairs are confounded by indication: the
    patients were treated because they had the disease. `indications` comes
    from counts.drug_indications (reports up to the same cutoff)."""
    out = pd.Series(np.nan, index=cand.index, dtype=object)
    if indications.empty or cand.empty:
        return out
    ind = indications.assign(core=indications["indication"].map(_course_core))
    ind = ind[ind["core"] != ""].drop_duplicates(["drug_key", "core"])  # keeps the most-reported indication
    events = pd.unique(cand["event"].astype(str))
    core = cand["event"].astype(str).map(dict(zip(events, map(_course_core, events))))
    hit = (pd.DataFrame({"drug_key": cand["drug_key"].to_numpy(), "core": core.to_numpy()})
           .merge(ind[["drug_key", "core", "indication"]], on=["drug_key", "core"], how="left"))
    out[:] = hit["indication"].to_numpy()
    return out
