"""Event coding level.

AEMS reports already carry MedDRA preferred-term (PT) text, and the EU label
dataset carries the same PT text, so matching at PT level needs no MedDRA
files of our own: both sides are compared as lower-case strings.

Grouping PTs into broader terms (HLT, SOC) normally needs the licensed MedDRA
hierarchy. If you do not have a licence, TRACE falls back to the PT -> HLT/SOC
mapping recorded inside the EU dataset (reference.pt_hierarchy). That mapping
only covers PTs that appear on some EU label; other PTs are dropped at the
coarser levels and the loss is reported.

Rule of thumb for the write-up: report PT-level results as primary, and use
HLT or SOC only as a sensitivity analysis.
"""
from __future__ import annotations

import pandas as pd

LEVELS = ("pt", "hlt", "hlgt", "soc")


def event_map(level: str, hierarchy: pd.DataFrame | None) -> pd.DataFrame | None:
    """Return a two-column frame (pt, event) for the chosen level, or None for PT."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")
    if level == "pt":
        return None
    if hierarchy is None:
        raise ValueError(f"level={level!r} needs a PT hierarchy (MedDRA files or reference.pt_hierarchy)")
    return hierarchy[["pt", level]].rename(columns={level: "event"}).dropna()


def map_reference_pairs(pairs: pd.DataFrame, level: str) -> pd.DataFrame:
    """Collapse reference pairs to the chosen level, keeping the earliest date
    and treating a group as baseline if any member PT was on the label at
    approval (conservative: we only call something new if all of it was new)."""
    if level == "pt":
        return pairs.assign(event=pairs["pt"])
    p = pairs.dropna(subset=[level]).assign(event=lambda d: d[level])
    agg = p.groupby(["drug_key", "event"], as_index=False).agg(
        date_added=("date_added", "min"),
        any_baseline=("status", lambda s: (s == "baseline").any()),
        drug_first_label=("drug_first_label", "min"),
    )
    agg["status"] = agg["any_baseline"].map({True: "baseline", False: "post_approval"})
    return agg.drop(columns="any_baseline")
