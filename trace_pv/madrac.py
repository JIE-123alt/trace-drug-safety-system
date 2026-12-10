"""RQ4: would each method have flagged Malaysia's 2024 signals in time?

For every MADRAC item the data are cut the day before it was endorsed (or at
the conservative cutoff when the date is unknown). Then, per item:

* how many reports already linked the drug and the event;
* the score and signal decision of each classical method;
* the pair's rank among all of that drug's events by EB05, which is what
  decides whether it would reach the agent's shortlist (top 20 by default);
* whether the EU label already carried the harm at that date, since a harm
  the EU had already labelled was not new to the world, only to Malaysia.

The agent's verdict on each item is added by `attach_agent` once an agent
run exists. Twelve items cannot support a rate; report them case by case.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from . import disproportionality
from .counts import report_counts
from .drugnames import clean_name


def load_items(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, comment="#").fillna("")
    df["drug_key"] = df["drug"].map(clean_name)
    df["event"] = df["event_pt"].str.strip().str.lower()
    endorsed = pd.to_datetime(df["endorsement_date"], errors="coerce")
    conservative = pd.to_datetime(df.get("conservative_cutoff", ""), errors="coerce")
    df["cutoff"] = (endorsed - pd.Timedelta(days=1)).fillna(conservative)
    df["cutoff_basis"] = endorsed.notna().map({True: "day before endorsement", False: "conservative"})
    return df[df["cutoff"].notna() & (df["event"] != "")].reset_index(drop=True)


def check_items(items: pd.DataFrame, interim_dir: Path, drug_keys: pd.DataFrame,
                eu_reference: pd.DataFrame | None = None, shortlist_size: int = 20,
                con: duckdb.DuckDBPyConnection | None = None,
                known: pd.DataFrame | None = None) -> pd.DataFrame:
    """`known` (known_effects.load_sider) adds three columns: whether the
    item itself was already on some label by its cutoff, and its EB05 rank
    and shortlist status once every effect known at the cutoff (EU label or
    `known`) is cleared off that drug's list."""
    con = con or duckdb.connect()
    ref = None
    if eu_reference is not None:
        ref = eu_reference.rename(columns={"pt": "event"}) if "event" not in eu_reference else eu_reference
    rows = []
    for cutoff, group in items.groupby("cutoff"):
        drugs = set(group["drug_key"])
        counts = report_counts(interim_dir, cutoff.strftime("%Y%m%d"), drug_keys, target_drugs=drugs, con=con)
        scored, _ = (disproportionality.score_all(counts) if len(counts) else (counts, None))
        for _, it in group.iterrows():
            base = {"drug": it["drug"], "event": it["event"], "source": it["source"],
                    "cutoff": cutoff.date(), "cutoff_basis": it["cutoff_basis"]}
            drug_rows = scored[scored["drug_key"] == it["drug_key"]] if len(scored) else scored
            if drug_rows.empty:
                rows.append({**base, "status": "drug not found in reports"})
                continue
            hit = drug_rows[drug_rows["event"] == it["event"]]
            if hit.empty:
                rows.append({**base, "status": "no reports of this event", "drug_reports": int(drug_rows["n_drug"].iloc[0])})
                continue
            r = hit.iloc[0]
            rank = int((drug_rows["eb05"] > r["eb05"]).sum()) + 1
            rows.append({
                **base, "status": "scored", "drug_reports": int(r["n_drug"]), "a": int(r["a"]),
                "prr": r["prr"], "prr_signal": bool(r["prr_signal"]),
                "ror_lower": r["ror_lower"], "ror_signal": bool(r["ror_signal"]),
                "ic025": r["ic025"], "ic_signal": bool(r["ic_signal"]),
                "eb05": r["eb05"], "eb_signal": bool(r["eb_signal"]),
                "eb05_rank_within_drug": rank, "events_for_drug": len(drug_rows),
                "on_agent_shortlist": rank <= shortlist_size and r["a"] >= 3,
            })
            if known is not None:
                k = known[known["known_since"] <= cutoff][["drug_key", "event"]]
                if ref is not None:
                    k = pd.concat([k, ref[ref["date_added"] <= cutoff][["drug_key", "event"]]])
                k_events = set(k.loc[k["drug_key"] == it["drug_key"], "event"])
                item_known = it["event"] in k_events
                rest = drug_rows[~drug_rows["event"].isin(k_events)]
                rank_u = int((rest["eb05"] > r["eb05"]).sum()) + 1
                rows[-1].update({"known_elsewhere": item_known,
                                 "eb05_rank_unknown_only": None if item_known else rank_u,
                                 "events_unknown_only": len(rest),
                                 "on_shortlist_after_known_filter": (not item_known) and rank_u <= shortlist_size
                                 and r["a"] >= 3})
    out = pd.DataFrame(rows)
    if ref is not None and not out.empty:
        keys = items[["drug", "event", "drug_key"]].drop_duplicates()
        out = out.merge(keys, on=["drug", "event"], how="left").merge(
            ref[["drug_key", "event", "date_added"]], on=["drug_key", "event"], how="left")
        on_eu = out["date_added"].notna() & (pd.to_datetime(out["date_added"]) <= pd.to_datetime(out["cutoff"]))
        out["eu_label_status"] = "not on EU label"
        out.loc[out["date_added"].notna(), "eu_label_status"] = "EU label after cutoff"
        out.loc[on_eu, "eu_label_status"] = "already on EU label"
        drugs_in_eu = set(ref["drug_key"])
        out.loc[~out["drug_key"].isin(drugs_in_eu), "eu_label_status"] = "drug not in EU dataset"
        out = out.drop(columns=["drug_key", "date_added"])
    return out


def attach_agent(check: pd.DataFrame, assessments: pd.DataFrame) -> pd.DataFrame:
    """Add the agent's confidence and abstention for each item it reviewed."""
    a = assessments.rename(columns={"drug_key": "agent_drug"})
    check = check.assign(agent_drug=check["drug"].map(clean_name))
    m = check.merge(a[["agent_drug", "event", "mode", "confidence", "abstain", "rationale"]],
                    on=["agent_drug", "event"], how="left")
    return m.drop(columns="agent_drug")
