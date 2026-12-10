"""Rolling cutoffs: when did each method first flag a harm, compared with the
date the harm reached the label? (RQ1, "does it find them earlier?")

At every quarter end from `start` to `end`, the baselines are recomputed
from the reports available on that date. For each method we record the first
quarter at which a pair met that method's standard signal threshold
(disproportionality.SCORE_COLUMNS). Lead time is the label date minus that
first-flag date; a positive lead means the method was early.

Only pairs that reached the label AFTER the first cutoff are scored, since a
flag can only be "early" if we could have raised it before the label did.
Thresholded flags are used here rather than top-k ranks because a reviewer
in practice acts on a signal, not on a rank in a list of thousands.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from . import disproportionality
from .aems import Quarter, quarter_range
from .counts import report_counts_panel


def quarter_end(q: Quarter) -> pd.Timestamp:
    return pd.Timestamp(q.end_date)


def flags_by_cutoff(interim_dir: Path, quarters: list[Quarter], drug_keys: pd.DataFrame,
                    event_map: pd.DataFrame | None, target_drugs: set[str],
                    con: duckdb.DuckDBPyConnection | None = None, refit_every: int = 4,
                    priors: list | None = None, progress=print) -> pd.DataFrame:
    """One row per (cutoff, drug, event) where at least one method signals.
    Counts for all cutoffs come from one pass over the reports
    (counts.report_counts_panel). The MGPS prior is refitted every
    `refit_every` cutoffs (4 = yearly for quarterly cutoffs) on the data
    available at that cutoff only, and reused until the next refit, so no
    cutoff ever sees a prior learned from later reports. Each fitted prior is
    appended to `priors` when a list is given."""
    con = con or duckdb.connect()
    signal_cols = [s for _, s in disproportionality.SCORE_COLUMNS.values()]
    out = []
    by_date = {q.end_date: q for q in quarters}
    prior, since = None, 0
    for cut, counts in report_counts_panel(interim_dir, list(by_date), drug_keys, event_map,
                                           target_drugs=target_drugs, con=con):
        q = by_date[cut]
        if counts.empty:
            continue
        refit = prior is None or since >= refit_every
        scored, prior = disproportionality.score_all(counts, None if refit else prior, sensitivity=False)
        since = 1 if refit else since + 1
        if refit and priors is not None:
            priors.append({"fitted_at": str(q), **prior.as_dict()})
        hit = scored[scored[signal_cols].any(axis=1)]
        out.append(hit[["drug_key", "event", "a", *signal_cols]].assign(cutoff=quarter_end(q)))
        progress(f"{q}: {len(counts)} pairs, {len(hit)} flagged by at least one method"
                 + (" (prior refitted)" if refit else ""))
    if not out:
        return pd.DataFrame(columns=["drug_key", "event", "a", *signal_cols, "cutoff"])
    return pd.concat(out, ignore_index=True)


def first_flags(flags: pd.DataFrame) -> pd.DataFrame:
    """Earliest cutoff at which each method flagged each pair."""
    rows = []
    for method, (_, sig) in disproportionality.SCORE_COLUMNS.items():
        f = flags[flags[sig].astype(bool)]
        first = f.groupby(["drug_key", "event"], as_index=False)["cutoff"].min()
        rows.append(first.assign(method=method).rename(columns={"cutoff": "first_flag_date"}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["drug_key", "event", "first_flag_date", "method"])


def lead_time_summary(first: pd.DataFrame, reference: pd.DataFrame, start: pd.Timestamp,
                      end: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per method: of the post-approval label additions dated after `start`
    and up to `end`, how many were flagged before their label date, and how
    early. Returns (summary, per-pair detail)."""
    ref = reference.rename(columns={"pt": "event"}) if "event" not in reference else reference
    pos = ref[(ref["status"] == "post_approval") & (ref["date_added"] > start)
              & (ref["date_added"] <= end)][["drug_key", "event", "date_added"]]
    rows, detail = [], []
    for method in disproportionality.SCORE_COLUMNS:
        f = first[first["method"] == method]
        m = pos.merge(f[["drug_key", "event", "first_flag_date"]], on=["drug_key", "event"], how="left")
        m["lead_months"] = (m["date_added"] - m["first_flag_date"]).dt.days / 30.44
        early = m["lead_months"] > 0
        # Flagged already at the first cutoff: the true first flag may be
        # earlier still, so these leads are lower bounds (left-censored).
        censored = early & (m["first_flag_date"] <= start)
        later = early & ~censored
        rows.append({
            "method": method, "positives": len(m),
            "flagged_before_label": int(early.sum()),
            "share_flagged_before_label": float(early.mean()) if len(m) else float("nan"),
            "median_lead_months": float(m.loc[early, "lead_months"].median()) if early.any() else float("nan"),
            "flagged_at_first_cutoff": int(censored.sum()),
            "flagged_before_label_after_first_cutoff": int(later.sum()),
            "median_lead_months_after_first_cutoff": (float(m.loc[later, "lead_months"].median())
                                                      if later.any() else float("nan")),
            "flagged_only_after_label": int((m["lead_months"] <= 0).sum()),
            "never_flagged": int(m["first_flag_date"].isna().sum()),
        })
        detail.append(m.assign(method=method))
    return pd.DataFrame(rows), pd.concat(detail, ignore_index=True)


def unconfirmed_flag_burden(first: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """How many flags each method raised on pairs that never reached the
    label: the review workload it would have created. Not a false-positive
    rate, because unlabelled is not the same as harmless."""
    ref = reference.rename(columns={"pt": "event"}) if "event" not in reference else reference
    known = ref[["drug_key", "event"]].assign(on_label=True)
    m = first.merge(known, on=["drug_key", "event"], how="left")
    m["on_label"] = m["on_label"].fillna(False).astype(bool)
    return (m.groupby("method").agg(flags=("event", "size"), never_labelled=("on_label", lambda s: int((~s).sum())))
             .reset_index())


def summarise(first: pd.DataFrame, reference: pd.DataFrame, quarters: list[Quarter],
              horizon_years: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lead-time summary and per-pair detail from first-flag dates."""
    first_cut = quarter_end(quarters[0])
    # Score label additions up to the last cutoff plus the horizon, so late
    # flags near the end still have a chance to be compared.
    last = quarter_end(quarters[-1]) + pd.DateOffset(days=int(round(365.25 * horizon_years)))
    summary, detail = lead_time_summary(first, reference, first_cut, last)
    burden = unconfirmed_flag_burden(first, reference)
    summary = summary.merge(burden, on="method", how="left")
    summary["flags_per_early_catch"] = summary["flags"] / summary["flagged_before_label"].where(
        summary["flagged_before_label"] > 0)
    return summary, detail


def run(interim_dir: Path, start: str, end: str, drug_keys: pd.DataFrame,
        event_map: pd.DataFrame | None, reference: pd.DataFrame, horizon_years: float,
        out_dir: Path, from_saved: bool = False, progress=print) -> pd.DataFrame:
    """With from_saved, reuse first_flags.parquet from an earlier run in
    out_dir and only redo the summary (seconds instead of minutes)."""
    quarters = quarter_range(start, end)
    out_dir.mkdir(parents=True, exist_ok=True)
    if from_saved:
        first = pd.read_parquet(out_dir / "first_flags.parquet")
    else:
        targets = set(reference["drug_key"])
        priors: list = []
        flags = flags_by_cutoff(interim_dir, quarters, drug_keys, event_map, targets, priors=priors,
                                progress=progress)
        first = first_flags(flags)
        flags.to_parquet(out_dir / "flags_by_cutoff.parquet", index=False)
        first.to_parquet(out_dir / "first_flags.parquet", index=False)
        pd.DataFrame(priors).to_csv(out_dir / "mgps_priors.csv", index=False)
    summary, detail = summarise(first, reference, quarters, horizon_years)
    detail.to_parquet(out_dir / "lead_time_detail.parquet", index=False)
    summary.to_csv(out_dir / "lead_time_summary.csv", index=False)
    return summary
