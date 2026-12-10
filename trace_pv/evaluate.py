"""Time-split evaluation against dated label confirmations.

The design, in one paragraph for the methods chapter:

Pick a cutoff date T and a horizon H. Every method sees only reports
received up to T. A drug-event pair is a *positive* if it was added to the
EU label as a post-approval discovery between T and T + H. Pairs already on
the label at T, and any pair that was on the label at approval, are removed
from the candidate pool, because flagging them is not discovery. Drugs first
labelled after T are removed entirely. Every other pair with at least one
report is *unconfirmed* (not "false": many real harms are never labelled).
Pairs confirmed after T + H are set aside as late positives and excluded by
default, so a method is not punished for being early.

Methods are compared at matched review workload: recall and precision among
the top k pairs, for the same k.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class EvalFrame:
    candidates: pd.DataFrame  # drug_key, event, label in {1, 0}, date_added
    audit: dict[str, int]


def build_eval_frame(counts: pd.DataFrame, reference: pd.DataFrame, cutoff: pd.Timestamp,
                     horizon_years: float = 2.0, include_late_positives: bool = False) -> EvalFrame:
    """counts: one row per (drug_key, event) observed up to the cutoff.
    reference: event-level reference pairs (events.map_reference_pairs)."""
    cutoff = pd.Timestamp(cutoff)
    horizon_end = cutoff + pd.DateOffset(days=int(round(365.25 * horizon_years)))
    ref = reference.rename(columns={"pt": "event"}) if "event" not in reference else reference
    audit: dict[str, int] = {"pairs_with_reports": len(counts)}

    drug_first = ref.groupby("drug_key")["drug_first_label"].min()
    evaluable_drugs = set(drug_first[drug_first <= cutoff].index)
    cand = counts[counts["drug_key"].isin(evaluable_drugs)].copy()
    audit["pairs_on_evaluable_drugs"] = len(cand)
    audit["evaluable_drugs_with_reports"] = cand["drug_key"].nunique()

    cand = cand.merge(ref[["drug_key", "event", "date_added", "status"]], on=["drug_key", "event"], how="left")
    known = cand["status"].eq("baseline") | (cand["date_added"] <= cutoff)
    audit["removed_already_labelled"] = int(known.sum())
    cand = cand[~known]

    is_pos = cand["status"].eq("post_approval") & (cand["date_added"] > cutoff) & (cand["date_added"] <= horizon_end)
    is_late = cand["status"].eq("post_approval") & (cand["date_added"] > horizon_end)
    audit["late_positives"] = int(is_late.sum())
    if not include_late_positives:
        cand = cand[~is_late]
        is_pos = is_pos[~is_late]
    cand["label"] = is_pos.astype(int)
    audit["positives"] = int(cand["label"].sum())
    audit["unconfirmed"] = int((cand["label"] == 0).sum())
    # Positives that never reached the data by T cannot be found by ANY
    # report-based method; count them so recall can be read honestly.
    ref_pos = ref[(ref["status"] == "post_approval") & (ref["date_added"] > cutoff)
                  & (ref["date_added"] <= horizon_end) & ref["drug_key"].isin(evaluable_drugs)]
    audit["positives_in_reference_window"] = len(ref_pos)
    audit["positives_with_zero_reports"] = len(ref_pos) - audit["positives"]
    return EvalFrame(cand.reset_index(drop=True), audit)


# ------------------------------------------------------------------ ranking
def ranking_metrics(labels: np.ndarray, scores: np.ndarray, ks=(50, 100, 250, 500, 1000)) -> dict[str, float]:
    """Recall@k and precision@k at matched workload, average precision, AUROC.
    Ties are broken by a fixed random order so results are reproducible."""
    labels = np.asarray(labels, int)
    scores = np.nan_to_num(np.asarray(scores, float), nan=-np.inf)
    rng = np.random.default_rng(0)
    order = np.lexsort((rng.random(len(scores)), -scores))
    hits = labels[order]
    n_pos = labels.sum()
    out: dict[str, float] = {"n": int(len(labels)), "n_pos": int(n_pos)}
    cum = np.cumsum(hits)
    for k in ks:
        kk = min(k, len(labels))
        out[f"recall@{k}"] = float(cum[kk - 1] / n_pos) if n_pos and kk else float("nan")
        out[f"precision@{k}"] = float(cum[kk - 1] / kk) if kk else float("nan")
    if n_pos:
        prec_at_hit = cum[hits == 1] / (np.flatnonzero(hits) + 1)
        out["average_precision"] = float(prec_at_hit.mean())
        out["auroc"] = auroc(labels, scores)
    return out


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks for ties."""
    labels = np.asarray(labels, int)
    ranks = pd.Series(np.asarray(scores, float)).rank(method="average").to_numpy()
    n1 = labels.sum()
    n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def compare_methods(frame: pd.DataFrame, score_columns: dict[str, str], ks=(50, 100, 250, 500, 1000)) -> pd.DataFrame:
    rows = []
    for method, col in score_columns.items():
        m = ranking_metrics(frame["label"].to_numpy(), frame[col].to_numpy(), ks)
        rows.append({"method": method, **m})
    return pd.DataFrame(rows)


# ------------------------------------------------------------- calibration
def calibration(confidence: np.ndarray, correct: np.ndarray, bins: int = 10) -> dict[str, float]:
    """Expected calibration error (equal-width bins) and Brier score."""
    p = np.clip(np.asarray(confidence, float), 0, 1)
    y = np.asarray(correct, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return {"ece": float(ece), "brier": float(np.mean((p - y) ** 2)), "n": int(len(p))}


def reliability_table(confidence: np.ndarray, correct: np.ndarray, bins: int = 10) -> pd.DataFrame:
    p = np.clip(np.asarray(confidence, float), 0, 1)
    y = np.asarray(correct, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    df = pd.DataFrame({"bin": idx, "p": p, "y": y})
    t = df.groupby("bin").agg(n=("y", "size"), mean_confidence=("p", "mean"), observed_rate=("y", "mean"))
    return t.reset_index()


def risk_coverage(confidence: np.ndarray, correct: np.ndarray) -> tuple[pd.DataFrame, float]:
    """Sort by confidence; at each coverage level, the error rate among the
    answered items. Returns the curve and its area (AURC, lower is better)."""
    p = np.asarray(confidence, float)
    y = np.asarray(correct, float)
    order = np.argsort(-p, kind="stable")
    errs = 1 - y[order]
    n = np.arange(1, len(p) + 1)
    curve = pd.DataFrame({"coverage": n / len(p), "risk": np.cumsum(errs) / n, "threshold": p[order]})
    return curve, float(curve["risk"].mean())


def abstention_effect(label: np.ndarray, abstained: np.ndarray) -> dict[str, float]:
    """RQ2 second half: does abstention remove more unconfirmed pairs than
    confirmed ones? Compares the share of each class that was abstained on."""
    label = np.asarray(label, int)
    ab = np.asarray(abstained, bool)
    pos, neg = label == 1, label == 0
    return {
        "abstain_rate_confirmed": float(ab[pos].mean()) if pos.any() else float("nan"),
        "abstain_rate_unconfirmed": float(ab[neg].mean()) if neg.any() else float("nan"),
        "n_abstained": int(ab.sum()),
    }


def lead_times(first_flag: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """first_flag: drug_key, event, first_flag_date (earliest cutoff at which a
    method flagged the pair). Returns months between flag and label date;
    positive means the method was early."""
    ref = reference.rename(columns={"pt": "event"}) if "event" not in reference else reference
    m = first_flag.merge(ref[["drug_key", "event", "date_added"]], on=["drug_key", "event"])
    m["lead_months"] = (m["date_added"] - pd.to_datetime(m["first_flag_date"])).dt.days / 30.44
    return m
