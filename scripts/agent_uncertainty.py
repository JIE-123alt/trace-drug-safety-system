"""Uncertainty for the 30-drug local-model run (2020 validation split).

Rebuilds the 591 reviewed (drug, event) pairs with all four scores from a
run folder and the validation scored_candidates.parquet, writes them to a
small CSV, and gives drug-cluster bootstrap intervals for AUROC and for the
differences between arms. With 30 positives on 30 drugs, point AUROCs alone
over-state what the run shows.

    python scripts/agent_uncertainty.py build  <validation folder> <agent run folder> <out.csv>
    python scripts/agent_uncertainty.py boot   <pairs.csv> [--b 4000] [--seed 7]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ["agent_full", "agent_no_data", "learned", "eb05"]
DIFFS = [("learned", "agent_full"), ("learned", "agent_no_data"),
         ("agent_no_data", "agent_full"), ("agent_full", "eb05")]


def build(val: Path, run: Path) -> pd.DataFrame:
    """Same scoring as trace_pv.cli: abstained pairs rank below every answered pair."""
    res = [json.loads(line) for line in (run / "results.jsonl").open()]
    cand = pd.read_parquet(val / "scored_candidates.parquet",
                           columns=["drug_key", "event", "a", "label", "eb05", "learned", "new_kind_term"])
    rev = pd.DataFrame([(r["drug"], e) for r in res for e in r["shortlist"]],
                       columns=["drug_key", "event"]).drop_duplicates()
    m = cand.merge(rev, on=["drug_key", "event"])
    for r in res:
        col = "agent_" + r["mode"]
        for a in r["assessments"]:
            key = (m["drug_key"] == r["drug"]) & (m["event"] == a["event"].strip().lower())
            m.loc[key, col] = float(a["confidence"]) - (2.0 if a["abstain"] else 0.0)
            m.loc[key, col + "_abstain"] = bool(a["abstain"])
    return m.fillna({c: -3.0 for c in ARMS[:2]})


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    r = pd.Series(s).rank().to_numpy()
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot(m: pd.DataFrame, b: int, seed: int) -> dict:
    y = m["label"].to_numpy().astype(int)
    point = {k: auroc(y, m[k].to_numpy()) for k in ARMS}
    rng = np.random.default_rng(seed)
    drugs = m["drug_key"].unique()
    rows = {d: np.flatnonzero(m["drug_key"].to_numpy() == d) for d in drugs}
    draws = []
    for _ in range(b):
        idx = np.concatenate([rows[d] for d in rng.choice(drugs, len(drugs))])
        yb = y[idx]
        if 0 < yb.sum() < len(yb):
            draws.append({k: auroc(yb, m[k].to_numpy()[idx]) for k in ARMS})
    d = pd.DataFrame(draws)
    ci = lambda x: [round(float(v), 3) for v in np.percentile(x, [2.5, 97.5])]
    out = {"pairs": int(len(m)), "positives": int(y.sum()), "drugs": int(len(drugs)),
           "bootstrap_draws": int(len(d)), "seed": seed,
           "auroc": {k: {"point": round(point[k], 3), "ci95": ci(d[k])} for k in ARMS},
           "differences": {f"{a} - {c}": {"point": round(point[a] - point[c], 3), "ci95": ci(d[a] - d[c]),
                                          "share_of_draws_at_or_below_0": round(float((d[a] - d[c] <= 0).mean()), 3)}
                           for a, c in DIFFS}}
    within = {k: [] for k in ARMS}
    for _, g in m.groupby("drug_key"):
        yy = g["label"].to_numpy().astype(int)
        if 0 < yy.sum() < len(yy):
            for k in ARMS:
                within[k].append(auroc(yy, g[k].to_numpy()))
    out["mean_within_drug_auroc"] = {k: round(float(np.mean(v)), 3) for k, v in within.items()}
    out["drugs_with_a_harm"] = len(within["eb05"])
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pb = sub.add_parser("build")
    pb.add_argument("val", type=Path)
    pb.add_argument("run", type=Path)
    pb.add_argument("out", type=Path)
    pt = sub.add_parser("boot")
    pt.add_argument("pairs", type=Path)
    pt.add_argument("--b", type=int, default=4000)
    pt.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    if a.cmd == "build":
        build(a.val, a.run).to_csv(a.out, index=False)
    else:
        print(json.dumps(boot(pd.read_csv(a.pairs), a.b, a.seed), indent=2))


if __name__ == "__main__":
    main()
