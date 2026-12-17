"""Command line for the TRACE pipeline. Run `python -m trace_pv.cli --help`.

Typical first run (several GB of downloads; start with a few quarters):

    python -m trace_pv.cli download --start 2019Q1 --end 2021Q4
    python -m trace_pv.cli ingest
    python -m trace_pv.cli reference --eu path/to/Processed_database.xlsx
    python -m trace_pv.cli baselines --cutoff 2020-12-31 --horizon 2
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import aems, disproportionality, evaluate, events, reference
from .config import default_paths
from .drugnames import load_aliases

REFERENCE_DIR = Path(__file__).resolve().parent.parent / "data" / "reference"


def _known_effects(args, paths):
    """Known-effects table for --known, or None."""
    if not getattr(args, "known", None):
        return None, {}
    from . import known_effects
    known, audit = known_effects.load_sider(paths.reference / "sider", load_aliases(args.aliases))
    return known, audit


def _score_cols(frame: pd.DataFrame) -> dict[str, str]:
    cols = {m: c for m, (c, _) in disproportionality.SCORE_COLUMNS.items()}
    for name in ("learned", "learned_reports_only", "learned_history_only", "learned_class"):
        if name in frame:
            cols[name] = name
    return cols


def _coverage_table(frame: pd.DataFrame) -> pd.DataFrame:
    from .known_effects import shortlist_coverage
    rows = [{"method": m, **shortlist_coverage(frame, col)} for m, col in _score_cols(frame).items()]
    return pd.DataFrame(rows)


def cmd_known_effects(args, paths):
    from . import known_effects
    folder = paths.reference / "sider"
    if args.download:
        for f in known_effects.download_sider(folder):
            print("saved", f)
    _, audit = known_effects.load_sider(folder, load_aliases(args.aliases))
    print(json.dumps(audit, indent=2))


def cmd_coverage(args, paths):
    """Shortlist coverage for an existing results folder (no recomputation)."""
    base = paths.processed / args.base
    frame = pd.read_parquet(base / "scored_candidates.parquet")
    groups = [("all", frame)]
    if "on_eu_dataset" in frame:
        groups += [("on_eu_dataset", frame[frame["on_eu_dataset"]]),
                   ("not_on_eu_dataset", frame[~frame["on_eu_dataset"]])]
    table = pd.concat([_coverage_table(g).assign(drugs=n) for n, g in groups if g["label"].sum() > 0],
                      ignore_index=True)
    table.to_csv(base / "shortlist_coverage.csv", index=False)
    print(table.to_string(index=False))


def cmd_anatomy(args, paths):
    """What fills each drug's top k, and how coverage changes if only terms
    already on some EU label by the cutoff are eligible (no recomputation)."""
    from . import anatomy
    from .known_effects import shortlist_coverage
    base = paths.processed / args.base
    frame = pd.read_parquet(base / "scored_candidates.parquet")
    cutoff = pd.Timestamp(json.loads((base / "audit.json").read_text())["cutoff"])
    ref, _ = _load_reference(paths, "pt")
    hier = pd.read_parquet(paths.reference / "pt_hierarchy.parquet")
    ever = anatomy.labelled_events(ref, cutoff)
    summary, top = anatomy.anatomy(frame, ever, hier, args.score, args.k)
    rows = [{"method": m, "eligible": which,
             **(anatomy.coverage_if_restricted(frame, ever, col) if which == "ever-labelled terms only"
                else shortlist_coverage(frame, col))}
            for m, (col, _) in disproportionality.SCORE_COLUMNS.items()
            for which in ("all terms", "ever-labelled terms only")]
    cov = pd.DataFrame(rows)
    summary.to_csv(base / f"shortlist_anatomy_top{args.k}.csv", index=False)
    top.to_csv(base / f"shortlist_top_events_top{args.k}.csv", index=False)
    cov.to_csv(base / "coverage_ever_labelled.csv", index=False)
    print(f"cutoff {cutoff.date()}: {len(ever)} terms on some EU label by then")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.head(25).to_string(index=False))
        print(top.head(30).to_string(index=False))
        print(cov.to_string(index=False))


def cmd_learned(args, paths):
    """Learned shortlist ranker on the EU set: trained at --train-cutoff with
    outcomes that end by --cutoff, then scored at --cutoff like baselines.
    --split validation can be rerun while developing. --split test is for the
    one final look (see ml_pipeline/PIPELINE.md) and refuses to overwrite."""
    from . import learned
    from .counts import build_drug_key_table, report_counts_panel
    t0 = pd.Timestamp(args.train_cutoff)
    base = None
    if args.base:
        # A post-cutoff PRAC folder (RQ3) is a held-out set: the model is
        # trained on the EU set at --train-cutoff and applied to its candidates.
        if args.split != "test":
            raise SystemExit("A post-cutoff folder is a held-out test set: pass --split test")
        base = paths.processed / args.base
        if not (base / "scored_candidates.parquet").exists():
            raise SystemExit(f"{base} is missing; run the postcutoff command first")
        meta = json.loads((base / "audit.json").read_text())
        cutoff = pd.Timestamp(meta["cutoff"])
        out = paths.processed / f"learned_test_{t0.date()}_{args.base}"
    elif args.cutoff:
        cutoff = pd.Timestamp(args.cutoff)
        out = paths.processed / f"learned_{args.split}_{t0.date()}_{cutoff.date()}_pt_h{args.horizon:g}"
    else:
        raise SystemExit("Give --cutoff (EU set) or --base (a postcutoff_... folder)")
    if args.split == "test" and out.exists():
        raise SystemExit(f"{out} already exists: a held-out set is scored once. Delete it only if that run "
                         "was broken, and say so in the write-up.")
    ref, _ = _load_reference(paths, "pt")
    vocab = set(ref["drug_key"])
    con = duckdb.connect()
    keys = build_drug_key_table(paths.interim, vocab, load_aliases(args.aliases), con)
    cuts = {t0.strftime("%Y%m%d"): None}
    if base is None:
        cuts[cutoff.strftime("%Y%m%d")] = None
    for cut, counts in report_counts_panel(paths.interim, list(cuts), keys, None, target_drugs=vocab, con=con):
        cuts[cut] = counts
    scored_t0, prior_t0 = disproportionality.score_all(cuts[t0.strftime("%Y%m%d")], sensitivity=False)
    try:
        train, train_audit = learned.train_frame(scored_t0, ref, t0, args.horizon, cutoff)
    except ValueError as e:
        raise SystemExit(str(e))
    if base is None:
        scored, prior = disproportionality.score_all(cuts[cutoff.strftime("%Y%m%d")])
        frame = evaluate.build_eval_frame(scored, ref, cutoff, args.horizon)
        cand, audit = frame.candidates, dict(frame.audit)
        cand_keys, prior_info = keys, prior.as_dict()
    else:
        cand = pd.read_parquet(base / "scored_candidates.parquet")
        audit = {k: v for k, v in meta.items() if k != "mgps_prior"}
        audit["base"] = args.base
        cand_keys, prior_info = pd.read_parquet(base / "drug_keys.parquet"), meta.get("mgps_prior")
    variants = dict(learned.VARIANTS) if args.ablations else {"learned": learned.FEATURES}
    if args.class_features:
        # Siblings in the same ATC class, counted on a wider drug pool (every
        # drug with an ATC code) with BCPNN, at the training cutoff for the
        # training rows and at the scored cutoff for the candidates.
        from .classes import CLASS_COLUMNS, class_features, load_atc
        atc = load_atc(ref, paths.reference)
        if atc.empty:
            raise SystemExit("No ATC codes: the EU file has none and data/reference/atc_wikidata.csv is missing "
                             "(run `atc --download`)")
        wide = vocab | set(atc["drug_key"])
        wide_keys = build_drug_key_table(paths.interim, wide, load_aliases(args.aliases), con)
        pool_at = {}
        for cut, counts in report_counts_panel(paths.interim, [t0.strftime("%Y%m%d"), cutoff.strftime("%Y%m%d")],
                                               wide_keys, None, target_drugs=wide, min_a=3, con=con):
            pool_at[cut] = pd.concat([counts[["drug_key", "event", "a"]], disproportionality.bcpnn(counts)], axis=1)
        on_label = learned._on_label_date(ref)
        ref_ev = ref.rename(columns={"pt": "event"}) if "event" not in ref else ref
        for frame_, when in ((train, t0), (cand, cutoff)):
            known_then = ref_ev.loc[on_label <= when, ["drug_key", "event"]]
            frame_[CLASS_COLUMNS] = class_features(frame_, pool_at[when.strftime("%Y%m%d")], atc, known_then,
                                                   min_a=3, threshold=0.0).to_numpy()
        cand["class_lane"] = cand["class_signal_drugs"].fillna(0) >= args.class_min
        audit["class"] = {"atc_rows": len(atc), "atc_drugs": int(atc["drug_key"].nunique()),
                          "atc_sources": atc["source"].value_counts().to_dict(),
                          "wide_pool_drugs": int(pool_at[cutoff.strftime("%Y%m%d")]["drug_key"].nunique()),
                          "candidates_with_class": int(cand["class_drugs"].notna().sum()),
                          "class_lane_min_siblings": args.class_min}
        variants.update(learned.CLASS_VARIANTS)
    scores, models = learned.train_and_score(train, t0, cand, cutoff, ref, args.l2, variants)
    for name, sc in scores.items():
        cand[name] = sc
    model = models["learned"]
    table = evaluate.compare_methods(cand, _score_cols(cand))
    # Coverage split by whether the harm's term was already on some EU label
    # by the cutoff: "new kind of term" harms are the discoveries that matter.
    from .anatomy import indication_terms, labelled_events, list_coverage, non_reaction_terms
    from .counts import drug_indications
    known_term = cand["event"].isin(labelled_events(ref, cutoff))
    cand["new_kind_term"] = ~known_term
    cand["non_reaction"] = non_reaction_terms(cand["event"])
    audit["positives_on_non_reaction_terms"] = int(cand.loc[cand["label"] == 1, "non_reaction"].notna().sum())
    # The drug's own reported indications up to the cutoff (empty until
    # `ingest --tables indi` has run): an event that names the treated
    # disease is confounded by indication, not a new harm.
    indications = drug_indications(paths.interim, cutoff.strftime("%Y%m%d"), cand_keys,
                                   set(cand["drug_key"]), con=con)
    if args.split == "test" and indications.empty:
        raise SystemExit("The frozen test setup removes indication terms: run `ingest --tables indi` first")
    cand["indication_term"] = indication_terms(cand, indications)
    pos_ind = cand[(cand["label"] == 1) & cand["indication_term"].notna()]
    audit["indications_ingested"] = not indications.empty
    audit["positives_on_indication_terms"] = int(len(pos_ind))
    audit["positives_on_indication_terms_list"] = [
        f"{d} | {e} (indication: {i})" for d, e, i in zip(pos_ind["drug_key"], pos_ind["event"], pos_ind["indication_term"])]
    coverage = pd.concat([_coverage_table(cand.assign(label=cand["label"] * m)).assign(positives_scope=name)
                          for name, m in [("all", 1), ("term already on some label", known_term.astype(int)),
                                          ("new kind of term", (~known_term).astype(int))]
                          if (cand["label"] * m).sum() > 0], ignore_index=True)
    calib = {n: evaluate.calibration(cand[n].to_numpy(), cand["label"].to_numpy()) for n in scores}
    # Two-lane shortlists: 20 per drug, the last m slots kept for the top
    # EB05 events whose term was on no label yet (agent.shortlist).
    from . import agent as ag
    pools = {"none": cand, "non-reaction": cand[cand["non_reaction"].isna()]}
    if not indications.empty:
        pools["non-reaction + indication"] = cand[cand["non_reaction"].isna() & cand["indication_term"].isna()]
    plan = [("none", "eb05", [0]), ("none", "learned", [0, 3, 5, 10])]
    plan += [(r, sc, ms) for r in list(pools)[1:] for sc, ms in [("eb05", [0]), ("learned", [0, 3, 5])]]
    plan = [(r, sc, m, 0) for r, sc, ms in plan for m in ms]
    if "class_lane" in cand:  # class lane: events that several same-class drugs report (after the new-kind lane)
        last = list(pools)[-1]
        plan += [(last, "eb05", 0, 3), (last, "learned", 3, 3), (last, "learned", 0, 3),
                 (last, "learned_class", 0, 0), (last, "learned_class", 3, 0), (last, "learned_class", 3, 3)]
    lanes = pd.DataFrame([{"shortlist": f"{sc} top 20" + (f", new-kind lane {m}" if m else "")
                           + (f", class lane {c}" if c else "")
                           + (f", {removed} terms removed" if removed != "none" else ""),
                           "score": sc, "new_kind_lane": m, "class_lane": c, "removed": removed,
                           **list_coverage(cand, ag.shortlist(pools[removed], 20, sc, new_kind_lane=m,
                                                              extra_lanes=(("class_lane", "eb05", c),) if c else ()))}
                          for removed, sc, m, c in plan])
    # The setup frozen in ml_pipeline/PIPELINE.md before the test runs.
    primary = ("learned", 3, 0, "non-reaction + indication")
    lanes["primary"] = [(r.score, r.new_kind_lane, r.class_lane, r.removed) == primary for r in lanes.itertuples()]
    if "class_lane" in cand:
        # How often a harm's siblings already report it, against other candidates.
        rows = []
        for scope, mask in [("all", pd.Series(True, index=cand.index)), ("new kind of term", cand["new_kind_term"])]:
            sub = cand[mask & cand["class_drugs"].notna()]
            for k in (1, 2, 3):
                hit = sub["class_signal_drugs"] >= k
                pos_rate, neg_rate = hit[sub["label"] == 1].mean(), hit[sub["label"] == 0].mean()
                rows.append({"positives_scope": scope, "siblings_signalling_at_least": k,
                             "positives_with_class": int((sub["label"] == 1).sum()),
                             "share_of_positives": float(pos_rate), "share_of_negatives": float(neg_rate),
                             "lift": float(pos_rate / neg_rate) if neg_rate else float("nan")})
        audit["class"]["signal_prevalence"] = rows
    # Every positive with its rank in its own drug's list under each score
    # (ties count against the score) and whether the primary list has it.
    cols = _score_cols(cand)
    ranks = {f"rank_{m}": cand[c].replace([np.inf, -np.inf], np.nan).fillna(-np.inf)
             .groupby(cand["drug_key"]).rank(method="max", ascending=False) for m, c in cols.items()}
    pos = cand.assign(**ranks)[cand["label"] == 1]
    keep = [c for c in ["drug_key", "event", "a", "eb05", "learned", "new_kind_term", "non_reaction",
                        "indication_term", "on_eu_dataset", "tier", "adoption_date", "date_added"] if c in pos]
    pos = pos[keep + list(ranks)].copy()
    picked = primary_picks(pools, primary)
    eb05_top = {(d, e) for d, es in ag.shortlist(cand, 20, "eb05").items() for e in es}
    pos["on_primary_shortlist"] = [(d, e) in picked for d, e in zip(pos["drug_key"], pos["event"])]
    pos["on_eb05_top20"] = [(d, e) in eb05_top for d, e in zip(pos["drug_key"], pos["event"])]
    if "on_eu_dataset" in cand:  # PRAC: nationally authorised drugs keep their already-labelled events
        groups = [("on_eu_dataset", cand[cand["on_eu_dataset"]]), ("not_on_eu_dataset", cand[~cand["on_eu_dataset"]])]
        by_group = [(n, g) for n, g in groups if g["label"].sum() > 0]
        table = pd.concat([table.assign(drugs="all")] + [evaluate.compare_methods(g, cols).assign(drugs=n)
                                                          for n, g in by_group], ignore_index=True)
        coverage = pd.concat([coverage] + [_coverage_table(g).assign(positives_scope=f"all, {n}")
                                           for n, g in by_group], ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    cand.to_parquet(out / "scored_candidates.parquet", index=False)
    cand_keys.to_parquet(out / "drug_keys.parquet", index=False)
    pos.to_csv(out / "positives.csv", index=False)
    table.to_csv(out / "metrics.csv", index=False)
    coverage.to_csv(out / "shortlist_coverage.csv", index=False)
    lanes.to_csv(out / "two_lane_shortlists.csv", index=False)
    indications.to_csv(out / "drug_indications.csv", index=False)
    (out / "model.json").write_text(json.dumps({n: m.as_dict() for n, m in models.items()}, indent=2))
    (out / "audit.json").write_text(json.dumps({
        "cutoff": str(cutoff.date()), "level": "pt", "horizon_years": args.horizon, "split": args.split,
        "train_horizon_years": args.horizon, "primary_shortlist": dict(zip(["score", "new_kind_lane", "removed"], primary)),
        "train": train_audit, "learned_calibration": calib,
        "mgps_prior": prior_info, "mgps_prior_train": prior_t0.as_dict(), **audit}, indent=2, default=str))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(json.dumps({"train": train_audit, "evaluated": audit, "learned_calibration": calib},
                         indent=2, default=str))
        print(pd.Series(model.as_dict()["coef_per_sd"]).round(3).to_string())
        print(table.to_string(index=False))
        print(coverage.to_string(index=False))
        print(lanes.to_string(index=False))
        print(pos.sort_values(["on_primary_shortlist", "rank_learned"], ascending=[False, True]).head(40).to_string(index=False))
    print(f"Saved to {out}")


def cmd_atc(args, paths):
    from .classes import fetch_wikidata_atc, load_atc
    if args.download:
        _, audit = fetch_wikidata_atc(paths.reference)
        print(json.dumps(audit, indent=2))
    ref = _load_reference(paths, "pt")[0] if (paths.reference / "eu_pairs.parquet").exists() else None
    atc = load_atc(ref, paths.reference)
    print(f"{atc['drug_key'].nunique()} drugs with ATC codes; by source: {atc['source'].value_counts().to_dict()}")
    if ref is not None:
        eu = set(ref["drug_key"])
        print(f"EU dataset drugs with a code: {len(eu & set(atc['drug_key']))} of {len(eu)}")


def cmd_download(args, paths):
    for q in aems.quarter_range(args.start, args.end):
        print(f"{q}: ", end="", flush=True)
        print(aems.download_quarter(q, paths.raw).name)


def cmd_ingest(args, paths):
    log = []
    kinds = tuple(t.strip().lower() for t in args.tables.split(",")) if args.tables else None
    for z in sorted(paths.raw.glob("faers_ascii_*.zip")):
        q = aems.Quarter.parse(z.stem.split("_")[-1])
        check = kinds or ("demo",)
        if all((paths.interim / k / f"{q}.parquet").exists() for k in check) and not args.force:
            continue
        stats = aems.ingest_quarter(z, q, paths.interim, kinds)
        log.append({"quarter": str(q), **stats})
        print(q, stats)
    if log:
        out = paths.processed / "ingest_log.csv"
        prev = pd.read_csv(out) if out.exists() else pd.DataFrame()
        new = pd.DataFrame(log).set_index("quarter")
        if not prev.empty:
            new = new.combine_first(prev.astype({"quarter": str}).set_index("quarter"))
        new.reset_index().to_csv(out, index=False)


def cmd_reference(args, paths):
    pairs, audit = reference.load_eu_reference(Path(args.eu))
    pairs.to_parquet(paths.reference / "eu_pairs.parquet", index=False)
    reference.pt_hierarchy(pairs).to_parquet(paths.reference / "pt_hierarchy.parquet", index=False)
    (paths.reference / "eu_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


def _load_reference(paths, level):
    pairs = pd.read_parquet(paths.reference / "eu_pairs.parquet")
    hier = pd.read_parquet(paths.reference / "pt_hierarchy.parquet")
    return events.map_reference_pairs(pairs, level), events.event_map(level, hier)


def cmd_baselines(args, paths):
    cutoff = pd.Timestamp(args.cutoff)
    ref, emap = _load_reference(paths, args.level)
    vocab = set(ref["drug_key"])
    con = duckdb.connect()
    from .counts import build_drug_key_table, report_counts
    keys = build_drug_key_table(paths.interim, vocab, load_aliases(args.aliases), con)
    cov = keys["key_source"].value_counts().to_dict()
    counts = report_counts(paths.interim, cutoff.strftime("%Y%m%d"), keys, emap,
                           target_drugs=vocab, con=con)
    scored, prior = disproportionality.score_all(counts)
    frame = evaluate.build_eval_frame(scored, ref, cutoff, args.horizon)
    cand, audit = frame.candidates, dict(frame.audit)
    known, known_audit = _known_effects(args, paths)
    if known is not None:
        if args.level != "pt":
            raise SystemExit("--known works at PT level only")
        from .known_effects import remove_known
        cand, removed = remove_known(cand, known, cutoff)
        audit.update(known_audit, **removed)
    cols = {m: c for m, (c, _) in disproportionality.SCORE_COLUMNS.items()}
    table = evaluate.compare_methods(cand, cols)
    coverage = _coverage_table(cand)
    tag = f"{cutoff.date()}_{args.level}_h{args.horizon:g}" + (f"_known-{args.known}" if args.known else "")
    out = paths.processed / f"baselines_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    cand.to_parquet(out / "scored_candidates.parquet", index=False)
    keys.to_parquet(out / "drug_keys.parquet", index=False)
    table.to_csv(out / "metrics.csv", index=False)
    coverage.to_csv(out / "shortlist_coverage.csv", index=False)
    (out / "audit.json").write_text(json.dumps({
        "cutoff": str(cutoff.date()), "level": args.level, "horizon_years": args.horizon,
        "drug_name_coverage": cov, "mgps_prior": prior.as_dict(), **audit,
    }, indent=2, default=str))
    print(json.dumps(audit, indent=2, default=str))
    print(table.to_string(index=False))
    print(coverage.to_string(index=False))


def cmd_rolling(args, paths):
    from . import rolling
    from .counts import build_drug_key_table
    ref, emap = _load_reference(paths, args.level)
    keys = None if args.from_saved else build_drug_key_table(
        paths.interim, set(ref["drug_key"]), load_aliases(args.aliases), duckdb.connect())
    out = paths.processed / f"rolling_{args.start}_{args.end}_{args.level}_h{args.horizon:g}"
    summary = rolling.run(paths.interim, args.start, args.end, keys, emap, ref, args.horizon, out,
                          from_saved=args.from_saved)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary.to_string(index=False))


def cmd_madrac(args, paths):
    from . import madrac
    from .counts import build_drug_key_table
    here = REFERENCE_DIR
    files = {"signals": ["madrac_2024_signals.csv"], "issues": ["madrac_2024_safety_issues.csv"],
             "both": ["madrac_2024_signals.csv", "madrac_2024_safety_issues.csv"]}[args.list]
    items = pd.concat([madrac.load_items(here / f) for f in files], ignore_index=True)
    con = duckdb.connect()
    keys = build_drug_key_table(paths.interim, None, load_aliases(args.aliases), con)
    eu = None
    if (paths.reference / "eu_pairs.parquet").exists():
        eu, _ = _load_reference(paths, "pt")
    known, _ = _known_effects(args, paths)
    out = madrac.check_items(items, paths.interim, keys, eu, con=con, known=known)
    dest = paths.processed / f"madrac_{args.list}{'_known-' + args.known if args.known else ''}.csv"
    out.to_csv(dest, index=False)
    cols = [c for c in ["drug", "event", "cutoff", "status", "a", "prr_signal", "ror_signal", "ic_signal",
                        "eb_signal", "eb05_rank_within_drug", "on_agent_shortlist", "eu_label_status",
                        "known_elsewhere", "eb05_rank_unknown_only", "on_shortlist_after_known_filter"] if c in out]
    print(out[cols].to_string(index=False))
    print(f"Saved to {dest}")


def cmd_postcutoff(args, paths):
    """RQ3 memory-proof test: PRAC recommendations adopted after the model's
    training cutoff, scored from reports received before `--cutoff`."""
    from . import agent as ag
    from . import prac
    from .counts import build_drug_key_table, report_counts
    cutoff = pd.Timestamp(args.cutoff)
    tiers = tuple(t.strip() for t in args.tiers.split(",") if t.strip())
    key = prac.load_prac(Path(args.key) if args.key else REFERENCE_DIR / "prac_signals_2026.csv", tiers)
    opens = max(cutoff, pd.Timestamp(args.from_date)) if args.from_date else cutoff
    later = key[key["adoption_date"] > opens]
    if later.empty:
        raise SystemExit(f"No PRAC items adopted after {opens.date()}; add newer meetings to the key or pick an earlier date")
    quarters = sorted((aems.Quarter.parse(f.stem) for f in (paths.interim / "demo").glob("*.parquet")),
                      key=lambda q: (q.year, q.q))
    if not quarters:
        raise SystemExit("No ingested AEMS quarters; run download and ingest first")
    last = pd.Timestamp(quarters[-1].end_date)
    if last < cutoff - pd.Timedelta(days=92):
        print(f"WARNING: newest ingested quarter is {quarters[-1]} (ends {last.date()}), well before the "
              f"cutoff {cutoff.date()}. The test will use stale reports; download up to the cutoff quarter.")
    eu = None
    vocab = set(later["drug_key"])
    if (paths.reference / "eu_pairs.parquet").exists():
        eu, _ = _load_reference(paths, "pt")
        vocab |= set(eu["drug_key"])  # a wider drug set gives the EBGM prior more to learn from
    con = duckdb.connect()
    keys = build_drug_key_table(paths.interim, vocab, load_aliases(args.aliases), con)
    counts = report_counts(paths.interim, cutoff.strftime("%Y%m%d"), keys, None, target_drugs=vocab, con=con)
    scored, prior = disproportionality.score_all(counts)
    end = pd.Timestamp(args.end) if args.end else None
    start = pd.Timestamp(args.from_date) if args.from_date else None
    frame, audit = prac.build_frame(scored, key, cutoff, eu, end, start)
    known, known_audit = _known_effects(args, paths)
    if known is not None:
        from .known_effects import remove_known
        frame, removed = remove_known(frame, known, cutoff)
        audit.update(known_audit, **removed)
    cols = {m: c for m, (c, _) in disproportionality.SCORE_COLUMNS.items()}
    ks = (10, 20, 50, 100)
    table = pd.concat([evaluate.compare_methods(g, cols, ks).assign(drugs=name)
                       for name, g in [("all", frame), ("on_eu_dataset", frame[frame["on_eu_dataset"]]),
                                       ("not_on_eu_dataset", frame[~frame["on_eu_dataset"]])]
                       if g["label"].sum() > 0], ignore_index=True)
    ranks = prac.per_target_ranks(frame, cols)
    lists = ag.shortlist(frame, per_drug=args.per_drug)
    if not ranks.empty:
        ranks["on_agent_shortlist"] = [e in lists.get(d, []) for d, e in zip(ranks["drug_key"], ranks["event"])]
    window_end = pd.Timestamp(audit["window_end"]) if audit["window_end"] else cutoff
    horizon = round((window_end - cutoff).days / 365.25, 2)
    coverage = pd.concat([_coverage_table(g).assign(drugs=name)
                          for name, g in [("all", frame), ("on_eu_dataset", frame[frame["on_eu_dataset"]]),
                                          ("not_on_eu_dataset", frame[~frame["on_eu_dataset"]])]
                          if g["label"].sum() > 0], ignore_index=True)
    out = paths.processed / (f"postcutoff_{cutoff.date()}_{'+'.join(tiers)}"
                             + (f"_from-{start.date()}" if start is not None else "")
                             + (f"_known-{args.known}" if args.known else ""))
    out.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(out / "shortlist_coverage.csv", index=False)
    frame.to_parquet(out / "scored_candidates.parquet", index=False)
    keys.to_parquet(out / "drug_keys.parquet", index=False)
    table.to_csv(out / "metrics.csv", index=False)
    ranks.to_csv(out / "target_ranks.csv", index=False)
    (out / "audit.json").write_text(json.dumps({
        "test_set": "post-cutoff PRAC", "tiers": list(tiers), "horizon_years": horizon,
        "mgps_prior": prior.as_dict(), **audit}, indent=2, default=str))
    print(json.dumps(audit, indent=2, default=str))
    print(table.to_string(index=False))
    print(ranks.to_string(index=False))
    print(coverage.to_string(index=False))
    print(f"Saved to {out}. Run the agent on it with: agent --base {out.name}")


def cmd_prac_parse(args, paths):
    from . import prac
    parsed = pd.concat([prac.parse_pdf(Path(f)) for f in args.pdfs], ignore_index=True)
    key = prac.read_key(Path(args.key) if args.key else REFERENCE_DIR / "prac_signals_2026.csv")
    check = prac.cross_check(parsed, key)
    dest = paths.processed / "prac_parse_check.csv"
    check.to_csv(dest, index=False)
    print(check.to_string(index=False))
    print(f"{len(parsed)} Section 1 items parsed; saved to {dest}")


def _evaluate_agent(paths, run_dir: Path, cand: pd.DataFrame, cutoff, horizon, level,
                    shortlist_score: str = "eb05"):
    from . import agent as ag
    if not (run_dir / "results.jsonl").exists():
        print("No drug was reviewed, so there is nothing to evaluate.")
        return
    results = [json.loads(l) for l in (run_dir / "results.jsonl").read_text().splitlines() if l.strip()]
    a = ag.assessments_frame(results)
    report = {"runs": len(results), "errors": sum(1 for r in results if r["error"]),
              "cited_ids": sum(r["cited_ids"] for r in results),
              "cited_ids_not_retrieved": sum(r["cited_ids_not_retrieved"] for r in results),
              "cited_pmids": sum(r.get("cited_pmids", 0) for r in results),
              "cited_pmids_not_retrieved": sum(r.get("cited_pmids_not_retrieved", 0) for r in results),
              # statistics_used checked against what the tools returned (runs before this check have none)
              **({k: sum(r.get(k, 0) for r in results)
                  for k in ("stats_cited", "stats_not_retrieved", "stats_value_mismatch")}
                 if any("stats_cited" in r for r in results) else {}),
              "tokens": {k: sum(r["usage"][k] for r in results) for k in results[0]["usage"]} if results else {}}
    if (run_dir / "stops.jsonl").exists():  # emergency stops: the run may cover only some drugs
        stops = [json.loads(l) for l in (run_dir / "stops.jsonl").read_text().splitlines() if l.strip()]
        report["emergency_stops"] = {"count": len(stops), "last": stops[-1]["reason"] if stops else None}
    local = [r for r in results if r.get("backend") == "ollama"]
    if local:  # how well a small local model kept to the protocol
        report["local_model"] = {
            k: sum(int(r.get(k, 0)) for r in local)
            for k in ("tool_calls", "tool_errors", "format_retries", "hit_round_cap", "context_full",
                      "replies_cut", "truncated_salvaged", "recovery_calls", "recovered_events",
                      "dropped_items", "off_list_events", "duplicate_events")}
        report["local_model"]["evidence"] = sorted({r.get("evidence", "tools") for r in local})
        report["local_model"]["max_context_tokens"] = max(r.get("max_context_tokens", 0) for r in local)
        report["local_model"]["minutes_per_drug"] = round(
            sum(r["usage"]["seconds"] for r in local) / 60 / len(local), 2)
        report["local_model"]["events_not_returned"] = sum(
            len(r.get("shortlist", [])) - len(r["assessments"]) for r in local)
    reviewed = cand.merge(pd.DataFrame([(r["drug"], e) for r in results for e in r.get("shortlist", [])],
                                       columns=["drug_key", "event"]).drop_duplicates(), on=["drug_key", "event"])
    rows = []
    for mode, g in a.groupby("mode"):
        m = reviewed.merge(g[["drug_key", "event", "confidence", "abstain", "agent_score"]],
                           on=["drug_key", "event"], how="left")
        missing = int(m["agent_score"].isna().sum())  # shortlisted but not returned by the agent
        m["agent_score"] = m["agent_score"].fillna(-3.0)
        rows.append({"method": f"agent_{mode}", "not_returned": missing,
                     **evaluate.ranking_metrics(m["label"].to_numpy(), m["agent_score"].to_numpy())})
        ans = m[m["abstain"].eq(False)]
        report[f"{mode}_calibration"] = evaluate.calibration(ans["confidence"].to_numpy(), ans["label"].to_numpy())
        report[f"{mode}_abstention"] = evaluate.abstention_effect(m["label"].to_numpy(), m["abstain"].eq(True).to_numpy())
        evaluate.reliability_table(ans["confidence"].to_numpy(), ans["label"].to_numpy()).to_csv(
            run_dir / f"reliability_{mode}.csv", index=False)
    if "epitt" in reviewed:  # post-cutoff PRAC set: where did each confirmed harm land?
        from . import prac
        for mode, g in a.groupby("mode"):
            m = reviewed.merge(g[["drug_key", "event", "agent_score"]], on=["drug_key", "event"], how="left")
            m["agent_score"] = m["agent_score"].fillna(-3.0)
            prac.per_target_ranks(m, {"eb05": "eb05", "agent": "agent_score"}).to_csv(
                run_dir / f"target_ranks_{mode}.csv", index=False)
        report["targets_reviewed"] = int(reviewed["label"].sum())
        report["targets_in_test_set"] = int(cand["label"].sum())
    for col in dict.fromkeys(["eb05", shortlist_score]):
        rows.append({"method": f"{col}_same_shortlist", "not_returned": 0,
                     **evaluate.ranking_metrics(reviewed["label"].to_numpy(), reviewed[col].to_numpy())})
    table = pd.DataFrame(rows)
    table.to_csv(run_dir / "metrics.csv", index=False)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    print(table.to_string(index=False))


def primary_picks(pools: dict, primary: tuple) -> set:
    """(drug, event) pairs on the frozen primary shortlist. primary is
    (score, new-kind lane, class lane, removed); pools maps each "removed"
    setting to its candidate table. Empty if that pool was not built."""
    from . import agent as ag
    score, lane, _class_lane, removed = primary
    if removed not in pools:
        return set()
    return {(d, e) for d, es in ag.shortlist(pools[removed], 20, score, new_kind_lane=lane).items()
            for e in es}


def sample_drugs(lists: dict[str, list[str]], cand: pd.DataFrame, n: int, n_positive: int,
                 seed: int = 7) -> tuple[list[str], dict]:
    """A seeded random sample of drugs for an agent run, stratified by whether
    the drug's shortlist holds at least one later-labelled harm. Most
    shortlists hold none, so a plain random sample (or the first drugs
    alphabetically) leaves too few harms to measure anything. The strata
    sizes are recorded, so rates can be reweighted to the full set."""
    lab = cand.set_index(["drug_key", "event"])["label"]
    lab = lab[~lab.index.duplicated()]
    hits = {d: int(sum(int(lab.get((d, e), 0)) for e in evs)) for d, evs in lists.items()}
    pos = sorted(d for d, h in hits.items() if h > 0)
    neg = sorted(d for d, h in hits.items() if h == 0)
    rng = np.random.default_rng(seed)
    k_pos = min(n_positive, len(pos), n)
    k_neg = min(n - k_pos, len(neg))
    picked = sorted([str(x) for x in rng.choice(pos, k_pos, replace=False)]
                    + [str(x) for x in rng.choice(neg, k_neg, replace=False)])
    info = {"seed": seed, "requested": n, "requested_with_positive": n_positive,
            "with_positive": k_pos, "without_positive": k_neg,
            "population_with_positive": len(pos), "population_without_positive": len(neg),
            "positives": sum(hits[d] for d in picked), "drugs": picked,
            "note": "Stratified by whether the shortlist holds a later-labelled harm; reweight rates by the "
                    "population counts before comparing with the full set."}
    return picked, info


def agent_run_name(backend: str, model: str, effort: str, think: bool = False, num_ctx: int = 32768) -> str:
    """Folder name for an agent run. Model names like qwen3:4b hold characters
    Windows does not allow in folder names, so they are replaced."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", model)
    if backend == "ollama":
        return f"agent_ollama-{safe}_{'think' if think else 'nothink'}_ctx{num_ctx}"
    return f"agent_{safe}_{effort}"


def cmd_agent(args, paths):
    from . import agent as ag
    from .counts import case_ids_for_pair
    if args.base:
        base = paths.processed / args.base
        if not base.exists():
            raise SystemExit(f"{base} is missing")
        meta = json.loads((base / "audit.json").read_text())
        cutoff, args.horizon = pd.Timestamp(meta["cutoff"]), float(meta["horizon_years"])
    elif args.cutoff:
        cutoff = pd.Timestamp(args.cutoff)
        base = paths.processed / f"baselines_{cutoff.date()}_{args.level}_h{args.horizon:g}"
        if not base.exists():
            raise SystemExit(f"Run the baselines command first: {base} is missing")
    else:
        raise SystemExit("Give --cutoff (EU test set) or --base (for example a postcutoff_... folder)")
    cand = pd.read_parquet(base / "scored_candidates.parquet")
    if args.shortlist_score not in cand:
        raise SystemExit(f"{base.name} has no '{args.shortlist_score}' column; for 'learned' use a learned_... folder")
    if args.new_kind_lane and "new_kind_term" not in cand:
        from .anatomy import labelled_events
        ref_nk, _ = _load_reference(paths, "pt")
        cand["new_kind_term"] = ~cand["event"].isin(labelled_events(ref_nk, cutoff))
    pool = cand
    if args.drop_non_reaction:
        from .anatomy import non_reaction_terms
        pool = pool[non_reaction_terms(pool["event"]).isna()]
    if args.drop_indication_terms:
        from .anatomy import indication_terms
        from .counts import drug_indications
        ind = drug_indications(paths.interim, cutoff.strftime("%Y%m%d"), pd.read_parquet(base / "drug_keys.parquet"),
                               set(pool["drug_key"]))
        if ind.empty:
            raise SystemExit("No reported indications found: run `ingest --tables indi` first")
        pool = pool[indication_terms(pool, ind).isna()]
    lists = ag.shortlist(pool, per_drug=args.per_drug, score_col=args.shortlist_score,
                         new_kind_lane=args.new_kind_lane)
    if args.drugs:
        by_lower = {k.lower(): k for k in lists}
        wanted = [d.strip() for d in args.drugs.split(",") if d.strip()]
        missing = [d for d in wanted if d.lower() not in by_lower]
        if missing:
            raise SystemExit(f"Not on any shortlist (no pair with enough reports): {', '.join(missing)}")
        drugs = [by_lower[d.lower()] for d in wanted]
    elif args.sample:
        drugs, sample_info = sample_drugs(lists, cand, args.sample, args.sample_positive, args.seed)
        print(f"Sample (seed {args.seed}): {sample_info['with_positive']} drugs with a later-labelled harm on the "
              f"shortlist, {sample_info['without_positive']} without; {sample_info['positives']} harms in all")
    else:
        drugs = sorted(lists)[: args.max_drugs] if args.max_drugs else sorted(lists)
    n_events = sum(len(lists[d]) for d in drugs)
    modes = ["no_data", "full"] if args.mode == "both" else [args.mode]
    local = args.backend == "ollama"
    model = args.model or (ag.DEFAULT_OLLAMA_MODEL if local else ag.DEFAULT_MODEL)
    max_rounds = args.max_rounds or (60 if local else 12)
    evidence = args.evidence or ("prompt" if local else "tools")
    print(f"{len(drugs)} drugs, {n_events} drug-event pairs, modes: {modes}, model: {model} ({args.backend})")
    if args.dry_run:
        # Rough planning numbers only; measure real usage on a 5-drug pilot first.
        print("Dry run: no model calls made. Pilot with --max-drugs 5 and read report.json before scaling up.")
        return
    if local:
        client = ag.OllamaClient(args.ollama_url)
        try:
            found = client.has_model(model)
        except ag.OllamaError as e:
            raise SystemExit(str(e))
        if not found:
            raise SystemExit(f"Ollama has no model '{model}'. Run `ollama pull {model}` first.")
    if (paths.reference / "eu_pairs.parquet").exists():
        ref, _ = _load_reference(paths, args.level)
        label = ref[(ref["date_added"] <= cutoff)][["drug_key", "event", "date_added"]]
    else:
        label = pd.DataFrame(columns=["drug_key", "event", "date_added"])
    keys = pd.read_parquet(base / "drug_keys.parquet")
    con = duckdb.connect()
    lookup = lambda d, e: case_ids_for_pair(paths.interim, cutoff.strftime("%Y%m%d"), keys, d, e, con=con)
    literature = None
    if args.literature:
        from .literature import PubMedSearch
        pubmed = PubMedSearch(paths.processed / "pubmed_cache")
        literature = lambda d, e: pubmed.search(d, e, str(cutoff.date()))
    backend = ag.EvidenceBackend(cand, label, lookup, literature)
    run_dir = base / (agent_run_name(args.backend, model, args.effort, args.think, args.num_ctx)
                      + ("_evidence-up-front" if evidence == "prompt" else "")
                      + (f"_gpu{args.num_gpu}" if args.num_gpu is not None else "")
                      + (f"_batch{args.batch_size}" if args.batch_size else "")
                      + ('_lit' if args.literature else '')
                      + ("" if args.shortlist_score == "eb05" else f"_sl-{args.shortlist_score}")
                      + (f"_lane{args.new_kind_lane}" if args.new_kind_lane else "")
                      + ("_reactions-only" if args.drop_non_reaction else "")
                      + ("_no-indication" if args.drop_indication_terms else ""))
    if args.sample:
        run_dir = run_dir.with_name(run_dir.name + f"_sample{args.sample}-{args.sample_positive}pos-seed{args.seed}")
    run_dir.mkdir(exist_ok=True)
    if args.sample:
        (run_dir / "sample.json").write_text(json.dumps(sample_info, indent=2))
    done = set()
    if (run_dir / "results.jsonl").exists():
        done = {(r["drug"], r["mode"]) for r in map(json.loads, (run_dir / "results.jsonl").read_text().splitlines()) if r}
    limits = ag.RunLimits(args.max_tokens, args.max_minutes,
                          Path(args.stop_file) if args.stop_file else run_dir / "STOP")
    if limits.stop_file.exists():
        raise SystemExit(f"{limits.stop_file} exists from an earlier stop: delete it to run again")
    t_start, spent, stopped = time.time(), 0, None
    for mode in modes:
        if stopped:
            break
        cfg = ag.AgentConfig(model=model, effort=args.effort, no_data=(mode == "no_data"), backend=args.backend,
                             ollama_url=args.ollama_url, num_ctx=args.num_ctx, think=args.think,
                             max_rounds=max_rounds, evidence=evidence, num_gpu=args.num_gpu,
                             batch_size=args.batch_size)
        for d in drugs:
            if (d, mode) in done:
                continue
            stopped = limits.reason_to_stop(spent, (time.time() - t_start) / 60)
            if stopped:
                left = [(m, x) for m in modes for x in drugs if (x, m) not in done]
                with open(run_dir / "stops.jsonl", "a") as fh:  # one line per stop, kept for the audit trail
                    fh.write(json.dumps({"reason": stopped, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                         "tokens_spent": spent, "minutes": round((time.time() - t_start) / 60, 2),
                                         "not_reviewed": left}) + "\n")
                print(f"STOPPED: {stopped}. {len(left)} drug reviews not done; rerun the same command to resume. "
                      "Metrics below cover finished drugs only.", flush=True)
                break
            res = ag.review_drug(d, lists[d], str(cutoff.date()), args.horizon,
                                 None if mode == "no_data" else backend, cfg, run_dir / "transcripts.jsonl")
            res["shortlist"] = lists[d]
            spent += ag.tokens_spent(res)
            done.add((d, mode))
            with open(run_dir / "results.jsonl", "a") as fh:
                fh.write(json.dumps(res) + "\n")
            extra = (f" {res['usage']['seconds']:.0f}s, {res['tool_calls']} tool calls,"
                     f" {res['format_retries']} format retries, context {res['max_context_tokens']}") if local else ""
            print(mode, d, res["error"] or f"{len(res['assessments'])}/{len(lists[d])} assessed", res["usage"], extra,
                  flush=True)
    _evaluate_agent(paths, run_dir, cand, cutoff, args.horizon, args.level, args.shortlist_score)


def cmd_demo(args, paths):
    """Build demo.html for one agent run: ranked harms per drug, cited reports
    checked against the reports on file, abstentions, and the run's numbers."""
    from . import demo
    if args.run:
        run_dir = Path(args.run)
        if not run_dir.is_absolute() and not run_dir.exists():
            run_dir = paths.processed / args.run
    else:
        runs = sorted(paths.processed.glob("*/agent_*/results.jsonl"), key=lambda p: p.stat().st_mtime)
        if not runs:
            raise SystemExit("No agent run found under data/processed: run the agent command first")
        run_dir = runs[-1].parent
    if not (run_dir / "results.jsonl").exists():
        raise SystemExit(f"{run_dir} has no results.jsonl")
    base = run_dir.parent
    print(f"Run: {base.name}/{run_dir.name}")
    drugs = sorted({r["drug"] for r in demo.load_results(run_dir)})
    scored = pd.read_parquet(base / "scored_candidates.parquet", filters=[("drug_key", "in", drugs)])
    meta = demo.run_meta(run_dir)
    cutoff = pd.Timestamp(meta.get("cutoff") or args.cutoff)
    records = None
    if not args.no_cases:
        if (paths.interim / "reac").exists() and (base / "drug_keys.parquet").exists():
            from .counts import case_records_for_pairs
            results = demo.load_results(run_dir)
            pairs = pd.DataFrame([(r["drug"], e) for r in results for e in (r.get("shortlist") or
                                  [a["event"] for a in r.get("assessments") or []])], columns=["drug_key", "event"])
            print(f"Looking up the source reports for {len(pairs.drop_duplicates())} pairs (one pass over the reports)...")
            records = case_records_for_pairs(paths.interim, cutoff.strftime("%Y%m%d"),
                                             pd.read_parquet(base / "drug_keys.parquet"), pairs)
        else:
            print("Report tables or drug_keys.parquet not found: cited case ids will be shown unchecked")
    label = None
    if (paths.reference / "eu_pairs.parquet").exists():
        ref, _ = _load_reference(paths, args.level)
        label = ref[(ref["date_added"] <= cutoff) & ref["drug_key"].isin(drugs)][["drug_key", "event"]]
    out = demo.write_demo(run_dir, demo.build_demo_data(run_dir, scored, records, label))
    print(f"Wrote {out}")
    if args.open:
        import webbrowser
        webbrowser.open(out.resolve().as_uri())


def main(argv=None):
    p = argparse.ArgumentParser(prog="trace_pv")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download", help="download AEMS quarterly ASCII zips")
    d.add_argument("--start", required=True)
    d.add_argument("--end", required=True)
    i = sub.add_parser("ingest", help="convert downloaded zips to parquet")
    i.add_argument("--force", action="store_true")
    i.add_argument("--tables", default=None,
                   help="only these tables, e.g. indi to add reported indications to quarters already ingested")
    r = sub.add_parser("reference", help="load the EU time-indexed label dataset")
    r.add_argument("--eu", required=True, help="Processed_database.xlsx from the UnionRegister repo")
    b = sub.add_parser("baselines", help="score PRR/ROR/BCPNN/EBGM at a cutoff and evaluate")
    b.add_argument("--cutoff", required=True, help="YYYY-MM-DD")
    b.add_argument("--horizon", type=float, default=2.0, help="years after cutoff that count as confirmation")
    b.add_argument("--level", default="pt", choices=events.LEVELS)
    b.add_argument("--aliases", default=None, help="optional CSV with columns alias,ingredient")
    b.add_argument("--known", default=None, choices=["sider"], help="also remove effects already on other labels")
    rl = sub.add_parser("rolling", help="baselines at every quarter end; lead time before the label date")
    rl.add_argument("--start", required=True, help="first cutoff quarter, e.g. 2016Q4")
    rl.add_argument("--end", required=True, help="last cutoff quarter, e.g. 2023Q4")
    rl.add_argument("--horizon", type=float, default=2.0)
    rl.add_argument("--level", default="pt", choices=events.LEVELS)
    rl.add_argument("--aliases", default=None)
    rl.add_argument("--from-saved", action="store_true",
                    help="reuse first_flags.parquet from an earlier run with the same settings; redo only the summary")
    md = sub.add_parser("madrac", help="RQ4: score MADRAC 2024 items using only data from before each was endorsed")
    md.add_argument("--list", default="signals", choices=["signals", "issues", "both"])
    md.add_argument("--aliases", default=None)
    md.add_argument("--known", default=None, choices=["sider"])
    pc = sub.add_parser("postcutoff", help="RQ3: memory-proof test on PRAC recommendations adopted after the model cutoff")
    pc.add_argument("--cutoff", default="2026-03-31", help="last report date used; before the first PRAC meeting in the key")
    pc.add_argument("--end", default=None, help="last adoption date that counts (default: all entered meetings)")
    pc.add_argument("--from", dest="from_date", default=None,
                    help="fresh test set: only items adopted after this date count; earlier post-cutoff items are dropped")
    pc.add_argument("--tiers", default="pi_update", help="comma list: pi_update, assessment, routine")
    pc.add_argument("--key", default=None, help="answer-key CSV (default data/reference/prac_signals_2026.csv)")
    pc.add_argument("--per-drug", type=int, default=20)
    pc.add_argument("--aliases", default=None)
    pc.add_argument("--known", default=None, choices=["sider"], help="also remove effects already on other labels")
    cv = sub.add_parser("coverage", help="how many positives reach each drug's top 20/50/100, for a results folder")
    cv.add_argument("--base", required=True, help="folder under data/processed, e.g. postcutoff_2026-03-31_pi_update")
    lr = sub.add_parser("learned", help="learned shortlist ranker: train at an earlier cutoff, score like baselines")
    lr.add_argument("--train-cutoff", required=True, help="e.g. 2018-12-31; plus --horizon must end by --cutoff")
    lr.add_argument("--cutoff", default=None, help="cutoff to score on the EU set, e.g. 2020-12-31 (validation)")
    lr.add_argument("--base", default=None,
                    help="instead of --cutoff: a postcutoff_... folder (PRAC, RQ3) to apply the model to; test split only")
    lr.add_argument("--split", choices=["validation", "test"], default="validation",
                    help="test = the one final look; refuses to overwrite an earlier test run")
    lr.add_argument("--horizon", type=float, default=2.0)
    lr.add_argument("--l2", type=float, default=1.0)
    lr.add_argument("--ablations", action="store_true",
                    help="also fit report-only and label-history-only variants (the latter sees no report counts)")
    lr.add_argument("--aliases", default=None)
    lr.add_argument("--class-features", action="store_true",
                    help="add drug-class (ATC sibling) features as a learned_class variant and class-lane rows")
    lr.add_argument("--class-min", type=int, default=2,
                    help="siblings that must signal an event for the class lane (default 2)")
    at = sub.add_parser("atc", help="ATC class map: EU dataset codes plus Wikidata (P267, CC0)")
    at.add_argument("--download", action="store_true", help="fetch the Wikidata map (needs query.wikidata.org)")
    an = sub.add_parser("anatomy", help="what fills each drug's shortlist; coverage if only ever-labelled terms count")
    an.add_argument("--base", required=True, help="folder under data/processed with scored_candidates.parquet")
    an.add_argument("--k", type=int, default=20)
    an.add_argument("--score", default="eb05", help="ranking column, e.g. eb05, ic025, ror_lower, prr_rank")
    ke = sub.add_parser("known-effects", help="load SIDER 4.1 (2015) known side effects for the --known filter")
    ke.add_argument("--download", action="store_true", help="fetch the SIDER files into data/reference/sider")
    ke.add_argument("--aliases", default=None)
    pp = sub.add_parser("prac-parse", help="parse PRAC signal PDFs and cross-check them against the answer key")
    pp.add_argument("pdfs", nargs="+")
    pp.add_argument("--key", default=None)
    g = sub.add_parser("agent", help="run TRACE (and its no-data control) on the baseline shortlist")
    g.add_argument("--cutoff", default=None, help="EU test set: the baselines cutoff")
    g.add_argument("--base", default=None, help="or a folder under data/processed, e.g. postcutoff_2026-03-31_pi_update")
    g.add_argument("--horizon", type=float, default=2.0)
    g.add_argument("--level", default="pt", choices=events.LEVELS)
    g.add_argument("--backend", default="anthropic", choices=["anthropic", "ollama"],
                   help="anthropic (Claude API) or ollama (a local model on this machine, free, no key)")
    g.add_argument("--model", default=None, help="default claude-opus-5-5, or qwen3:4b with --backend ollama")
    g.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"],
                   help="Claude only")
    g.add_argument("--ollama-url", default="http://localhost:11434")
    g.add_argument("--num-ctx", type=int, default=32768,
                   help="local model context window in tokens; Ollama's own default (4096) is too small")
    g.add_argument("--think", action="store_true", help="local model: switch on its thinking mode (much slower)")
    g.add_argument("--max-rounds", type=int, default=0, help="tool-call rounds per drug (default 12 Claude, 60 local)")
    g.add_argument("--drugs", default=None, help="comma list of drug keys to review instead of the first --max-drugs")
    g.add_argument("--sample", type=int, default=0,
                   help="review a seeded random sample of this many drugs instead of the first --max-drugs")
    g.add_argument("--sample-positive", type=int, default=0,
                   help="of the sample, how many drugs whose shortlist holds a later-labelled harm")
    g.add_argument("--seed", type=int, default=7, help="seed for --sample")
    g.add_argument("--evidence", default=None, choices=["tools", "prompt"],
                   help="tools: the model fetches evidence with tool calls; prompt: the same evidence is handed over "
                        "up front and the model answers in one call (default tools for Claude, prompt for local)")
    g.add_argument("--batch-size", type=int, default=0,
                   help="evidence up front or no-data: review this many events per call (0 = all at once); "
                        "short calls are much faster for a local model on a laptop")
    g.add_argument("--num-gpu", type=int, default=None,
                   help="local model: layers on the graphics chip; 0 = processor only (can be faster on laptops)")
    g.add_argument("--mode", default="both", choices=["both", "full", "no_data"])
    g.add_argument("--per-drug", type=int, default=20, help="events per drug on the shortlist")
    g.add_argument("--shortlist-score", default="eb05",
                   help="column that picks each drug's shortlist: eb05, or learned for a learned_... folder")
    g.add_argument("--new-kind-lane", type=int, default=0,
                   help="keep this many of each drug's slots for the top EB05 events whose term was on no EU label yet")
    g.add_argument("--drop-non-reaction", action="store_true",
                   help="leave terms in data/reference/non_reaction_terms.csv (off label use, dose omission, ...) off the shortlist")
    g.add_argument("--drop-indication-terms", action="store_true",
                   help="leave events that name the drug's own reported indication off the shortlist (needs ingest --tables indi)")
    g.add_argument("--max-drugs", type=int, default=5, help="0 for all; start small, every drug costs money")
    g.add_argument("--literature", action="store_true", help="give the agent PubMed search capped at the cutoff")
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--max-tokens", type=int, default=0,
                   help="emergency stop: end the run before the next drug once this run has spent this many "
                        "input + output tokens (0 = no cap)")
    g.add_argument("--max-minutes", type=float, default=0,
                   help="emergency stop: end the run before the next drug after this many minutes (0 = no cap)")
    g.add_argument("--stop-file", default=None,
                   help="emergency stop: end the run before the next drug when this file exists "
                        "(default: a file named STOP in the run folder)")
    dm = sub.add_parser("demo", help="one-page HTML demo of an agent run (ranked harms, cited reports, abstentions)")
    dm.add_argument("--run", default=None,
                    help="agent run folder (path, or base/run under data/processed); default: the newest run")
    dm.add_argument("--level", default="pt", choices=events.LEVELS)
    dm.add_argument("--cutoff", default=None, help="only if the base folder has no audit.json")
    dm.add_argument("--no-cases", action="store_true", help="skip the source-report lookup (faster; citations unchecked)")
    dm.add_argument("--open", action="store_true", help="open the page in the default browser when done")
    args = p.parse_args(argv)
    paths = default_paths().ensure()
    {"download": cmd_download, "ingest": cmd_ingest, "reference": cmd_reference,
     "baselines": cmd_baselines, "rolling": cmd_rolling, "madrac": cmd_madrac, "postcutoff": cmd_postcutoff,
     "prac-parse": cmd_prac_parse, "known-effects": cmd_known_effects,
     "coverage": cmd_coverage, "anatomy": cmd_anatomy, "learned": cmd_learned, "atc": cmd_atc,
     "agent": cmd_agent, "demo": cmd_demo}[args.cmd](args, paths)


if __name__ == "__main__":
    main()
