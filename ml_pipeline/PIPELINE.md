# TRACE learned shortlist ranker: pipeline record

This file records the split discipline for the one learned component in TRACE
(trace_pv/learned.py) and JMed's sign-offs. The rest of TRACE (baselines,
counts, PRAC and MADRAC checks, the agent) is not a trained model.

## Prediction problem

- Unit: one (drug, MedDRA preferred term) pair with at least one AEMS report
  by the cutoff, on a drug with an EU label by the cutoff, not already on
  that drug's EU label.
- Outcome: the pair is added to the drug's EU label (UnionRegister SmPC
  dataset, post-approval) within the horizon after the cutoff (2 years).
- Use: rank each drug's events to pick the shortlist the agent reviews
  (top 20 per drug among pairs with 3+ reports).
- Features: only reports with an FDA date up to the cutoff and EU label
  entries dated up to the cutoff. Tests: tests/test_learned_features.py.

## Splits (time-based, no random split)

- Train: cutoff 2018-12-31, outcomes to 2020-12-30. Pairs labelled later
  stay in as negatives (nobody knew at the time).
- Validation: cutoff 2020-12-31, outcomes to 2022-12-31. All tuning and
  feature choices happen here only.
- Test 1 (EU): train at 2020-12-31, evaluate at 2022-12-31, outcomes to
  2024-12-31. Touched once.
- Test 2 (memory-proof, RQ3): EMA PRAC recommendations adopted after
  2026-03-31, model trained at 2023-12-31. Touched once.
- Limitation: reports start in 2018Q1, so the 2018 training cutoff sees only
  one year of reports.
- Shortlist choices made on validation (fixed before any test run): the
  new-kind lane size, the non-reaction term list
  (data/reference/non_reaction_terms.csv) and the indication check (events
  naming the drug's own reported indication). Their effect is reported on the
  test splits as found, without retuning.

Model rationale:
- traits: about 600k candidate pairs per cutoff, positive rate about 0.14%, strong time structure, features on very different scales, label history explains much of the ranking failure (figure 04).
- baseline: EB05 (MGPS) per-drug ranking, plus PRR, ROR and BCPNN IC025, already scored on every split.
- candidates: L2-penalised logistic regression on standardised features (interpretable coefficients, output is a probability that can be calibration-checked).
- ruled out: gradient boosting and neural nets for now (harder to explain in a dissertation, no new dependency wanted, and too few positives on the PRAC test set to justify the variance); a hard filter on never-labelled terms (drops genuinely new harm types such as zolbetuximab protein-losing gastroenteropathy).
- metric: shortlist coverage (positives in their drug's top 20, 50, 100), with average precision, recall at k and AUROC as secondary; calibration by ECE and Brier for the predicted probabilities.

## Figures

- Figure 04_term_type_shortlist.png: on the EU set at the 2020 cutoff, terms never on any EU label take 59% of top-20 slots but only 0.018% of them are later labelled, against 0.344% for terms already on some label. This is the motivation for the label-history features. (From the anatomy command, validation cutoff.)
- Figure 12_validation_shortlists.png: validation (train 2018-12-31, scored 2020-12-31): share of the 875 later-labelled harms, and of the 28 harms of a new kind, in their drug's top 20. EB05 baseline 6.3% / 21.4%; learned 24.7% / 7.1%; learned + 3-slot lane 23.0% / 14.3%; learned + 3-slot lane + non-reaction and indication filters 22.7% / 17.9% (the frozen setup).

## Frozen setup for the test splits (recorded before any test run)

- Primary shortlist: learned ranker (all 13 features, L2 = 1.0, standardised, NaN = training mean), top 20
  per drug among pairs with at least 3 reports; the last 3 slots are the new-kind lane (top EB05 events whose
  term was on no EU label by the cutoff); terms on the non-reaction list (31 patterns, commit 1797cb3) and
  terms naming the drug's own reported indication are removed first.
- Baseline compared on the same footing: EB05 top 20 (raw, and with the same two filters).
- Primary metric: shortlist coverage of all positives and of new-kind positives. Secondary: AUROC, AP,
  recall at k, calibration (ECE, Brier) of the learned probabilities. All two_lane_shortlists.csv rows and
  the ablations are reported too, but the primary row is the one named here.
- Test 1: learned --train-cutoff 2020-12-31 --cutoff 2022-12-31 --split test --ablations.
- Test 2: model trained at 2023-12-31 (outcomes to 2025-12-31), applied to the PRAC post-cutoff candidates
  at 2026-03-31; primary tier pi_update, secondary pi_update+assessment. Disclosure: EB05 baselines were
  already run on the PRAC set, and one design choice (rejecting a hard never-labelled filter) cited a PRAC
  pair, so Test 2 is untouched for the learned model but not fully for shortlist design.
- No retuning after a test result. If a test run is broken (code error), the fix and rerun are reported.

## Sign-offs

- Override: Gate B - user approved training 2026-12-10 - reason: JMed chose "Yes, validation first" on the decision card (train the learned ranker, tune on the 2020 EU validation cutoff only, ask again before the test sets).
- Gate C: approved 2026-12-10 - JMed chose "Yes, score both test sets" on the decision card (score the held-out test sets once, with the shortlist setup frozen as recorded above).

## Test results (each scored once, 2026-12-10, commit c5f7f0e; logs on JMed's laptop in data/processed/test_run_logs)

- Step 14 final test: reported below as found; nothing was retuned afterwards.
- Test 1 (EU, train 2020-12-31, scored 2022-12-31; 864 positives, 29 of a new kind):
  primary shortlist 173 / 864 (20.0%), new kind 4 / 29. EB05 top 20 with the same filters 64 (7.4%), new kind 5;
  raw EB05 57 (6.6%). Learned without lane 188 (21.8%), new kind 0. AUROC learned 0.901 vs EBGM 0.661 and
  best classical (BCPNN) 0.676; AP 0.0182 vs 0.0019. ECE 0.0002, Brier 0.0010. Overlap with EB05 top 20:
  30 both, 143 primary only, 27 EB05 only. Validation (199 / 875, 22.7%) held up out of sample.
- Test 2 (PRAC after 2026-03-31, model trained 2023-12-31): pi_update (19 positives with reports, 2 new
  kind): primary 2 / 19 vs EB05 top 20 5 / 19; new kind 0 vs 1. Learned AUROC 0.858 vs EBGM 0.795, but
  AP 0.0011 vs 0.0018. pi_update + assessment (58, 10 new kind): primary 4 / 58 vs EB05 10 / 58; new
  kind 0 vs 1. The learned ranker does NOT transfer to the PRAC key at the top-20 cut: PRAC signals here
  are often class-wide (Raynaud's with four CGRP drugs, fixed eruption with seven iodinated contrast
  agents, meningioma with progestogens) or on drugs outside the EU dataset (12 of 19), which label-history
  features do not favour.
- Ideas raised by these results (a union of learned and EB05 lists; class-level features) were chosen after
  seeing the test sets, so they can only be judged on new data, for example PRAC meetings published after
  2026-12-10.

## After the test runs: drug-class features (validation only)

- Motivation (from Test 2): PRAC's new signals were often class-wide. Added classes.class_features:
  for each pair, how many ATC level-4 siblings signal the same event (a >= 3, IC025 > 0, on a wider
  drug pool), the share of siblings, and how many siblings already carry it on their EU label, all
  at the same cutoff. Used as a learned_class variant and as a class lane in the shortlist.
- These choices are tuned on the 2020 validation cutoff only. Test 1 and the current PRAC set are
  spent; the class design is judged on PRAC meetings published after 2026-12-10, with its setup
  frozen here before that set is built.
- Validation result (2026-12-11, commit 70b07c2, EU dataset ATC codes over Wikidata): confirmed harms
  have two or more signalling siblings 2.5 times as often as other candidates (28.0% vs 11.2%).
  learned_class AUROC 0.903 vs 0.897, AP 0.0258 vs 0.0214; top 20 with new-kind lane 3 and both filters
  216 / 875 vs 199 for the frozen v1 setup, new kind 5 / 28 for both. A class lane lowers coverage
  (193 with v1), so it is not used.

## Frozen before the fresh PRAC set (recorded 2026-12-11, before any meeting after 26-29 Oct 2026 is entered)

- Fresh set: PRAC signal recommendations adopted after 2026-10-29, added to
  data/reference/prac_signals_2026.csv as EMA publishes them; built with
  `postcutoff --cutoff 2026-03-31 --from 2026-10-29` (pi_update primary, pi_update+assessment
  secondary). Pairs PRAC handled between April and October 2026 are dropped.
- Arms, each scored once with models trained at 2023-12-31
  (`learned --base <fresh folder> --split test --ablations --class-features`):
  1. EB05 top 20, non-reaction and indication terms removed;
  2. v1 = learned top 20 + new-kind lane 3 + both filters (the frozen setup above);
  3. v2 = learned_class top 20 + new-kind lane 3 + both filters.
- Expectation stated now: v2 at least matches v1; on Test 2, EB05 beat v1, so EB05 may win again.
- Disclosure: the class features were motivated by the Test 2 PRAC results.
- The fresh set is a new held-out set: ask JMed before scoring it.
