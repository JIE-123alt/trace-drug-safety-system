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

## Sign-offs

- Override: Gate B - user approved training 2026-12-10 - reason: JMed chose "Yes, validation first" on the decision card (train the learned ranker, tune on the 2020 EU validation cutoff only, ask again before the test sets).
- Test sets: not yet signed off; ask JMed before any run on Test 1 or Test 2.
