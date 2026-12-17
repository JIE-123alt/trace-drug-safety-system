# TRACE final results (frozen 17 December 2026)

These are the result files behind every number in the dissertation's Results chapter, copied unchanged
from `data/processed/` on the laptop where the runs were made (git tag `results-v1.0`). Quote numbers from
here, not from memory or older notes. Large files (`scored_candidates.parquet`, `drug_keys.parquet`,
agent `transcripts.jsonl`) stay on the laptop; `MANIFEST.sha256` lists the files kept here.

Two changes from the laptop copies, both recorded:

1. The three agent run folders are renamed to short names (the originals pass Windows' 260-character path
   limit inside the repo):
   * `agent_qwen3_sample30` = `agent_ollama-qwen3-4b_nothink_ctx32768_evidence-up-front_gpu0_batch5_sl-learned_lane3_reactions-only_no-indication_sample30-20pos-seed7` (the 30-drug run, the one to report)
   * `agent_qwen3_pilot6` = `..._evidence-up-front_gpu0_batch5_sl-learned_lane3_reactions-only_no-indication` (first 6 drugs: 5 abacavir/abatacept products and tisagenlecleucel; pilot only)
   * `agent_qwen3_tools_1drug` = `agent_ollama-qwen3-4b_nothink_ctx32768_sl-learned_lane3_reactions-only_no-indication` (tool-calling mode, tisagenlecleucel only; the 70-minute timing test)
2. `learned_validation_2018-12-31_2020-12-31_pt_h2/positives.csv`: the `on_primary_shortlist` column was
   all False on the laptop because of a bug added with the class features (the primary-list lookup read
   the class-lane slot instead of the filter setting; fixed in `trace_pv/cli.py`, `primary_picks`, with a
   regression test). The column here is recomputed from the laptop's `scored_candidates.parquet` with the
   fixed code: 199 of 875 positives, 5 of 28 new-kind, matching `two_lane_shortlists.csv`. No headline
   number used that column, and the test-split folders were written before the bug and are unaffected.

Added here (derived, not on the laptop): `agent_qwen3_sample30/pairs_with_scores.csv` (the 591 reviewed
pairs with label and all four scores), `agent_qwen3_sample30/uncertainty.json` (drug-cluster bootstrap,
4,000 draws, seed 7; `scripts/agent_uncertainty.py`) and `figures/` (`scripts/final_figures.py`).

## Headline tables

### Data (ingest_log.csv)
AEMS (FAERS) 2018Q1-2026Q1, 33 quarters, 47.3 million reaction rows, 0 skipped lines.

### Classical baselines, EU set, cutoff 2020-12-31, 2-year horizon (baselines_2020-12-31_pt_h2/metrics.csv)
631,587 candidate pairs, 875 positives (base rate 0.14%).

| Method | AUROC | AP | Recall@1000 |
|---|---|---|---|
| PRR | 0.658 | 0.0021 | 0.2% |
| ROR | 0.560 | 0.0016 | 0.5% |
| BCPNN IC025 | 0.643 | 0.0026 | 0.6% |
| EBGM | 0.628 | 0.0022 | 0.6% |

### Learned shortlist ranker (logistic regression; splits in ml_pipeline/PIPELINE.md)

| Split | Positives (new kind) | AUROC learned / EBGM | AP learned / EBGM | Primary top-20 coverage | EB05 top-20 coverage (same filters) | New-kind: primary / EB05 |
|---|---|---|---|---|---|---|
| Validation EU 2020 (train 2018) | 875 (28) | 0.897 / 0.628 | 0.0214 / 0.0022 | 199 (22.7%) | 62 (7.1%) | 5 / 6 |
| Test 1 EU 2022 (train 2020) | 864 (29) | 0.901 / 0.661 | 0.0182 / 0.0019 | 173 (20.0%) | 64 (7.4%) | 4 / 5 |
| Test 2 PRAC pi_update (train 2023) | 19 (2) | 0.858 / 0.795 | 0.0011 / 0.0018 | 2 (10.5%) | 5 (26.3%) | 0 / 1 |
| Test 2 PRAC + assessment | 58 (10) | 0.791 / 0.741 | see metrics.csv | 4 (6.9%) | 10 (17.2%) | 0 / 1 |

Paired comparison against raw EB05 top 20 (exact McNemar on discordant harms, from positives.csv):
Test 1: 143 primary-only vs 27 EB05-only, p < 1e-19. Test 2 pi_update: 0 vs 3, p = 0.25.
Test 2 with assessment: 1 vs 7, p = 0.07.

Ablations (validation; test 1): history-only AUROC 0.883; 0.879. Reports-only 0.792; 0.822.
Calibration of learned probabilities (validation): ECE 0.0005, Brier 0.00137.

### Lead time, rolling cutoffs 2019Q4-2023Q4 (rolling_2019Q4_2023Q4_pt_h2/lead_time_summary.csv)
4,873 EU positives. Flagged before the label: PRR 24%, ROR 28%, BCPNN 25%, EBGM 18%; median lead 25-26
months (22-23 months excluding flags already present at the first cutoff); about 190-210 flags per early
catch for every method.

### MADRAC 2024 (madrac_both.csv)
32 items, 30 scorable; 20 signal on at least one classical method before endorsement; 3 in the drug's
EB05 top 20.

### Local-model agent, qwen3:4b, 30-drug stratified sample of the validation split (agent_qwen3_sample30)
591 pairs, 30 later-labelled harms, base rate 5.1%. 60 runs, 0 errors, 2 of 1,584 cited case ids not in
the evidence given.

| Arm (same 591 pairs) | AUROC (95% drug-cluster bootstrap) | AP |
|---|---|---|
| Learned ranker | 0.730 (0.655-0.808) | 0.110 |
| qwen3:4b, no evidence | 0.617 (0.512-0.716) | 0.082 |
| qwen3:4b, with evidence | 0.508 (0.380-0.641) | 0.053 |
| EB05 | 0.413 (0.334-0.495) | 0.041 |

Sensitivity (same pairs file): excluding the 81 new-kind lane events (none labelled), AUROC learned 0.684,
no evidence 0.578, with evidence 0.492, EB05 0.481. Reweighted to the whole split by sampling stratum (98/20 and
482/10 per drug; base rate 1.3%): learned 0.800, no evidence 0.635, with evidence 0.496, EB05 0.440.

Learned minus agent with evidence: +0.22 (0.07 to 0.38). Learned minus agent with no evidence: +0.11
(-0.02 to 0.26). No-evidence minus with-evidence: +0.11 (-0.04 to 0.27).
Agent with evidence: ECE 0.33, Brier 0.24 (466 answered pairs); abstained on 20% of harms and 21% of
other pairs (125 abstentions). No evidence: ECE 0.43, Brier 0.30. About 16 minutes per drug with
evidence, 4 without, on a laptop CPU.
