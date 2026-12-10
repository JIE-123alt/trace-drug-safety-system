# TRACE: Traceable Ranking of Adverse Candidate Events

Final-year project prototype. TRACE proposes drug-harm pairs from FDA adverse-event reports (AEMS, formerly FAERS), gives each a calibrated confidence and the option to abstain, and cites the reports it used. It is scored against the dates regulators actually added each harm to EU product labels.

TRACE output is a ranked list of hypotheses for human review. It is not clinical advice and does not claim any pair is causal. Do not publish its unconfirmed pairs as findings.

## What is built

| Part | File | Status |
|---|---|---|
| AEMS download, ingest, de-duplication (latest case version as of the cutoff, FDA-deleted cases removed) | `trace_pv/aems.py` | Tested on synthetic quarters |
| Drug-name normalisation (prefers the FDA's active-ingredient field, cleans strengths, forms and salts; unmatched names are counted, never guessed) | `trace_pv/drugnames.py` | Tested |
| Event coding at PT level, with an HLT/SOC fallback that needs no MedDRA licence | `trace_pv/events.py` | Tested |
| Report counts per drug-event pair at any cutoff, and the source case ids behind each pair | `trace_pv/counts.py` | Tested |
| Baselines: PRR, ROR, BCPNN (IC025), MGPS empirical Bayes (EBGM, EB05) | `trace_pv/disproportionality.py` | Tested against hand-computed values |
| Answer keys: EU time-indexed SmPC dataset; MADRAC 2024 list (partly filled) | `trace_pv/reference.py`, `data/reference/madrac_2024_signals.csv` | EU set loaded on the real file |
| Time-split evaluation: recall and precision at matched workload, AUROC, calibration (ECE, Brier, reliability), risk-coverage, abstention effect, lead time | `trace_pv/evaluate.py` | Tested |
| The agent and its no-data control | `trace_pv/agent.py` | Tested with a scripted fake model; not yet run against the real API |

Run `python -m pytest` to check everything (27 tests, no data or API key needed).

## How the evaluation works

1. Pick a cutoff date T (for example 2020-12-31) and a horizon H (2 years).
2. Every method sees only reports received by T, each case in the version that existed at T.
3. Positives are pairs the EU added to a label as a post-approval discovery between T and T + H.
4. Pairs already on the label at T, pairs on the label at approval, and drugs first authorised after T are removed. Everything else with a report is "unconfirmed", not "false".
5. The agent re-ranks a shortlist per drug (top 20 by EB05). The fair comparison at matched workload is three arms: EB05 alone, the agent with no data (RQ3), the full agent.

## Run it on real data

Needs Python 3.11 or later and about 2 GB of disk per year of AEMS quarters.

```shell
python -m venv .venv
.venv/bin/pip install -e ".[dev]" anthropic      # Windows: .venv\Scripts\pip
python -m pytest

# 1. Answer key: Processed_database.xlsx from
#    https://github.com/mauriziosessaku/UnionRegister_SmPCs_Database (underscores, not hyphens)
python -m trace_pv.cli reference --eu path/to/Processed_database.xlsx

# 2. Reports: start with three years, then extend
python -m trace_pv.cli download --start 2018Q1 --end 2020Q4
python -m trace_pv.cli ingest

# 3. Baselines at a cutoff, evaluated against labels added in the next 2 years
python -m trace_pv.cli baselines --cutoff 2020-12-31 --horizon 2

# 4. Agent pilot: 5 drugs, both the no-data control and the full agent
ant auth login        # or set ANTHROPIC_API_KEY
python -m trace_pv.cli agent --cutoff 2020-12-31 --horizon 2 --max-drugs 5
```

Each run writes `metrics.csv`, `audit.json` (what was dropped and why) and, for the agent, `report.json` (tokens, refusals, invented citations), reliability tables and full transcripts, under `data/processed/`.

## Cost control

The agent defaults to `claude-opus-5-5` at medium effort. Every drug is several API calls, so always pilot with `--max-drugs 5`, read the token totals in `report.json`, and multiply before a full run. Pass `--model` to try a cheaper model for bulk runs; if you do, run the same pilot on both and report the difference rather than assuming it.

## Known limits (put these in the dissertation)

* The EU dataset covers centrally authorised products only. Older generics such as atorvastatin, amlodipine and paracetamol are mostly absent, so several MADRAC signals cannot be scored against it.
* The EU "Date Added" is the procedure closing date, usually months after a signal was first detected, so lead times look better than they are for every method equally.
* The EU dataset's data lock is 15 December 2025 and its latest label date is 5 December 2025. No positive is dated after the model's training cutoff, so the no-data control (RQ3) is the only memorisation check available from this source. A post-cutoff subset needs another source.
* 4,132 of 110,823 EU rows have no MedDRA term and 30 have an unreadable date; they are dropped and counted in `eu_audit.json`.
* MedDRA: AEMS and the EU dataset both carry preferred-term text, so PT-level matching needs no licence. HLT/SOC grouping uses the hierarchy recorded in the EU dataset, which keeps one SOC per PT.
* Literature retrieval is not built yet. The agent sees statistics, case records and the label as of the cutoff.
