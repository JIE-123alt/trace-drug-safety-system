# TRACE: Traceable Ranking of Adverse Candidate Events

Final-year project prototype. TRACE proposes drug-harm pairs from FDA adverse-event reports (AEMS, formerly FAERS), gives each a calibrated confidence and the option to abstain, and cites the reports it used. It is scored against the dates regulators actually added each harm to EU product labels.

TRACE output is a ranked list of hypotheses for human review. It is not clinical advice and does not claim any pair is causal. Do not publish its unconfirmed pairs as findings.

## Final results

The frozen result files and headline tables are in [`results/final_2026-12-17/`](results/final_2026-12-17/README.md) (git tag `results-v1.0`). Quote dissertation numbers from there.

## What is built

| Part | File | Status |
|---|---|---|
| AEMS download, ingest, de-duplication (latest case version as of the cutoff, FDA-deleted cases removed) | `trace_pv/aems.py` | Tested on synthetic quarters |
| Drug-name normalisation (prefers the FDA's active-ingredient field, cleans strengths, forms and salts; unmatched names are counted, never guessed) | `trace_pv/drugnames.py` | Tested |
| Event coding at PT level, with an HLT/SOC fallback that needs no MedDRA licence | `trace_pv/events.py` | Tested |
| Report counts per drug-event pair at any cutoff, and the source case ids behind each pair | `trace_pv/counts.py` | Tested |
| Baselines: PRR, ROR, BCPNN (IC025), MGPS empirical Bayes (EBGM, EB05) | `trace_pv/disproportionality.py` | Tested against hand-computed values |
| Answer keys: EU time-indexed SmPC dataset | `trace_pv/reference.py` | Loaded on the real file |
| Malaysian answer keys: the 6 named MADRAC 2024 local signals, and 26 drug-event items from the 2024 MADRAC meetings with meeting dates | `data/reference/madrac_2024_*.csv` | Entered from the NPRA 2024 report; MedDRA terms provisional |
| RQ4 check: each MADRAC item scored on data from before it was endorsed | `trace_pv/madrac.py` | Tested on synthetic quarters |
| Post-cutoff answer key: EMA PRAC recommendations adopted June–October 2026, after the model's training cutoff (20 drug-harm pairs with a recommended label update, 52 pairs sent for further assessment) | `data/reference/prac_signals_2026.csv` | Entered from the published PDFs; Section 1 cross-checked with the parser on the real PDFs |
| RQ3 memory-proof test on that key, per-harm ranks, and a PDF parser to cross-check and extend it | `trace_pv/prac.py` | Tested on synthetic quarters and synthetic PDF text |
| Known-effects filter: clears side effects already on other labels by 2015 (SIDER 4.1) off the candidate list, and measures how many real harms reach each drug's top 20/50/100 | `trace_pv/known_effects.py` | Tested; loaded on the real SIDER files (140,677 pairs, 1,344 drugs) |
| Learned shortlist ranker (logistic regression on disproportionality and label history, time-split training, leakage checks) | `trace_pv/learned.py` | Tested on synthetic data; run on real data (validation, then each held-out set once; see `results/final_2026-12-17/`) |
| Shortlist anatomy: which terms take each drug's top 20, and coverage if only terms already on some EU label by the cutoff are eligible | `trace_pv/anatomy.py` | Tested |
| Rolling cutoffs: baselines at every quarter end, first-flag dates, lead time before the label date (RQ1) | `trace_pv/rolling.py` | Tested |
| PubMed literature tool for the agent, limited to articles indexed by the cutoff, cached on disk | `trace_pv/literature.py` | Tested with a fake PubMed |
| Time-split evaluation: recall and precision at matched workload, AUROC, calibration (ECE, Brier, reliability), risk-coverage, abstention effect, lead time | `trace_pv/evaluate.py` | Tested |
| One-page viva demo of an agent run: ranked harms, cited reports checked against the reports on file, abstentions, later outcome behind a switch | `trace_pv/demo.py` | Tested; built from the 30-drug local-model run |
| The agent and its no-data control | `trace_pv/agent.py` | Tested with a scripted fake model; not yet run against the Claude API (no credentials on the laptop), so all agent results so far are from the local model below |
| The same agent on a free local model through Ollama (`--backend ollama`) | `trace_pv/agent.py` | Tested with a scripted fake server and a real local HTTP server; run on real data (30-drug validation sample, qwen3:4b) |

Run `python -m pytest` to check everything (123 tests, no data, API key or local model needed).

## How the evaluation works

1. Pick a cutoff date T (for example 2020-12-31) and a horizon H (2 years).
2. Every method sees only reports received by T, each case in the version that existed at T.
3. Positives are pairs the EU added to a label as a post-approval discovery between T and T + H.
4. Pairs already on the label at T, pairs on the label at approval, and drugs first authorised after T are removed. Everything else with a report is "unconfirmed", not "false".
5. The agent re-ranks a shortlist per drug (top 20 by EB05). The fair comparison at matched workload is three arms: EB05 alone, the agent with no data (RQ3), the full agent.

### Guardrails

* **Input:** every tool reads only data up to the cutoff (PubMed dates are checked twice); tool inputs follow strict schemas; the drug is fixed by the code; non-reactions and indication terms can be filtered off the shortlist before the model sees it.
* **Output:** the answer format is enforced; every cited case id and PubMed id must have been returned by a tool in that run (`cited_ids_not_retrieved`); every statistic named in `statistics_used` must have been retrieved for that event, and any value quoted with it must match (`stats_not_retrieved`, `stats_value_mismatch`). These checks count; they never change an answer.
* **Corrective action:** unparseable or cut-off answers are re-asked (format enforced, missing events only); each repair is counted in `report.json`.
* **Human in the loop:** TRACE ranks hypotheses for a safety reviewer, abstains with a reason, never claims causality, and takes no action; the demo page shows each cited report checked against the files.
* **Emergency stop:** tool-round and reply-length caps per drug; `--max-tokens`, `--max-minutes` and a STOP file for the whole run (checked before each drug).

The statistics check and the run-level stop were added after the results were frozen (results-v1.0). They change no answer and no metric; older runs simply have no `stats_*` counts.

### The memory-proof test (RQ3)

Every EU label change is dated before the model's training cutoff (June 2026), so the model may simply remember it. The `postcutoff` command adds a second test set it cannot have read about: harms that EMA's safety committee (PRAC) recommended adding to product labels at meetings from June 2026 onward.

* Reports are cut at 31 March 2026 by default, before the first meeting in the key.
* Candidates are every reported event for the drugs PRAC discussed, minus events already on the EU label. A harm PRAC recommended is a positive. A signal PRAC sent for further assessment is left out, because it is neither confirmed nor rejected yet (pass `--tiers pi_update,assessment` to count those too, as a sensitivity analysis).
* With only tens of positives, report each harm's rank among its own drug's events (`target_ranks.csv`) rather than one headline rate.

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

# 4. Lead time across many cutoffs (RQ1); needs reports covering the whole span.
#    Counts for all cutoffs come from one pass over the reports; the EBGM prior is
#    refitted yearly on data up to that date only (mgps_priors.csv lists each fit).
#    With reports from 2018Q1, start late enough that each cutoff has some history.
python -m trace_pv.cli rolling --start 2019Q4 --end 2023Q4 --horizon 2
#    Add --from-saved to redo only the summary from an earlier run's first_flags.parquet.
#    The summary separates flags already present at the first cutoff (their lead is a
#    lower bound) and gives flags_per_early_catch, the review workload per early catch.

# 5. Malaysian signals (RQ4); needs reports up to 2024
python -m trace_pv.cli madrac --list both

# 6. Agent pilot: 5 drugs, both the no-data control and the full agent
ant auth login        # or set ANTHROPIC_API_KEY
python -m trace_pv.cli agent --cutoff 2020-12-31 --horizon 2 --max-drugs 5
#    add --literature to give it PubMed search (set NCBI_API_KEY for faster searches)

# 6b. The same pilot on a free local model (no key, no usage): install Ollama, then
ollama pull qwen3:4b
python -m trace_pv.cli agent --backend ollama --cutoff 2020-12-31 --horizon 2 --max-drugs 5
#    one drug first to time it: --mode full --drugs <drug key>
#    on a laptop, add --batch-size 5 --num-gpu 0 (short calls, processor only)
#    a fairer sample than the first drugs alphabetically: --sample 30 --sample-positive 20 --seed 7
#    (20 drugs whose shortlist holds a later-labelled harm, 10 without; sample.json records the strata)
#    emergency stop for any agent run: --max-tokens N and/or --max-minutes M end the run before
#    the next drug; so does creating a file named STOP in the run folder (or --stop-file PATH).
#    Finished drugs are kept, stops.jsonl records why, and rerunning the same command resumes.

# 7. Memory-proof test (RQ3); needs reports up to the newest published quarter before the cutoff
python -m trace_pv.cli download --start 2023Q1 --end 2026Q1
python -m trace_pv.cli ingest
python -m trace_pv.cli postcutoff --cutoff 2026-03-31
python -m trace_pv.cli agent --base postcutoff_2026-03-31_pi_update --max-drugs 5

# 7b. Known-effects filter: clear harms already on other labels (SIDER 4.1, frozen 2015) and compare
python -m trace_pv.cli known-effects --download
python -m trace_pv.cli coverage --base postcutoff_2026-03-31_pi_update            # without the filter
python -m trace_pv.cli postcutoff --cutoff 2026-03-31 --known sider               # with it
python -m trace_pv.cli madrac --list both --known sider

# 7c. What fills each drug's shortlist, and coverage if only terms already on some EU
#     label by the cutoff are eligible (uses label dates up to the cutoff only)
python -m trace_pv.cli anatomy --base baselines_2020-12-31_pt_h2

# 7d. Learned shortlist ranker: logistic regression on disproportionality plus label
#     history, trained at an earlier cutoff (outcomes must end by the scored cutoff).
#     Develop on the validation split only; the test splits are scored once, at the end,
#     after sign-off (ml_pipeline/PIPELINE.md records the splits and sign-offs).
python -m trace_pv.cli learned --train-cutoff 2018-12-31 --cutoff 2020-12-31 --ablations   # validation
#    --ablations adds a report-only model and a label-history-only model (no report counts at all,
#    the learned counterpart of the agent's no-data arm); coverage is also split by whether the
#    harm's term was already on some EU label ("new kind of term" harms are the real discoveries).
#    Then the agent can review the learned shortlist instead of the EB05 one:
#    python -m trace_pv.cli agent --base learned_validation_2018-12-31_2020-12-31_pt_h2 --shortlist-score learned --max-drugs 5
#    The learned ranker buries harms of a new kind (history cannot predict them), so
#    --new-kind-lane 5 keeps 5 of each drug's 20 slots for the top EB05 events whose term
#    was on no EU label yet; two_lane_shortlists.csv compares lane sizes 0, 3, 5 and 10.
#    --drop-non-reaction leaves off terms that describe use, errors, lack of effect, exposure,
#    outcome or disease course rather than a reaction (data/reference/non_reaction_terms.csv,
#    text patterns with a reason each, since MedDRA's own groupings need a licence).
#    --drop-indication-terms also leaves off events that name the drug's own reported
#    indication, or its course (relapse, refractory, progression): those patients were
#    treated because they had the disease. It needs the reports' INDI table, which the
#    first ingest skipped:  python -m trace_pv.cli ingest --tables indi
#    The learned run then adds "non-reaction + indication" rows to two_lane_shortlists.csv,
#    lists the positives the check would drop (audit.json), and saves drug_indications.csv.
#    Test splits, once each, with the setup frozen in ml_pipeline/PIPELINE.md (learned top 20,
#    3-slot new-kind lane, non-reaction and indication terms removed; the "primary" row of
#    two_lane_shortlists.csv, and positives.csv says which harms it holds):
# python -m trace_pv.cli learned --train-cutoff 2020-12-31 --cutoff 2022-12-31 --split test --ablations
# python -m trace_pv.cli learned --train-cutoff 2023-12-31 --base postcutoff_2026-03-31_pi_update --split test --ablations
#    (--base applies the EU-trained model to the PRAC post-cutoff candidates, RQ3)

# 7e. Drug classes (built after the test runs, so judged on validation and on PRAC meetings
#     published later): is the harm already a signal for the drug's ATC siblings?
python -m trace_pv.cli atc --download      # Wikidata ATC codes (P267, CC0); EU dataset codes are used too
python -m trace_pv.cli learned --train-cutoff 2018-12-31 --cutoff 2020-12-31 --ablations --class-features
#    adds a learned_class variant (plus sibling signal, sibling share, sibling labels) and
#    class-lane rows in two_lane_shortlists.csv (--class-min siblings must signal, default 2);
#    audit.json "class" gives how much more often confirmed harms have signalling siblings.

# 8. Add a newer PRAC meeting: download its "PRAC recommendations on signals" PDF from
#    https://www.ema.europa.eu/en/human-regulatory-overview/post-authorisation/pharmacovigilance-post-authorisation/signal-management/prac-recommendations-safety-signals
#    then compare it with the CSV and add any "parsed only" rows by hand
pip install -e ".[pdf]"
python -m trace_pv.cli prac-parse path/to/prac-recommendations.pdf
```

Each run writes `metrics.csv`, `audit.json` (what was dropped and why) and, for the agent, `report.json` (tokens, refusals, invented citations), reliability tables and full transcripts, under `data/processed/`.

## Viva demo

`demo` turns a finished agent run into one HTML page (`demo.html`, saved in the run folder) that opens in any browser, offline, with nothing extra to install:

```shell
python -m trace_pv.cli demo --open                       # the newest agent run
python -m trace_pv.cli demo --run learned_validation_2018-12-31_2020-12-31_pt_h2/agent_..._sample30-20pos-seed7 --open
```

Pick a drug to see TRACE's candidate harms ranked by its confidence, the harms it abstained on (with its reason), and, per harm, the statistics it was shown, its rationale and the source reports it cited. Each cited case id is checked against the reports on file (the drug and the event on the report, received by the cutoff), so an invented citation shows as "not found". Switch to the no-data control to show what the model says from memory alone. "Show what happened next" reveals which harms the EU later added to the label, so the list can first be read as a reviewer saw it on the cutoff date. The side panel repeats the run's own numbers, including the weak ones. Add `#drug=CEMIPLIMAB` to the page address to open on one drug.

The page is built only from files the run already wrote; nothing is re-scored and no model is called. Looking up the cited reports takes one pass over the report tables (a few minutes); `--no-cases` skips it and lists the citations unchecked.

## Cost control

The agent defaults to `claude-opus-5-5` at medium effort. Every drug is several API calls, so always pilot with `--max-drugs 5`, read the token totals in `report.json`, and multiply before a full run. Pass `--model` to try a cheaper model for bulk runs; if you do, run the same pilot on both and report the difference rather than assuming it.

## Local model (Ollama)

`--backend ollama` runs the same agent on a model on your own computer: same prompts, same tools, same output fields, same scoring. Only the model changes, so it works as a free comparison arm. It defaults to `qwen3:4b`; pass `--model` for another model you have pulled.

What differs, and why:

* Temperature 0 and a fixed seed, so a rerun gives the same answers.
* The context window is set to 32,768 tokens (`--num-ctx`). Ollama's own default is 4,096, and when a conversation outgrows the window Ollama drops the oldest messages without saying so. Runs that reach the limit are marked as errors.
* Thinking mode is off unless you pass `--think`; on a laptop processor it multiplies the time per drug.
* By default a local model gets the evidence up front (`--evidence prompt`). The code gathers everything the tools would return (the label at the cutoff, then for each event the report counts, the disproportionality scores, who reported it, when, from where, a few case ids, and PubMed hits with `--literature`) and hands it over in the first message. The model then answers in one call, with the format enforced (Ollama's `format`, the event names fixed to the drug's shortlist). The reason: in the first laptop test (tisagenlecleucel, 20 events, qwen3:4b on the processor), the tool-calling version took 70 minutes. The model wrote 5,471 tokens of free-text reasoning at about 2 tokens a second, made no tool calls at all, and cited 9 PubMed ids it had never been given. Report this as a finding: a small local model did not use the tools it was offered.
* `--batch-size 5` splits a drug's shortlist into calls of 5 events. Every call starts with the same instructions and label list, so Ollama reuses that part, and each answer is written against a short input. On the laptop, generation fell from about 9 tokens a second on a short input to under 2 with one drug's full evidence (about 5,000 tokens in, 4,000 out), so one 20-event call took over an hour. Batches change the protocol slightly: events are judged 5 at a time rather than all together. Claude accepts `--batch-size` too, for a like-for-like comparison.
* Answers are kept short: at most 3 case ids per event (the evidence lists 3), abstain_reason only when abstaining, rationales under 40 words. If an answer is still cut off at the reply cap, the events it lost are asked again (in halves if nothing came back), at most twice deep; `recovered_events` and `recovery_calls` count this. In the first batched test one cut-off answer had lost 4 of 20 events, 2 of them true harms.
* On a laptop processor, Ollama's flash attention with an 8-bit memory cache made writing about 35% faster but reading the prompt about half as fast; answers are mostly writing, so it is worth it. These are server settings, not request options: start the server with `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0` set (on Windows, quit the Ollama tray app and run `ollama serve` in a window where both are set).
* Result, 2020 validation split (16-17 Dec 2026, laptop, qwen3:4b Q4_K_M, evidence up front, batches of 5, flash attention): 30 drugs sampled with seed 7 (20 of the 98 drugs whose shortlist holds a later-labelled harm, 10 of the 482 without), 591 pairs, 30 harms. 0 errors, 0 cut-off answers, 2 invented case ids out of 1,584 cited. About 16 minutes per drug with evidence and 4 without; about 10 hours in all. AUROC on the same shortlists: agent with evidence 0.51 (chance), agent without evidence 0.62, learned ranker 0.73, EB05 0.41. AP: 0.053, 0.082, 0.110, 0.041 (base rate 0.051). Calibration with evidence: ECE 0.33, Brier 0.24; it abstained on 20% of harms and 21% of non-harms, so abstaining carried no information. The no-evidence arm doing better points to memory: qwen3 (2025) is newer than these 2021-22 label changes, and with no data it put several later-labelled harms first (remdesivir and ocrelizumab anaphylaxis). Read: a small local model does not beat the learned ranker; report it as a free baseline, not as the agent.
* `--evidence tools` keeps the tool-calling loop. Each reply while it calls tools is capped at 1,024 tokens. If the final reply does not parse, the model is asked once more with the format enforced and tools switched off. A run that hits `--max-rounds` (60 by default) ends the same way instead of failing. Claude accepts `--evidence prompt` too, so the two models can be compared on identical input.
* Every repair is counted in `report.json` under `local_model`: format retries, replies cut at the cap, items dropped or off the shortlist, tool errors, the largest context used and minutes per drug. Citations are not restricted to the listed ids, so invented ones are still counted.

Expect weaker judgement than Claude: a 4-billion-parameter model knows much less pharmacology. The qwen3 models date from 2025, so on the PRAC set (June 2026 onward) they cannot have seen the answers. Record the exact model version (`ollama show qwen3:4b`) and its training cutoff when you report it.

## Known limits (put these in the dissertation)

* The EU dataset covers centrally authorised products only. Older generics such as atorvastatin, amlodipine and paracetamol are mostly absent, so several MADRAC signals cannot be scored against it.
* The EU "Date Added" is the procedure closing date, usually months after a signal was first detected, so lead times look better than they are for every method equally.
* The EU dataset's data lock is 15 December 2025 and its latest label date is 5 December 2025. No positive is dated after the model's training cutoff, so on that set the no-data control is the only memorisation check. The PRAC set below is the post-cutoff check.
* PRAC set: small (20 confirmed pairs across 5 meetings, June–October 2026), and limited to drugs PRAC chose to discuss, so its rates are not comparable with the EU set. PRAC publishes its meeting agendas a few weeks before each recommendation, and some signals start from published case reports, so the model may have seen the question even if not the answer; June 2026 sits on the model's cutoff and the July meeting onward is cleanest. Several PRAC drugs are nationally authorised (for example desogestrel) and absent from the EU dataset, so their already-known harms cannot be removed; results are split by `on_eu_dataset` for that reason. Rows were entered from reading the PDFs; `checked=parsed` marks Section 1 rows whose EPITT number, substance and date match the parser. Sections 2 and 3 are checked by reading only.
* 4,132 of 110,823 EU rows have no MedDRA term and 30 have an unreadable date; they are dropped and counted in `eu_audit.json`.
* MedDRA: AEMS and the EU dataset both carry preferred-term text, so PT-level matching needs no licence. HLT/SOC grouping uses the hierarchy recorded in the EU dataset, which keeps one SOC per PT.
* MADRAC: the NPRA 2024 report says 12 local signals were endorsed but names six, with no meeting date for each. They are scored at a conservative cutoff of 31 December 2023. The 26 meeting items have dates but mostly came from other regulators, so they test whether TRACE flags a harm before Malaysia acted, not before anyone knew.
* Known-effects filter: SIDER 4.1 was frozen on 21 October 2015, so it cannot leak later knowledge, but it misses drugs approved after 2015, merges stereoisomers, shortens some names to their first word and uses US names (acetaminophen); add an alias file for those. A "confirmed" harm that SIDER already had is removed from the positives and listed in `audit.json` as known elsewhere, because it was not new. On real data the filter changed little (EBGM top-20 coverage 6.3% to 6.7% on the EU set; the PRAC shortlist set was unchanged), because SIDER covers only 17 of the 72 drugs in the post-cutoff set.
* EBGM prior: only pairs with at least one report are in the table, so the prior is fitted to zero-truncated counts (DuMouchel 1999). On real AEMS data that likelihood can peak on a boundary, where one gamma component collapses into a log-series shape that soaks up the excess of single-report pairs. The fit is run from three starts (one near that boundary) on squashed data (DuMouchel et al. 2001), then the best two are polished on a finer squash, because coarse squashing alone picked the wrong optimum in testing. When the result is on the boundary, `audit.json` records it, a second fit kept away from the boundary, and the Spearman correlation of the two EB05 rankings, so you can show whether the choice matters.
* Rolling runs before 2018Q1 have no reports in this setup, so early cutoffs see less history than a real reviewer would have had. This affects every method equally; download earlier quarters to reduce it.
* Non-reaction terms: the list in `data/reference/non_reaction_terms.csv` approximates MedDRA's product-issue, medication-error and lack-of-effect concepts with text patterns. It was written after seeing which terms crowd the validation shortlists, so judge its effect on the test splits, not on validation. Overdoses are deliberately kept.
* Indication check: indications come from the reports themselves (INDI, suspect drugs only, at least 3 cases and 1% of the drug's cases with a stated indication, up to the cutoff). A match is the same term once disease-course words are set aside, so a real harm that shares its name with an indication (for example psoriasis with a TNF inhibitor licensed for psoriasis) is dropped too; audit.json lists every positive the check removes. Like the non-reaction list it was designed on validation, so judge it on the test splits.
* Literature search uses the date PubMed indexed each article. A paper indexed before the cutoff can still have been revised later; PubMed keeps no history of abstract changes.
