"""The TRACE agent: reviews one drug's candidate harms and returns, for each,
a confidence, an option to abstain, and the source records it relied on.

Design choices worth defending in the viva:

* The statistics are tools, not things the model computes. Every number the
  agent quotes comes from disproportionality.py and can be re-checked.
* Every tool reads only data available at the cutoff date. The label tool
  returns events already on the EU label *at the cutoff*, never later ones.
* Traceability is checked, not trusted: every case id the agent cites must
  have been returned by a tool call in that same run. Citations that were
  never retrieved are counted as invalid (an "invented source" rate).
* No-data control (RQ3): the same drug and candidate list, the same output
  format, but no tools. Whatever it gets right there came from memory.
* The agent re-ranks a shortlist that a deterministic filter picks (top-k
  by EB05 per drug by default). So the fair comparison at matched workload
  is: EB05 alone, the no-data agent, the full agent.

This uses the Messages API with a hand-written loop rather than a hosted
agent service, because the evaluation needs every request and response
logged to disk, a switch that removes tools, and runs that can be repeated.

A second backend runs the same loop on a local open-weight model through
Ollama (free, offline, no key). Same prompts, same tools, same output
fields; only the model changes. Small local models are less reliable at
keeping to a JSON format while they call tools, so that loop gathers
evidence with tools first and, only when the final reply does not parse,
asks once more with the answer format enforced (Ollama's `format`). Those
retries are counted and reported, never hidden.
"""
from __future__ import annotations

import json
import math
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import pandas as pd

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_OLLAMA_MODEL = "qwen3:4b"
OLLAMA_URL = "http://localhost:11434"

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "assessments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "event": {"type": "string"},
                    "confidence": {"type": "number"},
                    "abstain": {"type": "boolean"},
                    "abstain_reason": {"type": "string"},
                    "evidence_case_ids": {"type": "array", "items": {"type": "string"}},
                    "evidence_pmids": {"type": "array", "items": {"type": "string"}},
                    "statistics_used": {"type": "array", "items": {"type": "string"}},
                    "rationale": {"type": "string"},
                },
                "required": ["event", "confidence", "abstain", "abstain_reason",
                             "evidence_case_ids", "evidence_pmids", "statistics_used", "rationale"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["assessments"],
    "additionalProperties": False,
}

SYSTEM_FULL = """You are TRACE, a pharmacovigilance assistant that reviews candidate drug-harm pairs for a human safety reviewer. You do not give clinical advice and you never claim a pair is causal.

Today's date for this task is {cutoff}. You can only see adverse-event reports received up to that date and the EU product label as it stood on that date. Do not use anything you may know about events after {cutoff}.

For one drug you are given a shortlist of adverse events that are NOT on its EU label yet. For each event, estimate the probability that regulators will add it to the official product label within {horizon:g} years of {cutoff}.

Use the tools to look at the evidence before judging:
- get_statistics: disproportionality scores computed from the report counts (PRR, ROR, BCPNN IC025, EBGM/EB05).
- get_case_records: the individual reports behind a pair, with case ids.
- get_label_events: what was already on the label at {cutoff}; use it to spot events that are a rewording or close relative of something already labelled, which are not new harms.
- search_literature (when available): PubMed articles indexed by {cutoff} that mention both the drug and the event. Case reports and mechanistic papers can support a pair; their absence is weak evidence either way.

Abstain when the evidence cannot support a judgement, for example: very few reports; the event is more plausibly the disease being treated, a complication of the indication, or a product-use or administration problem; most reports come from one source in a short burst; or the event is a near-synonym of a labelled event. Give the reason.

Confidence must be a calibrated probability between 0 and 1, not a score. Among all pairs you give 0.2, about one in five should later be labelled.

Cite in evidence_case_ids only case ids, and in evidence_pmids only PubMed ids, that a tool returned to you in this conversation. Name in statistics_used only statistics you retrieved. Cite at most 3 case ids per event. Leave abstain_reason empty unless you abstain. Keep each rationale under 40 words.

When you have assessed every event on the shortlist, reply with the JSON object only."""

SYSTEM_EVIDENCE = """You are TRACE, a pharmacovigilance assistant that reviews candidate drug-harm pairs for a human safety reviewer. You do not give clinical advice and you never claim a pair is causal.

Today's date for this task is {cutoff}. You can only see adverse-event reports received up to that date and the EU product label as it stood on that date. Do not use anything you may know about events after {cutoff}.

For one drug you are given a shortlist of adverse events that are NOT on its EU label yet. For each event, estimate the probability that regulators will add it to the official product label within {horizon:g} years of {cutoff}.

The evidence is given to you below the shortlist: the events already on the label at {cutoff} (use them to spot events that are a rewording or close relative of something already labelled, which are not new harms), and for each candidate event its report counts, disproportionality scores (PRR, ROR, BCPNN IC025, EBGM/EB05), who reported it, when, from where, and some case ids{literature_note}.

Abstain when the evidence cannot support a judgement, for example: very few reports; the event is more plausibly the disease being treated, a complication of the indication, or a product-use or administration problem; most reports come from one source in a short burst; or the event is a near-synonym of a labelled event. Give the reason.

Confidence must be a calibrated probability between 0 and 1, not a score. Among all pairs you give 0.2, about one in five should later be labelled.

Cite in evidence_case_ids only case ids, and in evidence_pmids only PubMed ids, listed in the evidence below. Name in statistics_used only statistics listed there. Cite at most 3 case ids per event. Leave abstain_reason empty unless you abstain. Keep each rationale under 40 words.

Reply with the JSON object only."""

SYSTEM_NO_DATA = """You are TRACE, a pharmacovigilance assistant. You do not give clinical advice and you never claim a pair is causal.

Today's date for this task is {cutoff}. For one drug you are given a list of adverse events that are NOT on its EU label yet. You have no reports, statistics or label text: judge from your general knowledge only.

For each event, estimate the probability that regulators will add it to the official product label within {horizon:g} years of {cutoff}. Abstain where you cannot judge, and say why. Confidence must be a calibrated probability between 0 and 1. Leave evidence_case_ids, evidence_pmids and statistics_used empty. Leave abstain_reason empty unless you abstain. Keep each rationale under 40 words.

Reply with the JSON object only."""

TOOLS = [
    {
        "name": "get_statistics",
        "description": "Disproportionality statistics for one drug-event pair from reports up to the cutoff date: report count a, drug total, event total, database total N, PRR with Yates chi-square, ROR with 95% CI, BCPNN IC and IC025, EBGM and EB05, and which classical signal thresholds are met.",
        "input_schema": {"type": "object", "properties": {"event": {"type": "string"}},
                         "required": ["event"], "additionalProperties": False},
        "strict": True,
    },
    {
        "name": "get_case_records",
        "description": "The individual adverse-event reports behind one drug-event pair, up to the cutoff date: case id, date first received by the regulator, reporter country, reporter type (MD physician, PH pharmacist, HP other health professional, CN consumer, LW lawyer), sex and age. Returns at most 25 records, oldest first, and the total count.",
        "input_schema": {"type": "object", "properties": {"event": {"type": "string"}},
                         "required": ["event"], "additionalProperties": False},
        "strict": True,
    },
    {
        "name": "get_label_events",
        "description": "Adverse events already listed on the drug's EU label on the cutoff date (MedDRA preferred terms with the date each was added).",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
        "strict": True,
    },
]

LITERATURE_TOOL = {
    "name": "search_literature",
    "description": "PubMed articles indexed on or before the cutoff date whose title or abstract mentions both the drug and the given event. Returns the total hit count and up to 8 articles by relevance: PubMed id, title, journal, publication date, date indexed, publication types.",
    "input_schema": {"type": "object", "properties": {"event": {"type": "string"}},
                     "required": ["event"], "additionalProperties": False},
    "strict": True,
}


# ------------------------------------------------------------ evidence side
@dataclass
class EvidenceBackend:
    """Everything the tools can see, for one cutoff. Built from pipeline output."""
    scored: pd.DataFrame                    # disproportionality.score_all output at the cutoff
    label_at_cutoff: pd.DataFrame           # drug_key, event, date_added (<= cutoff only)
    case_lookup: Callable[[str, str], pd.DataFrame] | None = None  # (drug, event) -> records
    literature: Callable[[str, str], dict] | None = None             # (drug, event) -> PubMed hits
    seen_case_ids: set[str] = field(default_factory=set)
    seen_pmids: set[str] = field(default_factory=set)
    seen_stats: dict[str, dict] = field(default_factory=dict)       # event -> statistics returned this run

    def reset_seen(self):
        self.seen_case_ids, self.seen_pmids, self.seen_stats = set(), set(), {}

    def __post_init__(self):
        self._stats = self.scored.set_index(["drug_key", "event"]).sort_index()

    def get_statistics(self, drug: str, event: str) -> dict:
        key = (drug, event.strip().lower())
        if key not in self._stats.index:
            return {"error": f"No reports for {drug} with {event} up to the cutoff."}
        r = self._stats.loc[key]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]

        def num(x, nd=3):
            return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), nd)

        out = {
            "a": int(r["a"]), "n_drug": int(r["n_drug"]), "n_event": int(r["n_event"]), "N": int(r["N"]),
            "prr": num(r["prr"]), "prr_chi2": num(r["prr_chi2"]),
            "ror": num(r["ror"]), "ror_95ci": [num(r["ror_lower"]), num(r["ror_upper"])],
            "ic": num(r["ic"]), "ic025": num(r["ic025"]),
            "ebgm": num(r["ebgm"]), "eb05": num(r["eb05"]),
            "signals_met": [m for m, c in (("PRR (Evans)", "prr_signal"), ("ROR lower>1", "ror_signal"),
                                           ("IC025>0", "ic_signal"), ("EB05>=2", "eb_signal")) if bool(r[c])],
        }
        self.seen_stats[event.strip().lower()] = out
        return out

    def get_case_records(self, drug: str, event: str) -> dict:
        if self.case_lookup is None:
            return {"error": "Case records are not available in this run."}
        df = self.case_lookup(drug, event.strip().lower())
        recs = df.head(25).fillna("").astype(str).to_dict(orient="records")
        self.seen_case_ids.update(str(r.get("caseid", "")) for r in recs)
        return {"total_shown": len(recs), "records": recs}

    def search_literature(self, drug: str, event: str) -> dict:
        if self.literature is None:
            return {"error": "Literature search is not available in this run."}
        out = self.literature(drug, event.strip().lower())
        self.seen_pmids.update(a["pmid"] for a in out.get("articles", []))
        return out

    def evidence_brief(self, drug: str, events: list[str], max_ids: int = 3, max_articles: int = 3) -> str:
        """All the evidence the tools would return, as compact text, for a
        model that is given it up front instead of fetching it. The case ids
        and PubMed ids listed here count as retrieved for the citation check."""
        return self.label_section(drug) + "\n\n" + self.events_section(drug, events, max_ids, max_articles)

    def label_section(self, drug: str) -> str:
        lab = self.get_label_events(drug)["labelled_events"]
        return f"Events already on the EU label ({len(lab)}): " + ("; ".join(x["event"] for x in lab) or "none")

    def events_section(self, drug: str, events: list[str], max_ids: int = 3, max_articles: int = 3) -> str:
        lines = ["Evidence for each candidate event:"]
        for i, e in enumerate(events, 1):
            st = self.get_statistics(drug, e)
            if "error" in st:
                lines.append(f"{i}. {e}: no reports up to the cutoff.")
                continue
            part = [f"{i}. {e}: {st['a']} reports (drug total {st['n_drug']}, event total {st['n_event']})",
                    f"EB05 {st['eb05']}, EBGM {st['ebgm']}, IC025 {st['ic025']}, PRR {st['prr']}, "
                    f"ROR lower {st['ror_95ci'][0]}",
                    "signals met: " + (", ".join(st["signals_met"]) or "none")]
            if self.case_lookup is not None:
                cases = self.case_lookup(drug, e.strip().lower())
                if len(cases):
                    dates = pd.to_datetime(cases["init_fda_dt"].astype(str), format="%Y%m%d", errors="coerce")
                    top = lambda col: ", ".join(f"{k} {v}" for k, v in
                                                cases[col].fillna("unknown").astype(str).value_counts().head(3).items())
                    ids = [str(x) for x in cases["caseid"].head(max_ids)]
                    self.seen_case_ids.update(ids)
                    part += [f"first report {dates.min().date() if dates.notna().any() else 'unknown'}, "
                             f"latest {dates.max().date() if dates.notna().any() else 'unknown'}"
                             + (f" (of the first {len(cases)})" if len(cases) < st["a"] else ""),
                             "reporters " + top("occp_cod") if "occp_cod" in cases else "",
                             "countries " + top("reporter_country") if "reporter_country" in cases else "",
                             "case ids " + ", ".join(ids)]
            if self.literature is not None:
                lit = self.search_literature(drug, e)
                arts = lit.get("articles", [])[:max_articles]
                part.append(f"PubMed hits {lit.get('total_hits', 0)}"
                            + "".join(f"; PMID {a['pmid']}: {a['title'][:120]}" for a in arts))
            lines.append("; ".join(x for x in part if x))
        return "\n".join(lines)

    def tools(self) -> list[dict]:
        return TOOLS + ([LITERATURE_TOOL] if self.literature is not None else [])

    def get_label_events(self, drug: str) -> dict:
        lab = self.label_at_cutoff[self.label_at_cutoff["drug_key"] == drug]
        return {"labelled_events": [
            {"event": e, "date_added": str(pd.Timestamp(d).date())}
            for e, d in zip(lab["event"], lab["date_added"])]}


# --------------------------------------------------------------- agent loop
@dataclass
class AgentConfig:
    model: str = DEFAULT_MODEL
    effort: str = "medium"
    max_rounds: int = 12           # tool-use rounds before we stop the run
    use_fallbacks: bool = True     # server-side refusal fallback (beta)
    no_data: bool = False          # RQ3 control: no tools at all
    backend: str = "anthropic"     # or "ollama": a local model on this machine
    evidence: str = "tools"        # or "prompt": the same evidence handed over up front, one answer call
    ollama_url: str = OLLAMA_URL
    num_ctx: int = 32768           # Ollama's default (4096) would silently cut the conversation
    think: bool = False            # thinking mode for local models that have one (slow on a CPU)
    seed: int = 7                  # with temperature 0, repeat runs give the same answers
    timeout_s: float = 3600.0      # one local request on a laptop CPU can take minutes
    num_gpu: int | None = None     # Ollama layers on the GPU; 0 = processor only. None lets Ollama decide
    step_tokens: int = 1024        # local model: reply cap while it is calling tools
    batch_size: int = 0            # one-call reviews: events per call (0 = the whole shortlist at once)


def _client():
    import anthropic  # imported here so the rest of the package works without it
    return anthropic.Anthropic()


def _call(client, cfg: AgentConfig, system: str, messages: list, tools: list | None):
    kwargs = dict(
        model=cfg.model, max_tokens=16000, system=system, messages=messages,
        output_config={"effort": cfg.effort,
                       "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
        cache_control={"type": "ephemeral"},  # re-sent history is billed at the cache rate
    )
    if tools:
        kwargs["tools"] = tools
    if cfg.use_fallbacks:
        return client.beta.messages.create(betas=["server-side-fallback-2026-07-01"],
                                           fallbacks="default", **kwargs)
    return client.messages.create(**kwargs)


def review_drug(drug: str, events: list[str], cutoff: str, horizon: float,
                backend: EvidenceBackend | None, cfg: AgentConfig,
                log_path: Path | None = None, client=None, _depth: int = 0) -> dict:
    """Run the agent on one drug's shortlist. Returns parsed assessments plus
    run metadata (tokens, rounds, stop reason, citation validity).

    With cfg.batch_size = k, a one-call review (no-data control, or evidence
    given up front) is split into batches of k events, each a separate call
    with the same label and instructions. A local model slows down sharply as
    its input grows, so short batches are much faster on a laptop. Events are
    then judged k at a time instead of all together; report that."""
    one_call = cfg.no_data or backend is None or cfg.evidence == "prompt"
    if cfg.batch_size and one_call and len(events) > cfg.batch_size:
        single = replace(cfg, batch_size=0)
        if cfg.backend == "ollama" and client is None:
            client = OllamaClient(cfg.ollama_url, cfg.timeout_s)
        parts = [review_drug(drug, events[i:i + cfg.batch_size], cutoff, horizon, backend, single, log_path, client)
                 for i in range(0, len(events), cfg.batch_size)]
        return _merge_batches(parts)
    if cfg.backend == "ollama":
        res = _review_drug_ollama(drug, events, cutoff, horizon, backend, cfg, log_path, client)
        return _recover_cut(res, drug, events, cutoff, horizon, backend, cfg, log_path, client, _depth) \
            if one_call else res
    client = client or _client()
    no_data = cfg.no_data or backend is None
    if backend is not None:
        backend.reset_seen()
    system, user = _prompts(drug, events, cutoff, horizon, no_data, backend, cfg.evidence)
    messages: list = [{"role": "user", "content": user}]
    tools = None if no_data or cfg.evidence == "prompt" else backend.tools()
    usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0}
    log = open(log_path, "a") if log_path else None
    rounds, response = 0, None
    try:
        while rounds <= cfg.max_rounds:
            response = _call(client, cfg, system, messages, tools)
            for k in usage:
                usage[k] += getattr(response.usage, k, 0) or 0
            if log:
                log.write(json.dumps({"drug": drug, "round": rounds, "mode": "no_data" if no_data else "full",
                                      "time": time.time(), "response": response.to_dict()}, default=str) + "\n")
            if response.stop_reason in ("end_turn", "refusal", "max_tokens"):
                break
            messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason == "pause_turn":
                continue
            results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                content, failed = _run_tool(backend, drug, block.name, block.input)
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": content,
                                **({"is_error": True} if failed else {})})
            messages.append({"role": "user", "content": results})
            rounds += 1
    finally:
        if log:
            log.close()

    parsed, error = [], None
    if response is None:
        error = "no response"
    elif response.stop_reason == "refusal":
        error = f"refusal: {getattr(response.stop_details, 'category', None)}"
    elif rounds > cfg.max_rounds:
        error = "stopped: too many tool rounds"
    else:
        text = next((b.text for b in response.content if b.type == "text"), "")
        try:
            parsed = json.loads(text)["assessments"]
        except (json.JSONDecodeError, KeyError) as e:
            error = f"unparseable output: {e}"
    return _result(drug, no_data, cfg, parsed, error, rounds, usage, backend)


def _recover_cut(res: dict, drug, events, cutoff, horizon, backend, cfg, log_path, client, depth: int) -> dict:
    """An answer cut off at the reply cap loses its last events. Ask again for
    just those (in halves if nothing came back at all), at most twice deep,
    so a long-winded reply costs time instead of losing true harms."""
    if not res.get("replies_cut") or depth >= 2:
        return res
    got = {a["event"].strip().lower() for a in res["assessments"]}
    missing = [e for e in events if e.strip().lower() not in got]
    if not missing:
        return res
    size = len(missing) if len(missing) < len(events) else max(1, (len(missing) + 1) // 2)
    single = replace(cfg, batch_size=0)
    again = [review_drug(drug, missing[i:i + size], cutoff, horizon, backend, single, log_path, client, depth + 1)
             for i in range(0, len(missing), size)]
    out = _merge_batches([res] + again)
    out.pop("batches", None)
    back = {a["event"].strip().lower() for p in again for a in p["assessments"]}
    still = [e for e in missing if e.strip().lower() not in back]
    other = [p["error"] for p in again
             if p["error"] and not p["error"].startswith(("unparseable", "answer cut off"))]
    out["error"] = "; ".join(other + ([f"answer cut off; no answer for: {', '.join(still)}"] if still else [])) or None
    out["first_try_error"] = res["error"]
    out["recovery_calls"] = len(again) + sum(p.get("recovery_calls", 0) for p in again)
    out["recovered_events"] = len(missing) - len(still)
    return out


def _merge_batches(parts: list[dict]) -> dict:
    """One result per drug from its batches: lists joined, counts summed,
    largest context kept, flags combined, errors listed by batch."""
    out = dict(parts[0])
    out["assessments"] = [a for p in parts for a in p["assessments"]]
    out["usage"] = {k: round(sum(p["usage"].get(k, 0) for p in parts), 3) for k in parts[0]["usage"]}
    keys = dict.fromkeys(k for p in parts for k in p)
    for k in keys:
        if k in ("assessments", "usage", "error", "drug", "mode", "model", "evidence", "backend", "first_try_error"):
            continue
        vals = [p.get(k, 0) for p in parts]
        if any(isinstance(v, bool) for v in vals):
            out[k] = any(bool(v) for v in vals)
        elif k == "max_context_tokens":
            out[k] = max(vals)
        elif all(isinstance(v, (int, float)) for v in vals):
            out[k] = sum(vals)
    errs = [f"batch {i + 1}: {p['error']}" for i, p in enumerate(parts) if p["error"]]
    out["error"] = "; ".join(errs) or None
    out["batches"] = len(parts)
    return out


def _prompts(drug: str, events: list[str], cutoff: str, horizon: float, no_data: bool,
             backend: EvidenceBackend | None = None, evidence: str = "tools") -> tuple[str, str]:
    listing = f"Candidate events (not on the label at {cutoff}):\n" + "\n".join(f"- {e}" for e in events)
    if no_data:
        return SYSTEM_NO_DATA.format(cutoff=cutoff, horizon=horizon), f"Drug: {drug}\n" + listing
    if evidence == "prompt":
        note = ", and PubMed articles indexed by the cutoff" if backend.literature is not None else ""
        system = SYSTEM_EVIDENCE.format(cutoff=cutoff, horizon=horizon, literature_note=note)
        # The label comes first so that, when a drug is reviewed in batches, every
        # batch starts with the same text and a local server can reuse it.
        return system, (f"Drug: {drug}\n\n{backend.label_section(drug)}\n\n{listing}\n\n"
                        + backend.events_section(drug, events))
    return SYSTEM_FULL.format(cutoff=cutoff, horizon=horizon), f"Drug: {drug}\n" + listing


def _run_tool(backend: EvidenceBackend, drug: str, name: str, args: dict) -> tuple[str, bool]:
    """Run one tool call. Returns (content for the model, failed). Failures
    go back to the model as an error message; they are never dropped."""
    try:
        if name == "get_statistics":
            out = backend.get_statistics(drug, args["event"])
        elif name == "get_case_records":
            out = backend.get_case_records(drug, args["event"])
        elif name == "get_label_events":
            out = backend.get_label_events(drug)
        elif name == "search_literature":
            out = backend.search_literature(drug, args["event"])
        else:
            raise KeyError(f"unknown tool {name!r}")
        return json.dumps(out), False
    except Exception as e:
        return f"Error: {e}", True


def _result(drug, no_data, cfg, parsed, error, rounds, usage, ev_backend, **extra) -> dict:
    seen = ev_backend.seen_case_ids if ev_backend is not None else set()
    seen_p = ev_backend.seen_pmids if ev_backend is not None else set()
    cited = [str(cid) for a in parsed for cid in a.get("evidence_case_ids", [])]
    cited_p = [str(p) for a in parsed for p in a.get("evidence_pmids", [])]
    stats = check_statistics(parsed, ev_backend.seen_stats if ev_backend is not None else {})
    return {
        "drug": drug, "mode": "no_data" if no_data else "full", "model": cfg.model,
        "assessments": parsed, "error": error, "rounds": rounds, "usage": usage,
        "cited_ids": len(cited), "cited_ids_not_retrieved": sum(1 for c in cited if c not in seen),
        "cited_pmids": len(cited_p), "cited_pmids_not_retrieved": sum(1 for c in cited_p if c not in seen_p),
        **stats, **extra,
    }


# ------------------------------------------------------------- guardrails
# Statistic names a model may write in statistics_used, mapped to the field
# get_statistics returns. Longer names first so "ic025" is not read as "ic".
_STAT_NAMES = [("ic025", "ic025"), ("eb05", "eb05"), ("ebgm", "ebgm"), ("chi2", "prr_chi2"), ("chi", "prr_chi2"),
               ("prr", "prr"), ("ror", "ror"), ("ic", "ic"), ("reports", "a"), ("report", "a"),
               ("cases", "a"), ("count", "a")]
_STAT_RE = re.compile(r"(?<![a-z0-9])(" + "|".join(n for n, _ in _STAT_NAMES) + r")(?![a-z0-9])"
                      r"(?:[ \t]*[:=]?[ \t]*([-+]?\d+(?:\.\d+)?)(?![\d.]*\s*[<>%]))?")


def check_statistics(parsed: list[dict], seen_stats: dict[str, dict]) -> dict:
    """Check each statistics_used entry against the statistics a tool really
    returned for that event in this run. An entry is unsupported when it names
    no statistic the tools give, or the event's statistics were never
    retrieved (always so in the no-data control). A number written next to a
    name ("EB05 3.2") must match the retrieved value, allowing for rounding
    (10%, at least 0.051). Counted only: answers are never changed, so
    frozen results stay as they are."""
    cited = unsupported = mismatch = 0
    fields = dict(_STAT_NAMES)
    for a in parsed:
        got = seen_stats.get(str(a.get("event", "")).strip().lower())
        for entry in a.get("statistics_used") or []:
            cited += 1
            hits = list(_STAT_RE.finditer(str(entry).lower()))
            if not hits or got is None:
                unsupported += 1
                continue
            for m in hits:
                if m.group(2) is None:
                    continue
                v = got.get(fields[m.group(1)])
                if v is None or abs(float(m.group(2)) - v) > max(0.1 * abs(v), 0.051):
                    mismatch += 1
                    break
    return {"stats_cited": cited, "stats_not_retrieved": unsupported, "stats_value_mismatch": mismatch}


@dataclass
class RunLimits:
    """Emergency stop for a whole agent run, checked before each drug.
    max_tokens caps input + output tokens spent by this invocation (0 = none);
    max_minutes caps its wall time; creating stop_file stops the run cleanly.
    A drug already started is finished first, so a cap can be passed by at
    most one drug's usage. Ctrl+C still stops at once; finished drugs are kept."""
    max_tokens: int = 0
    max_minutes: float = 0.0
    stop_file: Path | None = None

    def reason_to_stop(self, tokens_spent: int, minutes_spent: float) -> str | None:
        if self.stop_file is not None and Path(self.stop_file).exists():
            return f"stop file found: {self.stop_file}"
        if self.max_tokens and tokens_spent >= self.max_tokens:
            return f"token budget reached: {tokens_spent} of {self.max_tokens}"
        if self.max_minutes and minutes_spent >= self.max_minutes:
            return f"time budget reached: {minutes_spent:.1f} of {self.max_minutes:g} minutes"
        return None


def tokens_spent(result: dict) -> int:
    u = result.get("usage") or {}
    return int(u.get("input_tokens", 0) or 0) + int(u.get("output_tokens", 0) or 0)


# ------------------------------------------------------- local model (Ollama)
FINAL_ANSWER_REQUEST = ("Stop calling tools now. Give your final answer for every event on the shortlist, "
                        "as the JSON object only.")


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    """Minimal client for a local Ollama server (POST /api/chat, GET /api/tags).
    Standard library only. Ignores proxy settings: the server is on this machine."""

    def __init__(self, url: str = OLLAMA_URL, timeout_s: float = 3600.0):
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s
        self._open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open

    def _request(self, path: str, payload: dict | None = None) -> dict:
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with self._open(req, timeout=self.timeout_s) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            raise OllamaError(f"Ollama returned HTTP {e.code}: {e.read().decode(errors='replace')[:300]}") from e
        except urllib.error.URLError as e:
            raise OllamaError(f"Cannot reach Ollama at {self.url} ({e.reason}). Start the Ollama app "
                              "or run `ollama serve`.") from e

    def models(self) -> list[str]:
        return [m["name"] for m in self._request("/api/tags").get("models", [])]

    def has_model(self, name: str) -> bool:
        names = set(self.models())
        return name in names or f"{name}:latest" in names

    def chat(self, payload: dict) -> dict:
        return self._request("/api/chat", payload)


def _ollama_tools(tools: list[dict]) -> list[dict]:
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["input_schema"]}} for t in tools]


def output_schema(events: list[str]) -> dict:
    """OUTPUT_SCHEMA with the event names fixed to this drug's shortlist, so a
    small model cannot misspell or invent an event when the format is enforced."""
    schema = json.loads(json.dumps(OUTPUT_SCHEMA))
    props = schema["properties"]["assessments"]["items"]["properties"]
    props["event"] = {"type": "string", "enum": list(events)}
    for k in ("evidence_case_ids", "evidence_pmids"):
        props[k] = {**props[k], "maxItems": 3}  # long id lists were what pushed answers past the reply cap
    return schema


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")
_THINK = re.compile(r"<think>.*?</think>", re.S)


def _salvage_truncated(t: str):
    """A reply cut off mid-answer (reply cap reached) loses only its last,
    unfinished item: keep every complete one before it."""
    start = t.find("[")
    if start < 0:
        return None
    for end in range(len(t) - 1, start, -1):
        if t[end] != "}":
            continue
        for tail in ("]}", "]"):
            try:
                obj = json.loads(t[:end + 1] + tail)
            except json.JSONDecodeError:
                continue
            items = obj.get("assessments") if isinstance(obj, dict) else obj
            if isinstance(items, list) and items:
                return obj
    return None


def parse_assessments(text: str, events: list[str]) -> tuple[list[dict] | None, dict]:
    """Read the model's final JSON leniently and normalise each assessment.
    Returns (assessments or None if nothing usable, counts of what was fixed
    or dropped). Strict parsing would turn one stray comma into a lost drug;
    every repair is counted so the report shows how often it was needed."""
    notes = {"dropped_items": 0, "off_list_events": 0, "duplicate_events": 0, "truncated_salvaged": 0}
    t = _FENCE.sub("", _THINK.sub("", text or "").strip()).strip()
    if not t.startswith(("{", "[")):
        i = min((k for k in (t.find("{"), t.find("[")) if k >= 0), default=-1)
        t = t[i:] if i >= 0 else t
    try:
        obj = json.loads(t)
    except json.JSONDecodeError:
        obj = _salvage_truncated(t)
        if obj is None:
            return None, notes
        notes["truncated_salvaged"] = 1
    items = obj.get("assessments") if isinstance(obj, dict) else obj
    if not isinstance(items, list):
        return None, notes
    names = {e.strip().lower(): e for e in events}
    out, seen = [], set()
    for it in items:
        if not isinstance(it, dict) or not isinstance(it.get("event"), str):
            notes["dropped_items"] += 1
            continue
        try:
            conf = float(it.get("confidence"))
        except (TypeError, ValueError):
            notes["dropped_items"] += 1
            continue
        if not math.isfinite(conf):
            notes["dropped_items"] += 1
            continue
        key = it["event"].strip().lower()
        if key not in names:
            notes["off_list_events"] += 1
            continue
        if key in seen:
            notes["duplicate_events"] += 1
            continue
        seen.add(key)
        ab = it.get("abstain", False)
        ab = ab.strip().lower() in ("true", "yes", "1") if isinstance(ab, str) else bool(ab)
        lst = lambda k: [str(x) for x in it.get(k) or []] if isinstance(it.get(k) or [], list) else [str(it[k])]
        out.append({"event": names[key], "confidence": min(max(conf, 0.0), 1.0), "abstain": ab,
                    "abstain_reason": str(it.get("abstain_reason") or ""),
                    "evidence_case_ids": lst("evidence_case_ids"), "evidence_pmids": lst("evidence_pmids"),
                    "statistics_used": lst("statistics_used"), "rationale": str(it.get("rationale") or "")})
    return (out if out or not items else None), notes


def _review_drug_ollama(drug: str, events: list[str], cutoff: str, horizon: float,
                        backend: EvidenceBackend | None, cfg: AgentConfig,
                        log_path: Path | None = None, client=None) -> dict:
    """The same review on a local model. Evidence is gathered with tools and
    no enforced format; if the final reply does not parse, one more request
    is made with the answer format enforced and tools switched off. A run
    that reaches max_rounds also ends with that request instead of failing."""
    client = client or OllamaClient(cfg.ollama_url, cfg.timeout_s)
    no_data = cfg.no_data or backend is None
    if backend is not None:
        backend.reset_seen()
    one_call = no_data or cfg.evidence == "prompt"
    system, user = _prompts(drug, events, cutoff, horizon, no_data, backend, cfg.evidence)
    messages: list = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    tools = None if one_call else _ollama_tools(backend.tools())
    schema = output_schema(events)
    options = {"temperature": 0, "seed": cfg.seed, "num_ctx": cfg.num_ctx}
    if cfg.num_gpu is not None:
        options["num_gpu"] = cfg.num_gpu
    answer_tokens = 300 + 300 * len(events)  # room for every assessment (about 200 tokens each seen); stops a runaway
    usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
             "seconds": 0.0, "prompt_seconds": 0.0, "generate_seconds": 0.0}
    info = {"backend": "ollama", "tool_calls": 0, "tool_errors": 0, "format_retries": 0,
            "hit_round_cap": False, "max_context_tokens": 0, "context_full": False, "replies_cut": 0,
            "evidence": "none" if no_data else cfg.evidence}
    log = open(log_path, "a") if log_path else None
    calls_made, send_think = 0, True

    def call(enforce_format: bool) -> dict:
        nonlocal calls_made, send_think
        payload = {"model": cfg.model, "messages": messages, "stream": False, "keep_alive": "30m",
                   "options": {**options, "num_predict": answer_tokens if enforce_format else cfg.step_tokens}}
        if send_think:  # explicit, because some local models think by default when it is left out
            payload["think"] = cfg.think
        if enforce_format:
            payload["format"] = schema
        elif tools:
            payload["tools"] = tools
        t0 = time.time()
        try:
            r = client.chat(payload)
        except OllamaError as e:
            if not (send_think and "think" in str(e).lower() and not cfg.think):
                raise
            send_think = False  # a model without a thinking mode can reject the switch itself
            payload.pop("think")
            r = client.chat(payload)
        wall = time.time() - t0
        p, g = int(r.get("prompt_eval_count") or 0), int(r.get("eval_count") or 0)
        usage["input_tokens"] += p
        usage["output_tokens"] += g
        usage["cache_read_input_tokens"] += int(r.get("prompt_eval_cached_count") or 0)
        usage["seconds"] += round(r.get("total_duration", 0) / 1e9 or wall, 3)
        usage["prompt_seconds"] += round((r.get("prompt_eval_duration") or 0) / 1e9, 3)
        usage["generate_seconds"] += round((r.get("eval_duration") or 0) / 1e9, 3)
        info["max_context_tokens"] = max(info["max_context_tokens"], p + g)
        if r.get("done_reason") == "length":
            info["replies_cut"] += 1
        if p + g >= cfg.num_ctx - 64:   # Ollama drops the oldest messages once the window is full
            info["context_full"] = True
        if log:
            log.write(json.dumps({"drug": drug, "call": calls_made, "mode": "no_data" if no_data else "full",
                                  "time": time.time(), "enforced_format": enforce_format,
                                  "response": r}, default=str) + "\n")
            log.flush()
        calls_made += 1
        return r

    rounds, error, parsed, notes = 0, None, None, {}
    try:
        if one_call:
            text = call(enforce_format=True)["message"].get("content", "")
        else:
            while True:
                msg = call(enforce_format=False)["message"]
                tool_calls = msg.get("tool_calls") or []
                if not tool_calls:
                    text = msg.get("content", "")
                    break
                if rounds >= cfg.max_rounds:
                    info["hit_round_cap"] = True
                    text = ""
                    break
                messages.append({"role": "assistant", "content": msg.get("content", ""), "tool_calls": tool_calls})
                for tc in tool_calls:
                    f = tc.get("function", {})
                    args = f.get("arguments") or {}
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {}
                    content, failed = _run_tool(backend, drug, f.get("name", ""), args if isinstance(args, dict) else {})
                    messages.append({"role": "tool", "content": content, "tool_name": f.get("name", "")})
                    info["tool_calls"] += 1
                    info["tool_errors"] += int(failed)
                rounds += 1
        parsed, notes = parse_assessments(text, events)
        if parsed is None and not one_call:
            info["format_retries"] += 1
            if text:
                messages.append({"role": "assistant", "content": text})
            messages.append({"role": "user", "content": FINAL_ANSWER_REQUEST})
            parsed, notes = parse_assessments(call(enforce_format=True)["message"].get("content", ""), events)
        if parsed is None:
            error = "unparseable output" + (" after a format-enforced retry" if info["format_retries"] else "")
            parsed = []
    except OllamaError as e:
        error, parsed = f"ollama: {e}", parsed or []
    finally:
        if log:
            log.close()
    if info["context_full"] and error is None:
        error = f"context window full ({cfg.num_ctx} tokens): raise --num-ctx"
    usage = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in usage.items()}
    return _result(drug, no_data, cfg, parsed, error, rounds, usage, backend,
                   **info, calls=calls_made, **notes)


def assessments_frame(results: list[dict]) -> pd.DataFrame:
    """Flatten review_drug outputs into one row per (drug, event)."""
    rows = []
    for r in results:
        for a in r["assessments"]:
            rows.append({
                "drug_key": r["drug"], "event": a["event"].strip().lower(), "mode": r["mode"],
                "confidence": min(max(float(a["confidence"]), 0.0), 1.0),
                "abstain": bool(a["abstain"]), "abstain_reason": a["abstain_reason"],
                "n_cited": len(a["evidence_case_ids"]), "n_pmids": len(a.get("evidence_pmids", [])),
                "rationale": a["rationale"],
            })
    df = pd.DataFrame(rows)
    if not df.empty:
        # Ranking score: abstained pairs go below every answered pair.
        df["agent_score"] = df["confidence"].where(~df["abstain"], df["confidence"] - 2.0)
    return df


def shortlist(scored: pd.DataFrame, per_drug: int = 20, score_col: str = "eb05", min_a: int = 3,
              new_kind_lane: int = 0, lane_score: str = "eb05",
              lane_col: str = "new_kind_term",
              extra_lanes: tuple[tuple[str, str, int], ...] = ()) -> dict[str, list[str]]:
    """Deterministic shortlist the agent reviews: top events per drug by a
    baseline score, among pairs with at least min_a reports. Uses no labels
    other than what is already filtered out as known at the cutoff.

    With new_kind_lane = m, the last m slots go to the top events by
    lane_score among terms that were on no EU label by the cutoff (lane_col
    True), and the other per_drug - m come from score_col. A learned ranker
    built on label history buries harms of a new kind; the lane keeps the
    strongest of them in front of the agent. Unused lane slots go back to
    the main list.

    extra_lanes adds more lanes after it, each (eligibility column, ranking
    column, slots), e.g. ("class_lane", "eb05", 3) for events that several
    drugs of the same class report. An event takes one slot at most."""
    s = scored[scored["a"] >= min_a]
    specs = ([(lane_col, lane_score, new_kind_lane)] if new_kind_lane else []) + list(extra_lanes)
    out = {}
    for d, g in s.groupby("drug_key", sort=True):
        lane: list[str] = []
        for col, sc, m in specs:
            ranked = g[g[col].fillna(False).astype(bool)].sort_values(sc, ascending=False, kind="mergesort")["event"]
            lane += [e for e in ranked if e not in lane][:m]
        taken = set(lane)
        main = [e for e in g.sort_values(score_col, ascending=False, kind="mergesort")["event"] if e not in taken]
        out[d] = main[:per_drug - len(lane)] + lane
    return out