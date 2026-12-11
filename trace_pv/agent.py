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
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

DEFAULT_MODEL = "claude-opus-5-5"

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

Cite in evidence_case_ids only case ids, and in evidence_pmids only PubMed ids, that a tool returned to you in this conversation. Name in statistics_used only statistics you retrieved. Keep each rationale under 60 words.

When you have assessed every event on the shortlist, reply with the JSON object only."""

SYSTEM_NO_DATA = """You are TRACE, a pharmacovigilance assistant. You do not give clinical advice and you never claim a pair is causal.

Today's date for this task is {cutoff}. For one drug you are given a list of adverse events that are NOT on its EU label yet. You have no reports, statistics or label text: judge from your general knowledge only.

For each event, estimate the probability that regulators will add it to the official product label within {horizon:g} years of {cutoff}. Abstain where you cannot judge, and say why. Confidence must be a calibrated probability between 0 and 1. Leave evidence_case_ids, evidence_pmids and statistics_used empty. Keep each rationale under 60 words.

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

        return {
            "a": int(r["a"]), "n_drug": int(r["n_drug"]), "n_event": int(r["n_event"]), "N": int(r["N"]),
            "prr": num(r["prr"]), "prr_chi2": num(r["prr_chi2"]),
            "ror": num(r["ror"]), "ror_95ci": [num(r["ror_lower"]), num(r["ror_upper"])],
            "ic": num(r["ic"]), "ic025": num(r["ic025"]),
            "ebgm": num(r["ebgm"]), "eb05": num(r["eb05"]),
            "signals_met": [m for m, c in (("PRR (Evans)", "prr_signal"), ("ROR lower>1", "ror_signal"),
                                           ("IC025>0", "ic_signal"), ("EB05>=2", "eb_signal")) if bool(r[c])],
        }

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
                log_path: Path | None = None, client=None) -> dict:
    """Run the agent on one drug's shortlist. Returns parsed assessments plus
    run metadata (tokens, rounds, stop reason, citation validity)."""
    client = client or _client()
    no_data = cfg.no_data or backend is None
    system = (SYSTEM_NO_DATA if no_data else SYSTEM_FULL).format(cutoff=cutoff, horizon=horizon)
    user = f"Drug: {drug}\nCandidate events (not on the label at {cutoff}):\n" + "\n".join(f"- {e}" for e in events)
    messages: list = [{"role": "user", "content": user}]
    tools = None if no_data else backend.tools()
    if backend is not None:
        backend.seen_case_ids, backend.seen_pmids = set(), set()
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
                try:
                    if block.name == "get_statistics":
                        out = backend.get_statistics(drug, block.input["event"])
                    elif block.name == "get_case_records":
                        out = backend.get_case_records(drug, block.input["event"])
                    elif block.name == "get_label_events":
                        out = backend.get_label_events(drug)
                    elif block.name == "search_literature":
                        out = backend.search_literature(drug, block.input["event"])
                    else:
                        raise KeyError(block.name)
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(out)})
                except Exception as e:  # report tool failures to the model, never drop them
                    results.append({"type": "tool_result", "tool_use_id": block.id,
                                    "content": f"Error: {e}", "is_error": True})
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
    seen = backend.seen_case_ids if backend is not None else set()
    seen_p = backend.seen_pmids if backend is not None else set()
    cited = [cid for a in parsed for cid in a.get("evidence_case_ids", [])]
    cited_p = [p for a in parsed for p in a.get("evidence_pmids", [])]
    return {
        "drug": drug, "mode": "no_data" if no_data else "full", "model": cfg.model,
        "assessments": parsed, "error": error, "rounds": rounds, "usage": usage,
        "cited_ids": len(cited), "cited_ids_not_retrieved": sum(1 for c in cited if c not in seen),
        "cited_pmids": len(cited_p), "cited_pmids_not_retrieved": sum(1 for c in cited_p if c not in seen_p),
    }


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