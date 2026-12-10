"""Agent loop tests with a scripted fake client: no API calls, no cost."""
import json
from types import SimpleNamespace as NS

import pandas as pd

from trace_pv import agent
from trace_pv.disproportionality import score_all


class Usage(NS):
    pass


def msg(content, stop):
    m = NS(content=content, stop_reason=stop, stop_details=None,
           usage=Usage(input_tokens=100, output_tokens=20, cache_read_input_tokens=0))
    m.to_dict = lambda: {"stop_reason": stop}
    return m


def tool_use(i, name, inp):
    return NS(type="tool_use", id=f"t{i}", name=name, input=inp)


def text(obj):
    return NS(type="text", text=json.dumps(obj))


class FakeClient:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.messages = self
        self.beta = NS(messages=self)

    def create(self, **kw):
        self.calls.append(kw)
        return self.script.pop(0)


def backend():
    counts = pd.DataFrame({"drug_key": ["X"] * 3, "event": ["rash", "nausea", "cough"],
                           "a": [12, 4, 30], "n_drug": [100] * 3, "n_event": [200, 500, 300], "N": [100000] * 3})
    scored, _ = score_all(counts)
    label = pd.DataFrame({"drug_key": ["X"], "event": ["headache"], "date_added": [pd.Timestamp("2015-01-01")]})
    cases = lambda d, e: pd.DataFrame({"caseid": ["111", "222"], "init_fda_dt": ["20190101", "20190505"]})
    return agent.EvidenceBackend(scored, label, cases)


def assessment(event, conf, ids, abstain=False):
    return {"event": event, "confidence": conf, "abstain": abstain, "abstain_reason": "",
            "evidence_case_ids": ids, "evidence_pmids": [], "statistics_used": ["eb05"], "rationale": "r"}


def test_full_run_uses_tools_and_checks_citations(tmp_path):
    final = {"assessments": [assessment("rash", 0.7, ["111", "999"]), assessment("nausea", 0.1, [], True)]}
    fake = FakeClient([
        msg([tool_use(1, "get_statistics", {"event": "rash"}), tool_use(2, "get_case_records", {"event": "rash"}),
             tool_use(3, "get_label_events", {})], "tool_use"),
        msg([text(final)], "end_turn"),
    ])
    out = agent.review_drug("X", ["rash", "nausea"], "2020-12-31", 2, backend(), agent.AgentConfig(),
                            log_path=tmp_path / "log.jsonl", client=fake)
    assert out["error"] is None and out["rounds"] == 1
    assert out["cited_ids"] == 2 and out["cited_ids_not_retrieved"] == 1   # "999" was never retrieved
    results = fake.calls[1]["messages"][-1]["content"]
    assert len(results) == 3 and all(r["type"] == "tool_result" for r in results)
    assert json.loads(results[0]["content"])["a"] == 12
    assert "headache" in results[2]["content"]
    assert (tmp_path / "log.jsonl").read_text().count("\n") == 2
    df = agent.assessments_frame([out])
    assert df.set_index("event").loc["nausea", "agent_score"] < 0 < df.set_index("event").loc["rash", "agent_score"]


def test_no_data_control_sends_no_tools():
    fake = FakeClient([msg([text({"assessments": [assessment("rash", 0.3, [])]}) ], "end_turn")])
    cfg = agent.AgentConfig(no_data=True)
    out = agent.review_drug("X", ["rash"], "2020-12-31", 2, backend(), cfg, client=fake)
    assert "tools" not in fake.calls[0] and out["mode"] == "no_data"
    assert "no reports" in fake.calls[0]["system"]


def test_unknown_pair_and_refusal_are_reported():
    b = backend()
    assert "error" in b.get_statistics("X", "alopecia")
    refused = msg([], "refusal")
    out = agent.review_drug("X", ["rash"], "2020-12-31", 2, b, agent.AgentConfig(), client=FakeClient([refused]))
    assert out["error"].startswith("refusal") and out["assessments"] == []


def test_shortlist_is_deterministic_and_respects_min_a():
    counts = pd.DataFrame({"drug_key": ["X"] * 3, "event": ["a", "b", "c"], "a": [2, 5, 9],
                           "n_drug": [50] * 3, "n_event": [100] * 3, "N": [10000] * 3})
    scored, _ = score_all(counts)
    assert agent.shortlist(scored, per_drug=5) == {"X": ["c", "b"]}
