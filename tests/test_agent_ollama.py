"""The local-model (Ollama) backend, with a scripted fake server: no model needed."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pandas as pd
import pytest

from tests.test_agent import assessment, backend
from trace_pv import agent
from trace_pv import cli


def reply(content="", tool_calls=None, p=500, g=40):
    m = {"role": "assistant", "content": content}
    if tool_calls:
        m["tool_calls"] = tool_calls
    return {"message": m, "done": True, "prompt_eval_count": p, "eval_count": g,
            "prompt_eval_duration": 2_000_000_000, "eval_duration": 4_000_000_000, "total_duration": 6_500_000_000}


def call(name, **args):
    return {"function": {"name": name, "arguments": args}}


class FakeOllama:
    def __init__(self, script, models=("qwen3:4b",)):
        self.script, self.payloads, self._models = list(script), [], list(models)

    def chat(self, payload):
        self.payloads.append(json.loads(json.dumps(payload)))  # copy: the loop keeps appending
        out = self.script.pop(0)
        if isinstance(out, Exception):
            raise out
        return out

    def has_model(self, name):
        return name in self._models


def cfg(**kw):
    kw.setdefault("evidence", "tools")
    return agent.AgentConfig(backend="ollama", model="qwen3:4b", **kw)


def test_local_run_uses_tools_then_parses_the_answer(tmp_path):
    final = {"assessments": [assessment("rash", 0.7, ["111", "999"]), assessment("nausea", 0.1, [], True)]}
    fake = FakeOllama([
        reply(tool_calls=[call("get_statistics", event="rash"), call("get_case_records", event="rash")]),
        reply(tool_calls=[call("get_label_events")]),
        reply(content="```json\n" + json.dumps(final) + "\n```"),
    ])
    out = agent.review_drug("X", ["rash", "nausea"], "2020-12-31", 2, backend(), cfg(),
                            log_path=tmp_path / "log.jsonl", client=fake)
    assert out["error"] is None and out["rounds"] == 2 and out["tool_calls"] == 3 and out["format_retries"] == 0
    assert out["cited_ids"] == 2 and out["cited_ids_not_retrieved"] == 1        # "999" was never retrieved
    first = fake.payloads[0]
    assert first["options"]["num_ctx"] == 32768 and first["options"]["temperature"] == 0
    assert first["think"] is False and "format" not in first and len(first["tools"]) == 3
    assert first["messages"][0]["role"] == "system" and "rash" in first["messages"][1]["content"]
    tool_msgs = [m for m in fake.payloads[2]["messages"] if m["role"] == "tool"]
    assert [m["tool_name"] for m in tool_msgs] == ["get_statistics", "get_case_records", "get_label_events"]
    assert json.loads(tool_msgs[0]["content"])["a"] == 12 and "headache" in tool_msgs[2]["content"]
    assert out["usage"]["seconds"] == pytest.approx(19.5) and out["usage"]["input_tokens"] == 1500
    assert (tmp_path / "log.jsonl").read_text().count("\n") == 3
    df = agent.assessments_frame([out])
    assert set(df["event"]) == {"rash", "nausea"}


def test_unparseable_answer_gets_one_format_enforced_retry():
    good = {"assessments": [assessment("rash", 0.4, [])]}
    fake = FakeOllama([reply(content="Rash looks likely, moderate evidence."), reply(content=json.dumps(good))])
    out = agent.review_drug("X", ["rash"], "2020-12-31", 2, backend(), cfg(), client=fake)
    assert out["error"] is None and out["format_retries"] == 1 and len(out["assessments"]) == 1
    retry = fake.payloads[1]
    assert "tools" not in retry and retry["format"]["properties"]["assessments"]["items"]["properties"]["event"][
        "enum"] == ["rash"]
    assert retry["messages"][-1]["content"] == agent.FINAL_ANSWER_REQUEST


def test_still_unparseable_is_an_error_not_a_crash():
    fake = FakeOllama([reply(content="no idea"), reply(content="still no json")])
    out = agent.review_drug("X", ["rash"], "2020-12-31", 2, backend(), cfg(), client=fake)
    assert out["error"].startswith("unparseable") and out["assessments"] == []


def test_round_cap_ends_with_a_forced_answer_instead_of_failing():
    loop = [reply(tool_calls=[call("get_statistics", event="rash")]) for _ in range(3)]
    fake = FakeOllama(loop + [reply(content=json.dumps({"assessments": [assessment("rash", 0.3, [])]}))])
    out = agent.review_drug("X", ["rash"], "2020-12-31", 2, backend(), cfg(max_rounds=2), client=fake)
    assert out["hit_round_cap"] and out["rounds"] == 2 and out["tool_calls"] == 2 and out["error"] is None
    last = fake.payloads[-1]["messages"]
    assert "format" in fake.payloads[-1] and last[-1]["content"] == agent.FINAL_ANSWER_REQUEST
    assert sum(1 for m in last if m.get("tool_calls")) == 2   # the third, unexecuted call was not added


def test_no_data_control_enforces_format_and_sends_no_tools():
    fake = FakeOllama([reply(content=json.dumps({"assessments": [assessment("rash", 0.2, [])]}))])
    out = agent.review_drug("X", ["rash"], "2020-12-31", 2, backend(), cfg(no_data=True), client=fake)
    assert out["mode"] == "no_data" and "tools" not in fake.payloads[0] and "format" in fake.payloads[0]
    assert "no reports" in fake.payloads[0]["messages"][0]["content"]


def test_bad_tool_calls_go_back_to_the_model_as_errors():
    fake = FakeOllama([
        reply(tool_calls=[{"function": {"name": "get_statistics", "arguments": '{"event": "rash"}'}},
                          call("delete_everything")]),
        reply(content=json.dumps({"assessments": [assessment("rash", 0.5, [])]})),
    ])
    out = agent.review_drug("X", ["rash"], "2020-12-31", 2, backend(), cfg(), client=fake)
    tools = [m for m in fake.payloads[1]["messages"] if m["role"] == "tool"]
    assert json.loads(tools[0]["content"])["a"] == 12          # string arguments are accepted
    assert tools[1]["content"].startswith("Error") and out["tool_errors"] == 1


def test_model_without_thinking_mode_is_retried_without_the_switch():
    fake = FakeOllama([agent.OllamaError('Ollama returned HTTP 400: {"error":"model does not support thinking"}'),
                       reply(content=json.dumps({"assessments": [assessment("rash", 0.5, [])]})),
                       ])
    out = agent.review_drug("X", ["rash"], "2020-12-31", 2, None, cfg(no_data=True), client=fake)
    assert out["error"] is None and "think" not in fake.payloads[1]


def test_context_window_full_is_flagged():
    fake = FakeOllama([reply(content=json.dumps({"assessments": [assessment("rash", 0.5, [])]}), p=4090, g=10)])
    out = agent.review_drug("X", ["rash"], "2020-12-31", 2, backend(), cfg(num_ctx=4096), client=fake)
    assert out["context_full"] and "context window full" in out["error"]


def test_parser_is_lenient_but_counts_repairs():
    text = ("<think>hmm</think> Here you go: " + json.dumps([
        {"event": "Rash", "confidence": "0.8", "abstain": "false", "evidence_case_ids": "111"},
        {"event": "rash", "confidence": 0.1},                 # duplicate
        {"event": "alopecia", "confidence": 0.5},             # not on the shortlist
        {"event": "nausea", "confidence": "high"},            # no usable number
        {"event": "nausea", "confidence": 1.7, "abstain": True},
    ]))
    out, notes = agent.parse_assessments(text, ["rash", "nausea"])
    assert [(a["event"], a["confidence"], a["abstain"]) for a in out] == [("rash", 0.8, False), ("nausea", 1.0, True)]
    assert out[0]["evidence_case_ids"] == ["111"] and out[0]["rationale"] == ""
    assert notes == {"dropped_items": 1, "off_list_events": 1, "duplicate_events": 1, "truncated_salvaged": 0}
    assert agent.parse_assessments("not json", ["rash"])[0] is None
    assert agent.parse_assessments('{"assessments": []}', ["rash"])[0] == []


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"models": [{"name": "qwen3:4b"}, {"name": "llama3.2:latest"}]})

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if payload["model"] == "missing":
            return self._send({"error": "model 'missing' not found"}, 404)
        self._send(reply(content=json.dumps({"echo": payload["messages"][-1]["content"]})))


def test_http_client_against_a_local_server(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")   # must be ignored for the local server
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        c = agent.OllamaClient(f"http://127.0.0.1:{srv.server_port}", timeout_s=10)
        assert c.has_model("qwen3:4b") and c.has_model("llama3.2") and not c.has_model("qwen3:8b")
        r = c.chat({"model": "qwen3:4b", "messages": [{"role": "user", "content": "hi"}], "stream": False})
        assert json.loads(r["message"]["content"]) == {"echo": "hi"}
        with pytest.raises(agent.OllamaError, match="HTTP 404"):
            c.chat({"model": "missing", "messages": []})
    finally:
        srv.shutdown()
    with pytest.raises(agent.OllamaError, match="Cannot reach Ollama"):
        agent.OllamaClient("http://127.0.0.1:9", timeout_s=2).models()


def test_run_folder_name_is_safe_on_windows():
    assert cli.agent_run_name("ollama", "qwen3:4b", "medium") == "agent_ollama-qwen3-4b_nothink_ctx32768"
    assert cli.agent_run_name("anthropic", "claude-opus-5-5", "medium") == "agent_claude-opus-5-5_medium"


def test_agent_command_with_local_backend(tiny_aems, monkeypatch):
    from tests.test_end_to_end import fake_reference
    from trace_pv import agent as ag
    monkeypatch.setenv("TRACE_DATA", str(tiny_aems))
    cli.main(["ingest"])
    fake_reference(tiny_aems / "ref.pkl")
    cli.main(["reference", "--eu", str(tiny_aems / "ref.pkl")])
    cli.main(["baselines", "--cutoff", "2020-12-31", "--horizon", "2"])
    monkeypatch.setattr(ag, "shortlist", lambda scored, per_drug=20, **k: {
        d: g["event"].tolist() for d, g in scored.groupby("drug_key")})

    monkeypatch.setattr(ag, "OllamaClient", lambda *a, **k: FakeOllama([], models=()))
    with pytest.raises(SystemExit, match="ollama pull qwen3:4b"):
        cli.main(["agent", "--backend", "ollama", "--cutoff", "2020-12-31", "--max-drugs", "0"])

    script = [reply(content=json.dumps({"assessments": [assessment("acute kidney injury", 0.6, [])]})),
              reply(tool_calls=[call("get_statistics", event="acute kidney injury")]),
              reply(content="I think it is likely."),        # needs the format-enforced retry
              reply(content=json.dumps({"assessments": [assessment("acute kidney injury", 0.7, [])]}))]
    shared = FakeOllama(script)
    monkeypatch.setattr(ag, "OllamaClient", lambda *a, **k: shared)
    cli.main(["agent", "--backend", "ollama", "--cutoff", "2020-12-31", "--drugs", "spironolactone",
              "--evidence", "tools"])
    run = tiny_aems / "processed" / "baselines_2020-12-31_pt_h2" / "agent_ollama-qwen3-4b_nothink_ctx32768"
    report = json.loads((run / "report.json").read_text())
    assert report["runs"] == 2 and report["errors"] == 0
    assert report["local_model"]["format_retries"] == 1 and report["local_model"]["tool_calls"] == 1
    assert report["local_model"]["events_not_returned"] == 0
    assert shared.payloads[0]["model"] == "qwen3:4b" and not shared.script
    with pytest.raises(SystemExit, match="Not on any shortlist"):
        cli.main(["agent", "--backend", "ollama", "--cutoff", "2020-12-31", "--drugs", "aspirin"])

    # default for a local model: evidence up front, one call per drug and mode
    one = FakeOllama([reply(content=json.dumps({"assessments": [assessment("acute kidney injury", 0.5, [])]}))
                      for _ in range(2)])
    monkeypatch.setattr(ag, "OllamaClient", lambda *a, **k: one)
    cli.main(["agent", "--backend", "ollama", "--cutoff", "2020-12-31", "--drugs", "spironolactone",
              "--num-gpu", "0"])
    run2 = run.parent / "agent_ollama-qwen3-4b_nothink_ctx32768_evidence-up-front_gpu0"
    rep2 = json.loads((run2 / "report.json").read_text())
    assert rep2["runs"] == 2 and rep2["local_model"]["evidence"] == ["none", "prompt"]
    assert "acute kidney injury: " in one.payloads[1]["messages"][1]["content"] and not one.script


def test_evidence_up_front_is_one_enforced_call_with_the_evidence(tmp_path):
    ans = {"assessments": [assessment("rash", 0.6, ["111", "777"]), assessment("nausea", 0.1, [])]}
    fake = FakeOllama([reply(content=json.dumps(ans))])
    out = agent.review_drug("X", ["rash", "nausea", "alopecia"], "2020-12-31", 2, backend(),
                            cfg(evidence="prompt", num_gpu=0), client=fake)
    assert len(fake.payloads) == 1 and out["tool_calls"] == 0 and out["evidence"] == "prompt"
    pl = fake.payloads[0]
    assert "tools" not in pl and "format" in pl
    assert pl["options"]["num_gpu"] == 0 and pl["options"]["num_predict"] == 300 + 300 * 3
    user = pl["messages"][1]["content"]
    assert "headache" in user                                   # what is already on the label
    assert "1. rash: 12 reports" in user and "case ids 111, 222" in user
    assert "3. alopecia: no reports" in user
    assert "given to you below" in pl["messages"][0]["content"]
    assert out["cited_ids"] == 2 and out["cited_ids_not_retrieved"] == 1   # 111 was listed, 777 was not


def test_tool_phase_replies_are_capped_and_cut_replies_counted():
    fake = FakeOllama([dict(reply(content="Okay, let's think..." * 50), done_reason="length"),
                       reply(content=json.dumps({"assessments": [assessment("rash", 0.5, [])]}))])
    out = agent.review_drug("X", ["rash"], "2020-12-31", 2, backend(), cfg(step_tokens=256), client=fake)
    assert fake.payloads[0]["options"]["num_predict"] == 256 and out["replies_cut"] == 1
    assert out["format_retries"] == 1 and out["error"] is None


def test_claude_can_get_the_evidence_up_front_too():
    from tests.test_agent import FakeClient, msg, text
    fake = FakeClient([msg([text({"assessments": [assessment("rash", 0.5, ["111"])]})], "end_turn")])
    out = agent.review_drug("X", ["rash"], "2020-12-31", 2, backend(), agent.AgentConfig(evidence="prompt"),
                            client=fake)
    assert "tools" not in fake.calls[0] and "1. rash: 12 reports" in fake.calls[0]["messages"][0]["content"]
    assert out["cited_ids_not_retrieved"] == 0


def test_brief_lists_pubmed_when_literature_is_on():
    b = backend()
    b.literature = lambda d, e: {"total_hits": 4, "articles": [{"pmid": "321", "title": "Rash after X"}]}
    brief = b.evidence_brief("X", ["rash"])
    assert "PubMed hits 4; PMID 321: Rash after X" in brief and b.seen_pmids == {"321"}


def test_answer_cut_at_the_cap_keeps_its_complete_items():
    full = json.dumps({"assessments": [assessment("rash", 0.6, ["111"]), assessment("nausea", 0.2, [])]})
    cut = full[: full.index('"nausea"') + 20]                  # stops inside the second item
    out, notes = agent.parse_assessments(cut, ["rash", "nausea"])
    assert [a["event"] for a in out] == ["rash"] and notes["truncated_salvaged"] == 1
    assert agent.parse_assessments('{"assessments": [{"event": "ra', ["rash"])[0] is None


def test_batches_share_the_label_prefix_and_merge_into_one_result():
    events = ["rash", "nausea", "cough"]
    fake = FakeOllama([
        reply(content=json.dumps({"assessments": [assessment("rash", 0.6, ["111"]), assessment("nausea", 0.1, [])]}),
              p=900, g=300),
        reply(content="garbage"),                                   # second batch fails to parse
    ])
    out = agent.review_drug("X", events, "2020-12-31", 2, backend(), cfg(evidence="prompt", batch_size=2),
                            client=fake)
    assert len(fake.payloads) == 2 and out["batches"] == 2
    u1, u2 = (p["messages"][1]["content"] for p in fake.payloads)
    prefix = "Drug: X\n\nEvents already on the EU label (1): headache\n\n"
    assert u1.startswith(prefix) and u2.startswith(prefix)
    assert "- cough" in u2 and "- rash" not in u2 and "1. cough: 30 reports" in u2
    enum1 = fake.payloads[0]["format"]["properties"]["assessments"]["items"]["properties"]["event"]["enum"]
    assert enum1 == ["rash", "nausea"] and fake.payloads[1]["options"]["num_predict"] == 300 + 300 * 1
    assert [a["event"] for a in out["assessments"]] == ["rash", "nausea"]
    assert out["error"] == "batch 2: unparseable output" and out["cited_ids_not_retrieved"] == 0
    assert out["usage"]["input_tokens"] == 1400 and out["max_context_tokens"] == 1200


def test_batching_leaves_the_tool_loop_alone():
    fake = FakeOllama([reply(content=json.dumps({"assessments": [assessment("rash", 0.5, [])]}))])
    out = agent.review_drug("X", ["rash", "nausea"], "2020-12-31", 2, backend(), cfg(batch_size=1), client=fake)
    assert len(fake.payloads) == 1 and "tools" in fake.payloads[0] and "batches" not in out


def test_no_data_control_can_be_batched_for_claude_too():
    from tests.test_agent import FakeClient, msg, text
    fake = FakeClient([msg([text({"assessments": [assessment(e, 0.2, [])]})], "end_turn") for e in ("rash", "nausea")])
    out = agent.review_drug("X", ["rash", "nausea"], "2020-12-31", 2, None,
                            agent.AgentConfig(no_data=True, batch_size=1), client=fake)
    assert len(fake.calls) == 2 and out["batches"] == 2 and len(out["assessments"]) == 2 and out["error"] is None


def cut(content):
    return dict(reply(content=content), done_reason="length")


def test_events_lost_to_a_cut_answer_are_asked_again():
    full = json.dumps({"assessments": [assessment("rash", 0.6, []), assessment("nausea", 0.2, [])]})
    fake = FakeOllama([
        cut(full[: full.index('"nausea"') + 10]),                   # rash survives, nausea and cough lost
        reply(content=json.dumps({"assessments": [assessment("nausea", 0.3, []), assessment("cough", 0.1, [])]})),
    ])
    out = agent.review_drug("X", ["rash", "nausea", "cough"], "2020-12-31", 2, backend(), cfg(evidence="prompt"),
                            client=fake)
    assert [a["event"] for a in out["assessments"]] == ["rash", "nausea", "cough"]
    assert out["recovered_events"] == 2 and out["recovery_calls"] == 1 and out["error"] is None
    assert out["replies_cut"] == 1 and out["truncated_salvaged"] == 1
    second = fake.payloads[1]["messages"][1]["content"]
    assert "- nausea" in second and "- cough" in second and "- rash" not in second


def test_nothing_salvaged_is_asked_again_in_halves_and_depth_is_limited():
    ev = ["rash", "nausea", "cough", "alopecia"]
    fake = FakeOllama([cut('{"assessments": [{"event": "ra'),     # nothing usable
                       cut('{"assessments": [{"event": "ra'),     # first half cut again
                       cut('{"assessments": [{"event": "ra'),     # its halves are cut too: depth limit
                       cut('{"assessments": [{"event": "na'),
                       reply(content=json.dumps({"assessments": [assessment("cough", 0.2, []),
                                                                 assessment("alopecia", 0.1, [])]}))])
    out = agent.review_drug("X", ev, "2020-12-31", 2, backend(), cfg(evidence="prompt"), client=fake)
    assert not fake.script and [a["event"] for a in out["assessments"]] == ["cough", "alopecia"]
    assert out["recovered_events"] == 2 and out["recovery_calls"] == 4
    assert out["error"] == "answer cut off; no answer for: rash, nausea"
    assert out["first_try_error"].startswith("unparseable")


def test_local_schema_limits_cited_ids():
    props = agent.output_schema(["rash"])["properties"]["assessments"]["items"]["properties"]
    assert props["evidence_case_ids"]["maxItems"] == 3 and props["evidence_pmids"]["maxItems"] == 3
    assert "maxItems" not in json.dumps(agent.OUTPUT_SCHEMA)      # Claude's schema is unchanged


def test_stratified_drug_sample_is_seeded_and_recorded():
    lists = {f"D{i}": ["rash", "nausea"] for i in range(10)}
    cand = pd.DataFrame([(f"D{i}", e, int(i < 3 and e == "rash")) for i in range(10) for e in ("rash", "nausea")],
                        columns=["drug_key", "event", "label"])
    picked, info = cli.sample_drugs(lists, cand, n=5, n_positive=2, seed=1)
    assert len(picked) == 5 and info["with_positive"] == 2 and info["without_positive"] == 3
    assert sum(d in {"D0", "D1", "D2"} for d in picked) == 2 and info["positives"] == 2
    assert info["population_with_positive"] == 3 and info["population_without_positive"] == 7
    assert cli.sample_drugs(lists, cand, n=5, n_positive=2, seed=1)[0] == picked      # same seed, same drugs
    many, info = cli.sample_drugs(lists, cand, n=5, n_positive=9, seed=1)            # asks for more than exist
    assert info["with_positive"] == 3 and len(many) == 5
