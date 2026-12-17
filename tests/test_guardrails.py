"""Guardrails added after the frozen results: statistics check and emergency stop.
Both only count or stop; neither changes an answer the agent gives."""
import json

import pytest

from tests.test_agent import FakeClient, assessment, backend, msg, text, tool_use
from tests.test_agent_ollama import FakeOllama, reply
from trace_pv import agent, cli

STATS = {"rash": {"a": 12, "eb05": 3.214, "ebgm": 4.0, "ic025": 0.8, "ic": 1.2, "prr": 5.0, "ror": 5.5,
                  "prr_chi2": 30.0}}


def used(*entries, event="Rash"):
    return [{"event": event, "statistics_used": list(entries)}]


def test_named_statistics_must_have_been_retrieved():
    out = agent.check_statistics(used("EB05", "BCPNN IC025", "PRR (Evans)", "IC025>0", "ROR 95% CI"), STATS)
    assert out == {"stats_cited": 5, "stats_not_retrieved": 0, "stats_value_mismatch": 0}
    # a name the tools never return, and an event whose statistics were never fetched
    assert agent.check_statistics(used("signals met"), STATS)["stats_not_retrieved"] == 1
    assert agent.check_statistics(used("EB05", event="nausea"), STATS)["stats_not_retrieved"] == 1
    assert agent.check_statistics(used("EB05"), {})["stats_not_retrieved"] == 1


def test_quoted_values_must_match_allowing_rounding():
    ok = agent.check_statistics(used("EB05 3.2", "eb05=3", "reports 12", "EBGM: 4", "IC025 0.8"), STATS)
    assert ok["stats_value_mismatch"] == 0
    bad = agent.check_statistics(used("PRR 9.0", "EB05 2.1 and EBGM 4.0", "reports 40"), STATS)
    assert bad == {"stats_cited": 3, "stats_not_retrieved": 0, "stats_value_mismatch": 3}


def test_full_run_counts_statistics_only_for_events_it_fetched():
    final = {"assessments": [assessment("rash", 0.7, ["111"]), assessment("nausea", 0.1, [], True)]}
    fake = FakeClient([msg([tool_use(1, "get_statistics", {"event": "rash"})], "tool_use"),
                       msg([text(final)], "end_turn")])
    out = agent.review_drug("X", ["rash", "nausea"], "2020-12-31", 2, backend(), agent.AgentConfig(), client=fake)
    # both cite "eb05"; only rash's statistics were retrieved
    assert out["stats_cited"] == 2 and out["stats_not_retrieved"] == 1 and out["stats_value_mismatch"] == 0
    assert [a["confidence"] for a in out["assessments"]] == [0.7, 0.1]   # answers unchanged


def test_evidence_up_front_counts_as_retrieved_and_no_data_never_does():
    ans = {"assessments": [assessment("rash", 0.6, []), assessment("nausea", 0.1, [])]}
    up = agent.review_drug("X", ["rash", "nausea"], "2020-12-31", 2, backend(),
                           agent.AgentConfig(backend="ollama", evidence="prompt"),
                           client=FakeOllama([reply(content=json.dumps(ans))]))
    assert up["stats_cited"] == 2 and up["stats_not_retrieved"] == 0
    nd = agent.review_drug("X", ["rash"], "2020-12-31", 2, None, agent.AgentConfig(no_data=True),
                           client=FakeClient([msg([text({"assessments": [assessment("rash", 0.3, [])]})], "end_turn")]))
    assert nd["stats_cited"] == 1 and nd["stats_not_retrieved"] == 1


def test_seen_statistics_reset_between_drugs():
    b = backend()
    b.get_statistics("X", "rash")
    b.reset_seen()
    assert b.seen_stats == {} and b.seen_case_ids == set()


def test_run_limits(tmp_path):
    assert agent.RunLimits().reason_to_stop(10**9, 10**6) is None          # no caps by default
    lim = agent.RunLimits(max_tokens=1000, max_minutes=30, stop_file=tmp_path / "STOP")
    assert lim.reason_to_stop(999, 29.9) is None
    assert "token budget" in lim.reason_to_stop(1000, 0)
    assert "time budget" in lim.reason_to_stop(0, 30)
    (tmp_path / "STOP").touch()
    assert "stop file" in lim.reason_to_stop(0, 0)
    assert agent.tokens_spent({"usage": {"input_tokens": 500, "output_tokens": 40}}) == 540


def test_agent_command_stops_on_budget_and_stop_file(tiny_aems, monkeypatch):
    from tests.test_end_to_end import fake_reference
    monkeypatch.setenv("TRACE_DATA", str(tiny_aems))
    cli.main(["ingest"])
    fake_reference(tiny_aems / "ref.pkl")
    cli.main(["reference", "--eu", str(tiny_aems / "ref.pkl")])
    cli.main(["baselines", "--cutoff", "2020-12-31", "--horizon", "2"])
    monkeypatch.setattr(agent, "shortlist", lambda scored, per_drug=20, **k: {
        d: g["event"].tolist() for d, g in scored.groupby("drug_key")})
    ans = lambda: reply(content=json.dumps({"assessments": [assessment("acute kidney injury", 0.5, [])]}))
    fake = FakeOllama([ans() for _ in range(10)])
    monkeypatch.setattr(agent, "OllamaClient", lambda *a, **k: fake)
    base = ["agent", "--backend", "ollama", "--cutoff", "2020-12-31", "--drugs", "spironolactone"]

    cli.main(base + ["--max-tokens", "100"])        # one review spends 540 tokens, so the second never starts
    run = tiny_aems / "processed" / "baselines_2020-12-31_pt_h2" / "agent_ollama-qwen3-4b_nothink_ctx32768_evidence-up-front"
    stops = [json.loads(l) for l in (run / "stops.jsonl").read_text().splitlines()]
    assert len(fake.payloads) == 1 and "token budget" in stops[0]["reason"]
    assert stops[0]["not_reviewed"] == [["full", "SPIRONOLACTONE"]]
    report = json.loads((run / "report.json").read_text())
    assert report["runs"] == 1 and report["emergency_stops"]["count"] == 1
    assert report["stats_cited"] == 1 and report["stats_not_retrieved"] == 1   # the no-data review cited eb05

    (run / "STOP").touch()
    with pytest.raises(SystemExit, match="delete it to run again"):
        cli.main(base)
    (run / "STOP").unlink()
    cli.main(base)                                   # resumes: only the unfinished review runs
    assert len(fake.payloads) == 2
    assert json.loads((run / "report.json").read_text())["runs"] == 2
