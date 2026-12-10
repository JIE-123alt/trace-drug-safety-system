from tests.test_agent import FakeClient, assessment, backend, msg, text, tool_use
from trace_pv import agent
from trace_pv.literature import PubMedSearch


class FakePubMed:
    def __init__(self):
        self.urls = []

    def __call__(self, url):
        self.urls.append(url)
        if "esearch" in url:
            return {"esearchresult": {"count": "3", "idlist": ["1", "2", "3"]}}

        def hist(d):
            return [{"pubstatus": "pubmed", "date": d}, {"pubstatus": "entrez", "date": d}]

        return {"result": {
            "1": {"title": "Case report", "fulljournalname": "J", "pubdate": "2019",
                  "history": hist("2019/05/01 00:00"), "pubtype": ["Case Reports"]},
            "2": {"title": "Too late", "fulljournalname": "J", "pubdate": "2020", "history": hist("2021/02/01 00:00")},
            "3": {"title": "No indexing date", "fulljournalname": "J", "pubdate": "2018", "history": []},
        }}


def test_search_caps_at_cutoff_and_caches(tmp_path):
    fake = FakePubMed()
    s = PubMedSearch(tmp_path, fetch=fake, min_interval=0)
    out = s.search("ATORVASTATIN", "erectile dysfunction", "2020-12-31")
    assert [a["pmid"] for a in out["articles"]] == ["1"]   # later and undated records dropped
    assert "datetype=edat" in fake.urls[0] and "maxdate=2020%2F12%2F31" in fake.urls[0]
    assert out["total_hits"] == 3
    s.search("ATORVASTATIN", "erectile dysfunction", "2020-12-31")
    assert len(fake.urls) == 2  # second call served from the cache


def test_ncbi_key_never_written_to_cache(tmp_path, monkeypatch):
    token = "dummy-ncbi-token-for-test"
    monkeypatch.setenv("NCBI_API_KEY", token)
    fake = FakePubMed()
    PubMedSearch(tmp_path, fetch=fake, min_interval=0).search("X", "rash", "2020-01-01")
    assert token in fake.urls[0]
    assert not any(token in p.read_text() or token in p.name for p in tmp_path.iterdir())


def test_agent_literature_tool_and_pmid_citation_check(tmp_path):
    b = backend()
    b.literature = lambda d, e: PubMedSearch(tmp_path, fetch=FakePubMed(), min_interval=0).search(d, e, "2020-12-31")
    a = assessment("rash", 0.5, [])
    a["evidence_pmids"] = ["1", "2"]          # "2" was filtered out, so it was never retrieved
    fake = FakeClient([msg([tool_use(1, "search_literature", {"event": "rash"})], "tool_use"),
                       msg([text({"assessments": [a]})], "end_turn")])
    out = agent.review_drug("X", ["rash"], "2020-12-31", 2, b, agent.AgentConfig(), client=fake)
    assert any(t["name"] == "search_literature" for t in fake.calls[0]["tools"])
    assert out["cited_pmids"] == 2 and out["cited_pmids_not_retrieved"] == 1


def test_literature_tool_hidden_when_not_configured():
    assert all(t["name"] != "search_literature" for t in backend().tools())
