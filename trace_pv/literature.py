"""PubMed search, capped at the cutoff date, for the agent's literature tool.

Leakage rule: an article counts as available at the cutoff only if PubMed
had indexed it by then. We filter on the Entrez date (when the record was
added to PubMed), not the publication date, because a paper can carry an
earlier print date than the day it became findable. Results are filtered a
second time on the returned dates, so a search-side mistake cannot leak a
later paper into a run.

Every response is cached on disk, so re-running an evaluation sends no new
requests and returns exactly the same articles. NCBI asks for at most three
requests a second without an API key; set NCBI_API_KEY to raise that.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"


def _http_get(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "trace-pv research client"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


@dataclass
class PubMedSearch:
    cache_dir: Path
    fetch: Callable[[str], dict] = _http_get   # swapped for a fake in tests
    max_results: int = 8
    min_interval: float = 0.34                  # seconds between live requests
    _last: float = field(default=0.0, repr=False)

    def _get(self, endpoint: str, params: dict) -> dict:
        # Cache on the request without the API key, so the key never lands on disk.
        cache_key = hashlib.sha256(urllib.parse.urlencode(sorted(params.items())).encode()
                                   + endpoint.encode()).hexdigest()[:24]
        key = os.environ.get("NCBI_API_KEY")
        url = EUTILS + endpoint + "?" + urllib.parse.urlencode({**params, **({"api_key": key} if key else {})})
        path = self.cache_dir / f"{cache_key}.json"
        if path.exists():
            return json.loads(path.read_text())
        wait = self.min_interval - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        data = self.fetch(url)
        self._last = time.time()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return data

    def search(self, drug: str, event: str, cutoff: str) -> dict:
        """Articles mentioning both the drug and the event, indexed by cutoff.

        drug and event are plain text (the TRACE keys); cutoff is YYYY-MM-DD.
        Returns the total hit count and the top articles by relevance."""
        cut = pd.Timestamp(cutoff)
        term = f'("{drug.lower()}"[tiab]) AND ("{event.lower()}"[tiab])'
        found = self._get("esearch.fcgi", {
            "db": "pubmed", "term": term, "retmode": "json", "retmax": self.max_results,
            "sort": "relevance", "datetype": "edat",
            "mindate": "1800/01/01", "maxdate": cut.strftime("%Y/%m/%d"),
        })["esearchresult"]
        ids = found.get("idlist", [])
        articles = []
        if ids:
            summ = self._get("esummary.fcgi", {"db": "pubmed", "id": ",".join(ids), "retmode": "json"})["result"]
            for pmid in ids:
                r = summ.get(pmid, {})
                entrez = next((h.get("date") for h in r.get("history", []) if h.get("pubstatus") == "entrez"), None)
                entrez_ts = pd.to_datetime(entrez, errors="coerce")
                if entrez_ts is pd.NaT or pd.isna(entrez_ts) or entrez_ts.normalize() > cut:
                    continue  # second guard against leakage
                articles.append({
                    "pmid": pmid, "title": r.get("title", ""), "journal": r.get("fulljournalname", ""),
                    "pubdate": r.get("pubdate", ""), "indexed": str(entrez_ts.date()),
                    "types": r.get("pubtype", []),
                })
        return {"query": term, "indexed_by": str(cut.date()), "total_hits": int(found.get("count", 0)),
                "articles": articles}
