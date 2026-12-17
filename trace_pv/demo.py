"""A one-file demo screen for a finished agent run, for the viva.

`python -m trace_pv.cli demo` turns the saved outputs of an agent run into a
single HTML page (demo.html, in the run folder) that opens in any browser,
offline, with no server and no extra packages. Pick a drug and the page shows:

* TRACE's candidate harms for that drug, ranked by its confidence, with the
  harms it abstained on listed separately with its reason;
* for each harm, the report count and disproportionality statistics it was
  shown, its rationale, and the source reports it cited, each checked against
  the reports actually on file (drug and event on the report, received by the
  cutoff). A cited id that is not on file is shown as unverified;
* the no-data control on the same list, to show what the model says from
  memory alone;
* a switch that reveals what happened next (whether the EU added the harm to
  the label within the horizon), hidden by default so the list can first be
  read as a reviewer would have seen it on the cutoff date;
* the run's headline numbers (metrics.csv, report.json), including the
  negative ones, so the screen never shows more than the evaluation supports.

The page is built only from files the run already wrote. Nothing is
re-scored and no model is called.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

STAT_COLS = ["a", "n_drug", "n_event", "eb05", "ebgm", "prr", "ror_lower", "ic025", "learned",
             "prr_signal", "ror_signal", "ic_signal", "eb_signal", "label", "date_added"]
SIGNALS = (("PRR (Evans)", "prr_signal"), ("ROR lower>1", "ror_signal"),
           ("IC025>0", "ic_signal"), ("EB05>=2", "eb_signal"))
RECORD_COLS = ["caseid", "init_fda_dt", "reporter_country", "occp_cod", "sex", "age", "age_cod"]
REPORTER = {"MD": "physician", "PH": "pharmacist", "OT": "other health professional",
            "LW": "lawyer", "CN": "consumer", "HP": "health professional"}
METHOD_NAMES = {"agent_full": "TRACE agent (with evidence)", "agent_no_data": "No-data control (memory only)",
                "eb05_same_shortlist": "EB05 (classical baseline)", "learned_same_shortlist": "Learned ranker"}


def _num(x, nd=3):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, nd) if math.isfinite(x) else None


def _date(x) -> str | None:
    if x is None or (isinstance(x, float) and math.isnan(x)) or x is pd.NaT:
        return None
    s = str(x).strip()
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:]}"
    try:
        return str(pd.Timestamp(s).date())
    except (ValueError, TypeError):
        return s or None


def _record(r: dict) -> dict:
    age = str(r.get("age") or "").strip()
    unit = {"YR": "y", "MON": "mo", "WK": "wk", "DY": "d", "DEC": "decades"}.get(str(r.get("age_cod") or ""), "")
    occ = str(r.get("occp_cod") or "").strip()
    return {"received": _date(r.get("init_fda_dt")),
            "country": str(r.get("reporter_country") or "").strip() or None,
            "reporter": REPORTER.get(occ, occ or None),
            "sex": {"F": "female", "M": "male"}.get(str(r.get("sex") or ""), None),
            "age": f"{age} {unit}".strip() if age and age.lower() != "nan" else None}


def load_results(run_dir: Path) -> list[dict]:
    path = run_dir / "results.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} is missing: is this an agent run folder?")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_meta(run_dir: Path) -> dict:
    base = run_dir.parent
    meta = {"run": run_dir.name, "base": base.name}
    if (base / "audit.json").exists():
        audit = json.loads((base / "audit.json").read_text(encoding="utf-8"))
        meta["cutoff"] = str(audit.get("cutoff", ""))[:10]
        meta["horizon_years"] = audit.get("horizon_years")
        meta["split"] = audit.get("split")
    if (run_dir / "report.json").exists():
        meta["report"] = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    if (run_dir / "sample.json").exists():
        s = json.loads((run_dir / "sample.json").read_text(encoding="utf-8"))
        meta["sample"] = {k: s.get(k) for k in ("seed", "with_positive", "without_positive", "positives", "note")}
    if (run_dir / "metrics.csv").exists():
        m = pd.read_csv(run_dir / "metrics.csv")
        meta["metrics"] = [{"method": METHOD_NAMES.get(r["method"], r["method"]), "key": r["method"],
                            "n": int(r["n"]), "n_pos": int(r["n_pos"]),
                            "auroc": _num(r.get("auroc")), "ap": _num(r.get("average_precision"))}
                           for r in m.to_dict(orient="records")]
    return meta


def build_demo_data(run_dir: Path, scored: pd.DataFrame, records: pd.DataFrame | None = None,
                    label: pd.DataFrame | None = None) -> dict:
    """Everything the page shows, as one JSON-able dict.

    scored: the base folder's scored_candidates (only the run's drugs needed).
    records: source reports per pair (counts.case_records_for_pairs), or None
             when the report tables are not on this machine; then citations
             are shown as not checked rather than guessed.
    label: EU label events at the cutoff (drug_key, event), or None."""
    results = load_results(run_dir)
    meta = run_meta(run_dir)
    drugs = sorted({r["drug"] for r in results})
    have = [c for c in STAT_COLS if c in scored.columns]
    st = scored[scored["drug_key"].isin(drugs)][["drug_key", "event", *have]].copy()
    st["event"] = st["event"].str.strip().str.lower()
    st = st.drop_duplicates(["drug_key", "event"]).set_index(["drug_key", "event"])
    recs = {}
    if records is not None and len(records):
        r = records.copy()
        r["event"] = r["event"].str.strip().str.lower()
        r["caseid"] = r["caseid"].astype(str)
        for (d, e), g in r.groupby(["drug_key", "event"], sort=False):
            recs[(d, e)] = g[[c for c in RECORD_COLS if c in g.columns]].to_dict(orient="records")
    out = {"meta": meta, "cases_checked": records is not None, "drugs": []}
    for d in drugs:
        runs = {r["mode"]: r for r in results if r["drug"] == d}
        shortlist = next((r.get("shortlist") for r in runs.values() if r.get("shortlist")), None)
        if not shortlist:
            shortlist = sorted({a["event"] for r in runs.values() for a in (r.get("assessments") or [])})
        shortlist = [e.strip().lower() for e in shortlist]
        events = {}
        for e in shortlist:
            row = st.loc[(d, e)] if (d, e) in st.index else None
            info = {"event": e}
            if row is not None:
                info.update({k: _num(row[k]) for k in ("a", "n_drug", "eb05", "ebgm", "prr", "ror_lower",
                                                       "ic025", "learned") if k in row.index})
                if info.get("a") is not None:
                    info["a"] = int(info["a"])
                info["signals"] = [n for n, c in SIGNALS if c in row.index and bool(row[c])]
                pos = "label" in row.index and int(row["label"]) == 1
                info["outcome"] = {"labelled": pos, "date": _date(row.get("date_added")) if pos else None}
            pair_recs = recs.get((d, e), [])
            info["reports_on_file"] = len(pair_recs)
            info["first_reports"] = [dict(_record(x), caseid=str(x["caseid"])) for x in pair_recs[:5]]
            events[e] = info
        for col, key in (("eb05", "rank_eb05"), ("learned", "rank_learned")):
            vals = sorted((v[col] for v in events.values() if v.get(col) is not None), reverse=True)
            for v in events.values():
                if v.get(col) is not None:
                    v[key] = vals.index(v[col]) + 1
        modes = {}
        for mode, res in runs.items():
            items = []
            for a in res.get("assessments") or []:
                e = str(a.get("event", "")).strip().lower()
                on_file = {str(x["caseid"]): x for x in recs.get((d, e), [])}
                cited = []
                for cid in a.get("evidence_case_ids") or []:
                    cid = str(cid)
                    c = {"caseid": cid, "on_file": (cid in on_file) if records is not None else None}
                    if cid in on_file:
                        c.update(_record(on_file[cid]))
                    cited.append(c)
                items.append({"event": e, "confidence": _num(a.get("confidence"), 2),
                              "abstain": bool(a.get("abstain")), "abstain_reason": a.get("abstain_reason") or "",
                              "rationale": a.get("rationale") or "", "cited": cited,
                              "pmids": [str(p) for p in a.get("evidence_pmids") or []]})
            ranked = sorted([i for i in items if not i["abstain"]],
                            key=lambda i: -(i["confidence"] if i["confidence"] is not None else -1))
            for n, i in enumerate(ranked, 1):
                i["rank"] = n
            modes[mode] = {"ranked": ranked, "abstained": [i for i in items if i["abstain"]],
                           "model": res.get("model"), "error": res.get("error"),
                           "minutes": _num((res.get("usage") or {}).get("seconds", 0) / 60, 1),
                           "cited_ids_not_retrieved": res.get("cited_ids_not_retrieved")}
        on_label = []
        if label is not None and len(label):
            on_label = sorted(label.loc[label["drug_key"] == d, "event"].astype(str).str.lower().unique())
        out["drugs"].append({"drug": d, "events": events, "modes": modes, "on_label": on_label,
                             "n_harms": sum(1 for v in events.values() if (v.get("outcome") or {}).get("labelled"))})
    return out


def render_html(data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return TEMPLATE.replace("__DATA__", payload)


def write_demo(run_dir: Path, data: dict) -> Path:
    path = run_dir / "demo.html"
    path.write_text(render_html(data), encoding="utf-8")
    return path


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TRACE demo</title>
<style>
:root{--ink:#1d2430;--muted:#5b6575;--line:#dde2ea;--bg:#f6f7f9;--card:#fff;--accent:#1f5fa8;
--ok:#1e7a46;--okbg:#e6f4ec;--warn:#9a5b00;--warnbg:#fdf3e2;--bad:#b3261e;--badbg:#fbe9e7;--bar:#3d7bd1}
*{box-sizing:border-box}
body{margin:0;font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--ink);background:var(--bg)}
header{background:var(--card);border-bottom:1px solid var(--line);padding:16px 24px}
header h1{margin:0;font-size:20px}
header p{margin:2px 0 0;color:var(--muted);font-size:13px}
main{max-width:1180px;margin:0 auto;padding:20px 24px 60px}
.notice{background:var(--warnbg);border:1px solid #f0d9b0;color:#5c3b00;border-radius:8px;padding:10px 14px;font-size:13px;margin-bottom:16px}
.controls{display:flex;flex-wrap:wrap;gap:16px;align-items:end;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin-bottom:16px}
.controls label{display:flex;flex-direction:column;font-size:12px;color:var(--muted);gap:4px}
select{font:inherit;padding:6px 8px;border:1px solid var(--line);border-radius:6px;min-width:320px;background:#fff}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:6px;overflow:hidden}
.seg button{font:inherit;font-size:13px;border:0;background:#fff;padding:6px 12px;cursor:pointer;color:var(--ink)}
.seg button[aria-pressed=true]{background:var(--accent);color:#fff}
.toggle{flex-direction:row!important;align-items:center;gap:8px!important;font-size:14px!important;color:var(--ink)!important;cursor:pointer}
.grid{display:grid;grid-template-columns:1fr 300px;gap:16px}
@media(max-width:900px){.grid{grid-template-columns:1fr}select{min-width:0;width:100%}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin-bottom:16px}
.card h2{font-size:15px;margin:0 0 8px}
.card h3{font-size:13px;margin:12px 0 6px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.small{font-size:12px;color:var(--muted)}
table{border-collapse:collapse;width:100%}
th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top;font-size:14px}
th{font-size:12px;color:var(--muted);font-weight:600}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
tr.harm{cursor:pointer}
tr.harm:hover td{background:#f8fafc}
tr.harm:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
.conf{display:flex;align-items:center;gap:8px;min-width:120px}
.conf .track{flex:1;height:8px;background:#edf0f5;border-radius:4px;overflow:hidden}
.conf .fill{height:100%;background:var(--bar)}
.conf span{font-variant-numeric:tabular-nums;width:34px;text-align:right}
.badge{display:inline-block;font-size:11px;padding:1px 7px;border-radius:10px;border:1px solid var(--line);color:var(--muted);margin:1px 2px 1px 0;white-space:nowrap}
.badge.ok{background:var(--okbg);color:var(--ok);border-color:#bfe3cc}
.badge.bad{background:var(--badbg);color:var(--bad);border-color:#f2c4bf}
.badge.warn{background:var(--warnbg);color:var(--warn);border-color:#f0d9b0}
.badge.strong{color:var(--accent);border-color:#b9cfee;background:#eef4fc}
.outcome{display:none}
body.reveal tr.pos td{background:var(--okbg)}
body.reveal .outcome{display:table-cell}
tr.detail td{background:#fafbfd;font-size:13px}
.detail dl{display:grid;grid-template-columns:150px 1fr;gap:4px 12px;margin:0}
.detail dt{color:var(--muted)}
.detail dd{margin:0}
.cases td,.cases th{font-size:12px;padding:4px 6px}
ul.plain{margin:0;padding-left:18px}
.empty{color:var(--muted);font-style:italic;padding:8px 0}
</style>
</head>
<body>
<header>
  <h1>TRACE: Traceable Ranking of Adverse Candidate Events</h1>
  <p id="sub"></p>
</header>
<main>
  <div class="notice"><strong>Research prototype.</strong> TRACE ranks hypotheses for a human safety reviewer. It is not clinical advice and does not claim any drug-harm pair is causal. Spontaneous reports cannot show how often a harm happens.</div>
  <div class="controls">
    <label>Drug<select id="drug"></select></label>
    <label>Who ranked the list
      <span class="seg" role="group" aria-label="Mode">
        <button type="button" data-mode="full" aria-pressed="true">TRACE with evidence</button>
        <button type="button" data-mode="no_data" aria-pressed="false">No-data control</button>
      </span>
    </label>
    <label class="toggle"><input type="checkbox" id="reveal"> Show what happened next</label>
  </div>
  <div class="grid">
    <div>
      <div class="card">
        <h2 id="title"></h2>
        <p class="small" id="modeNote"></p>
        <table>
          <thead><tr><th>#</th><th>Candidate harm</th><th>Confidence</th><th class="num">Reports</th><th class="num">EB05</th><th title="PRR (Evans), ROR lower>1, IC025>0, EB05>=2">Signals met</th><th>Cited reports</th><th class="outcome">Next <span id="hz"></span></th></tr></thead>
          <tbody id="ranked"></tbody>
        </table>
        <h3>Abstained</h3>
        <table><tbody id="abstained"></tbody></table>
      </div>
    </div>
    <aside>
      <div class="card" id="drugCard"></div>
      <div class="card" id="runCard"></div>
    </aside>
  </div>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const M = D.meta;
let mode = "full";
const $ = (id) => document.getElementById(id);
function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") e.className = v; else if (k === "text") e.textContent = v; else e.setAttribute(k, v);
  }
  for (const k of kids) if (k != null) e.append(k);
  return e;
}
const fmt = (x, nd = 2) => (x == null ? "–" : Number(x).toFixed(nd));
const hz = M.horizon_years ? `${M.horizon_years} y` : "";

$("sub").textContent = `Reports up to ${M.cutoff || "?"} · harms scored against EU label changes in the next ${hz || "?"}` +
  (M.split ? ` · ${M.split} set` : "") + ` · run: ${M.run}`;
$("hz").textContent = hz ? `(${hz})` : "";

for (const d of D.drugs) {
  const o = el("option", {value: d.drug, text: d.drug});
  $("drug").append(o);
}
const fromHash = decodeURIComponent((location.hash.match(/drug=([^&]+)/) || [])[1] || "");
if (fromHash && D.drugs.some((d) => d.drug === fromHash)) $("drug").value = fromHash;

document.querySelectorAll(".seg button").forEach((b) => b.addEventListener("click", () => {
  mode = b.dataset.mode;
  document.querySelectorAll(".seg button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
  render();
}));
$("drug").addEventListener("change", () => { location.hash = "drug=" + encodeURIComponent($("drug").value); render(); });
$("reveal").addEventListener("change", (e) => { document.body.classList.toggle("reveal", e.target.checked); render(); });

function confBar(c) {
  const w = c == null ? 0 : Math.max(0, Math.min(1, c)) * 100;
  return el("div", {class: "conf"}, el("div", {class: "track"}, el("div", {class: "fill", style: `width:${w}%`})),
            el("span", {text: fmt(c)}));
}
function citeBadges(item) {
  const td = el("td");
  if (!item.cited.length) { td.append(el("span", {class: "small", text: "–"})); return td; }
  const ok = item.cited.filter((c) => c.on_file === true).length;
  const bad = item.cited.filter((c) => c.on_file === false).length;
  if (D.cases_checked) {
    if (ok) td.append(el("span", {class: "badge ok", text: `${ok} on file`}));
    if (bad) td.append(el("span", {class: "badge bad", text: `${bad} not found`}));
  } else td.append(el("span", {class: "badge", text: `${item.cited.length} cited`}));
  return td;
}
function signalCell(ev) {
  const s = (ev && ev.signals) || [];
  const b = el("span", {class: "badge" + (s.length >= 3 ? " strong" : ""), text: `${s.length} of 4`});
  b.title = s.length ? s.join(", ") : "no classical signal met";
  return el("td", {}, b);
}
function outcomeCell(ev) {
  const o = (ev && ev.outcome) || {};
  if (o.labelled) return el("td", {class: "outcome"}, el("span", {class: "badge ok", text: `labelled ${o.date || ""}`}));
  return el("td", {class: "outcome"}, el("span", {class: "small", text: "not labelled"}));
}
function detailRow(item, ev, cols) {
  const dl = el("dl");
  const add = (k, v) => { dl.append(el("dt", {text: k}), el("dd", {}, v)); };
  add("Rationale", item.rationale || "–");
  if (item.abstain) add("Why it abstained", item.abstain_reason || "no reason given");
  if (ev) {
    add("Statistics shown", `${ev.a ?? "–"} reports of ${ev.n_drug ?? "–"} for this drug · EB05 ${fmt(ev.eb05)} · EBGM ${fmt(ev.ebgm)} · PRR ${fmt(ev.prr)} · ROR lower ${fmt(ev.ror_lower)} · IC025 ${fmt(ev.ic025)}`);
    add("Other rankers", `rank ${ev.rank_eb05 ?? "–"} by EB05 · rank ${ev.rank_learned ?? "–"} by the learned ranker (of ${Object.keys(curDrug().events).length})`);
  }
  if (item.cited.length) {
    const t = el("table", {class: "cases"}, el("thead", {}, el("tr", {}, ...["Case id", "Check", "Received", "Country", "Reporter", "Sex", "Age"].map((h) => el("th", {text: h})))));
    const tb = el("tbody");
    for (const c of item.cited) {
      const chk = c.on_file === true ? el("span", {class: "badge ok", text: "on file"})
        : c.on_file === false ? el("span", {class: "badge bad", text: "not found for this drug and event"})
        : el("span", {class: "badge", text: "not checked"});
      const idCell = el("td", {text: c.caseid.length > 24 ? c.caseid.slice(0, 24) + "…" : c.caseid});
      if (c.caseid.length > 24) idCell.title = c.caseid;
      tb.append(el("tr", {}, idCell, el("td", {}, chk), el("td", {text: c.received || "–"}),
        el("td", {text: c.country || "–"}), el("td", {text: c.reporter || "–"}), el("td", {text: c.sex || "–"}), el("td", {text: c.age || "–"})));
    }
    t.append(tb);
    add("Cited source reports", t);
  }
  if (ev && ev.reports_on_file) add("Reports on file", `${ev.reports_on_file}${ev.reports_on_file >= 50 ? "+" : ""} source reports with this drug and event by the cutoff (earliest ${ev.first_reports[0]?.received || "?"})`);
  if (item.pmids && item.pmids.length) add("PubMed ids", item.pmids.join(", "));
  return el("tr", {class: "detail", hidden: ""}, el("td", {colspan: String(cols)}, el("div", {class: "detail"}, dl)));
}
function curDrug() { return D.drugs.find((d) => d.drug === $("drug").value) || D.drugs[0]; }

function render() {
  const d = curDrug();
  const m = d.modes[mode];
  $("title").textContent = d.drug;
  $("modeNote").textContent = mode === "full"
    ? "TRACE saw the report counts, disproportionality statistics, report details and the EU label as of the cutoff, and had to cite source reports. Click a row for the evidence."
    : "Same drug, same candidate list, no data at all. Whatever this ranking gets right came from the model's memory, so it is the check on memorisation.";
  const rk = $("ranked"), ab = $("abstained");
  rk.replaceChildren(); ab.replaceChildren();
  if (!m) { rk.append(el("tr", {}, el("td", {colspan: "8", class: "empty", text: "This mode was not run for this drug."}))); }
  else {
    if (m.error) rk.append(el("tr", {}, el("td", {colspan: "8", class: "empty", text: "Run error: " + m.error})));
    for (const it of m.ranked) {
      const ev = d.events[it.event];
      const tr = el("tr", {class: "harm" + (ev && ev.outcome && ev.outcome.labelled ? " pos" : ""), tabindex: "0", "aria-expanded": "false"},
        el("td", {text: String(it.rank)}), el("td", {text: it.event}), el("td", {}, confBar(it.confidence)),
        el("td", {class: "num", text: ev && ev.a != null ? String(ev.a) : "–"}), el("td", {class: "num", text: fmt(ev && ev.eb05)}),
        signalCell(ev),
        citeBadges(it), outcomeCell(ev));
      const det = detailRow(it, ev, 8);
      const flip = () => { det.hidden = !det.hidden; tr.setAttribute("aria-expanded", String(!det.hidden)); };
      tr.addEventListener("click", flip);
      tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); flip(); } });
      rk.append(tr, det);
    }
    if (!m.ranked.length) rk.append(el("tr", {}, el("td", {colspan: "8", class: "empty", text: "No ranked harms."})));
    for (const it of m.abstained) {
      const ev = d.events[it.event];
      const tr = el("tr", {class: "harm", tabindex: "0", "aria-expanded": "false"},
        el("td", {text: it.event}), el("td", {}, el("span", {class: "badge warn", text: "abstained"})),
        el("td", {class: "small", text: it.abstain_reason || "no reason given"}), outcomeCell(ev));
      const det = detailRow(it, ev, 4);
      const flip = () => { det.hidden = !det.hidden; tr.setAttribute("aria-expanded", String(!det.hidden)); };
      tr.addEventListener("click", flip);
      tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); flip(); } });
      ab.append(tr, det);
    }
    if (!m.abstained.length) ab.append(el("tr", {}, el("td", {class: "empty", text: "None."})));
  }
  // drug card
  const dc = $("drugCard");
  dc.replaceChildren(el("h2", {text: "This drug"}));
  const n = Object.keys(d.events).length;
  dc.append(el("p", {class: "small", text: `${n} candidate harms on the shortlist (not on the EU label at the cutoff).`}));
  if (m) dc.append(el("p", {class: "small", text: `Model ${m.model || "?"} · ${m.minutes ?? "?"} min · ${m.ranked.length} ranked, ${m.abstained.length} abstained.`}));
  if (document.body.classList.contains("reveal"))
    dc.append(el("p", {class: "small", text: `${d.n_harms} of these were added to the EU label within ${hz || "the horizon"}.`}));
  if (d.on_label.length) {
    const det = el("details", {}, el("summary", {class: "small", text: `Already on the EU label at the cutoff (${d.on_label.length})`}),
      el("p", {class: "small", text: d.on_label.join("; ")}));
    dc.append(det);
  }
}

function runCard() {
  const rc = $("runCard");
  rc.append(el("h2", {text: "Whole run (all drugs)"}));
  if (M.metrics) {
    const t = el("table", {}, el("thead", {}, el("tr", {}, el("th", {text: "Ranking on the same shortlists"}), el("th", {class: "num", text: "AUROC"}), el("th", {class: "num", text: "AP"}))));
    const tb = el("tbody");
    for (const r of M.metrics) tb.append(el("tr", {}, el("td", {text: r.method}), el("td", {class: "num", text: fmt(r.auroc)}), el("td", {class: "num", text: fmt(r.ap, 3)})));
    t.append(tb); rc.append(t);
    const r0 = M.metrics[0];
    rc.append(el("p", {class: "small", text: `${r0.n} drug-harm pairs, ${r0.n_pos} later labelled (base rate ${fmt(r0.n_pos / r0.n, 3)}). AUROC 0.5 is chance.`}));
  }
  const R = M.report;
  if (R) {
    const ul = el("ul", {class: "plain small"});
    if (R.cited_ids != null) ul.append(el("li", {text: `${R.cited_ids} case ids cited, ${R.cited_ids_not_retrieved} not among the reports it was given.`}));
    if (R.full_calibration) ul.append(el("li", {text: `Calibration (with evidence): ECE ${fmt(R.full_calibration.ece)}, Brier ${fmt(R.full_calibration.brier)}.`}));
    if (R.full_abstention) ul.append(el("li", {text: `Abstained on ${fmt(100 * R.full_abstention.abstain_rate_confirmed, 0)}% of later-labelled harms and ${fmt(100 * R.full_abstention.abstain_rate_unconfirmed, 0)}% of the rest.`}));
    rc.append(ul);
  }
  if (M.sample) rc.append(el("p", {class: "small", text: `Drug sample (seed ${M.sample.seed}): ${M.sample.with_positive} drugs with a later-labelled harm on the shortlist, ${M.sample.without_positive} without. ${M.sample.note || ""}`}));
  if (!D.cases_checked) rc.append(el("p", {class: "small", text: "Report tables were not available when this page was built, so cited case ids are listed but not checked."}));
}
runCard();
render();
</script>
</body>
</html>
"""
