"""Build the drug x event report counts that every method starts from.

For each (drug, event) pair and a cutoff date we need four numbers:

    a = reports with the drug AND the event
    n_drug  = reports with the drug          (a + b)
    n_event = reports with the event         (a + c)
    N       = all reports in the database    (a + b + c + d)

Counting rules (state these in the methods chapter):
* one row per case: the latest version on or before the cutoff, FDA-deleted
  cases removed (aems.latest_versions_sql);
* a drug counts only if its role is suspect (PS or SS) unless you change
  `roles`; concomitant drugs add noise and are excluded by most published
  studies;
* each drug and each event counts at most once per case;
* N counts cases with at least one counted drug and at least one event.

DuckDB runs the joins straight from the parquet files, so a laptop with
8 GB RAM can handle several years of quarters.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from .aems import latest_versions_sql
from .drugnames import normalise_drugs


def build_drug_key_table(interim_dir: Path, vocabulary: set[str] | None,
                         aliases: dict[str, str] | None,
                         con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Normalise each distinct (drugname, prod_ai) pair once, not per row."""
    drug_glob = (interim_dir / "drug" / "*.parquet").as_posix()
    uniq = con.sql(f"SELECT DISTINCT drugname, prod_ai FROM read_parquet('{drug_glob}')").df()
    return normalise_drugs(uniq, vocabulary, aliases)


def report_counts(interim_dir: Path, cutoff: str, drug_keys: pd.DataFrame,
                  event_map: pd.DataFrame | None = None,
                  roles: tuple[str, ...] = ("PS", "SS"),
                  target_drugs: set[str] | None = None,
                  min_a: int = 1,
                  con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    """Return one row per (drug, event) with a, n_drug, n_event, N.

    target_drugs limits the pair table (not the totals) to drugs we can
    evaluate, which keeps the output small. cutoff is YYYYMMDD.
    """
    con = con or duckdb.connect()
    con.register("drug_keys", drug_keys[["drugname", "prod_ai", "drug_key"]])
    if event_map is not None:
        con.register("event_map", event_map)
        event_expr = "em.event"
        event_join = "JOIN event_map em ON em.pt = lower(trim(r.pt))"
    else:
        event_expr = "lower(trim(r.pt))"
        event_join = ""
    roles_sql = ", ".join(f"'{r}'" for r in roles)
    drug_glob = (interim_dir / "drug" / "*.parquet").as_posix()
    reac_glob = (interim_dir / "reac" / "*.parquet").as_posix()

    con.sql(f"CREATE OR REPLACE TEMP TABLE cases AS SELECT primaryid FROM ({latest_versions_sql(interim_dir, cutoff)})")
    con.sql(f"""
        CREATE OR REPLACE TEMP TABLE rd AS
        SELECT DISTINCT d.primaryid, k.drug_key
        FROM read_parquet('{drug_glob}') d
        JOIN cases USING (primaryid)
        JOIN drug_keys k ON k.drugname IS NOT DISTINCT FROM d.drugname
                        AND k.prod_ai IS NOT DISTINCT FROM d.prod_ai
        WHERE upper(d.role_cod) IN ({roles_sql}) AND k.drug_key <> ''
    """)
    con.sql(f"""
        CREATE OR REPLACE TEMP TABLE re AS
        SELECT DISTINCT r.primaryid, {event_expr} AS event
        FROM read_parquet('{reac_glob}') r
        JOIN cases USING (primaryid)
        {event_join}
        WHERE trim(r.pt) <> ''
    """)
    # Keep only cases that have both a counted drug and an event.
    con.sql("""
        CREATE OR REPLACE TEMP TABLE both_ids AS
        SELECT primaryid FROM rd INTERSECT SELECT primaryid FROM re
    """)
    con.sql("CREATE OR REPLACE TEMP TABLE rd2 AS SELECT rd.* FROM rd JOIN both_ids USING (primaryid)")
    con.sql("CREATE OR REPLACE TEMP TABLE re2 AS SELECT re.* FROM re JOIN both_ids USING (primaryid)")

    if target_drugs is not None:
        con.register("targets", pd.DataFrame({"drug_key": sorted(target_drugs)}))
        target_filter = "WHERE rd2.drug_key IN (SELECT drug_key FROM targets)"
    else:
        target_filter = ""

    return con.sql(f"""
        WITH n AS (SELECT count(*) AS N FROM both_ids),
        nd AS (SELECT drug_key, count(*) AS n_drug FROM rd2 GROUP BY drug_key),
        ne AS (SELECT event, count(*) AS n_event FROM re2 GROUP BY event),
        a AS (
            SELECT rd2.drug_key, re2.event, count(*) AS a
            FROM rd2 JOIN re2 USING (primaryid)
            {target_filter}
            GROUP BY rd2.drug_key, re2.event
            HAVING count(*) >= {int(min_a)}
        )
        SELECT a.drug_key, a.event, a.a, nd.n_drug, ne.n_event, n.N
        FROM a JOIN nd USING (drug_key) JOIN ne USING (event) CROSS JOIN n
        ORDER BY a.drug_key, a.event
    """).df()


def case_ids_for_pair(interim_dir: Path, cutoff: str, drug_keys: pd.DataFrame,
                      drug_key: str, event: str, roles: tuple[str, ...] = ("PS", "SS"),
                      limit: int = 50, con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    """The source records behind one pair: case ids, report dates, country,
    reporter type. TRACE attaches these to every flag so a reviewer can open
    the actual reports."""
    con = con or duckdb.connect()
    con.register("drug_keys", drug_keys[["drugname", "prod_ai", "drug_key"]])
    roles_sql = ", ".join(f"'{r}'" for r in roles)
    drug_glob = (interim_dir / "drug" / "*.parquet").as_posix()
    reac_glob = (interim_dir / "reac" / "*.parquet").as_posix()
    return con.execute(f"""
        WITH cases AS ({latest_versions_sql(interim_dir, cutoff)})
        SELECT DISTINCT c.primaryid, c.caseid, c.init_fda_dt, c.reporter_country,
               c.occp_cod, c.sex, c.age, c.age_cod
        FROM cases c
        JOIN read_parquet('{drug_glob}') d USING (primaryid)
        JOIN drug_keys k ON k.drugname IS NOT DISTINCT FROM d.drugname
                        AND k.prod_ai IS NOT DISTINCT FROM d.prod_ai
        JOIN read_parquet('{reac_glob}') r USING (primaryid)
        WHERE k.drug_key = ? AND lower(trim(r.pt)) = ? AND upper(d.role_cod) IN ({roles_sql})
        ORDER BY c.init_fda_dt
        LIMIT {int(limit)}
    """, [drug_key, event]).df()


def case_records_for_pairs(interim_dir: Path, cutoff: str, drug_keys: pd.DataFrame,
                           pairs: pd.DataFrame, roles: tuple[str, ...] = ("PS", "SS"),
                           per_pair: int = 50, con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    """case_ids_for_pair for many (drug_key, event) pairs in ONE pass over the
    reports, so the demo can show the source reports behind every pair of a
    run without one full scan per pair. Same rows and order as
    case_ids_for_pair (earliest first, at most per_pair per pair), plus the
    drug_key and event columns."""
    con = con or duckdb.connect()
    con.register("drug_keys", drug_keys[["drugname", "prod_ai", "drug_key"]])
    want = pairs[["drug_key", "event"]].drop_duplicates().copy()
    want["event"] = want["event"].str.strip().str.lower()
    con.register("want", want)
    roles_sql = ", ".join(f"'{r}'" for r in roles)
    drug_glob = (interim_dir / "drug" / "*.parquet").as_posix()
    reac_glob = (interim_dir / "reac" / "*.parquet").as_posix()
    return con.execute(f"""
        WITH cases AS ({latest_versions_sql(interim_dir, cutoff)}),
        hits AS (
            SELECT DISTINCT k.drug_key, lower(trim(r.pt)) AS event, c.primaryid, c.caseid, c.init_fda_dt,
                   c.reporter_country, c.occp_cod, c.sex, c.age, c.age_cod
            FROM cases c
            JOIN read_parquet('{drug_glob}') d USING (primaryid)
            JOIN drug_keys k ON k.drugname IS NOT DISTINCT FROM d.drugname
                            AND k.prod_ai IS NOT DISTINCT FROM d.prod_ai
            JOIN read_parquet('{reac_glob}') r USING (primaryid)
            JOIN want w ON w.drug_key = k.drug_key AND w.event = lower(trim(r.pt))
            WHERE upper(d.role_cod) IN ({roles_sql})
        )
        SELECT * EXCLUDE (n) FROM (
            SELECT *, row_number() OVER (PARTITION BY drug_key, event ORDER BY init_fda_dt, primaryid) AS n
            FROM hits)
        WHERE n <= {int(per_pair)}
        ORDER BY drug_key, event, init_fda_dt, primaryid
    """).df()


def report_counts_panel(interim_dir: Path, cutoffs: list[str], drug_keys: pd.DataFrame,
                        event_map: pd.DataFrame | None = None,
                        roles: tuple[str, ...] = ("PS", "SS"),
                        target_drugs: set[str] | None = None,
                        min_a: int = 1,
                        con: duckdb.DuckDBPyConnection | None = None):
    """Same counts as report_counts, for many cutoffs from ONE pass over the
    reports. Yields (cutoff, counts) in cutoff order.

    Each case version is the one in force from its own fda_dt until the
    case's next version arrives, so it counts at every cutoff inside that
    interval. Reading the DRUG and REAC tables once and filtering by
    interval per cutoff replaces a full re-read per cutoff, which is what
    made 25+ rolling cutoffs take hours. Equality with report_counts is
    checked in tests/test_counts_panel.py."""
    con = con or duckdb.connect()
    cutoffs = sorted(cutoffs)
    n = len(cutoffs)
    con.register("drug_keys", drug_keys[["drugname", "prod_ai", "drug_key"]])
    con.register("cutoffs", pd.DataFrame({"idx": range(n), "cut": cutoffs}))
    demo = (interim_dir / "demo" / "*.parquet").as_posix()
    drug_glob = (interim_dir / "drug" / "*.parquet").as_posix()
    reac_glob = (interim_dir / "reac" / "*.parquet").as_posix()
    deleted = interim_dir / "deleted"
    not_deleted = ""
    if deleted.exists() and any(deleted.glob("*.parquet")):
        not_deleted = f"AND caseid NOT IN (SELECT caseid FROM read_parquet('{(deleted / '*.parquet').as_posix()}'))"
    if event_map is not None:
        con.register("event_map", event_map)
        event_expr, event_join = "em.event", "JOIN event_map em ON em.pt = lower(trim(r.pt))"
    else:
        event_expr, event_join = "lower(trim(r.pt))", ""
    roles_sql = ", ".join(f"'{r}'" for r in roles)

    # 1. Versions and the cutoff indices [from_idx, to_idx) at which each is the latest.
    con.sql(f"""
        CREATE OR REPLACE TEMP TABLE ver AS
        WITH v AS (
            SELECT DISTINCT caseid, primaryid, fda_dt FROM read_parquet('{demo}')
            WHERE fda_dt <> '' {not_deleted}
        ), o AS (
            SELECT primaryid, fda_dt,
                   lead(fda_dt) OVER (PARTITION BY caseid
                                      ORDER BY fda_dt, TRY_CAST(primaryid AS BIGINT), primaryid) AS next_dt
            FROM v
        )
        SELECT primaryid,
               (SELECT count(*) FROM cutoffs c WHERE c.cut < o.fda_dt) AS from_idx,
               CASE WHEN next_dt IS NULL THEN {n}
                    ELSE (SELECT count(*) FROM cutoffs c WHERE c.cut < o.next_dt) END AS to_idx
        FROM o
    """)
    con.sql("CREATE OR REPLACE TEMP TABLE ver_live AS SELECT * FROM ver WHERE from_idx < to_idx")
    # 2. Per-version drug and event sets, exactly as report_counts builds them.
    con.sql(f"""
        CREATE OR REPLACE TEMP TABLE prd AS
        SELECT DISTINCT d.primaryid, k.drug_key
        FROM read_parquet('{drug_glob}') d
        JOIN ver_live USING (primaryid)
        JOIN drug_keys k ON k.drugname IS NOT DISTINCT FROM d.drugname
                        AND k.prod_ai IS NOT DISTINCT FROM d.prod_ai
        WHERE upper(d.role_cod) IN ({roles_sql}) AND k.drug_key <> ''
    """)
    con.sql(f"""
        CREATE OR REPLACE TEMP TABLE pre AS
        SELECT DISTINCT r.primaryid, {event_expr} AS event
        FROM read_parquet('{reac_glob}') r
        JOIN ver_live USING (primaryid)
        {event_join}
        WHERE trim(r.pt) <> ''
    """)
    con.sql("""
        CREATE OR REPLACE TEMP TABLE pboth AS
        SELECT v.* FROM ver_live v
        WHERE primaryid IN (SELECT primaryid FROM prd) AND primaryid IN (SELECT primaryid FROM pre)
    """)
    # Small integer ids keep the per-pair table compact.
    con.sql("CREATE OR REPLACE TEMP TABLE did AS SELECT drug_key, row_number() OVER (ORDER BY drug_key)::INTEGER AS d FROM (SELECT DISTINCT drug_key FROM prd)")
    con.sql("CREATE OR REPLACE TEMP TABLE eid AS SELECT event, row_number() OVER (ORDER BY event)::INTEGER AS e FROM (SELECT DISTINCT event FROM pre)")
    con.sql("""CREATE OR REPLACE TEMP TABLE vd AS
               SELECT did.d, b.from_idx, b.to_idx, b.primaryid FROM prd JOIN pboth b USING (primaryid) JOIN did USING (drug_key)""")
    con.sql("""CREATE OR REPLACE TEMP TABLE ve AS
               SELECT eid.e, b.from_idx, b.to_idx, b.primaryid FROM pre JOIN pboth b USING (primaryid) JOIN eid USING (event)""")
    if target_drugs is not None:
        con.register("targets", pd.DataFrame({"drug_key": sorted(target_drugs)}))
        target_filter = "WHERE vd.d IN (SELECT d FROM did WHERE drug_key IN (SELECT drug_key FROM targets))"
    else:
        target_filter = ""
    con.sql(f"""CREATE OR REPLACE TEMP TABLE vp AS
                SELECT vd.d, ve.e, vd.from_idx, vd.to_idx
                FROM vd JOIN ve USING (primaryid) {target_filter}""")

    for i, cut in enumerate(cutoffs):
        live = f"from_idx <= {i} AND to_idx > {i}"
        out = con.sql(f"""
            WITH n AS (SELECT count(*) AS N FROM pboth WHERE {live}),
            nd AS (SELECT d, count(*) AS n_drug FROM vd WHERE {live} GROUP BY d),
            ne AS (SELECT e, count(*) AS n_event FROM ve WHERE {live} GROUP BY e),
            a AS (SELECT d, e, count(*) AS a FROM vp WHERE {live} GROUP BY d, e HAVING count(*) >= {int(min_a)})
            SELECT did.drug_key, eid.event, a.a, nd.n_drug, ne.n_event, n.N
            FROM a JOIN nd USING (d) JOIN ne USING (e) JOIN did USING (d) JOIN eid USING (e) CROSS JOIN n
            ORDER BY did.drug_key, eid.event
        """).df()
        yield cut, out


UNKNOWN_INDICATIONS = ("product used for unknown indication", "drug use for unknown indication",
                       "unknown indication")


def drug_indications(interim_dir: Path, cutoff: str, drug_keys: pd.DataFrame,
                     target_drugs: set[str] | None = None,
                     roles: tuple[str, ...] = ("PS", "SS"),
                     min_cases: int = 3, min_share: float = 0.01,
                     con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    """What each drug was given for, from the reports' own INDI table.

    One row per (drug_key, indication) with the number of cases (latest
    version on or before the cutoff, same roles as report_counts) that give
    that indication for that drug, and its share of the drug's cases with any
    stated indication. Rows below min_cases or min_share are dropped so one
    odd report does not mark a reaction as an indication. Unknown-indication
    terms are left out. Returns an empty frame when INDI was not ingested
    (run `ingest --tables indi`)."""
    cols = ["drug_key", "indication", "cases", "share"]
    indi = interim_dir / "indi"
    if not (indi.exists() and any(indi.glob("*.parquet"))):
        return pd.DataFrame(columns=cols)
    con = con or duckdb.connect()
    con.register("drug_keys", drug_keys[["drugname", "prod_ai", "drug_key"]])
    roles_sql = ", ".join(f"'{r}'" for r in roles)
    unknown_sql = ", ".join(f"'{u}'" for u in UNKNOWN_INDICATIONS)
    drug_glob = (interim_dir / "drug" / "*.parquet").as_posix()
    indi_glob = (indi / "*.parquet").as_posix()
    target_filter = ""
    if target_drugs is not None:
        con.register("ind_targets", pd.DataFrame({"drug_key": sorted(target_drugs)}))
        target_filter = "AND k.drug_key IN (SELECT drug_key FROM ind_targets)"
    out = con.sql(f"""
        WITH cases AS (SELECT primaryid FROM ({latest_versions_sql(interim_dir, cutoff)})),
        di AS (
            SELECT DISTINCT d.primaryid, k.drug_key, lower(trim(i.indi_pt)) AS indication
            FROM read_parquet('{drug_glob}') d
            JOIN cases USING (primaryid)
            JOIN drug_keys k ON k.drugname IS NOT DISTINCT FROM d.drugname
                            AND k.prod_ai IS NOT DISTINCT FROM d.prod_ai
            JOIN read_parquet('{indi_glob}') i
              ON i.primaryid = d.primaryid AND trim(i.indi_drug_seq) = trim(d.drug_seq)
            WHERE upper(d.role_cod) IN ({roles_sql}) AND k.drug_key <> ''
              AND trim(i.indi_pt) <> '' AND lower(trim(i.indi_pt)) NOT IN ({unknown_sql})
              {target_filter}
        ),
        per AS (SELECT drug_key, indication, count(DISTINCT primaryid) AS cases FROM di GROUP BY ALL),
        tot AS (SELECT drug_key, count(DISTINCT primaryid) AS n FROM di GROUP BY drug_key)
        SELECT per.drug_key, per.indication, per.cases, per.cases / tot.n AS share
        FROM per JOIN tot USING (drug_key)
        WHERE per.cases >= {int(min_cases)} AND per.cases / tot.n >= {float(min_share)}
        ORDER BY per.drug_key, per.cases DESC, per.indication
    """).df()
    return out[cols]
