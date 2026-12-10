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
