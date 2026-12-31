"""Legacy and optimized pgvector query strategies operating on a cursor."""

from __future__ import annotations

import time
from contextlib import nullcontext, suppress
from typing import Any

from storage.vector_filters import (
    _filter_uses_index,
    _metadata_filter_sql,
    supports_compound_filters,
)


def _set_statement_budget(cursor, deadline: float | None) -> None:
    if deadline is None:
        return
    remaining_ms = int((deadline - time.monotonic()) * 1000)
    if remaining_ms < 1:
        raise TimeoutError("PostgreSQL vector SQL budget expired")
    cursor.execute(
        """
        SELECT set_config(
            'statement_timeout',
            LEAST(%s, NULLIF(setting::integer, 0))::text,
            false
        )
        FROM pg_settings
        WHERE name = 'statement_timeout'
        """,
        (remaining_ms,),
    )


def _has_city_filter(where: dict[str, Any]) -> bool:
    if "$and" in where:
        return any(_has_city_filter(child) for child in where["$and"])
    return "city_id" in where


def _legacy_query_rows(
    table_sql: str,
    cursor,
    *,
    vector_literal: str,
    n_results: int,
    where_clause: str,
    filter_clause: str,
    filter_params: list[Any],
    where: dict[str, Any] | None,
    exact_filter_max_rows: int | None,
    post_filter_n_results: int | None,
    deadline: float | None = None,
) -> tuple[list[dict[str, Any]], str, int | None]:
    rows = None
    strategy = "hnsw"
    eligible_rows: int | None = None
    if (
        filter_clause
        and exact_filter_max_rows is not None
        and exact_filter_max_rows > 0
        and _filter_uses_index(where)
    ):
        _set_statement_budget(cursor, deadline)
        cursor.execute(
            f"""
            WITH eligible AS MATERIALIZED (
                SELECT id
                FROM {table_sql}
                {where_clause}
                LIMIT %s
            ),
            eligibility AS (
                SELECT COUNT(*) AS eligible_count
                FROM eligible
            ),
            ranked AS (
                SELECT vectors.id,
                       vectors.document,
                       vectors.metadata,
                       vectors.embedding <=> %s::vector AS distance
                FROM {table_sql} AS vectors
                JOIN eligible USING (id)
                WHERE (
                    SELECT eligible_count FROM eligibility
                ) <= %s
                ORDER BY vectors.embedding <=> %s::vector
                LIMIT %s
            )
            SELECT ranked.id,
                   ranked.document,
                   ranked.metadata,
                   ranked.distance,
                   eligibility.eligible_count
            FROM eligibility
            LEFT JOIN ranked ON TRUE
            ORDER BY ranked.distance NULLS LAST
            """,
            (
                *filter_params,
                exact_filter_max_rows + 1,
                vector_literal,
                exact_filter_max_rows,
                vector_literal,
                n_results,
            ),
        )
        exact_rows = cursor.fetchall()
        eligible_rows = int(exact_rows[0]["eligible_count"])
        if eligible_rows <= exact_filter_max_rows:
            strategy = "exact_filtered"
            rows = [row for row in exact_rows if row["id"] is not None]
    if rows is None:
        active_where_clause = where_clause
        active_filter_params = filter_params
        active_n_results = n_results
        if (
            eligible_rows is not None
            and exact_filter_max_rows is not None
            and eligible_rows > exact_filter_max_rows
            and post_filter_n_results is not None
            and post_filter_n_results > 0
        ):
            strategy = "hnsw_post_filter"
            active_where_clause = ""
            active_filter_params = []
            active_n_results = max(n_results, post_filter_n_results)
        _set_statement_budget(cursor, deadline)
        cursor.execute(
            f"""
            SELECT id, document, metadata,
                   embedding <=> %s::vector AS distance
            FROM {table_sql}
            {active_where_clause}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (
                vector_literal,
                *active_filter_params,
                vector_literal,
                active_n_results,
            ),
        )
        rows = cursor.fetchall()
    return rows, strategy, eligible_rows


def _optimized_query_rows(
    table_sql: str,
    cursor,
    *,
    vector_literal: str,
    n_results: int,
    where_clause: str,
    filter_clause: str,
    filter_params: list[Any],
    where: dict[str, Any] | None,
    exact_filter_max_rows: int | None,
    post_filter_n_results: int | None,
    city_membership_sql: str | None = None,
    city_embeddings_sql: str | None = None,
    city_inline_max_rows: int = 0,
    compound_filters_sql: str | None = None,
    deadline: float | None = None,
    probe_where_clause: str | None = None,
    probe_filter_params: list[Any] | None = None,
) -> tuple[list[dict[str, Any]], str, int | None]:
    strategy = "hnsw"
    eligible_rows: int | None = None
    can_probe = bool(
        filter_clause and exact_filter_max_rows and exact_filter_max_rows > 0
    )
    indexed_filter = can_probe and _filter_uses_index(where)
    compound_filter = (
        can_probe
        and compound_filters_sql
        and city_embeddings_sql
        and city_inline_max_rows > 0
        and where
        and supports_compound_filters(where)
    )
    if indexed_filter or compound_filter:
        # A singleton IN from a list-valued filter is also an equality.
        # Never drop another constraint when switching to the lookup.
        use_membership = (
            city_membership_sql is not None
            and where is not None
            and where.keys() == {"city_id"}
            and len(filter_params) == 1
            and (
                not isinstance(where["city_id"], dict)
                or where["city_id"].keys() == {"$in"}
            )
        )
        if not use_membership and compound_filter:
            predicate, params = _metadata_filter_sql(where, projected=True)
            _set_statement_budget(cursor, deadline)
            cursor.execute(
                f"""
                SELECT count(*) AS n, count(city_id) AS with_city FROM (
                    SELECT city_id FROM {compound_filters_sql}
                    WHERE {predicate} LIMIT %s
                ) subset
                """,
                (*params, city_inline_max_rows + 1),
            )
            probe = cursor.fetchone()
            if probe["n"] == probe["with_city"] and probe["n"] <= city_inline_max_rows:
                if probe["n"] == 0:
                    return [], "exact_compound_inline", 0
                # Keep the small lookup as the driving relation. OFFSET 0
                # prevents a hash join scanning the entire vector heap.
                # Materialize only winner IDs before reading source payloads.
                _set_statement_budget(cursor, deadline)
                cursor.execute(
                    f"""
                    WITH ranked AS MATERIALIZED (
                        SELECT f.id, e.embedding <=> %s::vector AS distance
                        FROM (SELECT city_id, id FROM {compound_filters_sql}
                              WHERE {predicate}) AS f
                        CROSS JOIN LATERAL (
                            SELECT embedding FROM {city_embeddings_sql} AS c
                            WHERE c.city_id = f.city_id AND c.id = f.id OFFSET 0
                        ) AS e
                        ORDER BY distance, f.id LIMIT %s
                    )
                    SELECT v.id, v.document, v.metadata, r.distance
                    FROM ranked AS r JOIN {table_sql} AS v ON v.id = r.id
                    {where_clause}
                    ORDER BY r.distance, r.id
                    """,
                    (vector_literal, *params, n_results, *filter_params),
                )
                return cursor.fetchall(), "exact_compound_inline", probe["n"]
            if probe["n"] > max(exact_filter_max_rows, city_inline_max_rows):
                eligible_rows = int(probe["n"])
    if indexed_filter and eligible_rows is None:
        # On broad cities a sequential scan detoasts thousands of metadata
        # values just to choose a ranking strategy. Scope the index preference
        # to this probe on the query's dedicated autocommit connection.
        city_probe = not use_membership and _has_city_filter(where)
        inline_city = (
            use_membership and city_embeddings_sql and city_inline_max_rows > 0
        )
        probe_limit = (
            max(exact_filter_max_rows, city_inline_max_rows)
            if inline_city
            else exact_filter_max_rows
        )
        count_table = city_membership_sql if use_membership else table_sql
        count_where = (
            "WHERE city_id = %s"
            if use_membership
            else probe_where_clause or where_clause
        )
        count_params = (
            filter_params
            if use_membership or probe_filter_params is None
            else probe_filter_params
        )
        with cursor.connection.transaction() if city_probe else nullcontext():
            if city_probe:
                cursor.execute("SET LOCAL enable_seqscan = off")
            _set_statement_budget(cursor, deadline)
            cursor.execute(
                f"""
                SELECT COUNT(*) AS eligible_count
                FROM (
                    SELECT 1
                    FROM {count_table}
                    {count_where}
                    LIMIT %s
                ) AS eligible
                """,
                (*count_params, probe_limit + 1),
            )
            eligible_rows = int(cursor.fetchone()["eligible_count"])
        if inline_city and eligible_rows <= city_inline_max_rows:
            # Rank inline vectors first. Only the winning IDs need documents
            # and JSON metadata. Keep the original city predicate on winners.
            _set_statement_budget(cursor, deadline)
            cursor.execute(
                f"""
                WITH ranked AS MATERIALIZED (
                    SELECT id, embedding <=> %s::vector AS distance
                    FROM {city_embeddings_sql}
                    WHERE city_id = %s
                    ORDER BY distance, id
                    LIMIT %s
                )
                SELECT v.id, v.document, v.metadata, r.distance
                FROM ranked AS r JOIN {table_sql} AS v ON v.id = r.id
                WHERE v.metadata ->> 'city_id' = %s
                ORDER BY r.distance, r.id
                """,
                (vector_literal, filter_params[0], n_results, filter_params[0]),
            )
            return cursor.fetchall(), "exact_city_inline", eligible_rows
        if eligible_rows <= exact_filter_max_rows:
            strategy = "exact_filtered"
            cursor.execute("SET enable_indexscan = off")
            try:
                _set_statement_budget(cursor, deadline)
                cursor.execute(
                    f"""
                    SELECT id, document, metadata,
                           embedding <=> %s::vector AS distance
                    FROM {table_sql}
                    {where_clause}
                    ORDER BY distance
                    LIMIT %s
                    """,
                    (vector_literal, *filter_params, n_results),
                )
                return cursor.fetchall(), strategy, eligible_rows
            finally:
                with suppress(Exception):
                    cursor.execute("SET enable_indexscan = on")
        if use_membership:
            # OFFSET 0 keeps this as a correlated index lookup during HNSW
            # traversal instead of letting the planner replace it with a join.
            _set_statement_budget(cursor, deadline)
            cursor.execute(
                f"""
                SELECT v.id, v.document, v.metadata,
                       v.embedding <=> %s::vector AS distance
                FROM {table_sql} AS v
                WHERE EXISTS (
                    SELECT 1 FROM {city_membership_sql} AS m
                    WHERE m.city_id = %s AND m.id = v.id
                    OFFSET 0
                )
                ORDER BY v.embedding <=> %s::vector
                LIMIT %s
                """,
                (vector_literal, *filter_params, vector_literal, n_results),
            )
            return cursor.fetchall(), "hnsw_city_membership", eligible_rows

    if (
        indexed_filter
        and eligible_rows is not None
        and eligible_rows > exact_filter_max_rows
    ):
        # pgvector 0.8 iterative scans continue traversing HNSW until the
        # metadata predicate has produced enough rows. This avoids both
        # the cold full-subset exact scan and the recall loss of filtering
        # a fixed global-nearest window.
        strategy = "hnsw_filtered"

    _set_statement_budget(cursor, deadline)
    cursor.execute(
        f"""
        SELECT id, document, metadata,
               embedding <=> %s::vector AS distance
        FROM {table_sql}
        {where_clause}
        ORDER BY embedding <=> %s::vector
        LIMIT %s
        """,
        (
            vector_literal,
            *filter_params,
            vector_literal,
            n_results,
        ),
    )
    return cursor.fetchall(), strategy, eligible_rows
