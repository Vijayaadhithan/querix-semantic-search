import json
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager

import pytest

from storage import pgvector as pgvector_store
from storage.pgvector import PgVectorCollection
from storage.postgres import PostgresRuntimeConfig
from storage.vector_filters import _metadata_filter_sql
from storage.vector_query import _optimized_query_rows


def test_pgvector_prewarm_reads_hnsw_index(monkeypatch):
    statements = []

    class FakeCursor:
        rows = iter(
            [
                {"relation_bytes": 512, "blocks": 4},
                {"relation_bytes": 1024, "blocks": 8},
                {"relation_bytes": 512, "blocks": 4},
                {"relation_bytes": 1024, "blocks": 8},
                {"blocks": 3},
                {"relation_bytes": 512, "blocks": 4},
                {"relation_bytes": 1024, "blocks": 8},
                {"blocks": 12},
                {"blocks": 3},
            ]
        )

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, query, params=None):
            statements.append((" ".join(query.split()), params))

        def fetchone(self):
            return next(self.rows)

    class FakeConnection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def cursor(self):
            return FakeCursor()

    monkeypatch.setattr(
        pgvector_store,
        "postgres_connection",
        lambda *_args, **_kwargs: FakeConnection(),
    )
    collection = PgVectorCollection.__new__(PgVectorCollection)
    collection.config = PostgresRuntimeConfig(
        host="localhost",
        port=5432,
        database="vectors",
        user="vectors",
        password="secret",
        schema="tenant",
    )
    collection.table = "gainr_vectors"
    collection._city_membership_sql = None

    result = collection.prewarm_hnsw_index()

    assert result["city_blocks"] == 0
    assert result["index"] == "tenant.gainr_vectors_embedding_hnsw"
    assert result["table"] == "tenant.gainr_vectors"
    assert result["table_blocks"] == 4
    assert result["table_bytes"] == 512
    assert result["mode"] == "read"
    assert result["blocks"] == 8
    assert result["bytes"] == 1024
    assert statements[0][0] == "CREATE EXTENSION IF NOT EXISTS pg_prewarm"
    assert statements[1][1] == (
        "tenant.gainr_vectors",
        "tenant.gainr_vectors",
        "read",
    )
    assert statements[2][1] == (
        "tenant.gainr_vectors_embedding_hnsw",
        "tenant.gainr_vectors_embedding_hnsw",
        "read",
    )

    collection._city_membership_sql = '"tenant"."gainr_vectors_city_membership"'
    buffered = collection.prewarm_hnsw_index(mode="buffer")

    assert buffered["mode"] == "buffer"
    assert buffered["city_blocks"] == 3
    assert statements[-1][1] == (
        "buffer",
        collection._city_membership_sql,
        collection._city_membership_sql,
        '"tenant"."gainr_vectors_filter_city_id"',
    )
    assert "indisprimary" in statements[-1][0]
    assert statements[-3][1] == (
        "tenant.gainr_vectors",
        "tenant.gainr_vectors",
        "buffer",
    )
    assert statements[-2][1] == (
        "tenant.gainr_vectors_embedding_hnsw",
        "tenant.gainr_vectors_embedding_hnsw",
        "buffer",
    )

    projection = '"tenant"."gainr_vectors_city_embeddings"'
    collection._city_embeddings_sql = projection
    assert collection.prewarm_hnsw_index(mode="buffer")["city_blocks"] == 15
    sql, args = statements[-2]
    assert "indisprimary AND indisvalid" in sql
    assert args == ("buffer", projection, projection, '"tenant"."gainr_vectors"')


def test_pgvector_prewarm_rejects_unknown_mode():
    collection = PgVectorCollection.__new__(PgVectorCollection)

    with pytest.raises(ValueError, match="buffer, read, or prefetch"):
        collection.prewarm_hnsw_index(mode="unknown")


def test_pgvector_metadata_filter_supports_collection_where_shape():
    clause, params = PgVectorCollection._metadata_filter_sql(
        {
            "$and": [
                {"city_name": "Chennai"},
                {"subcategory_name": {"$in": ["Bike", "Car"]}},
                {"rental_fee": {"$gte": 100, "$lte": 1000}},
            ]
        }
    )

    assert "metadata ->> 'city_name' = %s" in clause
    assert "metadata ->> 'subcategory_name' IN (%s, %s)" in clause
    assert "::double precision >=" in clause
    assert "::double precision <=" in clause
    assert params == [
        "Chennai",
        "Bike",
        "Car",
        r"^-?[0-9]+(\.[0-9]+)?$",
        100.0,
        r"^-?[0-9]+(\.[0-9]+)?$",
        1000.0,
    ]


def test_pgvector_metadata_filter_rejects_unknown_operator():
    try:
        PgVectorCollection._metadata_filter_sql({"city_name": {"$ne": "Chennai"}})
    except ValueError as exc:
        assert "$ne" in str(exc)
    else:
        raise AssertionError("Expected unsupported pgvector operator to fail.")


def test_pgvector_exact_ranks_complete_selective_filter(monkeypatch):
    statements = []

    class FakeCursor:
        rows = []

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, query, params=None):
            compact = " ".join(query.split())
            statements.append((compact, params))
            if compact.startswith("WITH eligible AS MATERIALIZED"):
                self.rows = [
                    {
                        "id": "nearest",
                        "document": "nearest car",
                        "metadata": {"city_name": "Chennai"},
                        "distance": 0.05,
                        "eligible_count": 2,
                    },
                    {
                        "id": "second",
                        "document": "second car",
                        "metadata": {"city_name": "Chennai"},
                        "distance": 0.1,
                        "eligible_count": 2,
                    },
                ]

        def fetchall(self):
            return self.rows

    class FakeConnection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def cursor(self):
            return FakeCursor()

    monkeypatch.setattr(
        pgvector_store,
        "postgres_connection",
        lambda *_args, **_kwargs: FakeConnection(),
    )
    collection = PgVectorCollection.__new__(PgVectorCollection)
    collection.config = PostgresRuntimeConfig(
        host="localhost",
        port=5432,
        database="vectors",
        user="vectors",
        password="secret",
    )
    collection.table = "gainr_vectors"
    collection.dimensions = 2
    collection.hnsw_ef_search = 100
    collection._query_state = threading.local()

    results = collection.query(
        query_embeddings=[[0.1, 0.2]],
        n_results=2,
        where={"city_name": "Chennai"},
        include=["documents", "metadatas", "distances"],
        exact_filter_max_rows=100,
    )

    assert results["ids"] == [["nearest", "second"]]
    assert collection.last_query_metrics()["strategy"] == "exact_filtered"
    assert collection.last_query_metrics()["eligible_rows"] == 2
    exact_sql, exact_params = next(
        entry for entry in statements if entry[0].startswith("WITH eligible")
    )
    assert "metadata ->> 'city_name' = %s" in exact_sql
    assert exact_params[0] == "Chennai"


def test_pgvector_broad_filtered_subset_falls_back_to_hnsw(monkeypatch):
    statements = []

    class FakeCursor:
        rows = []

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, query, params=None):
            compact = " ".join(query.split())
            statements.append(compact)
            if compact.startswith("WITH eligible AS MATERIALIZED"):
                self.rows = [
                    {
                        "id": None,
                        "document": None,
                        "metadata": None,
                        "distance": None,
                        "eligible_count": 101,
                    }
                ]
            elif compact.startswith("SELECT id, document, metadata"):
                self.rows = [
                    {
                        "id": "hnsw-result",
                        "document": "broad match",
                        "metadata": {"state_name": "Tamil Nadu"},
                        "distance": 0.2,
                    }
                ]

        def fetchall(self):
            return self.rows

    class FakeConnection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def cursor(self):
            return FakeCursor()

    monkeypatch.setattr(
        pgvector_store,
        "postgres_connection",
        lambda *_args, **_kwargs: FakeConnection(),
    )
    collection = PgVectorCollection.__new__(PgVectorCollection)
    collection.config = PostgresRuntimeConfig(
        host="localhost",
        port=5432,
        database="vectors",
        user="vectors",
        password="secret",
    )
    collection.table = "gainr_vectors"
    collection.dimensions = 2
    collection.hnsw_ef_search = 100
    collection._query_state = threading.local()

    results = collection.query(
        query_embeddings=[[0.1, 0.2]],
        n_results=1,
        where={"state_name": "Tamil Nadu"},
        include=["documents", "metadatas", "distances"],
        exact_filter_max_rows=100,
    )

    assert results["ids"] == [["hnsw-result"]]
    assert collection.last_query_metrics()["strategy"] == "hnsw"
    assert collection.last_query_metrics()["eligible_rows"] == 101
    assert (
        sum(sql.startswith("SELECT id, document, metadata") for sql in statements) == 1
    )


def test_pgvector_broad_filter_can_use_bounded_unfiltered_hnsw(monkeypatch):
    statements = []

    class FakeCursor:
        rows = []

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, query, params=None):
            compact = " ".join(query.split())
            statements.append((compact, params))
            if compact.startswith("WITH eligible AS MATERIALIZED"):
                self.rows = [
                    {
                        "id": None,
                        "document": None,
                        "metadata": None,
                        "distance": None,
                        "eligible_count": 101,
                    }
                ]
            elif compact.startswith("SELECT id, document, metadata"):
                self.rows = [
                    {
                        "id": "hnsw-result",
                        "document": "broad match",
                        "metadata": {"state_name": "Tamil Nadu"},
                        "distance": 0.2,
                    }
                ]

        def fetchall(self):
            return self.rows

    class FakeConnection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def cursor(self):
            return FakeCursor()

    monkeypatch.setattr(
        pgvector_store,
        "postgres_connection",
        lambda *_args, **_kwargs: FakeConnection(),
    )
    collection = PgVectorCollection.__new__(PgVectorCollection)
    collection.config = PostgresRuntimeConfig(
        host="localhost",
        port=5432,
        database="vectors",
        user="vectors",
        password="secret",
    )
    collection.table = "gainr_vectors"
    collection.dimensions = 2
    collection.hnsw_ef_search = 100
    collection._query_state = threading.local()

    results = collection.query(
        query_embeddings=[[0.1, 0.2]],
        n_results=80,
        where={"state_name": "Tamil Nadu"},
        include=["documents", "metadatas", "distances"],
        exact_filter_max_rows=100,
        post_filter_n_results=800,
    )

    assert results["ids"] == [["hnsw-result"]]
    assert collection.last_query_metrics()["strategy"] == "hnsw_post_filter"
    query_sql, query_params = next(
        entry
        for entry in statements
        if entry[0].startswith("SELECT id, document, metadata")
    )
    assert "metadata ->> 'state_name'" not in query_sql
    assert query_params[-1] == 800


def optimized_collection(monkeypatch):
    monkeypatch.setattr(PgVectorCollection, "_require_table", lambda self: None)
    config = PostgresRuntimeConfig("localhost", 5432, "vectors", "reader", "secret")
    return PgVectorCollection(config, "gainr_vectors", 2, query_mode="optimized")


@pytest.mark.parametrize("fail", [False, True])
def test_filtered_query_shares_only_overlapping_identical_sql(monkeypatch, fail):
    collection = optimized_collection(monkeypatch)
    started = threading.Event()
    joined = threading.Event()
    calls = []

    class WatchedFuture(Future):
        def result(self, timeout=None):
            joined.set()
            return super().result(timeout=5)

    def query_rows(table, cursor, **params):
        vector = params["vector_literal"]
        calls.append((vector, tuple(params["filter_params"])))
        if len(calls) == 1:
            started.set()
            assert joined.wait(5)
            if fail:
                raise ValueError("query failed")
        return [{"metadata": {"city": "A"}}], "hnsw_filtered", 101

    monkeypatch.setattr(pgvector_store, "Future", WatchedFuture)
    monkeypatch.setattr(pgvector_store, "_optimized_query_rows", query_rows)

    def run(vector="[1,0]", city="A"):
        return collection._optimized_query_rows(
            None,
            vector_literal=vector,
            n_results=10,
            where_clause="WHERE city = %s",
            filter_clause="city = %s",
            filter_params=[city],
            where={"city_id": city},
            exact_filter_max_rows=100,
            post_filter_n_results=None,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(run)
        assert started.wait(5)
        run(vector="[0,1]")
        run(city="B")
        second = pool.submit(run)
        if fail:
            for task in (first, second):
                with pytest.raises(ValueError, match="query failed"):
                    task.result(timeout=5)
        else:
            original, shared = first.result(timeout=5), second.result(timeout=5)
            assert original == shared
            original[0][0]["metadata"].clear()
            assert shared[0][0]["metadata"] == {"city": "A"}
    run()
    assert calls == [
        ("[1,0]", ("A",)),
        ("[0,1]", ("A",)),
        ("[1,0]", ("B",)),
        ("[1,0]", ("A",)),
    ]


def test_pgvector_optimized_exact_filter_avoids_id_rejoin(monkeypatch):
    statements = []

    class FakeCursor:
        rows = []

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, query, params=None):
            compact = " ".join(query.split())
            statements.append((compact, params))
            if compact.startswith("SELECT COUNT(*) AS eligible_count"):
                self.rows = [{"eligible_count": 2}]
            elif compact.startswith("SELECT id, document, metadata"):
                self.rows = [
                    {
                        "id": "nearest",
                        "document": "nearest car",
                        "metadata": {"city_name": "Chennai"},
                        "distance": 0.05,
                    },
                    {
                        "id": "second",
                        "document": "second car",
                        "metadata": {"city_name": "Chennai"},
                        "distance": 0.1,
                    },
                ]

        def fetchone(self):
            return self.rows[0]

        def fetchall(self):
            return self.rows

    class FakeConnection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def cursor(self):
            return FakeCursor()

    monkeypatch.setattr(
        pgvector_store,
        "postgres_connection",
        lambda *_args, **_kwargs: FakeConnection(),
    )
    collection = optimized_collection(monkeypatch)

    results = collection.query(
        query_embeddings=[[0.1, 0.2]],
        n_results=2,
        where={"city_name": "Chennai"},
        include=["documents", "metadatas", "distances"],
        exact_filter_max_rows=100,
    )

    assert results["ids"] == [["nearest", "second"]]
    metrics = collection.last_query_metrics()
    assert metrics["query_mode"] == "optimized"
    assert metrics["strategy"] == "exact_filtered"
    assert not any(sql.startswith("WITH eligible") for sql, _ in statements)
    exact_sql = next(
        sql
        for sql, _params in statements
        if sql.startswith("SELECT id, document, metadata")
    )
    assert "metadata ->> 'city_name' = %s" in exact_sql
    assert "JOIN eligible" not in exact_sql


def test_pgvector_optimized_broad_filter_uses_iterative_hnsw(
    monkeypatch,
):
    statements = []

    class FakeCursor:
        rows = []

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, query, params=None):
            compact = " ".join(query.split())
            statements.append((compact, params))
            if compact.startswith("SELECT COUNT(*) AS eligible_count"):
                self.rows = [{"eligible_count": 101}]
            elif compact.startswith("SELECT id, document, metadata"):
                self.rows = [
                    {
                        "id": "filtered-result",
                        "document": "Tamil Nadu camera",
                        "metadata": {"state_name": "Tamil Nadu"},
                        "distance": 0.2,
                    }
                ]

        def fetchone(self):
            return self.rows[0]

        def fetchall(self):
            return self.rows

    class FakeConnection:
        @contextmanager
        def transaction(self):
            statements.append(("BEGIN", None))
            yield
            statements.append(("COMMIT", None))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def cursor(self):
            cursor = FakeCursor()
            cursor.connection = self
            return cursor

    monkeypatch.setattr(
        pgvector_store,
        "postgres_connection",
        lambda *_args, **_kwargs: FakeConnection(),
    )
    collection = optimized_collection(monkeypatch)
    collection._city_membership_sql = "membership"

    results = collection.query(
        query_embeddings=[[0.1, 0.2]],
        n_results=80,
        where={"$and": [{"state_name": "Tamil Nadu"}, {"city_id": 129}]},
        include=["documents", "metadatas", "distances"],
        exact_filter_max_rows=100,
        post_filter_n_results=800,
    )

    assert results["ids"] == [["filtered-result"]]
    metrics = collection.last_query_metrics()
    assert metrics["strategy"] == "hnsw_filtered"
    assert metrics["eligible_rows_capped"] is True
    optimized_sql, optimized_params = next(
        entry
        for entry in statements
        if entry[0].startswith("SELECT id, document, metadata")
    )
    assert "(metadata ->> 'state_name' = %s)" in optimized_sql
    assert "(metadata ->> 'city_id' = %s)" in optimized_sql
    commands = [sql for sql, _ in statements]
    start = commands.index("BEGIN")
    assert commands[start + 1] == "SET LOCAL enable_seqscan = off"
    assert commands[start + 2].startswith("SELECT COUNT(*)")
    assert commands[start + 3 : start + 5] == ["COMMIT", optimized_sql]
    assert "LIMIT %s" in optimized_sql
    assert optimized_params[-1] == 80
    assert not any(
        sql.startswith("WITH nearest AS MATERIALIZED") for sql, _params in statements
    )


def test_typed_price_probe_keeps_ranking_predicates_and_shares_sql_deadline(
    monkeypatch,
):
    clock = iter([10.0, 10.25])
    monkeypatch.setattr("storage.vector_query.time.monotonic", lambda: next(clock))
    where = {
        "$and": [
            {"city_id": 129},
            {"main_category_name": "Automotive Professionals"},
            {"rental_fee": {"$gte": 650}},
        ]
    }
    rank_filter, rank_params = _metadata_filter_sql(where)
    probe_filter, probe_params = _metadata_filter_sql(where, typed_price_filters=True)
    statements = []

    class Cursor:
        @property
        def connection(self):
            return self

        @contextmanager
        def transaction(self):
            yield

        def execute(self, query, params=None):
            statements.append((" ".join(query.split()), params))

        def fetchone(self):
            return {"eligible_count": 101}

        def fetchall(self):
            return [{"id": "candidate"}]

    rows, strategy, count = _optimized_query_rows(
        "vectors",
        Cursor(),
        vector_literal="[0.1,0.2]",
        n_results=100,
        where_clause=f"WHERE {rank_filter}",
        filter_clause=rank_filter,
        filter_params=rank_params,
        where=where,
        exact_filter_max_rows=100,
        post_filter_n_results=None,
        deadline=11.0,
        probe_where_clause=f"WHERE {probe_filter}",
        probe_filter_params=probe_params,
    )

    assert (rows, strategy, count) == ([{"id": "candidate"}], "hnsw_filtered", 101)
    assert "filter_city_id = %s" in statements[2][0]
    assert "filter_main_category = %s" in statements[2][0]
    assert "filter_rental_fee >= %s" in statements[2][0]
    assert statements[2][1] == ("129", "Automotive Professionals", 650.0, 101)
    assert "metadata ->> 'rental_fee'" in statements[4][0]
    assert statements[4][1] == ("[0.1,0.2]", *rank_params, "[0.1,0.2]", 100)
    assert [params for query, params in statements if "set_config" in query] == [
        (1000,),
        (750,),
    ]


@pytest.mark.parametrize(
    "eligible,expected", [(101, "hnsw_city_membership"), (50, "exact_filtered")]
)
@pytest.mark.parametrize("city", [129, {"$in": [129]}])
def test_city_membership_preserves_selective_city_ranking(eligible, expected, city):
    statements = []
    where = {"city_id": city}
    clause, params = _metadata_filter_sql(where)

    class Cursor:
        def execute(self, query, params=None):
            statements.append((" ".join(query.split()), params))

        def fetchone(self):
            return {"eligible_count": eligible}

        def fetchall(self):
            return [{"id": "candidate"}]

    rows, strategy, count = _optimized_query_rows(
        "vectors",
        Cursor(),
        vector_literal="[0.1,0.2]",
        n_results=80,
        where_clause=f"WHERE {clause}",
        filter_clause=clause,
        filter_params=params,
        where=where,
        exact_filter_max_rows=100,
        post_filter_n_results=800,
        city_membership_sql="membership",
    )

    assert (rows, strategy, count) == ([{"id": "candidate"}], expected, eligible)
    count_query, count_params = statements[0]
    assert "FROM membership WHERE city_id = %s" in count_query
    assert count_params == ("129", 101)
    if eligible > 100:
        rank_query, rank_params = statements[1]
        assert "FROM membership AS m WHERE m.city_id = %s AND m.id = v.id" in rank_query
        assert rank_params == ("[0.1,0.2]", "129", "[0.1,0.2]", 80)
    else:
        assert f"FROM vectors WHERE {clause}" in statements[2][0]


@pytest.mark.parametrize(
    "where",
    [
        {"city_id": {"$in": [129, 142]}},
        {"$and": [{"city_id": "129"}, {"user_gender": "2"}]},
        {"city_id": "129", "rental_fee": {"$lte": 500}},
    ],
)
def test_city_membership_keeps_compound_filters_on_original_path(where):
    clause, params = _metadata_filter_sql(where)
    statements = []

    class Cursor:
        @property
        def connection(self):
            return self

        @contextmanager
        def transaction(self):
            yield

        def execute(self, query, params=None):
            statements.append((query, params))

        def fetchone(self):
            return {"eligible_count": 101}

        def fetchall(self):
            return []

    _, strategy, _ = _optimized_query_rows(
        "vectors",
        Cursor(),
        vector_literal="[0.1,0.2]",
        n_results=80,
        where_clause=f"WHERE {clause}",
        filter_clause=clause,
        filter_params=params,
        where=where,
        exact_filter_max_rows=100,
        post_filter_n_results=800,
        city_membership_sql="membership",
        city_embeddings_sql="city_vectors",
        city_inline_max_rows=30000,
    )
    assert strategy == "hnsw_filtered"
    assert all("membership" not in sql for sql, _ in statements)
    assert all("city_vectors" not in sql for sql, _ in statements)
    assert statements[-1][1][1:-2] == tuple(params)


def test_pgvector_shadow_serves_legacy_and_records_equivalence(monkeypatch):
    class FakeCursor:
        rows = []

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, query, params=None):
            compact = " ".join(query.split())
            if compact.startswith("WITH eligible AS MATERIALIZED"):
                self.rows = [
                    {
                        "id": "same",
                        "document": "same document",
                        "metadata": {"city_name": "Chennai"},
                        "distance": 0.05,
                        "eligible_count": 1,
                    }
                ]
            elif compact.startswith("SELECT COUNT(*) AS eligible_count"):
                self.rows = [{"eligible_count": 1}]
            elif compact.startswith("SELECT id, document, metadata"):
                self.rows = [
                    {
                        "id": "same",
                        "document": "same document",
                        "metadata": {"city_name": "Chennai"},
                        "distance": 0.05,
                    }
                ]

        def fetchone(self):
            return self.rows[0]

        def fetchall(self):
            return self.rows

    class FakeConnection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def cursor(self):
            return FakeCursor()

    monkeypatch.setattr(
        pgvector_store,
        "postgres_connection",
        lambda *_args, **_kwargs: FakeConnection(),
    )
    collection = PgVectorCollection.__new__(PgVectorCollection)
    collection.config = PostgresRuntimeConfig(
        host="localhost",
        port=5432,
        database="vectors",
        user="vectors",
        password="secret",
    )
    collection.table = "gainr_vectors"
    collection.dimensions = 2
    collection.hnsw_ef_search = 100
    collection.query_mode = "shadow"
    collection._query_state = threading.local()
    collection._city_membership_sql = None

    results = collection.query(
        query_embeddings=[[0.1, 0.2]],
        n_results=1,
        where={"city_name": "Chennai"},
        include=["documents", "metadatas", "distances"],
        exact_filter_max_rows=100,
    )

    assert results["ids"] == [["same"]]
    metrics = collection.last_query_metrics()
    assert metrics["query_mode"] == "shadow"
    assert metrics["shadow_equal"] is True
    assert metrics["shadow_legacy_rows"] == 1
    assert metrics["shadow_optimized_rows"] == 1


def test_pgvector_shadow_optimization_failure_serves_legacy(monkeypatch):
    class FakeCursor:
        rows = []

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, query, params=None):
            compact = " ".join(query.split())
            if compact.startswith("WITH eligible AS MATERIALIZED"):
                self.rows = [
                    {
                        "id": "legacy",
                        "document": "legacy document",
                        "metadata": {"city_name": "Chennai"},
                        "distance": 0.05,
                        "eligible_count": 1,
                    }
                ]
            elif compact.startswith("SELECT COUNT(*) AS eligible_count"):
                raise RuntimeError("optimized SQL unavailable")

        def fetchall(self):
            return self.rows

    class FakeConnection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def cursor(self):
            return FakeCursor()

    monkeypatch.setattr(
        pgvector_store,
        "postgres_connection",
        lambda *_args, **_kwargs: FakeConnection(),
    )
    collection = PgVectorCollection.__new__(PgVectorCollection)
    collection.config = PostgresRuntimeConfig(
        host="localhost",
        port=5432,
        database="vectors",
        user="vectors",
        password="secret",
    )
    collection.table = "gainr_vectors"
    collection.dimensions = 2
    collection.hnsw_ef_search = 100
    collection.query_mode = "shadow"
    collection._query_state = threading.local()
    collection._city_membership_sql = None

    results = collection.query(
        query_embeddings=[[0.1, 0.2]],
        n_results=1,
        where={"city_name": "Chennai"},
        include=["documents", "metadatas", "distances"],
        exact_filter_max_rows=100,
    )

    assert results["ids"] == [["legacy"]]
    metrics = collection.last_query_metrics()
    assert metrics["shadow_equal"] is False
    assert metrics["shadow_error"] == "RuntimeError"


def test_pgvector_delete_chunks_large_id_lists(monkeypatch):
    statements = []

    class FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, query, params=None):
            statements.append((" ".join(query.split()), params))

    class FakeConnection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def cursor(self):
            return FakeCursor()

    monkeypatch.setattr(pgvector_store, "DELETE_BATCH_SIZE", 2)
    monkeypatch.setattr(
        pgvector_store,
        "postgres_connection",
        lambda *_args, **_kwargs: FakeConnection(),
    )
    collection = PgVectorCollection.__new__(PgVectorCollection)
    collection.config = PostgresRuntimeConfig(
        host="localhost",
        port=5432,
        database="vectors",
        user="vectors",
        password="secret",
    )
    collection.table = "gainr_vectors"

    collection.delete(
        ids=["1", "2", "3", "4", "5"],
        where={"source_file": "mysql:catalog.search_ready"},
    )

    assert len(statements) == 3
    assert [params for _query, params in statements] == [
        ["1", "2", "source_file", "mysql:catalog.search_ready"],
        ["3", "4", "source_file", "mysql:catalog.search_ready"],
        ["5", "source_file", "mysql:catalog.search_ready"],
    ]


def test_pgvector_source_migration_keeps_existing_target_rows(monkeypatch):
    state = {
        "source_batches": [
            [
                {
                    "id": "old-1",
                    "metadata": {
                        "source_file": "mysql:local.search_ready",
                        "source_database": "local",
                        "primary_key_value": 1,
                    },
                },
                {
                    "id": "old-2",
                    "metadata": {
                        "source_file": "mysql:local.search_ready",
                        "source_database": "local",
                        "primary_key_value": 2,
                    },
                },
            ],
            [],
        ],
        "deleted": [],
        "updated": [],
        "commits": 0,
        "rollbacks": 0,
    }

    class FakeCursor:
        def __init__(self):
            self.rows = []

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, query, params=None):
            compact = " ".join(query.split())
            if "to_regclass" in compact:
                self.rows = [{"table_name": "public.gainr_vectors"}]
            elif "SELECT id, metadata" in compact:
                self.rows = state["source_batches"].pop(0)
            elif compact.startswith("SELECT id FROM"):
                self.rows = [{"id": "new-1"}]
            elif compact.startswith("DELETE FROM"):
                state["deleted"].extend(params[0])

        def executemany(self, _query, rows):
            state["updated"].extend(rows)

        def fetchall(self):
            return self.rows

        def fetchone(self):
            return self.rows[0]

    class FakeConnection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def cursor(self):
            return FakeCursor()

        def commit(self):
            state["commits"] += 1

        def rollback(self):
            state["rollbacks"] += 1

    monkeypatch.setattr(
        pgvector_store,
        "postgres_connection",
        lambda *_args, **_kwargs: FakeConnection(),
    )
    config = PostgresRuntimeConfig(
        host="localhost",
        port=5432,
        database="vectors",
        user="vectors",
        password="secret",
    )
    collection = PgVectorCollection(config, "gainr_vectors", 768)

    migrated, kept = collection.migrate_source_namespace(
        "mysql:local.search_ready",
        "mysql:production.search_ready",
        target_database="production",
        target_id=lambda primary_key: f"new-{primary_key}",
    )

    assert (migrated, kept) == (1, 1)
    assert state["deleted"] == ["old-1"]
    assert state["updated"][0][0] == "new-2"
    assert state["updated"][0][2] == "old-2"
    updated_metadata = json.loads(state["updated"][0][1])
    assert updated_metadata["source_file"] == ("mysql:production.search_ready")
    assert updated_metadata["source_database"] == "production"
    assert state["commits"] == 1
    assert state["rollbacks"] == 1


@pytest.mark.parametrize(
    "city,eligible,expected",
    [
        (129, 0, "exact_city_inline"),
        ({"$in": [129]}, 30000, "exact_city_inline"),
        (129, 30001, "hnsw_city_membership"),
    ],
)
def test_inline_city_ranks_before_loading_documents(city, eligible, expected):
    statements = []

    class Cursor:
        def execute(self, query, params=None):
            statements.append((" ".join(query.split()), params))

        def fetchone(self):
            return {"eligible_count": eligible}

        def fetchall(self):
            return [{"id": "winner"}] if eligible else []

    where = {"city_id": city}
    clause, params = _metadata_filter_sql(where)
    rows, strategy, count = _optimized_query_rows(
        "vectors",
        Cursor(),
        vector_literal="[1,2]",
        n_results=80,
        where_clause=f"WHERE {clause}",
        filter_clause=clause,
        filter_params=params,
        where=where,
        exact_filter_max_rows=10000,
        post_filter_n_results=None,
        city_membership_sql="membership",
        city_embeddings_sql="city_vectors",
        city_inline_max_rows=30000,
    )
    assert (strategy, count) == (expected, eligible)
    assert bool(rows) == bool(eligible)
    assert statements[0][1] == ("129", 30001)
    sql, params = statements[1]
    if strategy == "exact_city_inline":
        assert "FROM city_vectors WHERE city_id = %s" in sql
        assert sql.index("LIMIT %s") < sql.index("JOIN vectors")
        assert "v.metadata ->> 'city_id' = %s" in sql
        assert params == ("[1,2]", "129", 80, "129")
    else:
        assert "FROM membership AS m" in sql
        assert "city_vectors" not in sql
