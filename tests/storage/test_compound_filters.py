import getpass
import os
import uuid
from contextlib import nullcontext

import pytest

from storage.pgvector import PgVectorCollection
from storage.postgres import PostgresRuntimeConfig, postgres_connection
from storage.vector_compound_filters import ensure_compound_filters
from storage.vector_filters import _metadata_filter_sql, supports_compound_filters
from storage.vector_query import _optimized_query_rows

PRICE = {
    "$and": [
        {"city_id": {"$in": [129, 130]}},
        {"rental_fee": {"$gte": 100}},
        {"rental_fee": {"$lte": 200}},
    ]
}
DRIVER = {
    "main_category_name": "Automotive Professionals",
    "subcategory_name": "Acting Driver",
    "rental_duration": "Day",
}


@pytest.mark.parametrize(
    "where",
    [DRIVER, PRICE, {"subcategory_id": {"$in": [1, 2]}}, {"main_category_id": 12}],
)
def test_compound_inline_rechecks_original_constraints_on_winners(where):
    statements = []

    class Cursor:
        def execute(self, query, params):
            statements.append((" ".join(query.split()), params))

        def fetchone(self):
            return {"n": 30000, "with_city": 30000}

        def fetchall(self):
            return [{"id": "a"}]

    clause, values = _metadata_filter_sql(where)
    rows, strategy, eligible = _optimized_query_rows(
        "vectors",
        Cursor(),
        vector_literal="[1,2]",
        n_results=80,
        where_clause=f"WHERE {clause}",
        filter_clause=clause,
        filter_params=values,
        where=where,
        exact_filter_max_rows=100,
        post_filter_n_results=800,
        city_membership_sql="membership",
        city_embeddings_sql="embeddings",
        compound_filters_sql="filters",
        city_inline_max_rows=30000,
    )
    assert (rows, strategy, eligible) == ([{"id": "a"}], "exact_compound_inline", 30000)
    compact, params = _metadata_filter_sql(where, projected=True)
    assert "metadata" not in compact
    assert compact in statements[0][0]
    assert statements[0][1] == (*params, 30001)
    sql, arguments = statements[1]
    assert (
        sql.index("FROM filters")
        < sql.index("FROM embeddings")
        < sql.index("JOIN vectors")
    )
    assert "c.city_id = f.city_id AND c.id = f.id" in sql
    assert f"WHERE {clause}" in sql
    assert arguments == ("[1,2]", *params, 80, *values)


@pytest.mark.parametrize(
    "where",
    [
        {"$and": [DRIVER, {"unknown": "abc"}]},
        {"rental_fee": "100", "city_id": 1},
        {"rental_duration": {"$gte": 3}},
        {"locality_id": 42},
        {"user_gender": 1},
        {"rental_fee": {"$gt": 1, "$lte": 500}},
    ],
)
def test_unsupported_predicates_cannot_be_partially_projected(where):
    assert not supports_compound_filters(where)


def test_compound_inline_short_circuits_zero_matches_and_supports_gt_fee():
    where = {
        "$and": [
            {"city_id": 129},
            {"rental_fee": {"$gt": 1}},
            {"rental_fee": {"$lte": 500}},
        ]
    }
    assert supports_compound_filters(where)
    statements = []

    class Cursor:
        def execute(self, query, params):
            statements.append((" ".join(query.split()), params))

        def fetchone(self):
            return {"n": 0, "with_city": 0}

        def fetchall(self):
            raise AssertionError("Zero-match compound probe must not rank rows")

    clause, values = _metadata_filter_sql(where)
    rows, strategy, eligible = _optimized_query_rows(
        "vectors",
        Cursor(),
        vector_literal="[1,2]",
        n_results=80,
        where_clause=f"WHERE {clause}",
        filter_clause=clause,
        filter_params=values,
        where=where,
        exact_filter_max_rows=100,
        post_filter_n_results=800,
        city_membership_sql="membership",
        city_embeddings_sql="embeddings",
        compound_filters_sql="filters",
        city_inline_max_rows=30000,
    )
    assert (rows, strategy, eligible) == ([], "exact_compound_inline", 0)
    assert len(statements) == 1


@pytest.mark.parametrize("n,with_city", [(30001, 30001), (100, 99)])
def test_cityless_or_over_limit_uses_original_query(n, with_city):
    statements = []

    class Cursor:
        @property
        def connection(self):
            return self

        def transaction(self):
            return nullcontext()

        def execute(self, sql, params=None):
            statements.append(sql)

        def fetchone(self):
            return {"n": n, "with_city": with_city, "eligible_count": 101}

        def fetchall(self):
            return []

    clause, values = _metadata_filter_sql(DRIVER)
    _, strategy, _ = _optimized_query_rows(
        "vectors",
        Cursor(),
        vector_literal="[1,2]",
        n_results=80,
        where_clause=f"WHERE {clause}",
        filter_clause=clause,
        filter_params=values,
        where=DRIVER,
        exact_filter_max_rows=100,
        post_filter_n_results=800,
        city_membership_sql="membership",
        city_embeddings_sql="embeddings",
        compound_filters_sql="filters",
        city_inline_max_rows=30000,
    )
    assert strategy == "hnsw_filtered"
    assert not any("FROM embeddings" in sql for sql in statements)
    assert clause in statements[-1]


@pytest.mark.skipif(
    not os.getenv("TEST_PGVECTOR_SOCKET"), reason="needs local pgvector"
)
@pytest.mark.parametrize("upgrade", [False, True])
def test_compound_projection_lifecycle_and_exact_ranking(upgrade):
    config = PostgresRuntimeConfig(
        host=os.environ["TEST_PGVECTOR_SOCKET"],
        port=int(os.getenv("TEST_PGVECTOR_PORT", "5432")),
        user=getpass.getuser(),
        password="",
        database="postgres",
    )
    table = "test_compound_" + uuid.uuid4().hex[:12]
    options = {
        "query_mode": "optimized",
        "use_city_membership": True,
        "city_inline_max_rows": 30,
        "query_budget_ms": 5000,
    }
    collection = PgVectorCollection(config, table, 3, create=True, **options)
    try:
        docs = [
            {**DRIVER, "city_id": 129, "rental_fee": "100", "main_category_id": 12},
            {**DRIVER, "city_id": 130, "rental_fee": 200},
            {**DRIVER, "city_id": 129, "rental_fee": "invalid"},
            {**DRIVER, "city_id": 129, "rental_fee": 201, "rental_duration": "Hour"},
        ]
        collection.upsert(
            ids=list("abcd"),
            documents=list("ABCD"),
            embeddings=[[1, i, 0] for i in range(4)],
            metadatas=docs,
        )

        def search(c, where):
            return c.query(
                query_embeddings=[[1, 0, 0]],
                n_results=10,
                where=where,
                exact_filter_max_rows=30,
                include=["metadatas", "documents", "distances"],
            )

        expected = search(collection, DRIVER)
        before = PgVectorCollection(config, table, 3, compound_inline=True, **options)
        assert search(before, DRIVER) == expected
        assert before.last_query_metrics()["strategy"] == "exact_filtered"
        ensure_compound_filters(config, table)
        if upgrade:
            # Simulate the original projection with only category names.
            with postgres_connection(config) as db:
                db.execute(
                    f"ALTER TABLE {table}_compound_filters DROP COLUMN main_category_id"
                )
            old = PgVectorCollection(config, table, 3, compound_inline=True, **options)
            assert old._compound_filters_sql is None
        ensure_compound_filters(config, table)
        current = PgVectorCollection(config, table, 3, compound_inline=True, **options)
        assert search(current, {"main_category_id": 12})["ids"] == [["a"]]
        assert current.last_query_metrics()["strategy"] == "exact_compound_inline"
        assert search(current, DRIVER) == expected
        assert current.last_query_metrics()["strategy"] == "exact_compound_inline"
        assert search(current, PRICE)["ids"] == [["a", "b"]]
        current.update_metadatas(
            ids=["b"], metadatas=[{**docs[1], "rental_fee": 99, "main_category_id": 12}]
        )
        assert search(current, PRICE)["ids"] == [["a"]]
        assert search(current, {"main_category_id": 12})["ids"] == [["a", "b"]]
        current.delete(ids=["a"])
        assert search(current, PRICE)["ids"] == [[]]
        current.upsert(
            ids=["e"], documents=["E"], embeddings=[[1, 0, 0]], metadatas=[DRIVER]
        )
        assert search(current, DRIVER)["ids"] == [["e", "b", "c"]]
        assert current.last_query_metrics()["strategy"] == "exact_filtered"
        with postgres_connection(config) as db:
            db.execute(f"TRUNCATE TABLE {table}")
            assert db.execute(
                f"SELECT count(*) FROM {table}_compound_filters"
            ).fetchone() == (0,)
    finally:
        PgVectorCollection.drop_table(config, table)
