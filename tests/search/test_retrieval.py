from search.retrieval import VECTOR_EXACT_FILTER_MAX_ROWS, vector_search


class SqlLimitCollection:
    query_limit_requires_count = False

    def __init__(self):
        self.options = None

    def count(self):
        raise AssertionError("SQL-backed vector search must not count per query")

    def query(self, **options):
        self.options = options
        return {
            "ids": [["1"]],
            "documents": [["camera"]],
            "metadatas": [
                [
                    {
                        "primary_key_value": "1",
                        "source_file": "ads",
                        "city_id": 456,
                        "subcategory_id": 12,
                    }
                ]
            ],
            "distances": [[0.1]],
        }


def test_sql_vector_search_skips_redundant_count_round_trip():
    collection = SqlLimitCollection()
    metrics = {}

    results = vector_search(
        "camera",
        collection,
        top_k=20,
        candidate_k=80,
        query_embedding=[0.1, 0.2],
        metrics=metrics,
    )

    assert [row["id"] for row in results] == ["1"]
    assert collection.options["n_results"] == 80
    assert metrics["count_ms"] == 0.0


def test_city_exact_limit_applies_only_to_structured_city_filter():
    collection = SqlLimitCollection()
    common = {
        "query_embedding": [0.1, 0.2],
        "source_name": "ads",
        "post_filter_metadata": "adaptive",
        "city_exact_filter_max_rows": 10_000,
    }

    vector_search(
        "camera",
        collection,
        resolved_filters={"categorical": {"city_id": 456}},
        **common,
    )
    assert collection.options["exact_filter_max_rows"] == 10_000
    assert collection.options["where"] == {"city_id": 456}

    vector_search(
        "camera",
        collection,
        resolved_filters={"categorical": {"subcategory_id": 12}},
        **common,
    )
    assert collection.options["exact_filter_max_rows"] == (VECTOR_EXACT_FILTER_MAX_ROWS)


def test_vector_where_filter_excludes_unpriced_sentinels_for_max_price():
    from search.retrieval import vector_where_filter

    where = vector_where_filter(
        {"categorical": {"city_id": 129}, "max_rental_fee": 5000},
        include_unpriced=False,
    )
    assert where == {
        "$and": [
            {"city_id": 129},
            {"rental_fee": {"$gt": 1}},
            {"rental_fee": {"$lte": 5000}},
        ]
    }


def test_sql_vector_search_preserves_post_filter_overfetch():
    collection = SqlLimitCollection()
    vector_search(
        "camera",
        collection,
        top_k=20,
        candidate_k=80,
        source_name="ads",
        resolved_filters={"categorical": {"city_id": 456}},
        post_filter_metadata="adaptive",
        query_embedding=[0.1, 0.2],
    )
    assert collection.options["post_filter_n_results"] == 800


def test_metadata_matches_filters_allows_text_int_equivalence():
    from search.retrieval import metadata_matches_filters

    assert metadata_matches_filters(
        {"source_file": "ads", "city_id": "129", "subcategory_id": 12},
        "ads",
        {"categorical": {"city_id": 129, "subcategory_id": ["12"]}},
    )


def test_related_tail_pushes_ad_type_filter_into_bm25_browse(tmp_path):
    from search.bm25 import PersistentBM25Index
    from search.retrieval import related_tail_product_ids

    index = PersistentBM25Index(tmp_path / "tail-types.sqlite3")
    try:
        index.upsert(
            [
                {
                    "doc_id": f"offer-{i}",
                    "product_id": str(i),
                    "content": "bike",
                    "city_id": 129,
                    "ad_type": 1,
                }
                for i in range(1, 5)
            ]
            + [
                {
                    "doc_id": "wanted-5",
                    "product_id": "5",
                    "content": "bike",
                    "city_id": 129,
                    "ad_type": 2,
                },
                {
                    "doc_id": "legacy-6",
                    "product_id": "6",
                    "content": "bike",
                    "city_id": 129,
                },
            ]
        )
        seen_by_fetcher = []

        def fetch_types(ids):
            seen_by_fetcher.extend(str(i) for i in ids)
            return {str(i): ("2" if str(i) in {"5", "6"} else "1") for i in ids}

        ids = related_tail_product_ids(
            index,
            {"categorical": {"city_id": 129}},
            {},
            "wanted",
            limit=10,
            type_fetcher=fetch_types,
            allowed_ad_types={"2"},
        )
        assert set(ids) == {"5", "6"}
        assert set(seen_by_fetcher) == {"5", "6"}
    finally:
        index.close()
