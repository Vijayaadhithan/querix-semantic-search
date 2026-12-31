import time

from core.settings import (
    BM25_WEIGHT,
    MYSQL_SEARCH_ID_COLUMN,
    MYSQL_TABLE,
    RRF_CONSTANT,
    SOFT_CATEGORY_BOOST,
    UNPRICED_RENTAL_FEE_CEILING,
    VECTOR_EXACT_FILTER_MAX_ROWS,
    VECTOR_POST_FILTER_MAX_CANDIDATES,
    VECTOR_POST_FILTER_OVERFETCH_FACTOR,
    VECTOR_WEIGHT,
)
from providers.ollama import embed_text
from search.planner import OFFER_AD_TYPE, WANTED_AD_TYPE
from storage.mysql import fetch_product_types_by_ids


def metadata_matches_filters(
    metadata,
    source_name,
    resolved_filters,
    company_id=None,
    include_unpriced=False,
) -> bool:
    if metadata.get("source_file") != source_name:
        return False
    if company_id is not None and metadata.get("company_id") != company_id:
        return False
    for key, expected in resolved_filters["categorical"].items():
        actual = metadata.get(key)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected and (
                actual is None or str(actual) not in {str(value) for value in expected}
            ):
                return False
        elif actual != expected and (actual is None or str(actual) != str(expected)):
            return False

    minimum = resolved_filters.get("min_rental_fee")
    maximum = resolved_filters.get("max_rental_fee")
    if minimum is None and maximum is None:
        return True
    raw_rental_fee = metadata.get("rental_fee")
    if raw_rental_fee in (None, "") and include_unpriced:
        return True
    try:
        rental_fee = float(raw_rental_fee)
    except (TypeError, ValueError):
        return False
    if rental_fee <= UNPRICED_RENTAL_FEE_CEILING:
        return include_unpriced
    if minimum is not None and rental_fee < minimum:
        return False
    return not (maximum is not None and rental_fee > maximum)


def vector_where_filter(
    resolved_filters,
    include_unpriced=False,
):
    # Each tenant owns an isolated pgvector table. Source and tenant metadata
    # are still verified by metadata_matches_filters after vector retrieval.
    clauses = []
    for key, expected in resolved_filters.get("categorical", {}).items():
        if isinstance(expected, (list, tuple, set)):
            values = list(dict.fromkeys(expected))
            if not values:
                continue
            clauses.append({key: {"$in": values}})
        else:
            clauses.append({key: expected})
    # A wanted/request ad commonly stores 0 when its budget was not supplied.
    # Omitting the vector-store price predicate preserves those rows; the exact
    # price-or-unpriced rule is still enforced below in metadata_matches_filters.
    if not include_unpriced:
        minimum = resolved_filters.get("min_rental_fee")
        maximum = resolved_filters.get("max_rental_fee")
        if minimum is not None or maximum is not None:
            if minimum is None or minimum <= UNPRICED_RENTAL_FEE_CEILING:
                clauses.append({"rental_fee": {"$gt": UNPRICED_RENTAL_FEE_CEILING}})
            else:
                clauses.append({"rental_fee": {"$gte": minimum}})
            if maximum is not None:
                clauses.append({"rental_fee": {"$lte": maximum}})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def vector_search(
    query,
    collection,
    top_k=15,
    candidate_k=100,
    source_name=None,
    resolved_filters=None,
    embedding_provider=None,
    company_id=None,
    post_filter_metadata=False,
    city_exact_filter_max_rows=None,
    include_unpriced=False,
    metrics=None,
    query_embedding=None,
):
    metrics = metrics if metrics is not None else {}
    requires_count = getattr(collection, "query_limit_requires_count", True)
    if requires_count:
        count_started = time.perf_counter()
        row_count = collection.count()
        metrics["count_ms"] = (time.perf_counter() - count_started) * 1000
        if row_count <= 0:
            return []
    else:
        # SQL LIMIT safely exceeds the number of available rows. Avoid a
        # separate PostgreSQL connection and COUNT(*) round trip per query.
        row_count = max(candidate_k, top_k)
        metrics["count_ms"] = 0.0

    if query_embedding is None:
        embedding_started = time.perf_counter()
        query_embedding = (
            embedding_provider.embed_text(query)
            if embedding_provider is not None
            else embed_text(query)
        )
        metrics["embedding_ms"] = (time.perf_counter() - embedding_started) * 1000
        metrics["embedding_prefetch_reused"] = False
    else:
        metrics["embedding_ms"] = 0.0
        metrics["embedding_prefetch_reused"] = True
    query_options = {
        "query_embeddings": [query_embedding],
        "n_results": min(max(candidate_k, top_k), row_count),
        "include": ["documents", "metadatas", "distances"],
    }
    if source_name is not None and resolved_filters is not None:
        where_filter = vector_where_filter(
            resolved_filters,
            include_unpriced,
        )
        exact_filter_max_rows = VECTOR_EXACT_FILTER_MAX_ROWS
        if city_exact_filter_max_rows is not None and "city_id" in resolved_filters.get(
            "categorical", {}
        ):
            exact_filter_max_rows = city_exact_filter_max_rows
        overfetch_limit = min(
            max(candidate_k, top_k) * VECTOR_POST_FILTER_OVERFETCH_FACTOR,
            VECTOR_POST_FILTER_MAX_CANDIDATES,
        )
        if requires_count:
            overfetch_limit = min(overfetch_limit, row_count)
        if where_filter is not None and post_filter_metadata == "adaptive":
            query_options["where"] = where_filter
            query_options["exact_filter_max_rows"] = exact_filter_max_rows
            query_options["post_filter_n_results"] = overfetch_limit
        elif where_filter is not None and post_filter_metadata:
            # Some metadata-filtered ANN paths can be expensive on large
            # tables. Retrieve a bounded HNSW window and enforce the exact
            # constraints with metadata_matches_filters below.
            query_options["n_results"] = overfetch_limit
        elif where_filter is not None:
            query_options["where"] = where_filter
            query_options["exact_filter_max_rows"] = exact_filter_max_rows
    database_started = time.perf_counter()
    while True:
        try:
            results = collection.query(**query_options)
            break
        except TypeError as exc:
            message = str(exc)
            if (
                "post_filter_n_results" in message
                and "post_filter_n_results" in query_options
            ):
                # Older/custom adapters retain the filtered query and exact
                # selective-ranking behavior without adaptive post-filtering.
                query_options.pop("post_filter_n_results")
                continue
            if (
                "exact_filter_max_rows" in message
                and "exact_filter_max_rows" in query_options
            ):
                # Keep the database filter when an older adapter only lacks
                # the adaptive exact-ranking option.
                query_options.pop("exact_filter_max_rows")
                continue
            if "where" in message and "where" in query_options:
                # Older adapters may not expose metadata filters at all. The
                # exact metadata check below remains the correctness fallback.
                query_options.pop("where")
                continue
            raise
    metrics["database_ms"] = (time.perf_counter() - database_started) * 1000
    collection_metrics = getattr(collection, "last_query_metrics", None)
    if callable(collection_metrics):
        metrics.update(collection_metrics())

    filter_started = time.perf_counter()
    output = []
    for doc_id, text, metadata, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        if (
            source_name is not None
            and resolved_filters is not None
            and not metadata_matches_filters(
                metadata,
                source_name,
                resolved_filters,
                company_id,
                include_unpriced,
            )
        ):
            continue
        output.append(
            {
                "id": doc_id,
                "text": text,
                "metadata": metadata,
                "score": float(distance),
                "source": "vector",
            }
        )
        if len(output) >= top_k:
            break
    metrics["post_filter_ms"] = (time.perf_counter() - filter_started) * 1000
    return output


def bm25_search(
    query,
    index,
    resolved_filters,
    top_k=15,
    *,
    include_unpriced=False,
    source_name=None,
    company_id=None,
    source_type="mysql",
    search_table=MYSQL_TABLE,
    search_id_column=MYSQL_SEARCH_ID_COLUMN,
):
    ranked = index.search(
        query,
        resolved_filters,
        top_k,
        include_unpriced=include_unpriced,
    )
    if not ranked:
        return []

    return [
        {
            "id": item["doc_id"],
            "text": item.get("content", ""),
            "metadata": {
                **(item.get("metadata") or {}),
                "source_file": source_name,
                "company_id": company_id,
                "source_type": source_type,
                "source_table": search_table,
                search_id_column: item["product_id"],
            },
            "score": item["score"],
            "source": "bm25",
        }
        for item in ranked
    ]


def related_tail_product_ids(
    index,
    resolved_filters,
    inferred_categories,
    target_ad_type,
    limit,
    exclude_doc_ids=None,
    exclude_product_ids=None,
    type_fetcher=fetch_product_types_by_ids,
    sort_order=None,
    allowed_ad_types: set[str] | None = None,
):
    """Return a stable filtered tail without requiring keyword relevance."""
    if limit <= 0:
        return []

    categorical = resolved_filters.get("categorical", {})
    category_filters = {}
    category_keys = {
        "main_category": "main_category_name",
        "subcategory": "subcategory_name",
    }
    for category_key, metadata_key in category_keys.items():
        if metadata_key in categorical:
            continue
        value = (inferred_categories or {}).get(category_key)
        if value:
            category_filters[metadata_key] = value

    has_price_filter = any(
        key in resolved_filters for key in ("min_rental_fee", "max_rental_fee")
    )
    if not categorical and not category_filters and not has_price_filter:
        return []

    expected_types = (
        {str(value) for value in allowed_ad_types}
        if allowed_ad_types is not None
        else {WANTED_AD_TYPE if target_ad_type == "wanted" else OFFER_AD_TYPE}
    )
    include_unpriced = expected_types == {WANTED_AD_TYPE}
    excluded_products = {
        str(product_id) for product_id in (exclude_product_ids or set())
    }
    seen_products = set(excluded_products)
    product_ids = []
    offset = 0
    page_size = max(100, min(limit * 3, 500))

    while len(product_ids) < limit:
        browse_kwargs = {
            "category_filters": category_filters,
            "exclude_doc_ids": set(exclude_doc_ids or set()),
            "offset": offset,
            "sort_order": sort_order,
            "include_unpriced": include_unpriced,
        }
        try:
            rows = index.browse(
                resolved_filters,
                page_size,
                allowed_ad_types=expected_types,
                **browse_kwargs,
            )
        except TypeError:
            rows = index.browse(
                resolved_filters,
                page_size,
                **browse_kwargs,
            )
        if not rows:
            break
        offset += len(rows)
        row_product_ids = [row["product_id"] for row in rows]
        product_types = type_fetcher(row_product_ids)
        for product_id in row_product_ids:
            identity = str(product_id)
            if identity in seen_products:
                continue
            seen_products.add(identity)
            if product_types.get(identity) not in expected_types:
                continue
            product_ids.append(product_id)
            if len(product_ids) >= limit:
                break
        if len(rows) < page_size:
            break

    return product_ids


def merge_results(
    vector_results,
    bm25_results,
    inferred_categories=None,
    rrf_constant=RRF_CONSTANT,
    vector_weight=VECTOR_WEIGHT,
    bm25_weight=BM25_WEIGHT,
    soft_category_boost=SOFT_CATEGORY_BOOST,
):
    merged = {}
    ranked_sources = (
        ("vector", vector_results, vector_weight),
        ("bm25", bm25_results, bm25_weight),
    )
    for source, results, weight in ranked_sources:
        for rank, item in enumerate(results, start=1):
            if item["id"] not in merged:
                merged[item["id"]] = {
                    **item,
                    "source": source,
                    "fusion_score": 0.0,
                }
            elif source not in merged[item["id"]]["source"].split("+"):
                merged[item["id"]]["source"] += f"+{source}"
            merged[item["id"]]["fusion_score"] += weight / (rrf_constant + rank)

    inferred_categories = inferred_categories or {}
    metadata_keys = {
        "main_category": "main_category_name",
        "subcategory": "subcategory_name",
    }
    for item in merged.values():
        metadata = item.get("metadata") or {}
        for category_key, metadata_key in metadata_keys.items():
            expected = inferred_categories.get(category_key)
            if expected is not None and metadata.get(metadata_key) == expected:
                item["fusion_score"] += soft_category_boost

    return sorted(
        merged.values(),
        key=lambda item: item["fusion_score"],
        reverse=True,
    )


def extract_product_ids(
    candidates,
    search_table=MYSQL_TABLE,
    search_id_column=MYSQL_SEARCH_ID_COLUMN,
):
    product_ids = []
    seen = set()

    for result in candidates:
        metadata = result.get("metadata") or {}
        if metadata.get("source_type") not in {"mysql", "postgres"}:
            continue
        if metadata.get("source_table") != search_table:
            continue

        product_id = metadata.get(search_id_column)
        if (
            product_id is None
            and metadata.get("primary_key_column") == search_id_column
        ):
            product_id = metadata.get("primary_key_value")
        if product_id is None:
            continue

        identity = str(product_id)
        if identity in seen:
            continue
        seen.add(identity)
        product_ids.append(product_id)
    return product_ids


def filter_candidates_by_ad_type(
    candidates,
    target_ad_type: str,
    connection=None,
    type_fetcher=None,
    search_table=MYSQL_TABLE,
    search_id_column=MYSQL_SEARCH_ID_COLUMN,
    allowed_ad_types: set[str] | None = None,
):
    expected_types = (
        {str(value) for value in allowed_ad_types}
        if allowed_ad_types is not None
        else {WANTED_AD_TYPE if target_ad_type == "wanted" else OFFER_AD_TYPE}
    )
    product_ids = extract_product_ids(
        candidates,
        search_table=search_table,
        search_id_column=search_id_column,
    )
    if type_fetcher is None:
        product_types = fetch_product_types_by_ids(
            product_ids,
            connection=connection,
        )
    else:
        product_types = type_fetcher(product_ids)

    filtered = []
    for candidate in candidates:
        candidate_ids = extract_product_ids(
            [candidate],
            search_table=search_table,
            search_id_column=search_id_column,
        )
        if not candidate_ids:
            continue
        if product_types.get(str(candidate_ids[0])) in expected_types:
            filtered.append(candidate)
    return filtered
