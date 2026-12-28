"""Execute a bounded Gainr result page through catalogue or semantic retrieval."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from tenants.gainr.boosts import (
    match_boosts,
    promote,
    promotion_filters,
    scoring_documents,
)
from tenants.gainr.models import (
    GainrFilterResultRequest,
)

LOGGER = logging.getLogger("uvicorn.error")


@dataclass(frozen=True)
class GainrSearchPage:
    rows: list[dict]
    boosted_ids: set[str]
    total: int
    route: str
    usage: dict
    analytics_result: dict
    window_limited: bool
    engine_ms: float
    database_ms: float
    eligibility_ms: float
    hydration_ms: float
    usage_ms: float
    trace_id: str
    eligibility_source: str


class GainrPageExecutor:
    def __init__(
        self,
        profile,
        product_search_service,
        repository,
        indexed_filters,
        boosted_ids,
        category_index,
    ):
        self.profile = profile
        self.product_search_service = product_search_service
        self.repository = repository
        self.indexed_filters = indexed_filters
        self.boosted_ids = boosted_ids
        self.category_index = category_index

    def _boost_rows(self, request, effective, allowed_ad_types):
        try:
            return self.repository.eligible_boosts(
                effective, request.filter, allowed_ad_types
            )
        except Exception as exc:
            LOGGER.warning(
                "Gainr boost lookup failed error_type=%s; using normal order",
                type(exc).__name__,
            )
            return []

    def execute(
        self,
        request: GainrFilterResultRequest,
        planned: dict,
        effective: dict,
        allowed_ad_types: set[str],
        *,
        page_size: int,
        execution_path: str,
        database_only_filters: bool,
        speculative_embedding_future,
    ) -> GainrSearchPage:
        engine_ms = database_ms = eligibility_ms = hydration_ms = usage_ms = 0.0
        trace_id = "-"
        eligibility_source = "database"
        boost_filters = promotion_filters(request.searchTerm, planned, effective)
        if execution_path == "deterministic_filter":
            if speculative_embedding_future is not None:
                speculative_embedding_future.cancel()
            database_started = time.perf_counter()
            repository_filters = self.indexed_filters(effective)
            boosted_ids = (
                self.boosted_ids()
                if boost_filters == effective
                else {
                    str(row["id"])
                    for row in self._boost_rows(
                        request, boost_filters, allowed_ad_types
                    )
                }
            )
            rows, total = self.repository.search_catalog(
                repository_filters,
                request.filter,
                search_term=request.searchTerm,
                page=request.page,
                page_size=page_size,
                sort_order=planned["query_plan"].get("sort_order"),
                allowed_ad_types=allowed_ad_types,
                boosted_ids=boosted_ids,
            )
            database_ms = (time.perf_counter() - database_started) * 1000
            route = "deterministic"
            usage_store = self.product_search_service.usage_store
            usage_started = time.perf_counter()
            if usage_store is not None:
                usage_store.record(
                    company_id=self.profile.company_id,
                    provider="internal",
                    model="deterministic_filter",
                    operation="search",
                    status="success",
                )
            usage_ms = (time.perf_counter() - usage_started) * 1000
            usage = {
                "tracked": usage_store is not None,
                "model_requests": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "breakdown": [],
            }
            analytics_result = {
                **planned,
                "result_cache_hit": False,
                "embedding_model_metrics": {},
                "reranker_attempts": [],
            }
            window_limited = False
        else:
            database_started = time.perf_counter()
            plan = planned["query_plan"]
            boost_rows = self._boost_rows(request, boost_filters, allowed_ad_types)
            # An active campaign can appear organically even when the query
            # doesn't qualify it for promotion.
            boosted_ids = {str(row["id"]) for row in boost_rows}
            matches = match_boosts(
                boost_rows,
                request.searchTerm,
                plan,
                effective,
                getattr(
                    self.product_search_service.engine, "planner_query_aliases", {}
                ),
                self.category_index,
            )
            database_ms = (time.perf_counter() - database_started) * 1000
            engine_started = time.perf_counter()
            result = self.product_search_service.run_engine_search(
                request.searchTerm,
                capacity_acquired=True,
                limit=self.product_search_service.max_results,
                ranking_window=(self.profile.compatibility.semantic_ranked_window),
                planned_result=planned,
                **(
                    {"supplemental_documents": scoring_documents(matches)}
                    if matches
                    else {}
                ),
                resolved_filters=effective,
                allowed_ad_types=allowed_ad_types,
                **(
                    {"speculative_embedding_future": (speculative_embedding_future)}
                    if speculative_embedding_future is not None
                    else {}
                ),
                # The compatibility repository checks current eligibility and
                # hydrates the requested 20-row page from the enriched
                # search-ready projection. Avoid the engine's earlier generic
                # MySQL hydration unless a price sort needs complete rows. This
                # removes one remote database round trip from normal semantic
                # searches without changing ranking or live-ad validation.
                hydrate_products=(
                    planned["query_plan"].get("sort_order")
                    in {"price_asc", "price_desc"}
                ),
            )
            engine_ms = (time.perf_counter() - engine_started) * 1000
            promoted = promote(
                matches,
                result,
                plan.get("sort_order"),
                self.product_search_service.max_results,
            )
            if matches:
                LOGGER.info(
                    "[search:%s] Gainr boosts candidates=%d promoted=%d "
                    "lookup_ms=%.0f result_cache_hit=%s",
                    result.get("trace_id", "-"),
                    len(matches),
                    len(promoted),
                    database_ms,
                    bool(result.get("result_cache_hit")),
                )
            trace_id = str(result.get("trace_id") or "-")
            if promoted or database_only_filters or not result.get("products"):
                eligibility_source = "ranked_page"
                hydration_started = time.perf_counter()
                rows, total = self.repository.hydrate_ranked_page(
                    result.get("product_ids", []),
                    effective,
                    request.filter,
                    allowed_ad_types,
                    page=request.page,
                    page_size=page_size,
                )
                hydration_ms = (time.perf_counter() - hydration_started) * 1000
            else:
                eligibility_source = "engine_rows"
                eligibility_started = time.perf_counter()
                id_column = self.repository.config.result_id_column
                current_rows = {
                    str(row[id_column]): row
                    for row in result.get("products", [])
                    if row.get(id_column) is not None
                }
                eligible_ids = []
                for product_id in result.get("product_ids", []):
                    row = current_rows.get(str(product_id))
                    if row is None:
                        continue
                    deleted_at = row.get("deleted_at")
                    if deleted_at is not None and str(deleted_at).strip():
                        continue
                    if (
                        allowed_ad_types is not None
                        and str(row.get("type")) not in allowed_ad_types
                    ):
                        continue
                    eligible_ids.append(product_id)
                eligibility_ms = (time.perf_counter() - eligibility_started) * 1000
                total = len(eligible_ids)
                start = (request.page - 1) * page_size
                hydration_started = time.perf_counter()
                rows = self.repository.hydrate_filtered(
                    eligible_ids[start : start + page_size],
                    effective,
                    request.filter,
                    allowed_ad_types,
                )
                hydration_ms = (time.perf_counter() - hydration_started) * 1000
            window_limited = (
                len(result.get("product_ids", []))
                >= self.product_search_service.max_results
            )
            route = execution_path
            usage_started = time.perf_counter()
            usage = self.product_search_service._record_usage(result)
            usage_ms = (time.perf_counter() - usage_started) * 1000
            analytics_result = {
                **result,
                "query_model_metrics": (
                    result.get("query_model_metrics")
                    or planned.get("query_model_metrics")
                    or {}
                ),
                "plan_cache_hit": bool(planned.get("plan_cache_hit")),
            }
        if request.filter.category_type == 3:
            # The page SQL itself requires an active campaign.
            boosted_ids = {str(row["id"]) for row in rows}
        elif rows and boost_filters != effective:
            # A city mentioned in the query narrows promotion only. Organic
            # results from other cities still need their live campaign status.
            started = time.perf_counter()
            boosted_ids = boosted_ids | self.boosted_ids()
            database_ms += (time.perf_counter() - started) * 1000
        return GainrSearchPage(
            rows=rows,
            boosted_ids=boosted_ids,
            total=total,
            route=route,
            usage=usage,
            analytics_result=analytics_result,
            window_limited=window_limited,
            engine_ms=engine_ms,
            database_ms=database_ms,
            eligibility_ms=eligibility_ms,
            hydration_ms=hydration_ms,
            usage_ms=usage_ms,
            trace_id=trace_id,
            eligibility_source=eligibility_source,
        )
