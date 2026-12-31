from __future__ import annotations

import copy
import hashlib
import logging
import math
import queue
import re
import threading
import time
from collections import OrderedDict
from typing import Any

from core.tenant_config import TenantProfile
from tenants.gainr.cards import _card, _integer, _number, _user_payload
from tenants.gainr.filter_diagnostics import zero_result_filter_diagnostics
from tenants.gainr.filtered_page import GainrPageExecutor
from tenants.gainr.models import (
    GainrFilterDataRequest,
    GainrFilterResultRequest,
    GainrSuggestionRequest,
)
from tenants.gainr.models import (
    GainrSearchFilter as GainrSearchFilter,
)
from tenants.gainr.repository import GainrDatabaseRepository

PERFORMANCE_LOGGER = logging.getLogger("uvicorn.error")
_DIAGNOSTICS_STOP = object()


class GainrCompatibilityService:
    _ZERO_RESULT_DIAGNOSTICS_QUEUE_CAPACITY = 64
    _MEMORY_CACHE_MAX_ENTRIES = 2048

    def __init__(
        self,
        profile: TenantProfile,
        product_search_service,
        shared_cache=None,
        repository: GainrDatabaseRepository | None = None,
    ):
        if profile.compatibility.adapter != "gainr_legacy":
            raise ValueError(
                f"Tenant {profile.company_id!r} has not enabled gainr_legacy"
            )
        self.profile = profile
        self.product_search_service = product_search_service
        self.engine = product_search_service.engine
        self.shared_cache = shared_cache
        self.repository = repository or GainrDatabaseRepository(
            profile,
            getattr(self.engine, "database_pool", None),
        )
        category_id_index = getattr(
            getattr(self.engine, "bm25_index", None),
            "category_id_index",
            None,
        )
        self._category_id_index = (
            category_id_index() if callable(category_id_index) else {}
        )
        paths = getattr(
            getattr(self.engine, "bm25_index", None), "subcategory_paths", None
        )
        self._subcategory_paths = paths() if callable(paths) else set()
        self._memory_cache: OrderedDict[str, tuple[float, dict[str, Any]]] = (
            OrderedDict()
        )
        self._lock = threading.RLock()
        self._diagnostics_queue: queue.Queue = queue.Queue(
            maxsize=self._ZERO_RESULT_DIAGNOSTICS_QUEUE_CAPACITY
        )
        self._diagnostics_lock = threading.Lock()
        self._diagnostics_worker: threading.Thread | None = None
        self._diagnostics_closed = False
        self._pages = GainrPageExecutor(
            self.profile,
            self.product_search_service,
            self.repository,
            self._indexed_catalog_filters,
            self._active_boosted_ad_ids,
            self._category_id_index,
        )

    def parse_filter_result(
        self,
        payload: dict[str, Any],
    ) -> GainrFilterResultRequest:
        normalized = copy.deepcopy(payload)
        raw_filter = normalized.get("filter")
        if isinstance(raw_filter, dict):
            compatibility = self.profile.compatibility
            for configured, canonical in (
                (compatibility.min_fee_field, "min_fee"),
                (compatibility.max_fee_field, "max_fee"),
            ):
                if configured in raw_filter:
                    configured_value = raw_filter.pop(configured)
                    raw_filter.setdefault(canonical, configured_value)
        request = GainrFilterResultRequest.model_validate(normalized)
        supported_fee_ids = {
            self.profile.compatibility.fixed_fee_id,
            self.profile.compatibility.negotiable_fee_id,
        }
        unsupported = sorted(set(request.filter.fee) - supported_fee_ids)
        if unsupported:
            raise ValueError(f"Unsupported fee filter IDs: {unsupported}")
        return request

    def parse_search_suggestions(
        self,
        payload: dict[str, Any],
    ) -> GainrSuggestionRequest:
        return GainrSuggestionRequest.model_validate(payload)

    def parse_filter_data(
        self,
        payload: dict[str, Any],
    ) -> GainrFilterDataRequest:
        return GainrFilterDataRequest.model_validate(payload)

    def _cache_key(self, namespace: str, value: str) -> str:
        digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
        return f"{self.profile.company_id}:{namespace}:{digest}"

    def _get_cached(self, key: str) -> dict[str, Any] | None:
        if self.shared_cache is not None:
            cached = self.shared_cache.get_json("gainr_compat", key)
            if cached is not None:
                return cached
        with self._lock:
            cached = self._memory_cache.get(key)
            if cached is None:
                return None
            expires_at, value = cached
            if expires_at <= time.monotonic():
                del self._memory_cache[key]
                return None
            self._memory_cache.move_to_end(key)
            return copy.deepcopy(value)

    def _set_cached(
        self,
        key: str,
        value: dict[str, Any],
        ttl_seconds: int,
    ) -> None:
        if self.shared_cache is not None:
            self.shared_cache.set_json(
                "gainr_compat",
                key,
                value,
                ttl_seconds,
            )
        self._set_memory_cached(key, value, ttl_seconds)

    def _set_memory_cached(
        self,
        key: str,
        value: dict[str, Any],
        ttl_seconds: int,
    ) -> None:
        now = time.monotonic()
        with self._lock:
            self._memory_cache[key] = (
                now + ttl_seconds,
                copy.deepcopy(value),
            )
            self._memory_cache.move_to_end(key)
            if len(self._memory_cache) > self._MEMORY_CACHE_MAX_ENTRIES:
                expired = [
                    cached_key
                    for cached_key, (expires_at, _cached_value) in (
                        self._memory_cache.items()
                    )
                    if expires_at <= now
                ]
                for expired_key in expired:
                    del self._memory_cache[expired_key]
            while len(self._memory_cache) > self._MEMORY_CACHE_MAX_ENTRIES:
                self._memory_cache.popitem(last=False)

    def search_suggestions(
        self,
        request: GainrSuggestionRequest,
    ) -> dict[str, Any]:
        normalized = request.term.casefold()
        key = self._cache_key("suggestions", normalized)
        cached = self._get_cached(key)
        if cached is not None:
            return cached
        values = self.repository.suggestions(
            request.term,
            self.profile.compatibility.suggestions_limit,
        )
        response = {
            "status": True,
            "data": [{"value": value} for value in values],
        }
        self._set_cached(key, response, 300)
        return response

    def filter_data(
        self,
        request: GainrFilterDataRequest,
    ) -> dict[str, Any]:
        key = self._cache_key("filter_data", str(request.city_id))
        cached = self._get_cached(key)
        if cached is not None:
            return cached
        durations, localities = self.repository.filter_data(request.city_id)
        compatibility = self.profile.compatibility
        response = {
            "data": {
                "rental_duration": {
                    "title": "Duration",
                    "value": durations,
                },
                "ad_type": {
                    "title": "Ad Type",
                    "value": [
                        {"id": 1, "value": "Offer Ads"},
                        {"id": 2, "value": "Need Ads"},
                    ],
                },
                "fee": {
                    "title": "Fee Type",
                    "value": [
                        {
                            "id": compatibility.fixed_fee_id,
                            "value": "Fixed",
                        },
                        {
                            "id": compatibility.negotiable_fee_id,
                            "value": "Negotiable",
                        },
                    ],
                },
                "localityList": {
                    "title": "Locality",
                    "value": localities,
                },
            }
        }
        self._set_cached(key, response, 900)
        return response

    def _effective_plan(
        self,
        request: GainrFilterResultRequest,
        planned: dict | None = None,
    ) -> tuple[dict, dict, dict]:
        if request.searchTerm:
            if planned is None:
                planned = self.engine.plan(request.searchTerm)
        else:
            planned = {
                "query_plan": {
                    "semantic_query": "",
                    "keyword_query": "",
                    "target_ad_type": "offer",
                    "sort_order": None,
                    "execution_path": "deterministic_filter",
                    "inferred_categories": {},
                },
                "resolved_filters": {"categorical": {}},
                "unresolved_filters": {},
                "query_model_metrics": {},
                "seconds": 0.0,
                "plan_cache_hit": False,
            }
        auto_filters = copy.deepcopy(planned["resolved_filters"])
        effective = copy.deepcopy(auto_filters)
        categorical = effective.setdefault("categorical", {})
        ignored: dict[str, Any] = {}
        # Gainr receives the selected location as structured frontend IDs on
        # mobile, web, and every other supported client. Chat text must never
        # create a competing hard geographic filter.
        for auto_key in ("state_name", "city_name", "locality_name"):
            if auto_key in categorical:
                ignored[auto_key] = categorical.pop(auto_key)
        explicit = request.filter
        replacements = (
            (
                explicit.city_id,
                ("state_name", "city_name", "locality_name"),
                "city_id",
            ),
            (
                explicit.category_id
                if explicit.category_id not in ("", None)
                else None,
                ("main_category_name", "subcategory_name"),
                "main_category_id",
            ),
            (
                explicit.subcategory_id
                if explicit.subcategory_id not in ("", None)
                else None,
                ("main_category_name", "subcategory_name"),
                "subcategory_id",
            ),
            (
                explicit.locality_id or None,
                ("state_name", "city_name", "locality_name"),
                "locality_id",
            ),
            (
                explicit.rental_duration or None,
                ("rental_duration",),
                "rental_duration",
            ),
        )
        for value, auto_keys, structured_key in replacements:
            if value is None:
                continue
            # Frontend ID filters are authoritative. Clear both the inferred
            # field and related inferred parents/children; otherwise a user
            # changing Camera to Car can retain Audio & Video as the parent,
            # or changing Chennai to Bengaluru can retain Tamil Nadu/locality
            # constraints and incorrectly produce an empty result set.
            for auto_key in auto_keys:
                if auto_key in categorical:
                    ignored[auto_key] = categorical.pop(auto_key)
            categorical[structured_key] = value
        for field_name, value in (
            ("min_rental_fee", explicit.min_fee),
            ("max_rental_fee", explicit.max_fee),
        ):
            if value is None:
                continue
            if field_name in effective:
                ignored[field_name] = effective[field_name]
            effective[field_name] = value
        if explicit.ad_type:
            ignored["target_ad_type"] = planned["query_plan"].get("target_ad_type")
        if (
            request.searchTerm
            and planned["query_plan"].get("execution_path") == "deterministic_filter"
            and ("main_category_name" in ignored or "subcategory_name" in ignored)
            and not self._matches_selected_category(ignored, explicit)
        ):
            # A matching parent alone cannot express a more specific query
            # such as "Bike" within "Automobiles".
            planned["query_plan"]["execution_path"] = "semantic"
            planned["query_plan"]["route_reason"] = "explicit_category_override"
        return (
            planned,
            effective,
            {
                "auto_filters": auto_filters,
                "ignored_auto_filters": ignored,
            },
        )

    def _matches_selected_category(
        self, inferred: dict, selected: GainrSearchFilter
    ) -> bool:
        parent = inferred.get("main_category_name")
        child = inferred.get("subcategory_name")
        parent_id = None
        if isinstance(parent, str):
            parent_id = self._category_id_index.get("main_category_name", {}).get(
                " ".join(parent.casefold().split())
            )
            if selected.category_id not in (None, "", parent_id):
                return False
        if child is None:
            return parent_id is not None and parent_id == selected.category_id
        if not isinstance(child, str) or not isinstance(selected.subcategory_id, int):
            return False
        name = " ".join(child.casefold().split())
        child_id = self._category_id_index.get("subcategory_name", {}).get(name)
        if child_id is not None:
            return child_id == selected.subcategory_id
        # "Acting Driver" occurs in multiple branches. Only an observed
        # parent/name/ID combination can disambiguate the selected child.
        return (parent_id, name, selected.subcategory_id) in self._subcategory_paths

    def _indexed_catalog_filters(self, resolved_filters: dict) -> dict:
        """Prefer existing numeric category indexes for deterministic SQL."""
        indexed = copy.deepcopy(resolved_filters)
        categorical = indexed.setdefault("categorical", {})
        for name_key, id_key in (
            ("main_category_name", "main_category_id"),
            ("subcategory_name", "subcategory_id"),
        ):
            if id_key in categorical or name_key not in categorical:
                continue
            raw_name = categorical[name_key]
            if not isinstance(raw_name, str):
                continue
            normalized = " ".join(raw_name.casefold().split())
            category_id = self._category_id_index.get(name_key, {}).get(normalized)
            if category_id is None:
                continue
            categorical.pop(name_key)
            categorical[id_key] = category_id
        return indexed

    def _active_boosted_ad_ids(self) -> set[str]:
        try:
            return self.repository.active_boosted_ad_ids()
        except Exception as exc:
            PERFORMANCE_LOGGER.warning(
                "Gainr boost lookup failed error_type=%s; using normal order",
                type(exc).__name__,
            )
            return set()

    def filter_results(
        self,
        request: GainrFilterResultRequest,
        *,
        user_id: str | None = None,
        _capacity_acquired: bool = False,
        _request_started: float | None = None,
    ) -> dict[str, Any]:
        request_started = _request_started or time.perf_counter()
        if not _capacity_acquired:
            with self.product_search_service.search_capacity_slot():
                return self.filter_results(
                    request,
                    user_id=user_id,
                    _capacity_acquired=True,
                    _request_started=request_started,
                )
        planning_started = time.perf_counter()
        plan_for_search = getattr(self.engine, "plan_for_search", None)
        planned = speculative_embedding_future = None
        if request.searchTerm and plan_for_search is not None:
            planned, speculative_embedding_future = plan_for_search(request.searchTerm)
        planned, effective, meta = self._effective_plan(request, planned)
        explicit_sort_order = {
            1: "price_asc",
            2: "price_desc",
        }.get(request.filter.sort_by)
        if explicit_sort_order is not None:
            planned["query_plan"]["sort_order"] = explicit_sort_order
        planning_ms = (time.perf_counter() - planning_started) * 1000
        page_size = self.profile.compatibility.page_size
        execution_path = planned["query_plan"].get(
            "execution_path",
            "semantic",
        )
        allowed_ad_types = (
            {str(value) for value in request.filter.ad_type}
            if request.filter.ad_type
            else {
                "2" if planned["query_plan"].get("target_ad_type") == "wanted" else "1"
            }
        )
        database_only_filters = bool(
            effective.get("categorical")
            or effective.get("min_rental_fee") is not None
            or effective.get("max_rental_fee") is not None
            or request.filter.category_type not in ("", None)
            or request.filter.fee
            or request.filter.attribute_value
        )
        page = self._pages.execute(
            request,
            planned,
            effective,
            allowed_ad_types,
            page_size=page_size,
            execution_path=execution_path,
            database_only_filters=database_only_filters,
            speculative_embedding_future=speculative_embedding_future,
        )
        card_mapping_started = time.perf_counter()
        cards = [
            self._card(row, is_boosted=str(row["id"]) in page.boosted_ids)
            for row in page.rows
        ]
        card_mapping_ms = (time.perf_counter() - card_mapping_started) * 1000
        response: dict[str, Any] = {
            "status": True,
            "message": "",
            "data": cards,
            "current_page": request.page,
            "last_page": max(1, math.ceil(page.total / page_size)),
            "image_path": self.profile.compatibility.image_path,
        }
        if self.profile.compatibility.emit_search_meta:
            response["search_meta"] = {
                "route": page.route,
                **meta,
                "explicit_filters": request.filter.model_dump(),
                "effective_filters": effective,
                "total_results": page.total,
                "result_window_limited": (
                    page.route in {"semantic", "direct_semantic"}
                    and page.window_limited
                ),
                "usage": page.usage,
            }
        recent_started = time.perf_counter()
        if request.page == 1 and request.searchTerm:
            self.remember_search(user_id, request.searchTerm)
        recent_ms = (time.perf_counter() - recent_started) * 1000
        duration_ms = (time.perf_counter() - request_started) * 1000
        page.analytics_result["_analytics_timings_ms"] = {
            "total_server_ms": duration_ms,
            "planning_ms": planning_ms,
            "engine_total_ms": page.engine_ms,
            "database_filter_ms": page.database_ms,
            "eligibility_ms": page.eligibility_ms,
            "hydration_ms": page.hydration_ms,
            "response_mapping_ms": card_mapping_ms,
            "usage_recording_ms": page.usage_ms,
            "recent_search_ms": recent_ms,
        }
        # Analytics uses client-selected structured filters, never location
        # terms inferred from chat text.
        page.analytics_result["resolved_filters"] = copy.deepcopy(effective)
        page.analytics_result["_analytics_target_ad_type"] = (
            "offer"
            if allowed_ad_types == {"1"}
            else "wanted"
            if allowed_ad_types == {"2"}
            else "offer_and_wanted"
        )
        page.analytics_result["_analytics_explicit_filters"] = (
            self.analytics_failure_context(request)["explicit_filters"]
        )
        page.analytics_result["_analytics_inferred_filters"] = (
            self.product_search_service._analytics_filter_context(
                {"resolved_filters": copy.deepcopy(meta["auto_filters"])}
            )
        )
        page.analytics_result["_analytics_ignored_filter_names"] = sorted(
            str(name) for name in meta["ignored_auto_filters"]
        )
        page.analytics_result["_analytics_candidate_counts"] = {
            "retrieved_candidates": (
                int(page.total)
                if execution_path == "deterministic_filter"
                else len(page.analytics_result.get("product_ids") or ())
            ),
            "eligible_candidates": int(page.total),
            "hydrated_results": len(cards),
            "returned_results": len(cards),
        }
        analytics_deferred = (
            page.total == 0
            and request.page == 1
            and (
                self._defer_zero_result_analytics(
                    request,
                    effective,
                    allowed_ad_types,
                    product_ids=(
                        None
                        if execution_path == "deterministic_filter"
                        else list(page.analytics_result.get("product_ids") or ())
                    ),
                    analytics_result=page.analytics_result,
                    duration_ms=duration_ms,
                    result_count=len(cards),
                    total_results=page.total,
                    trace_id=page.trace_id,
                )
            )
        )
        if not analytics_deferred:
            self.product_search_service.record_search_analytics(
                request.searchTerm,
                page.analytics_result,
                duration_ms=duration_ms,
                result_count=len(cards),
                total_results=page.total,
            )

        route_reason = planned["query_plan"].get("route_reason") or "none"
        query_words = len(re.findall(r"[^\W_]+", request.searchTerm, re.UNICODE))
        PERFORMANCE_LOGGER.info(
            "[search:%s] step=compat_response status=complete route=%s "
            "route_reason=%s query_words=%d "
            "planning_ms=%.0f engine_ms=%.0f database_ms=%.0f "
            "eligibility_source=%s "
            "eligibility_ms=%.0f "
            "hydration_ms=%.0f response_map_ms=%.0f usage_ms=%.0f "
            "recent_ms=%.0f products=%d duration_ms=%.0f",
            page.trace_id,
            page.route,
            route_reason,
            query_words,
            planning_ms,
            page.engine_ms,
            page.database_ms,
            page.eligibility_source,
            page.eligibility_ms,
            page.hydration_ms,
            card_mapping_ms,
            page.usage_ms,
            recent_ms,
            len(cards),
            duration_ms,
        )
        if page.route == "deterministic":
            self.product_search_service.record_external_search(
                request.searchTerm,
                execution_path="deterministic_filter",
                duration_ms=duration_ms,
                products=len(cards),
                timeline=[
                    {
                        "step": "plan",
                        "status": "complete",
                        "duration_ms": round(planning_ms, 3),
                        "execution_path": "deterministic_filter",
                    },
                    {
                        "step": "database_filter",
                        "status": "complete",
                        "duration_ms": round(page.database_ms, 3),
                        "page_rows": len(page.rows),
                        "total_results": page.total,
                    },
                    {
                        "step": "response_map",
                        "status": "complete",
                        "duration_ms": round(card_mapping_ms, 3),
                        "products": len(cards),
                    },
                    {
                        "step": "filter_result",
                        "status": "complete",
                        "duration_ms": round(duration_ms, 3),
                        "products": len(cards),
                    },
                ],
            )
        return response

    @staticmethod
    def _incomplete_filter_diagnostics(diagnosis: str) -> dict[str, Any]:
        return {
            "evidence_complete": False,
            "diagnosis": diagnosis,
            "counterfactual_counts": {},
            "blocking_filters": [],
        }

    def _defer_zero_result_analytics(
        self,
        request: GainrFilterResultRequest,
        effective: dict,
        allowed_ad_types: set[str],
        *,
        product_ids: list[Any] | None,
        analytics_result: dict[str, Any],
        duration_ms: float,
        result_count: int,
        total_results: int,
        trace_id: str,
    ) -> bool:
        """Run analytics-only counterfactual queries outside response latency."""
        if self.product_search_service.analytics_store is None:
            return False
        job = {
            "request": request.model_copy(deep=True),
            "effective": copy.deepcopy(effective),
            "allowed_ad_types": set(allowed_ad_types),
            "product_ids": copy.deepcopy(product_ids),
            "analytics_result": copy.deepcopy(analytics_result),
            "duration_ms": duration_ms,
            "result_count": result_count,
            "total_results": total_results,
            "trace_id": trace_id,
        }
        with self._diagnostics_lock:
            if self._diagnostics_closed:
                return False
            if self._diagnostics_worker is None:
                self._diagnostics_worker = threading.Thread(
                    target=self._run_zero_result_diagnostics,
                    name=f"zero-result-diagnostics-{self.profile.company_id}",
                    daemon=True,
                )
                self._diagnostics_worker.start()
            try:
                self._diagnostics_queue.put_nowait(job)
            except queue.Full:
                analytics_result["_analytics_filter_diagnostics"] = (
                    self._incomplete_filter_diagnostics("diagnostics_queue_full")
                )
                PERFORMANCE_LOGGER.warning(
                    "Zero-result diagnostics queue full company=%s trace_id=%s",
                    self.profile.company_id,
                    trace_id,
                )
                self.product_search_service.record_search_analytics(
                    request.searchTerm,
                    analytics_result,
                    duration_ms=duration_ms,
                    result_count=result_count,
                    total_results=total_results,
                )
            return True

    def _run_zero_result_diagnostics(self) -> None:
        while True:
            job = self._diagnostics_queue.get()
            try:
                if job is _DIAGNOSTICS_STOP:
                    return
                diagnostics_started = time.perf_counter()
                analytics_result = job["analytics_result"]
                try:
                    analytics_result["_analytics_filter_diagnostics"] = (
                        self._zero_result_filter_diagnostics(
                            job["request"],
                            job["effective"],
                            job["allowed_ad_types"],
                            product_ids=job["product_ids"],
                        )
                    )
                except Exception:
                    PERFORMANCE_LOGGER.exception(
                        "Zero-result filter diagnostics failed trace_id=%s",
                        job["trace_id"],
                    )
                    analytics_result["_analytics_filter_diagnostics"] = (
                        self._incomplete_filter_diagnostics("diagnostic_query_failed")
                    )
                diagnostics_ms = (time.perf_counter() - diagnostics_started) * 1000
                analytics_result["_analytics_timings_ms"]["filter_diagnostics_ms"] = (
                    diagnostics_ms
                )
                self.product_search_service.record_search_analytics(
                    job["request"].searchTerm,
                    analytics_result,
                    duration_ms=job["duration_ms"],
                    result_count=job["result_count"],
                    total_results=job["total_results"],
                )
                PERFORMANCE_LOGGER.info(
                    "Zero-result filter diagnostics complete company=%s "
                    "trace_id=%s duration_ms=%.0f",
                    self.profile.company_id,
                    job["trace_id"],
                    diagnostics_ms,
                )
            finally:
                self._diagnostics_queue.task_done()

    def close(self, timeout_seconds: float = 5.0) -> None:
        with self._diagnostics_lock:
            if self._diagnostics_closed:
                return
            self._diagnostics_closed = True
            worker = self._diagnostics_worker
        if worker is None:
            return
        deadline = time.monotonic() + max(timeout_seconds, 0.0)
        while self._diagnostics_queue.unfinished_tasks:
            if time.monotonic() >= deadline:
                PERFORMANCE_LOGGER.warning(
                    "Zero-result diagnostics worker did not drain company=%s",
                    self.profile.company_id,
                )
                return
            time.sleep(0.01)
        try:
            self._diagnostics_queue.put(
                _DIAGNOSTICS_STOP,
                timeout=max(timeout_seconds, 0.1),
            )
        except queue.Full:
            PERFORMANCE_LOGGER.warning(
                "Zero-result diagnostics worker could not stop company=%s",
                self.profile.company_id,
            )
            return
        worker.join(timeout=max(timeout_seconds, 0.1))

    def _zero_result_filter_diagnostics(
        self,
        request: GainrFilterResultRequest,
        effective: dict,
        allowed_ad_types: set[str],
        *,
        product_ids: list[Any] | None,
    ) -> dict[str, Any]:
        return zero_result_filter_diagnostics(
            self.repository.count_filter_variants,
            request,
            effective,
            allowed_ad_types,
            product_ids=product_ids,
        )

    @staticmethod
    def analytics_failure_context(request: GainrFilterResultRequest) -> dict[str, Any]:
        """Return safe explicit filters even when planning/search fails."""
        explicit = request.filter
        context: dict[str, Any] = {}
        for source, target in (
            ("category_id", "main_category_id"),
            ("subcategory_id", "subcategory_id"),
            ("city_id", "city_id"),
            ("locality_id", "locality_id"),
            ("rental_duration", "rental_duration"),
            ("min_fee", "min_rental_fee"),
            ("max_fee", "max_rental_fee"),
            ("sort_by", "sort_by"),
        ):
            value = getattr(explicit, source)
            if value not in (None, "", [], {}):
                context[target] = value
        if explicit.ad_type:
            context["target_ad_type"] = list(explicit.ad_type)
        return {"explicit_filters": context, **context}

    _integer = staticmethod(_integer)

    _number = staticmethod(_number)

    _user_payload = staticmethod(_user_payload)

    _card = staticmethod(_card)

    @staticmethod
    def _recent_scope(user_id: str | None) -> str | None:
        if user_id is None:
            return None
        normalized = user_id.strip()
        if not normalized or len(normalized) > 128:
            return None
        return normalized

    def remember_search(self, user_id: str | None, value: str) -> None:
        scope = self._recent_scope(user_id)
        if scope is None:
            return
        value = " ".join(value.split())
        if not value:
            return
        key = self._cache_key("recent", scope)
        ttl_seconds = self.profile.compatibility.recent_ttl_seconds
        limit = self.profile.compatibility.recent_limit
        item = {
            "id": int(time.time() * 1000),
            "value": value,
            "is_prosper": int(bool(re.fullmatch(r"[A-Za-z]{2}\d+", value))),
        }
        atomic_prepend = getattr(
            self.shared_cache,
            "prepend_unique_json_item",
            None,
        )
        if callable(atomic_prepend):
            payload = atomic_prepend(
                "gainr_compat",
                key,
                item,
                ttl_seconds,
                limit,
            )
            if payload is not None:
                self._set_memory_cached(key, payload, ttl_seconds)
                return

        # The read-modify-write must be one critical section when Redis is
        # disabled or unavailable, otherwise concurrent requests lose entries.
        with self._lock:
            cached = self._get_cached(key)
            items = list(cached.get("items", [])) if cached else []
            items = [
                existing
                for existing in items
                if str(existing.get("value", "")).casefold() != value.casefold()
            ]
            existing_ids = {
                int(existing["id"])
                for existing in items
                if str(existing.get("id", "")).isdigit()
            }
            while int(item["id"]) in existing_ids:
                item["id"] = int(item["id"]) + 1
            payload = {"items": [item, *items][:limit]}
            self._set_cached(key, payload, ttl_seconds)

    def recent_searches(self, user_id: str | None) -> dict[str, Any]:
        scope = self._recent_scope(user_id)
        if scope is None:
            return {"status": True, "data": []}
        key = self._cache_key("recent", scope)
        cached = self._get_cached(key) or {"items": []}
        return {
            "status": True,
            "data": list(cached.get("items", [])),
        }
