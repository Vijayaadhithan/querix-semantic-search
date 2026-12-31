import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pymysql
import pytest

from api import ProductSearchService
from core.tenant_config import (
    TenantCompatibilityConfig,
    TenantPayloadConfig,
    TenantProfile,
    TenantRateLimit,
    TenantStorageConfig,
)
from search.bm25 import PersistentBM25Index
from search.planner import deterministic_filter_query_plan, query_filter_value_index
from search.planner_catalog import resolve_query_filters
from storage.mysql import MySQLRuntimeConfig
from tenants.gainr.compatibility import (
    GainrCompatibilityService,
    GainrDatabaseRepository,
    GainrFilterResultRequest,
    GainrSearchFilter,
)
from tenants.gainr.policy import GainrSearchPolicy


def profile(tmp_path, **compatibility_overrides):
    compatibility = TenantCompatibilityConfig(
        adapter="gainr_legacy",
        **compatibility_overrides,
    )
    return TenantProfile(
        company_id="gainr",
        database=MySQLRuntimeConfig(
            host="localhost",
            port=3306,
            database="gainr",
            user="gainr",
            password="secret",
            search_table="ads_search_ready",
            content_column="embedding_content",
            bm25_column="bm25_content",
            search_id_column="id",
            result_table="ads",
            result_id_column="id",
            active_column="is_search_active",
        ),
        storage=TenantStorageConfig(
            bm25_path=tmp_path / "bm25.sqlite3",
        ),
        payload=TenantPayloadConfig(public_fields=("id",)),
        rate_limit=TenantRateLimit(),
        planner_adapter="gainr",
        api_key_envs=("GAINR_API_KEY",),
        config_path=tmp_path / "gainr.yaml",
        compatibility=compatibility,
    )


class FakeBM25:
    def count(self):
        return 10


class FakeEngine:
    def __init__(self, execution_path="semantic"):
        self.execution_path = execution_path
        self.bm25_index = FakeBM25()
        self.calls = []
        self.ranker = None

    def plan(self, query):
        return {
            "query_plan": {
                "semantic_query": query,
                "keyword_query": query,
                "target_ad_type": "offer",
                "sort_order": None,
                "execution_path": self.execution_path,
                "inferred_categories": {},
            },
            "resolved_filters": {
                "categorical": {
                    "subcategory_name": "Bike",
                    "city_name": "Chennai",
                    "rental_duration": "Per Day",
                },
                "max_rental_fee": 500,
            },
            "unresolved_filters": {},
            "query_model_metrics": {},
            "seconds": 0.0,
            "plan_cache_hit": False,
        }

    def search(self, query, limit=None, **kwargs):
        self.calls.append((query, limit, kwargs))
        return {
            "query_plan": kwargs["planned_result"]["query_plan"],
            "resolved_filters": kwargs["resolved_filters"],
            "unresolved_filters": {},
            "products": [],
            "product_ids": [1, 2],
            "query_model_metrics": {},
            "reranker_attempts": [],
        }


class FakeRepository:
    def __init__(self):
        self.boosted_ids = set()
        self.boost_rows = []
        self.catalog_call = None
        self.filter_ids_call = None
        self.hydrate_call = None
        self.ranked_page_call = None
        self.filter_variant_call = None

    def eligible_boosts(self, effective, request_filter, allowed_ad_types):
        self.boost_args = (effective, request_filter, allowed_ad_types)
        return self.boost_rows

    def active_boosted_ad_ids(self):
        return set(self.boosted_ids)

    def suggestions(self, term, limit):
        return ["Bike", "Bike Cargo Rider"][:limit]

    def filter_data(self, city_id):
        return ["Per Hour"], [{"id": 7, "area": "Churchgate"}]

    def search_catalog(self, resolved, request_filter, **kwargs):
        self.catalog_call = (resolved, request_filter, kwargs)
        return (
            [
                {
                    "id": "1",
                    "type": "1",
                    "title": "Bike",
                    "rental_fee": "350",
                    "is_rent_negotiable": "0",
                    "city_id": "456",
                    "locality_id": "7",
                    "__city_name": "Mumbai",
                    "__locality_name": "Churchgate",
                }
            ],
            41,
        )

    def count_filter_variants(self, variants, **kwargs):
        self.filter_variant_call = (variants, kwargs)
        return {name: 7 if name == "without_location" else 0 for name in variants}

    def hydrate_filtered(
        self,
        product_ids,
        resolved,
        request_filter,
        allowed_ad_types,
    ):
        self.hydrate_call = (
            product_ids,
            resolved,
            request_filter,
            allowed_ad_types,
        )
        return [
            {
                "id": "2",
                "type": "2",
                "title": "Need a bike",
                "rental_fee": "700",
                "is_rent_negotiable": "0",
                "city_id": "456",
                "locality_id": "7",
                "__city_name": "Mumbai",
                "__locality_name": "Churchgate",
            }
        ]

    def filter_product_ids(
        self,
        product_ids,
        resolved,
        request_filter,
        allowed_ad_types,
    ):
        self.filter_ids_call = (
            product_ids,
            resolved,
            request_filter,
            allowed_ad_types,
        )
        return list(product_ids)

    def hydrate_ranked_page(
        self,
        product_ids,
        resolved,
        request_filter,
        allowed_ad_types,
        *,
        page,
        page_size,
    ):
        self.ranked_page_call = (
            product_ids,
            resolved,
            request_filter,
            allowed_ad_types,
            page,
            page_size,
        )
        return self.hydrate_filtered(
            product_ids[(page - 1) * page_size : page * page_size],
            resolved,
            request_filter,
            allowed_ad_types,
        ), len(product_ids)


def service(tmp_path, execution_path="semantic", **compatibility):
    engine = FakeEngine(execution_path)
    product_service = ProductSearchService(
        engine,
        max_results=200,
        company_id="gainr",
    )
    repository = FakeRepository()
    adapter = GainrCompatibilityService(
        profile(tmp_path, **compatibility),
        product_service,
        repository=repository,
    )
    return adapter, engine, repository


class CaptureAnalyticsStore:
    def __init__(self):
        self.events = []

    def submit(self, event):
        self.events.append(event)
        return True

    def close(self):
        pass


def test_gainr_cached_plan_does_not_launch_speculative_work(tmp_path):
    adapter, engine, _ = service(tmp_path)
    request = adapter.parse_filter_result(
        {"searchTerm": "red bike", "filter": {"city_id": 129}, "page": 1}
    )
    cached = engine.plan(request.searchTerm)
    cached["plan_cache_hit"] = True
    engine.plan_for_search = lambda query: (cached, None)
    engine.start_speculative_embedding = lambda query: pytest.fail("unexpected embed")
    engine.plan = lambda query: pytest.fail("unexpected replan")
    adapter.filter_results(request)
    kwargs = engine.calls[0][2]
    assert kwargs["planned_result"]["plan_cache_hit"]
    assert kwargs["resolved_filters"]["categorical"]["city_id"] == 129
    assert "speculative_embedding_future" not in kwargs


def test_explicit_filters_override_only_matching_auto_filters(tmp_path):
    adapter, engine, repository = service(tmp_path)
    request = adapter.parse_filter_result(
        {
            "searchTerm": "cheap bike in Chennai per day",
            "filter": {
                "city_id": 456,
                "locality_id": [7, 8],
                "rental_duration": ["Per Hour"],
                "ad_type": [2],
                "fee": [1],
                "min_fee": 100,
                "max_fee": 1000,
            },
            "page": 1,
        }
    )

    response = adapter.filter_results(request, user_id="user-1")

    _, _, search_kwargs = engine.calls[0]
    effective = search_kwargs["resolved_filters"]
    categorical = effective["categorical"]
    assert categorical["subcategory_name"] == "Bike"
    assert "city_name" not in categorical
    assert categorical["city_id"] == 456
    assert categorical["locality_id"] == [7, 8]
    assert categorical["rental_duration"] == ["Per Hour"]
    assert effective["min_rental_fee"] == 100
    assert effective["max_rental_fee"] == 1000
    assert search_kwargs["allowed_ad_types"] == {"2"}
    assert search_kwargs["ranking_window"] == 40
    assert search_kwargs["hydrate_products"] is False
    assert repository.filter_ids_call is None
    assert repository.ranked_page_call[0] == [1, 2]
    assert repository.hydrate_call[0] == [1, 2]
    assert response["data"][0]["city"] == {
        "id": 456,
        "city": "Mumbai",
    }
    assert response["search_meta"]["route"] == "semantic"
    assert response["search_meta"]["ignored_auto_filters"] == {
        "city_name": "Chennai",
        "rental_duration": "Per Day",
        "max_rental_fee": 500,
        "target_ad_type": "offer",
    }


def test_deployed_gainr_filter_payload_is_accepted_and_mapped(tmp_path):
    adapter, engine, repository = service(tmp_path)
    request = adapter.parse_filter_result(
        {
            "searchTerm": "comfortable car for long travel",
            "filter": {
                "category_id": "4",
                "subcategory_id": "313",
                "category_type": "1",
                "city_id": 129,
                "attribute_value": ["4897", 5133],
                "rental_duration": ["Per Day"],
                "ad_type": [1],
                "fee": [1],
                "fee_max": "5000",
                "fee_min": "500",
                "locality_id": [156307],
                "sort_by": "1",
            },
            "page": 2,
        }
    )

    response = adapter.filter_results(request)

    assert request.filter.category_id == 4
    assert request.filter.subcategory_id == 313
    assert request.filter.category_type == 1
    assert request.filter.attribute_value == [4897, 5133]
    assert request.filter.min_fee == 500
    assert request.filter.max_fee == 5000
    assert request.filter.sort_by == 1
    search_kwargs = engine.calls[0][2]
    assert search_kwargs["resolved_filters"]["categorical"] == {
        "main_category_id": 4,
        "subcategory_id": 313,
        "city_id": 129,
        "locality_id": [156307],
        "rental_duration": ["Per Day"],
    }
    assert search_kwargs["planned_result"]["query_plan"]["sort_order"] == ("price_asc")
    assert search_kwargs["hydrate_products"] is False
    assert repository.ranked_page_call is not None
    assert response["status"] is True


def test_deployed_gainr_empty_legacy_filter_fields_do_not_fail(tmp_path):
    adapter, _, _ = service(tmp_path, execution_path="deterministic_filter")

    request = adapter.parse_filter_result(
        {
            "searchTerm": "",
            "filter": {
                "category_id": "",
                "subcategory_id": "",
                "category_type": "",
                "city_id": "",
                "attribute_value": [],
                "rental_duration": [],
                "ad_type": [],
                "fee": [],
                "fee_max": "",
                "fee_min": "",
                "locality_id": "",
                "sort_by": "",
            },
            "page": 2,
        }
    )

    response = adapter.filter_results(request)

    assert request.filter.city_id is None
    assert request.filter.locality_id == []
    assert response["current_page"] == 2
    assert response["last_page"] == 3
    assert len(response["data"]) == 1


def test_filter_result_capacity_bounds_planning_and_hydration(tmp_path):
    adapter, engine, _repository = service(tmp_path)
    adapter.product_search_service._search_slots = threading.BoundedSemaphore(1)
    adapter.product_search_service.search_slot_timeout_seconds = 0.01
    entered = threading.Event()
    release = threading.Event()
    original_plan = engine.plan

    def blocking_plan(query):
        entered.set()
        release.wait(timeout=2)
        return original_plan(query)

    engine.plan = blocking_plan
    request = adapter.parse_filter_result(
        {"searchTerm": "family bike", "filter": {}, "page": 1}
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(adapter.filter_results, request)
        assert entered.wait(timeout=1)
        second = executor.submit(adapter.filter_results, request)
        with pytest.raises(RuntimeError, match="Search capacity is busy"):
            second.result(timeout=1)
        release.set()
        assert first.result(timeout=2)["status"] is True


def test_filter_result_queues_minimized_durable_history(tmp_path):
    adapter, _engine, _repository = service(tmp_path)
    analytics = CaptureAnalyticsStore()
    adapter.product_search_service.analytics_store = analytics
    request = adapter.parse_filter_result(
        {
            "searchTerm": "family bike",
            "filter": {"city_id": 456},
            "page": 1,
        }
    )

    response = adapter.filter_results(request, user_id="user-7")

    assert response["status"] is True
    event = analytics.events[0]
    assert event.query_text == "family bike"
    assert not hasattr(event, "user_id")
    assert not hasattr(event, "filters")
    assert event.result_count == len(response["data"])
    assert event.plan_cache_hit is False
    assert event.result_cache_hit is False
    assert event.context["city_id"] == 456
    assert event.context["target_ad_type"] == "offer"
    assert "city" not in event.context
    assert event.timings_ms["total_server_ms"] == pytest.approx(
        event.duration_ms,
        abs=0.001,
    )
    assert set(event.timings_ms) >= {
        "planning_ms",
        "engine_total_ms",
        "eligibility_ms",
        "hydration_ms",
        "response_mapping_ms",
        "usage_recording_ms",
        "recent_search_ms",
    }


def test_unfiltered_semantic_search_defers_to_one_ranked_page_hydration(tmp_path):
    adapter, engine, repository = service(tmp_path)

    class RepositoryConfig:
        result_id_column = "id"

    repository.config = RepositoryConfig()

    def plan(query):
        return {
            "query_plan": {
                "semantic_query": query,
                "keyword_query": query,
                "target_ad_type": "offer",
                "sort_order": None,
                "execution_path": "semantic",
                "inferred_categories": {},
            },
            "resolved_filters": {"categorical": {}},
            "unresolved_filters": {},
            "query_model_metrics": {},
            "seconds": 0.0,
            "plan_cache_hit": False,
        }

    def search(query, limit=None, **kwargs):
        engine.calls.append((query, limit, kwargs))
        return {
            "query_plan": kwargs["planned_result"]["query_plan"],
            "resolved_filters": kwargs["resolved_filters"],
            "unresolved_filters": {},
            "products": (
                [
                    {"id": 1, "type": "1", "deleted_at": None},
                    {"id": 2, "type": "2", "deleted_at": None},
                    {"id": 3, "type": "1", "deleted_at": "2026-01-01"},
                ]
                if kwargs["hydrate_products"]
                else []
            ),
            "product_ids": [1, 2, 3],
            "query_model_metrics": {},
            "reranker_attempts": [],
        }

    engine.plan = plan
    engine.search = search
    request = GainrFilterResultRequest.model_validate(
        {"searchTerm": "something useful", "filter": {}, "page": 1}
    )

    adapter.filter_results(request)

    assert engine.calls[0][2]["hydrate_products"] is False
    assert repository.filter_ids_call is None
    assert repository.ranked_page_call[0] == [1, 2, 3]
    assert repository.hydrate_call[0] == [1, 2, 3]


def test_explicit_ids_clear_conflicting_inferred_filter_hierarchy(tmp_path):
    adapter, engine, _repository = service(tmp_path)

    def plan(_query):
        planned = FakeEngine().plan(_query)
        planned["resolved_filters"]["categorical"].update(
            {
                "main_category_name": "Audio & Video Equipments",
                "state_name": "Tamil Nadu",
                "locality_name": "T Nagar",
            }
        )
        return planned

    engine.plan = plan
    request = adapter.parse_filter_result(
        {
            "searchTerm": "camera in Chennai",
            "filter": {
                "city_id": 81,
                "subcategory_id": 313,
            },
            "page": 1,
        }
    )

    _planned, effective, meta = adapter._effective_plan(request)

    assert effective["categorical"] == {
        "rental_duration": "Per Day",
        "city_id": 81,
        "subcategory_id": 313,
    }
    assert meta["ignored_auto_filters"] == {
        "state_name": "Tamil Nadu",
        "city_name": "Chennai",
        "locality_name": "T Nagar",
        "main_category_name": "Audio & Video Equipments",
        "subcategory_name": "Bike",
    }


def test_chat_location_is_discarded_without_a_structured_location(tmp_path):
    adapter, _engine, _repository = service(tmp_path)
    request = adapter.parse_filter_result(
        {
            "searchTerm": "bike in Chennai",
            "filter": {},
            "page": 1,
        }
    )

    _planned, effective, meta = adapter._effective_plan(request)

    assert effective["categorical"] == {
        "subcategory_name": "Bike",
        "rental_duration": "Per Day",
    }
    assert meta["ignored_auto_filters"] == {
        "city_name": "Chennai",
    }


def test_zero_result_diagnostics_identify_location_blocker(tmp_path):
    adapter, _engine, repository = service(tmp_path)
    request = adapter.parse_filter_result(
        {
            "searchTerm": "bike",
            "filter": {"city_id": 81, "subcategory_id": 313},
            "page": 1,
        }
    )
    diagnostics = adapter._zero_result_filter_diagnostics(
        request,
        {
            "categorical": {
                "city_id": 81,
                "subcategory_id": 313,
            }
        },
        {"1"},
        product_ids=[10, 11],
    )

    variants, kwargs = repository.filter_variant_call
    assert set(variants) == {
        "without_category",
        "without_location",
        "without_ad_type",
    }
    assert kwargs == {"product_ids": [10, 11], "fallback_term": ""}
    assert diagnostics == {
        "evidence_complete": True,
        "diagnosis": "filter_blocked_candidates",
        "counterfactual_counts": {
            "without_category": 0,
            "without_location": 7,
            "without_ad_type": 0,
        },
        "blocking_filters": ["location"],
    }


def test_zero_result_diagnostics_do_not_delay_response(tmp_path):
    adapter, _engine, repository = service(tmp_path)
    analytics = CaptureAnalyticsStore()
    adapter.product_search_service.analytics_store = analytics
    diagnostics_started = threading.Event()
    release_diagnostics = threading.Event()

    def empty_ranked_page(*_args, **_kwargs):
        return [], 0

    def blocking_counts(variants, **kwargs):
        repository.filter_variant_call = (variants, kwargs)
        diagnostics_started.set()
        release_diagnostics.wait(timeout=2)
        return dict.fromkeys(variants, 0)

    repository.hydrate_ranked_page = empty_ranked_page
    repository.count_filter_variants = blocking_counts
    request = adapter.parse_filter_result(
        {
            "searchTerm": "bike",
            "filter": {"city_id": 81, "subcategory_id": 313},
            "page": 1,
        }
    )

    started = time.perf_counter()
    response = adapter.filter_results(request)
    response_ms = (time.perf_counter() - started) * 1000

    assert response["status"] is True
    assert response_ms < 500
    assert diagnostics_started.wait(timeout=1)
    assert analytics.events == []

    release_diagnostics.set()
    adapter.close()

    assert len(analytics.events) == 1
    event = analytics.events[0]
    assert event.context["filter_diagnostics"]["evidence_complete"] is True
    assert event.timings_ms["filter_diagnostics_ms"] >= 0
    assert event.timings_ms["total_server_ms"] == pytest.approx(
        event.duration_ms,
        abs=0.001,
    )


def test_explicit_locality_id_clears_inferred_location_hierarchy(tmp_path):
    adapter, engine, _repository = service(tmp_path)

    def plan(_query):
        planned = FakeEngine().plan(_query)
        planned["resolved_filters"]["categorical"].update(
            {
                "state_name": "Tamil Nadu",
                "locality_name": "T Nagar",
            }
        )
        return planned

    engine.plan = plan
    request = adapter.parse_filter_result(
        {
            "searchTerm": "bike near T Nagar",
            "filter": {"locality_id": [163496]},
            "page": 1,
        }
    )

    _planned, effective, _meta = adapter._effective_plan(request)

    assert effective["categorical"] == {
        "subcategory_name": "Bike",
        "rental_duration": "Per Day",
        "locality_id": [163496],
    }


def test_deterministic_result_uses_full_catalog_pagination(tmp_path):
    adapter, engine, repository = service(
        tmp_path,
        execution_path="deterministic_filter",
    )
    adapter._category_id_index = {
        "subcategory_name": {"bike": 312},
    }
    request = GainrFilterResultRequest.model_validate(
        {"searchTerm": "Bike", "filter": {}, "page": 2}
    )

    response = adapter.filter_results(request)

    assert engine.calls == []
    assert repository.catalog_call[2]["page"] == 2
    assert repository.catalog_call[2]["page_size"] == 20
    assert repository.catalog_call[2]["allowed_ad_types"] == {"1"}
    assert repository.catalog_call[0]["categorical"] == {
        "subcategory_id": 312,
        "rental_duration": "Per Day",
    }
    assert response["current_page"] == 2
    assert response["last_page"] == 3
    assert response["search_meta"]["total_results"] == 41
    monitor = adapter.product_search_service.monitor_status()
    assert monitor["completed"] == 1
    assert monitor["recent"][0]["execution_path"] == "deterministic_filter"
    assert [event["step"] for event in monitor["recent"][0]["timeline"]] == [
        "plan",
        "database_filter",
        "response_map",
        "filter_result",
    ]


def test_deterministic_search_passes_live_boosts_into_catalog_order(tmp_path):
    adapter, _, repository = service(tmp_path, execution_path="deterministic_filter")
    repository.boosted_ids = {"2"}
    request = GainrFilterResultRequest(searchTerm="Bike")
    ordinary = adapter.filter_results(request)["data"][0]
    assert repository.catalog_call[2]["boosted_ids"] == {"2"}
    assert ordinary["boost_ad_count"] == 0

    repository.boosted_ids = {"1"}
    boosted = adapter.filter_results(request)["data"][0]
    assert boosted == {**ordinary, "boost_ad_count": 1}
    assert type(boosted["boost_ad_count"]) is int


def test_catalog_results_survive_usage_record_failure(tmp_path):
    adapter, _, _ = service(tmp_path, execution_path="deterministic_filter")

    class LockedStore:
        def record(self, **kwargs):
            raise sqlite3.OperationalError("database is locked")

    adapter.product_search_service.usage_store = LockedStore()
    response = adapter.filter_results(GainrFilterResultRequest(searchTerm="Bike"))
    assert response["data"][0]["title"] == "Bike"
    assert response["search_meta"]["usage"]["tracked"] is False


@pytest.mark.parametrize("route", ["deterministic_filter", "semantic"])
def test_boost_only_filter_marks_all_returned_cards(tmp_path, route):
    adapter, _, _ = service(tmp_path, execution_path=route)
    request = GainrFilterResultRequest(
        searchTerm="bike", filter=GainrSearchFilter(category_type=3)
    )
    assert adapter.filter_results(request)["data"][0]["boost_ad_count"] == 1


def test_boost_lookup_failure_keeps_normal_search_available(tmp_path, monkeypatch):
    adapter, _, repository = service(tmp_path, execution_path="deterministic_filter")

    def unavailable():
        raise RuntimeError("boost table unavailable")

    monkeypatch.setattr(repository, "active_boosted_ad_ids", unavailable)
    response = adapter.filter_results(
        GainrFilterResultRequest.model_validate(
            {"searchTerm": "Bike", "filter": {}, "page": 1}
        )
    )

    assert response["status"] is True
    assert repository.catalog_call[2]["boosted_ids"] == set()
    assert response["data"][0]["boost_ad_count"] == 0


@pytest.mark.parametrize("execution_path", ["semantic", "direct_semantic"])
def test_semantic_routes_add_missing_matches_before_paging(
    tmp_path, monkeypatch, execution_path
):
    adapter, engine, repository = service(tmp_path, execution_path=execution_path)
    repository.boost_rows = [
        {"id": 25, "title": "Red Bike", "subcategory_name": "Bike"},
        {"id": 999, "title": "Road Bike", "subcategory_name": "Bike"},
        {"id": 24, "title": "Toyota Innova", "subcategory_name": "Car"},
    ]

    def search(query, limit=None, **kwargs):
        return {
            "query_plan": kwargs["planned_result"]["query_plan"],
            "resolved_filters": kwargs["resolved_filters"],
            "unresolved_filters": {},
            "products": [],
            "product_ids": list(range(1, 46)),
            "query_model_metrics": {},
            "reranker_attempts": [],
        }

    def hydrate(product_ids, *_args, page, page_size):
        selected = product_ids[(page - 1) * page_size : page * page_size]
        return ([{"id": product_id} for product_id in selected], len(product_ids))

    monkeypatch.setattr(engine, "search", search)
    monkeypatch.setattr(repository, "hydrate_ranked_page", hydrate)
    request = GainrFilterResultRequest.model_validate(
        {"searchTerm": "bike", "filter": {}, "page": 1}
    )

    response = adapter.filter_results(request)

    assert [card["id"] for card in response["data"]] == [25, 999, *range(1, 19)]
    assert [card["boost_ad_count"] for card in response["data"]] == [1, 1] + [0] * 18
    page_two = adapter.filter_results(request.model_copy(update={"page": 2}))
    assert [card["id"] for card in page_two["data"]] == [*range(19, 25), *range(26, 40)]
    # Ad 24 has an active boost but was not promoted for "bike".
    assert [c["id"] for c in page_two["data"] if c["boost_ad_count"]] == [24]
    assert repository.boost_args[2] == {"1"}
    repository.boost_rows = []
    expired = adapter.filter_results(request)
    assert [card["id"] for card in expired["data"]] == list(range(1, 21))
    expired_two = adapter.filter_results(request.model_copy(update={"page": 2}))
    assert all(card["boost_ad_count"] == 0 for card in expired_two["data"])
    assert response["last_page"] == 3
    assert "boosted" not in response["data"][0]


def test_semantic_result_hydrates_only_requested_twenty_row_page(
    tmp_path,
    monkeypatch,
):
    adapter, engine, repository = service(tmp_path)

    def search(query, limit=None, **kwargs):
        engine.calls.append((query, limit, kwargs))
        return {
            "query_plan": kwargs["planned_result"]["query_plan"],
            "resolved_filters": kwargs["resolved_filters"],
            "unresolved_filters": {},
            "products": [],
            "product_ids": list(range(1, 46)),
            "query_model_metrics": {},
            "reranker_attempts": [],
        }

    hydrated_pages = []

    def hydrate(
        product_ids,
        *_args,
        page,
        page_size,
    ):
        selected = product_ids[(page - 1) * page_size : page * page_size]
        hydrated_pages.append(list(selected))
        return (
            [{"id": str(product_id)} for product_id in selected],
            len(product_ids),
        )

    monkeypatch.setattr(engine, "search", search)
    monkeypatch.setattr(repository, "hydrate_ranked_page", hydrate)
    request = GainrFilterResultRequest.model_validate(
        {
            "searchTerm": "comfortable vehicle",
            "filter": {"city_id": 456},
            "page": 2,
        }
    )

    response = adapter.filter_results(request)

    assert hydrated_pages == [list(range(21, 41))]
    assert [card["id"] for card in response["data"]] == list(range(21, 41))
    assert response["current_page"] == 2
    assert response["last_page"] == 3
    assert engine.calls[0][1] == 200
    assert engine.calls[0][2]["ranking_window"] == 40


def test_ranked_page_query_preserves_order_total_and_relations(
    tmp_path,
    monkeypatch,
):
    repository = GainrDatabaseRepository(profile(tmp_path))
    executions = []

    class Cursor:
        result_index = 0

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def execute(self, sql, params):
            executions.append((sql, tuple(params)))
            self.result_index = len(executions)

        def fetchall(self):
            if self.result_index == 1:
                return [
                    {
                        "id": 2,
                        "user_id": 7,
                        "__eligible_total": 2,
                    },
                    {
                        "id": 1,
                        "user_id": 8,
                        "__eligible_total": 2,
                    },
                ]
            if self.result_index == 2:
                return [
                    {
                        "ads_id": 2,
                        "attribute_id": 959,
                        "value": "hourly",
                    }
                ]
            if self.result_index == 3:
                return [
                    {"user_id": 7, "service_ad_count": 3},
                    {"user_id": 8, "service_ad_count": 1},
                ]
            return [
                {
                    "id": 7,
                    "name": "Renter",
                },
                {
                    "id": 8,
                    "name": "Owner",
                },
            ]

    class Connection:
        def cursor(self):
            return Cursor()

        def rollback(self):
            return None

    @contextmanager
    def connection():
        yield Connection()

    monkeypatch.setattr(repository, "connection", connection)

    rows, total = repository.hydrate_ranked_page(
        [2, 1],
        {"categorical": {"city_id": 456}},
        GainrSearchFilter(),
        {"1"},
        page=1,
        page_size=20,
    )

    assert total == 2
    assert [row["id"] for row in rows] == [2, 1]
    assert rows[0]["__user"]["id"] == 7
    assert rows[0]["__user"]["name"] == "Renter"
    assert rows[0]["__ads_attributes"] == [
        {
            "ads_id": 2,
            "attribute_id": 959,
            "value": "hourly",
        }
    ]
    assert rows[1]["__ads_attributes"] == []
    assert "COUNT(*) OVER () AS __eligible_total" in executions[0][0]
    assert "AS __rank_order" in executions[0][0]
    assert "JOIN `ads` AS page_ad" in executions[0][0]
    assert "`sr`.`is_search_active` = 1" in executions[0][0]
    assert executions[0][1] == ("2", "1", 456, "1", "2", "1", 20, 0)
    assert executions[1][1] == (2, 1)


@pytest.mark.parametrize("product_ids", [[2, 1], ["2", "1"], [2, "1", "2", 1]])
def test_search_ready_ranked_page_uses_one_query_and_embedded_card_relations(
    tmp_path,
    monkeypatch,
    product_ids,
):
    repository = GainrDatabaseRepository(
        profile(tmp_path, serves_cards_from_search_ready=True)
    )
    executions = []

    class Cursor:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def execute(self, sql, params):
            executions.append((sql, tuple(params)))

        def fetchall(self):
            return [
                {
                    "id": 2,
                    "user_id": 7,
                    "city_name": "Mumbai",
                    "locality_name": "City",
                    "service_ad_count": 3,
                    "ads_attributes_json": (
                        '[{"ads_id":2,"attribute_id":959,"value":12121}]'
                    ),
                    "user_prosper_id": "AA0007",
                    "user_name": "Public User",
                    "user_photo": "profile.jpg",
                    "user_is_aadhaar_gst_verified": 1,
                    "__eligible_total": 1,
                    "__rank_order": 1,
                }
            ]

    class Connection:
        def cursor(self):
            return Cursor()

    @contextmanager
    def connection():
        yield Connection()

    monkeypatch.setattr(repository, "connection", connection)

    rows, total = repository.hydrate_ranked_page(
        product_ids,
        {"categorical": {"city_id": 456}},
        GainrSearchFilter(),
        {"1"},
        page=1,
        page_size=20,
    )

    assert total == 1
    assert len(executions) == 1
    assert "querix:gainr_ranked_search_ready_page" in executions[0][0]
    assert "JOIN `ads`" not in executions[0][0]
    assert "FROM `users`" not in executions[0][0]
    assert "FROM `ads_attributes`" not in executions[0][0]
    assert executions[0][1] == ("2", "1", 456, "1", "2", "1", 20, 0)
    assert rows[0]["__ads_attributes"] == [
        {"ads_id": 2, "attribute_id": 959, "value": 12121}
    ]
    assert rows[0]["__user"] == {
        "id": 7,
        "prosper_id": "AA0007",
        "name": "Public User",
        "photo": "profile.jpg",
        "is_aadhaar_gst_verified": 1,
    }


@pytest.mark.parametrize(
    "categorical,index_missing,expected_hint",
    [
        ({"subcategory_name": "Car"}, False, False),
        ({"city_id": 129, "subcategory_name": "Car"}, False, True),
        ({"city_id": 129, "subcategory_id": 42}, False, False),
        ({"city_id": 129, "subcategory_name": "Car"}, True, True),
    ],
)
def test_search_ready_catalog_counts_without_materializing_full_rows(
    tmp_path, monkeypatch, categorical, index_missing, expected_hint
):
    repository = GainrDatabaseRepository(
        profile(tmp_path, serves_cards_from_search_ready=True)
    )
    executions = []

    class Cursor:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def execute(self, sql, params):
            executions.append((sql, tuple(params)))
            if index_missing and "FORCE INDEX" in sql:
                raise pymysql.err.OperationalError(1176, "Index does not exist")

        def fetchone(self):
            return {"total": 41}

        def fetchall(self):
            return [
                {
                    "id": 2,
                    "user_id": 7,
                    "city_name": "Mumbai",
                    "locality_name": "City",
                    "ads_attributes_json": "[]",
                }
            ]

    class Connection:
        def cursor(self):
            return Cursor()

    @contextmanager
    def connection():
        yield Connection()

    monkeypatch.setattr(repository, "connection", connection)

    rows, total = repository.search_catalog(
        {"categorical": categorical},
        GainrSearchFilter(),
        search_term="car",
        page=1,
        page_size=20,
        sort_order=None,
        allowed_ad_types={"1"},
    )

    assert total == 41
    assert [row["id"] for row in rows] == [2]
    assert len(executions) == (3 if index_missing else 2)
    count_query, count_params = executions[0]
    assert "SELECT COUNT(*) AS total" in count_query
    assert "FORCE INDEX" not in count_query
    assert count_params == (*categorical.values(), "1")
    index_hint = "FORCE INDEX (idx_ads_search_ready_10)"
    assert (index_hint in executions[1][0]) == expected_hint
    page_query, page_params = executions[-1]
    assert "COUNT(*) OVER" not in page_query
    assert "ORDER BY sr.updated_at DESC, sr.id DESC" in page_query
    assert page_params == (*count_params, 20, 0)
    if index_missing:
        assert "FORCE INDEX" not in page_query


@pytest.mark.parametrize("sort_order", [None, "price_asc", "price_desc"])
def test_search_ready_catalog_promotes_boosts_before_sort_and_paging(
    tmp_path, monkeypatch, sort_order
):
    repository = GainrDatabaseRepository(
        profile(tmp_path, serves_cards_from_search_ready=True)
    )
    executions = []

    class Cursor:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def execute(self, sql, params):
            executions.append((sql, tuple(params)))

        def fetchone(self):
            return {"total": 41}

        def fetchall(self):
            return []

    class Connection:
        def cursor(self):
            return Cursor()

    @contextmanager
    def connection():
        yield Connection()

    monkeypatch.setattr(repository, "connection", connection)
    repository.search_catalog(
        {"categorical": {"subcategory_name": "Car"}},
        GainrSearchFilter(),
        search_term="car",
        page=2,
        page_size=20,
        sort_order=sort_order,
        allowed_ad_types={"1"},
        boosted_ids={"25", "2"},
    )

    assert len(executions) == 2
    assert "COUNT(*) AS total" in executions[0][0]
    assert "boost_ads" not in executions[0][0]
    order = executions[1][0].split("ORDER BY ")[1].split("LIMIT")[0].strip()
    if sort_order is None:
        assert order == (
            "CASE WHEN sr.id IN (%s, %s) THEN "
            "CASE WHEN sr.user_is_aadhaar_gst_verified = 1 THEN 0 ELSE 1 END "
            "ELSE 2 END, sr.updated_at DESC, sr.id DESC"
        )
    else:
        assert order.startswith("CASE WHEN sr.id IN (%s, %s) THEN 0 ELSE 1 END")
        assert "user_is_aadhaar_gst_verified" not in order
        direction = "ASC" if sort_order == "price_asc" else "DESC"
        assert f"sr.rental_fee {direction}" in order
    assert executions[1][1] == ("Car", "1", "2", "25", 20, 20)


@pytest.mark.parametrize("serves_cards_from_search_ready", [True, False])
def test_boosted_category_filter_uses_live_boost_dates(
    tmp_path, serves_cards_from_search_ready
):
    repository = GainrDatabaseRepository(
        profile(
            tmp_path,
            serves_cards_from_search_ready=serves_cards_from_search_ready,
        )
    )

    where_clause, params = repository._where_clause(
        {"categorical": {"city_id": 798}},
        GainrSearchFilter(category_type=3),
        allowed_ad_types={"1"},
    )

    assert "sr.boost_ad_count" not in where_clause
    assert "SELECT boost.ads_id FROM `boost_ads` AS boost" in where_clause
    assert "boost.deleted_at IS NULL" in where_clause
    assert "boost.start_date <= CURDATE()" in where_clause
    assert "boost.end_date >= CURDATE()" in where_clause
    assert params == [798, "1"]


def test_search_ready_catalog_retries_one_transient_mysql_disconnect(
    tmp_path,
    monkeypatch,
):
    repository = GainrDatabaseRepository(
        profile(tmp_path, serves_cards_from_search_ready=True)
    )
    connection_attempts = 0

    class OperationalError(Exception):
        pass

    class Cursor:
        def __init__(self, attempt):
            self.attempt = attempt

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def execute(self, _sql, _params):
            if self.attempt == 1:
                raise OperationalError(2013, "Lost connection during query")

        def fetchone(self):
            return {"total": 1}

        def fetchall(self):
            return [{"id": 2, "ads_attributes_json": "[]"}]

    class Connection:
        def __init__(self, attempt):
            self.attempt = attempt

        def cursor(self):
            return Cursor(self.attempt)

    @contextmanager
    def connection():
        nonlocal connection_attempts
        connection_attempts += 1
        yield Connection(connection_attempts)

    monkeypatch.setattr(repository, "connection", connection)

    rows, total = repository.search_catalog(
        {"categorical": {"subcategory_name": "Car"}},
        GainrSearchFilter(),
        search_term="car",
        page=1,
        page_size=20,
        sort_order=None,
        allowed_ad_types={"1"},
    )

    assert connection_attempts == 2
    assert total == 1
    assert [row["id"] for row in rows] == [2]


def test_search_ready_catalog_parallelizes_count_and_page_with_pool(tmp_path):
    query_barrier = threading.Barrier(2)
    queries = []

    class Cursor:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def execute(self, sql, _params):
            queries.append(sql)
            query_barrier.wait(timeout=1)

        def fetchone(self):
            return {"total": 1}

        def fetchall(self):
            return [{"id": 2, "ads_attributes_json": "[]"}]

    class Connection:
        def cursor(self):
            return Cursor()

    class Pool:
        @contextmanager
        def connection(self):
            yield Connection()

    repository = GainrDatabaseRepository(
        profile(tmp_path, serves_cards_from_search_ready=True),
        database_pool=Pool(),
    )

    rows, total = repository.search_catalog(
        {"categorical": {"subcategory_name": "Car"}},
        GainrSearchFilter(),
        search_term="car",
        page=1,
        page_size=20,
        sort_order=None,
        allowed_ad_types={"1"},
    )

    assert len(queries) == 2
    assert total == 1
    assert [row["id"] for row in rows] == [2]


def test_pooled_relation_hydration_runs_independent_queries_concurrently(
    tmp_path,
):
    active = 0
    maximum_active = 0
    lock = threading.Lock()

    class Cursor:
        rows = []

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def execute(self, sql, _params):
            nonlocal active, maximum_active
            with lock:
                active += 1
                maximum_active = max(maximum_active, active)
            time.sleep(0.02)
            with lock:
                active -= 1
            if "FROM `ads_attributes`" in sql:
                self.rows = [{"ads_id": 2, "attribute_id": 959, "value": "hourly"}]
            elif "service_ad_count" in sql:
                self.rows = [{"user_id": 7, "service_ad_count": 3}]
            else:
                self.rows = [{"id": 7, "name": "Renter"}]

        def fetchall(self):
            return self.rows

    class Connection:
        def cursor(self):
            return Cursor()

    class Pool:
        @contextmanager
        def connection(self):
            yield Connection()

    repository = GainrDatabaseRepository(
        profile(tmp_path),
        database_pool=Pool(),
    )
    rows = [{"id": 2, "user_id": 7}]

    repository._attach_attributes(rows)

    assert maximum_active >= 2
    assert rows[0]["__ads_attributes"] == [
        {"ads_id": 2, "attribute_id": 959, "value": "hourly"}
    ]
    assert rows[0]["service_ad_count"] == 3
    assert rows[0]["__user"] == {"id": 7, "name": "Renter"}


def test_public_filter_result_matches_gainr_response_envelope(tmp_path):
    adapter, _, _ = service(
        tmp_path,
        execution_path="deterministic_filter",
        emit_search_meta=False,
        image_path="https://gainr.in/uploads/post/",
    )
    request = GainrFilterResultRequest.model_validate(
        {"searchTerm": "Bike", "filter": {}, "page": 1}
    )

    response = adapter.filter_results(request)

    assert list(response) == [
        "status",
        "message",
        "data",
        "current_page",
        "last_page",
        "image_path",
    ]
    assert response["image_path"] == "https://gainr.in/uploads/post/"
    assert "search_meta" not in response


def test_card_emits_minimal_numeric_attribute_contract(tmp_path):
    adapter, _, _ = service(tmp_path)

    card = adapter._card(
        {
            "id": "235255",
            "user_id": "297587",
            "service_ad_count": "1",
            "city_id": "456",
            "locality_id": "167889",
            "__city_name": "Mumbai",
            "__locality_name": "City",
            "__ads_attributes": [
                {
                    "id": "999",
                    "ads_id": "235255",
                    "attribute_id": "959",
                    "value": "12121",
                    "created_at": "ignored",
                }
            ],
        }
    )

    assert card["service_ad_count"] == 1
    assert card["ads_attributes"] == [
        {
            "ads_id": 235255,
            "attribute_id": 959,
            "value": 12121,
        }
    ]
    assert card["city"] == {"id": 456, "city": "Mumbai"}
    assert card["locality"] == {"id": 167889, "area": "City"}


def test_card_hydrates_compact_and_verified_user_contract(tmp_path):
    adapter, _, _ = service(tmp_path)

    card = adapter._card(
        {
            "id": "235570",
            "user_id": "297952",
            "is_aadhar_gst_verified_count": "0",
            "__user": {
                "id": "297952",
                "prosper_id": "BT6310",
                "name": "Verified User",
                "available_credit": "0.00",
                "city_id": "456",
                "status": "1",
                "is_aadhaar_gst_verified": "1",
            },
        }
    )

    assert card["user"] == {
        "prosper_id": "BT6310",
        "id": 297952,
        "is_aadhaar_gst_verified": 1,
    }
    assert card["is_aadhar_gst_verified_count"] == 1
    assert card["is_aadhar_gst_verified"]["id"] == 297952
    assert card["is_aadhar_gst_verified"]["name"] == "Verified User"
    assert "available_credit" not in card["is_aadhar_gst_verified"]
    assert "email" not in card["is_aadhar_gst_verified"]
    assert "phone" not in card["is_aadhar_gst_verified"]
    assert "fcm_token" not in card["is_aadhar_gst_verified"]


def test_card_keeps_full_verification_null_for_ordinary_user(tmp_path):
    adapter, _, _ = service(tmp_path)

    card = adapter._card(
        {
            "id": "15145",
            "user_id": "4643",
            "__user": {
                "id": "4643",
                "prosper_id": "AA6934",
                "is_aadhaar_gst_verified": "0",
            },
        }
    )

    assert card["user"] == {
        "prosper_id": "AA6934",
        "id": 4643,
        "is_aadhaar_gst_verified": 0,
    }
    assert card["is_aadhar_gst_verified_count"] == 0
    assert card["is_aadhar_gst_verified"] is None


def test_gainr_repository_requires_current_ad_status(tmp_path):
    repository = GainrDatabaseRepository(profile(tmp_path))

    where_clause, params = repository._where_clause(
        {"categorical": {}},
        GainrFilterResultRequest().filter,
        allowed_ad_types={"1"},
    )

    assert "a.status = 1" in where_clause
    assert "a.deleted_at IS NULL" in where_clause
    assert "`sr`.`is_search_active` = 1" in where_clause
    assert params == ["1"]


def test_search_ready_cards_recheck_authoritative_ad_status(tmp_path):
    repository = GainrDatabaseRepository(
        profile(tmp_path, serves_cards_from_search_ready=True)
    )

    where_clause, params = repository._where_clause(
        {"categorical": {}},
        GainrFilterResultRequest().filter,
        allowed_ad_types={"1"},
    )

    assert "EXISTS (SELECT 1 FROM `ads` AS live_ad" in where_clause
    assert "live_ad.id = sr.id" in where_clause
    assert "live_ad.status = 1" in where_clause
    assert "live_ad.deleted_at IS NULL" in where_clause
    assert "`sr`.`is_search_active` = 1" in where_clause
    assert params == ["1"]


def test_gainr_repository_applies_legacy_category_and_attribute_filters(tmp_path):
    repository = GainrDatabaseRepository(
        profile(tmp_path, serves_cards_from_search_ready=True)
    )
    request_filter = GainrSearchFilter.model_validate(
        {
            "category_type": 1,
            "attribute_value": [4897, "automatic"],
        }
    )

    where_clause, params = repository._where_clause(
        {"categorical": {"main_category_id": 4, "subcategory_id": 313}},
        request_filter,
        allowed_ad_types={"1"},
    )

    assert "sr.main_category_id = %s" in where_clause
    assert "sr.subcategory_id = %s" in where_clause
    assert "sr.category_type = %s" in where_clause
    assert where_clause.count("JSON_CONTAINS") == 2
    assert "a." not in where_clause
    assert params == [
        4,
        313,
        1,
        '{"value": 4897}',
        '{"value": "automatic"}',
        "1",
    ]


def test_gainr_repository_applies_user_gender_during_final_hydration(tmp_path):
    repository = GainrDatabaseRepository(
        profile(tmp_path, serves_cards_from_search_ready=True)
    )

    where_clause, params = repository._where_clause(
        {"categorical": {"user_gender": 2}},
        GainrFilterResultRequest().filter,
        product_ids=[127869, 126564],
        allowed_ad_types={"1"},
    )

    assert "sr.user_gender = %s" in where_clause
    assert "sr.id IN (%s, %s)" in where_clause
    assert params == [2, "1", 127869, 126564]


def test_gainr_wanted_budget_keeps_rows_without_a_published_budget(tmp_path):
    repository = GainrDatabaseRepository(profile(tmp_path))

    wanted_clause, wanted_params = repository._where_clause(
        {"categorical": {}, "max_rental_fee": 1000},
        GainrFilterResultRequest().filter,
        allowed_ad_types={"2"},
    )
    offer_clause, offer_params = repository._where_clause(
        {"categorical": {}, "max_rental_fee": 1000},
        GainrFilterResultRequest().filter,
        allowed_ad_types={"1"},
    )

    assert "a.type = %s" in wanted_clause
    assert "sr.rental_fee IS NULL OR sr.rental_fee <= 1" in wanted_clause
    assert wanted_params == ["2", 1000, "2"]
    assert "sr.rental_fee IS NULL" not in offer_clause
    assert offer_params == [1000, "1"]


def test_fee_range_keys_can_be_changed_per_gainr_config(tmp_path):
    adapter, _, _ = service(
        tmp_path,
        min_fee_field="minimum_price",
        max_fee_field="maximum_price",
    )

    request = adapter.parse_filter_result(
        {
            "searchTerm": "Bike",
            "filter": {
                "minimum_price": 100,
                "maximum_price": 900,
            },
            "page": 1,
        }
    )

    assert request.filter.min_fee == 100
    assert request.filter.max_fee == 900


def test_invalid_fee_range_is_rejected():
    with pytest.raises(ValueError, match="min_fee"):
        GainrFilterResultRequest.model_validate(
            {
                "searchTerm": "Bike",
                "filter": {"min_fee": 1000, "max_fee": 100},
                "page": 1,
            }
        )


def test_recent_searches_are_isolated_by_user(tmp_path):
    adapter, _, _ = service(tmp_path)

    adapter.remember_search("user-a", "bike")
    adapter.remember_search("user-b", "camera")
    adapter.remember_search(None, "must not be shared")

    assert [item["value"] for item in adapter.recent_searches("user-a")["data"]] == [
        "bike"
    ]
    assert [item["value"] for item in adapter.recent_searches("user-b")["data"]] == [
        "camera"
    ]
    assert adapter.recent_searches(None)["data"] == []


def test_concurrent_recent_search_updates_do_not_lose_entries(tmp_path, monkeypatch):
    adapter, _, _ = service(tmp_path)
    original_get = adapter._get_cached
    active_gets = 0
    max_active_gets = 0
    counter_lock = threading.Lock()

    def slow_get(key):
        nonlocal active_gets, max_active_gets
        with counter_lock:
            active_gets += 1
            max_active_gets = max(max_active_gets, active_gets)
        time.sleep(0.01)
        try:
            return original_get(key)
        finally:
            with counter_lock:
                active_gets -= 1

    monkeypatch.setattr(adapter, "_get_cached", slow_get)
    values = [f"query-{number}" for number in range(8)]

    with ThreadPoolExecutor(max_workers=len(values)) as executor:
        list(
            executor.map(lambda value: adapter.remember_search("user-a", value), values)
        )

    recent = adapter.recent_searches("user-a")["data"]
    assert max_active_gets == 1
    assert {item["value"] for item in recent} == set(values)
    assert len({item["id"] for item in recent}) == len(values)


def test_recent_search_response_matches_gainr_contract(tmp_path, monkeypatch):
    adapter, _, _ = service(tmp_path)
    monkeypatch.setattr("tenants.gainr.compatibility.time.time", lambda: 3951.953)
    expected = [
        ("bike", 0),
        ("AA5160", 1),
        ("bike cargo rider", 0),
        ("CB7873", 1),
        ("Mumbai", 0),
        ("car", 0),
        ("Editor", 0),
        ("AY2381", 1),
        ("CB6514", 1),
        ("CA3614", 1),
    ]
    for value, _ in reversed(expected):
        adapter.remember_search("user-a", value)

    response = adapter.recent_searches("user-a")

    assert list(response) == ["status", "data"]
    assert response["status"] is True
    assert [
        (item["value"], item["is_prosper"]) for item in response["data"]
    ] == expected
    assert all(list(item) == ["id", "value", "is_prosper"] for item in response["data"])
    assert all(isinstance(item["id"], int) for item in response["data"])
    assert len({item["id"] for item in response["data"]}) == 10


def test_semantic_boost_lookup_reuses_live_card_filters(tmp_path, monkeypatch):
    repo = GainrDatabaseRepository(
        profile(tmp_path, serves_cards_from_search_ready=True)
    )
    calls = []

    class Connection:
        def cursor(self):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def execute(self, sql, params):
            calls.append((sql, params))

        def fetchall(self):
            return [{"id": 19}]

    @contextmanager
    def connection():
        yield Connection()

    monkeypatch.setattr(repo, "connection", connection)
    rows = repo.eligible_boosts(
        {"categorical": {"city_id": 129, "user_gender": 2}, "max_rental_fee": 900},
        GainrSearchFilter(attribute_value=["blue"], fee=[1]),
        {"1"},
    )
    assert rows == [{"id": 19}]
    ((sql, params),) = calls
    assert "sr.user_is_aadhaar_gst_verified" in sql.split("FROM")[0]
    for token in (
        "`sr`.`is_search_active` = 1",
        "live_ad.status = 1",
        "live_ad.deleted_at",
        "boost.start_date <= CURDATE()",
        "boost.end_date >= CURDATE()",
        "boost.deleted_at IS NULL",
        "sr.type",
        "sr.city_id",
        "sr.user_gender",
        "sr.rental_fee <=",
        "sr.is_rent_negotiable",
        "JSON_CONTAINS",
    ):
        assert token in sql
    assert params == [129, 2, '{"value": "blue"}', 900, "1", 0]


def test_semantic_degraded_boost_lookup_preserves_search(tmp_path, monkeypatch):
    adapter, _, repository = service(tmp_path)

    def unavailable(*args):
        raise RuntimeError("lookup unavailable")

    monkeypatch.setattr(repository, "eligible_boosts", unavailable)
    adapter.filter_results(GainrFilterResultRequest(searchTerm="bike"))
    assert repository.ranked_page_call[0] == [1, 2]


@pytest.mark.parametrize("route", ["deterministic_filter", "semantic"])
def test_stated_city_only_limits_promotions_without_ui_location(tmp_path, route):
    adapter, _, repo = service(tmp_path, execution_path=route)
    repo.boosted_ids = {"1", "2"}
    response = adapter.filter_results(
        GainrFilterResultRequest(searchTerm="bike Chennai")
    )
    assert response["data"][0]["boost_ad_count"] == 1
    if repo.catalog_call:
        assert repo.catalog_call[2]["boosted_ids"] == set()
    assert repo.boost_args[0]["categorical"]["city_name"] == "Chennai"
    ordinary = repo.catalog_call[0] if repo.catalog_call else repo.ranked_page_call[1]
    assert "city_name" not in ordinary["categorical"]
    adapter.filter_results(
        GainrFilterResultRequest(
            searchTerm="bike Chennai", filter=GainrSearchFilter(city_id=142)
        )
    )
    ordinary = repo.catalog_call[0] if repo.catalog_call else repo.ranked_page_call[1]
    assert ordinary["categorical"]["city_id"] == 142
    assert "city_name" not in ordinary["categorical"]


def test_explicit_category_override_downgrades_deterministic_plan_to_semantic(
    tmp_path,
):
    adapter, engine, repository = service(
        tmp_path, execution_path="deterministic_filter"
    )
    request = adapter.parse_filter_result(
        {
            "searchTerm": "Bike",
            "filter": {"category_id": 5},
            "page": 1,
        }
    )

    response = adapter.filter_results(request)
    assert response["status"] is True
    assert len(engine.calls) == 1
    assert repository.catalog_call is None
    assert engine.calls[0][2]["resolved_filters"]["categorical"] == {
        "main_category_id": 5,
        "rental_duration": "Per Day",
    }


def test_category_type_uses_ranked_page_and_memory_cache_is_bounded(tmp_path):
    adapter, _engine, repository = service(tmp_path, execution_path="semantic")
    request = adapter.parse_filter_result(
        {
            "searchTerm": "comfortable car",
            "filter": {"category_type": 2},
            "page": 1,
        }
    )
    adapter.filter_results(request)
    assert repository.ranked_page_call is not None

    adapter._MEMORY_CACHE_MAX_ENTRIES = 3
    for i in range(6):
        adapter._set_memory_cached(f"k-{i}", {"i": i}, 300)
    assert len(adapter._memory_cache) == 3
    assert "k-0" not in adapter._memory_cache
    assert "k-5" in adapter._memory_cache


@pytest.mark.parametrize(
    "inferred,selected,route",
    [
        (
            {"main_category_name": "  AUTOMOBILES "},
            {"category_id": "4"},
            "deterministic",
        ),
        ({"main_category_name": "Automobiles"}, {"category_id": 5}, "semantic"),
        ({"main_category_name": "Unknown"}, {"category_id": 4}, "semantic"),
        ({"subcategory_name": "Bike"}, {"subcategory_id": 312}, "deterministic"),
        ({"subcategory_name": "Bike"}, {"subcategory_id": 313}, "semantic"),
        (
            {"main_category_name": "Automobiles", "subcategory_name": "Bike"},
            {"category_id": 4},
            "semantic",
        ),
    ],
)
def test_catalog_routing_checks_selected_category_identity(
    tmp_path, inferred, selected, route
):
    adapter, engine, repo = service(tmp_path, execution_path="deterministic_filter")
    adapter._category_id_index = {
        "main_category_name": {"automobiles": 4},
        "subcategory_name": {"bike": 312},
    }
    query = inferred.get("subcategory_name") or inferred["main_category_name"]
    plan = engine.plan(query)
    plan["resolved_filters"] = {"categorical": inferred}
    engine.plan = lambda _query: plan
    response = adapter.filter_results(
        adapter.parse_filter_result({"searchTerm": query, "filter": selected})
    )
    assert response["search_meta"]["route"] == route
    if route == "deterministic":
        assert not engine.calls
        assert repo.catalog_call is not None
        assert response["search_meta"]["total_results"] == 41


def test_duplicate_child_uses_inferred_parent_and_selected_id(tmp_path):
    engine = FakeEngine()
    index = PersistentBM25Index(tmp_path / "driver.sqlite3")
    engine.bm25_index = index
    try:
        index.upsert(
            [
                {
                    "doc_id": child,
                    "product_id": child,
                    "content": "Acting Driver",
                    "main_category_id": parent,
                    "main_category_name": name,
                    "subcategory_id": child,
                    "subcategory_name": "Acting Driver",
                }
                for parent, name, child in [
                    (22, "Automotive Professionals", 574),
                    (35, "Other Services", 2825),
                ]
            ]
        )
        values = query_filter_value_index(index)

        def plan(query):
            qp = deterministic_filter_query_plan(
                query, values, search_policy=GainrSearchPolicy()
            )
            resolved, _ = resolve_query_filters(qp["filters"], values)
            return {
                **FakeEngine.plan(engine, query),
                "query_plan": qp,
                "resolved_filters": resolved,
            }

        engine.plan = plan
        repo = FakeRepository()
        adapter = GainrCompatibilityService(
            profile(tmp_path),
            ProductSearchService(engine, max_results=200, company_id="gainr"),
            repository=repo,
        )
        for selected in (
            {"subcategory_id": 574},
            {"category_id": "22", "subcategory_id": "574"},
        ):
            response = adapter.filter_results(
                adapter.parse_filter_result(
                    {
                        "searchTerm": "Acting Driver",
                        "filter": {"city_id": 129, "ad_type": [2], **selected},
                    }
                )
            )
            assert response["search_meta"]["route"] == "deterministic"
            assert repo.catalog_call[2]["allowed_ad_types"] == {"2"}
            assert repo.catalog_call[0]["categorical"]["subcategory_id"] == 574
        assert not engine.calls
        for selected in (
            {"subcategory_id": 2825},
            {"category_id": 35, "subcategory_id": 574},
            {"category_id": 22},
        ):
            request = adapter.parse_filter_result(
                {"searchTerm": "Acting Driver", "filter": selected}
            )
            assert (
                adapter._effective_plan(request)[0]["query_plan"]["execution_path"]
                == "semantic"
            )
    finally:
        index.close()


@pytest.mark.parametrize("sort_by", [1, 2])
@pytest.mark.parametrize("route", ["catalog", "search_ready", "joined"])
def test_explicit_price_across_pages(tmp_path, monkeypatch, sort_by, route):
    """Execute the page SQL against tied prices, a boost and disabled inventory."""
    repo = GainrDatabaseRepository(
        profile(tmp_path, serves_cards_from_search_ready=route != "joined")
    )
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.create_function("FIELD", -1, lambda value, *ids: ids.index(str(value)) + 1)
    db.executescript("""
        CREATE TABLE ads(id INTEGER PRIMARY KEY, status INTEGER,
            deleted_at TEXT, rental_fee REAL);
        CREATE TABLE ads_search_ready(id INTEGER PRIMARY KEY,is_search_active INTEGER,
            city_name TEXT,locality_name TEXT,rental_fee REAL);
        INSERT INTO ads VALUES (1,1,NULL,1500),(2,1,NULL,400),(3,1,NULL,3000),
            (4,1,NULL,1500),(5,1,NULL,1),(6,1,NULL,NULL),(7,0,NULL,9000);
        INSERT INTO ads_search_ready SELECT id,1,'Mumbai','',rental_fee FROM ads;
    """)

    class Cursor:
        def execute(self, sql, params):
            self.rows = db.execute(sql.replace("%s", "?"), params)

        def fetchone(self):
            return dict(self.rows.fetchone())

        def fetchall(self):
            return [dict(row) for row in self.rows]

    class Connection:
        @contextmanager
        def cursor(self):
            yield Cursor()

    @contextmanager
    def connection():
        yield Connection()

    monkeypatch.setattr(repo, "connection", connection)
    monkeypatch.setattr(repo, "_attach_attributes", lambda *args, **kwargs: {})
    selected = GainrSearchFilter(sort_by=sort_by)
    rows = []
    try:
        for page in (1, 2, 3):
            if route == "catalog":
                cards, total = repo.search_catalog(
                    {"categorical": {}},
                    selected,
                    search_term="",
                    page=page,
                    page_size=2,
                    sort_order="price_asc" if sort_by == 1 else "price_desc",
                    allowed_ad_types=None,
                    boosted_ids={"1"},
                )
            else:
                cards, total = repo.hydrate_ranked_page(
                    [1, 2, 3, 4, 5, 6, 7, "1"],
                    {"categorical": {}},
                    selected,
                    None,
                    page=page,
                    page_size=2,
                )
            assert total == 6
            rows.extend(cards)
        assert [row["id"] for row in rows[:4]] == (
            [2, 1, 4, 3] if sort_by == 1 else [3, 1, 4, 2]
        )
        assert {row["id"] for row in rows[4:]} == {5, 6}
    finally:
        db.close()
