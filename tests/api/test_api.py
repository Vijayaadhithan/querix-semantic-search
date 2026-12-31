import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import api
from api import (
    ExpiredCursorError,
    ProductSearchService,
    SearchCapacityError,
    SearchRequest,
    SearchSessionStore,
    TenantServicePool,
    create_app,
)
from api.readiness import readiness_response
from core.rate_limit import TenantRateLimiter
from core.tenant_config import (
    TenantCompatibilityConfig,
    TenantPayloadConfig,
    TenantProfile,
    TenantRateLimit,
    TenantRegistry,
    TenantStorageConfig,
)
from storage.index_generations import read_generation_state, record_candidate_ready
from storage.mysql import MySQLRuntimeConfig
from storage.postgres import PostgresRuntimeConfig
from storage.usage import MonthlyUsageStore
from tenants.gainr.compatibility import GainrFilterResultRequest


class CaptureAnalyticsStore:
    def __init__(self):
        self.events = []

    def submit(self, event):
        self.events.append(event)
        return True

    def close(self):
        pass


class FakeBM25Index:
    def count(self):
        return 12


class FakeEngine:
    def __init__(self):
        self.bm25_index = FakeBM25Index()
        self.calls = []
        self.ranker = None
        self.reranker_loads = 0

    def ensure_reranker(self):
        if self.ranker is not None:
            return 0.0
        self.reranker_loads += 1
        self.ranker = object()
        return 0.123

    def search(self, query, limit=None):
        self.calls.append((query, limit))
        return {
            "query_plan": {
                "semantic_query": query,
                "keyword_query": query,
                "target_ad_type": "offer",
                "sort_order": "price_asc",
            },
            "resolved_filters": {"categorical": {"city_name": "Chennai"}},
            "unresolved_filters": {},
            "seconds": 0.01,
            "vector_seconds": 0.02,
            "bm25_seconds": 0.003,
            "reranker_load_seconds": 0.0,
            "reranker_seconds": 0.04,
            "products": [
                {
                    "id": number,
                    "title": f"Product {number}",
                    "mobile": "private",
                }
                for number in range(1, 6)
            ],
        }


def tenant_profile(
    tmp_path: Path,
    company_id: str,
    *,
    public_fields=("id", "title"),
    field_mapping=None,
    requests_per_minute=60,
    burst=10,
    request_mapping=None,
    endpoint_slug="",
    compatibility=None,
    prewarm_on_startup=False,
    prewarm_mode="read",
):
    return TenantProfile(
        company_id=company_id,
        database=MySQLRuntimeConfig(
            host="localhost",
            port=3306,
            database=f"db_{company_id}",
            user=company_id,
            password="secret",
            search_table="search_ready",
            content_column="embedding_content",
            bm25_column="bm25_content",
            search_id_column="id",
            result_table="products",
            result_id_column="id",
        ),
        storage=TenantStorageConfig(
            bm25_path=tmp_path / company_id / "bm25.sqlite3",
            pgvector_database=PostgresRuntimeConfig(
                host="localhost",
                port=5432,
                database="vectors",
                user="vectors",
                password="secret",
            ),
            pgvector_table=f"{company_id}_vectors",
            pgvector_prewarm_on_startup=prewarm_on_startup,
            pgvector_prewarm_mode=prewarm_mode,
        ),
        payload=TenantPayloadConfig(
            public_fields=tuple(public_fields),
            field_mapping=field_mapping or {},
            filter_schema={"category": "keyword"},
            request_mapping=request_mapping or {},
        ),
        rate_limit=TenantRateLimit(
            requests_per_minute=requests_per_minute,
            burst=burst,
        ),
        planner_adapter="gainr",
        api_key_envs=(f"{company_id.upper()}_API_KEY",),
        config_path=tmp_path / f"{company_id}.yaml",
        endpoint_slug=endpoint_slug,
        compatibility=compatibility or TenantCompatibilityConfig(),
    )


def test_tenant_pool_prewarms_enabled_pgvector_index(tmp_path, monkeypatch):
    profile = tenant_profile(
        tmp_path,
        "alpha",
        prewarm_on_startup=True,
        prewarm_mode="buffer",
    )
    registry = TenantRegistry(
        {"alpha": profile},
        api_keys={"alpha": ["alpha-key"]},
    )
    calls = []

    class FakeCollection:
        def prewarm_hnsw_index(self, *, mode):
            calls.append(mode)
            return {
                "index": "public.alpha_vectors_embedding_hnsw",
                "mode": mode,
                "blocks": 10,
                "bytes": 81920,
                "duration_ms": 12.0,
            }

    monkeypatch.setattr(
        api,
        "get_tenant_vector_collection",
        lambda *_args, **_kwargs: FakeCollection(),
    )
    pool = TenantServicePool(registry)

    result = pool.prewarm_pgvector_indexes()

    assert calls == ["buffer"]
    assert result["alpha"]["status"] == "complete"
    assert result["alpha"]["blocks"] == 10


def test_tenant_pool_hot_promotes_generation_without_closing_active_service(
    tmp_path,
    monkeypatch,
):
    profile = tenant_profile(tmp_path, "alpha")
    registry = TenantRegistry(
        {"alpha": profile},
        api_keys={"alpha": ["alpha-key"]},
    )
    pool = TenantServicePool(registry)

    class SwapService:
        def __init__(self, generation, slot):
            self.index_generation = generation
            self.index_generation_slot = slot
            self.closed = False

        def readiness(self):
            return {"ok": True, "components": {}}

        def monitor_status(self):
            return {"active": 0}

        def close(self):
            self.closed = True

    old = SwapService("legacy-a", "a")
    new = SwapService("run-1", "b")
    pool._services["alpha"] = old
    record_candidate_ready(
        profile,
        slot="b",
        generation="run-1",
        validation={"source_rows": 10, "vectors": 10, "bm25": 10},
    )
    monkeypatch.setattr(pool, "_build_service", lambda *_args, **_kwargs: new)

    result = pool.activate_candidate(
        "alpha",
        slot="b",
        generation="run-1",
    )

    assert result["status"] == "promoted"
    assert result["previous_generation"] == "legacy-a"
    assert pool.get("alpha") is new
    assert old.closed is False
    assert read_generation_state(profile)["active_slot"] == "b"
    pool.close()
    assert old.closed is True
    assert new.closed is True


def test_tenant_pool_eviction_waits_for_grace_and_active_searches(
    tmp_path,
    monkeypatch,
):
    profiles = {
        company_id: tenant_profile(tmp_path, company_id)
        for company_id in ("alpha", "beta")
    }
    registry = TenantRegistry(
        profiles,
        api_keys={"alpha": ["alpha-key"], "beta": ["beta-key"]},
    )
    pool = TenantServicePool(registry, max_services=1)
    now = [100.0]

    class EvictedService:
        def __init__(self, company_id):
            self.company_id = company_id
            self.active = 0
            self.closed = False

        def monitor_status(self):
            return {"active": self.active}

        def close(self):
            self.closed = True

    services = {}

    def build(profile, **_kwargs):
        service = EvictedService(profile.company_id)
        services[profile.company_id] = service
        return service

    monkeypatch.setattr("api.tenants.time.monotonic", lambda: now[0])
    monkeypatch.setattr(pool, "_build_service", build)

    alpha = pool.get("alpha")
    pool.get("beta")
    assert alpha.closed is False

    now[0] += 301
    alpha.active = 1
    pool.get("beta")
    assert alpha.closed is False

    alpha.active = 0
    pool.get("beta")
    assert alpha.closed is True
    pool.close()


def test_candidate_build_does_not_block_requests_on_active_generation(
    tmp_path,
    monkeypatch,
):
    profile = tenant_profile(tmp_path, "alpha")
    registry = TenantRegistry(
        {"alpha": profile},
        api_keys={"alpha": ["alpha-key"]},
    )
    pool = TenantServicePool(registry)
    build_started = threading.Event()
    finish_build = threading.Event()

    class SwapService:
        def __init__(self, generation, slot):
            self.index_generation = generation
            self.index_generation_slot = slot

        def readiness(self):
            return {"ok": True, "components": {}}

        def monitor_status(self):
            return {"active": 0}

        def close(self):
            pass

    old = SwapService("legacy-a", "a")
    new = SwapService("run-2", "b")
    pool._services["alpha"] = old
    record_candidate_ready(
        profile,
        slot="b",
        generation="run-2",
        validation={"source_rows": 10, "vectors": 10, "bm25": 10},
    )

    def build(*_args, **_kwargs):
        build_started.set()
        finish_build.wait(timeout=2)
        return new

    monkeypatch.setattr(pool, "_build_service", build)
    with ThreadPoolExecutor(max_workers=1) as executor:
        promotion = executor.submit(
            pool.activate_candidate,
            "alpha",
            slot="b",
            generation="run-2",
        )
        assert build_started.wait(timeout=1)
        assert pool.get("alpha") is old
        finish_build.set()
        assert promotion.result(timeout=2)["status"] == "promoted"

    assert pool.get("alpha") is new
    pool.close()


def test_tenant_pool_rolls_back_without_closing_active_service(tmp_path, monkeypatch):
    profile = tenant_profile(tmp_path, "alpha")
    registry = TenantRegistry(
        {"alpha": profile},
        api_keys={"alpha": ["alpha-key"]},
    )
    pool = TenantServicePool(registry)

    class SwapService:
        def __init__(self, generation, slot):
            self.index_generation = generation
            self.index_generation_slot = slot
            self.closed = False

        def readiness(self):
            return {"ok": True, "components": {}}

        def monitor_status(self):
            return {"active": 0}

        def close(self):
            self.closed = True

    old = SwapService("legacy-a", "a")
    current = SwapService("run-1", "b")
    restored = SwapService("legacy-a", "a")
    pool._services["alpha"] = old
    record_candidate_ready(
        profile,
        slot="b",
        generation="run-1",
        validation={"source_rows": 10, "vectors": 10, "bm25": 10},
    )
    monkeypatch.setattr(pool, "_build_service", lambda *_args, **_kwargs: current)
    pool.activate_candidate("alpha", slot="b", generation="run-1")
    monkeypatch.setattr(pool, "_build_service", lambda *_args, **_kwargs: restored)

    result = pool.rollback_generation("alpha")

    assert result["status"] == "rolled_back"
    assert result["generation"] == "legacy-a"
    assert pool.get("alpha") is restored
    assert current.closed is False
    assert read_generation_state(profile)["active_slot"] == "a"
    pool.close()
    assert current.closed is True
    assert restored.closed is True


def test_cursor_pages_one_stable_search_without_repeating_engine_work():
    engine = FakeEngine()
    service = ProductSearchService(engine, max_results=20)

    first = service.search(SearchRequest(query="camera", page_size=2))
    second = service.search(
        SearchRequest(cursor=first.pagination.next_cursor, page_size=2)
    )
    third = service.search(
        SearchRequest(cursor=second.pagination.next_cursor, page_size=2)
    )

    assert [item["id"] for item in first.items] == [1, 2]
    assert "mobile" not in first.items[0]
    assert [item["id"] for item in second.items] == [3, 4]
    assert [item["id"] for item in third.items] == [5]
    assert first.search_id == second.search_id == third.search_id
    assert first.pagination.total_results == 5
    assert third.pagination.has_more is False
    assert third.pagination.next_cursor is None
    assert engine.calls == [("camera", 20)]


def test_default_api_page_contains_twenty_products():
    assert SearchRequest(query="camera").page_size == 20


def test_search_is_blocked_while_indexes_are_being_refreshed(tmp_path):
    state_path = tmp_path / ".ingestion-state.json"
    state_path.write_text('{"status":"running"}', encoding="utf-8")
    service = ProductSearchService(
        FakeEngine(),
        ingestion_state_path=state_path,
    )

    with pytest.raises(SearchCapacityError, match="being refreshed"):
        service.search(SearchRequest(query="camera", page_size=2))

    assert service.readiness()["components"]["ingestion"] == {
        "ok": False,
        "status": "running",
    }


def test_ranked_results_fill_first_three_pages_before_related_tail():
    class TieredEngine(FakeEngine):
        def search(self, query, limit=None):
            result = super().search(query, limit)
            result["products"] = [
                {
                    "id": number,
                    "title": f"Product {number}",
                    "result_tier": "ranked" if number <= 60 else "related",
                }
                for number in range(1, 66)
            ]
            return result

    service = ProductSearchService(TieredEngine(), max_results=65)
    pages = []
    response = service.search(SearchRequest(query="bike", page_size=20))
    pages.append(response)
    while response.pagination.next_cursor:
        response = service.search(
            SearchRequest(
                cursor=response.pagination.next_cursor,
                page_size=20,
            )
        )
        pages.append(response)

    assert len(pages) == 4
    assert all(
        item["result_tier"] == "ranked" for page in pages[:3] for item in page.items
    )
    assert [item["id"] for item in pages[3].items] == [61, 62, 63, 64, 65]
    assert all(item["result_tier"] == "related" for item in pages[3].items)


def test_expired_cursor_requires_a_new_query():
    now = [100.0]
    sessions = SearchSessionStore(ttl_seconds=5, clock=lambda: now[0])
    service = ProductSearchService(FakeEngine(), sessions=sessions)
    first = service.search(SearchRequest(query="camera", page_size=2))

    now[0] = 106.0

    try:
        service.search(SearchRequest(cursor=first.pagination.next_cursor, page_size=2))
    except ExpiredCursorError as exc:
        assert "expired" in str(exc)
    else:
        raise AssertionError("Expected the cursor to expire")


def test_http_contract_and_validation():
    service = ProductSearchService(FakeEngine(), max_results=20)
    with TestClient(create_app(service=service)) as client:
        ready = client.get("/api/v1/ready")
        cached_ready = client.get("/api/v1/ready")
        live = client.get("/api/v1/live")
        health = client.get("/api/v1/health")
        response = client.post(
            "/api/v1/search",
            json={"query": "camera in Chennai", "page_size": 2},
        )
        invalid = client.post(
            "/api/v1/search",
            json={"query": "camera", "cursor": "also-set"},
        )

    assert ready.status_code == 200
    assert ready.json()["cached"] is False
    assert ready.json()["cache_seconds"] == 0
    assert cached_ready.status_code == 200
    assert cached_ready.json()["cached"] is False
    assert cached_ready.json()["cache_seconds"] == 0
    assert set(ready.json()) == {
        "status",
        "tenant_mode",
        "configured_companies",
        "checked_at_utc",
        "cache_seconds",
        "cached",
    }
    assert live.status_code == 200
    assert live.json() == {"status": "ok"}
    assert health.status_code == 200
    assert health.json()["indexed_products"] == 12
    assert health.json()["reranker_loaded"] is True
    assert health.json()["reranker_load_ms"] == 123.0
    assert health.json()["redis_enabled"] is False
    assert health.json()["redis_connected"] is False
    assert health.json()["query_plan_cache_backend"] == "memory"
    assert health.json()["result_cache_enabled"] is False
    assert service.engine.reranker_loads == 1
    assert response.status_code == 200
    assert response.json()["pagination"]["returned"] == 2
    assert response.json()["pagination"]["has_more"] is True
    assert response.json()["interpreted_query"]["query_corrections"] == []
    assert response.json()["interpreted_query"]["sort_order"] == "price_asc"
    assert response.json()["interpreted_query"]["result_cache_hit"] is False
    assert invalid.status_code == 422


def test_readiness_fails_when_a_critical_index_is_empty():
    class EmptyCollection:
        indexed_products = 0

        def count(self):
            return self.indexed_products

    engine = FakeEngine()
    collection = EmptyCollection()
    engine.collection = collection
    service = ProductSearchService(engine, max_results=20)

    with TestClient(create_app(service=service)) as client:
        response = client.get("/api/v1/ready")
        collection.indexed_products = 12
        recovered = client.get("/api/v1/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
    assert "checks" not in response.json()
    assert recovered.status_code == 200
    assert recovered.json()["cached"] is False


def test_readiness_rechecks_dependencies_after_a_success():
    class MutableCollection:
        indexed_products = 12

        def count(self):
            return self.indexed_products

    engine = FakeEngine()
    collection = MutableCollection()
    engine.collection = collection
    service = ProductSearchService(engine, max_results=20)

    with TestClient(create_app(service=service)) as client:
        ready = client.get("/api/v1/ready")
        collection.indexed_products = 0
        failed = client.get("/api/v1/ready")

    assert ready.status_code == 200
    assert failed.status_code == 503
    assert failed.json()["status"] == "not_ready"
    assert failed.json()["cached"] is False


def test_readiness_fails_when_usage_tracking_storage_is_degraded():
    class UnreadyUsageStore:
        @staticmethod
        def readiness():
            return {"ok": False, "error_type": "OperationalError"}

    service = ProductSearchService(FakeEngine(), max_results=20)
    with TestClient(
        create_app(service=service, usage_store=UnreadyUsageStore())
    ) as client:
        response = client.get("/api/v1/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
    assert "checks" not in response.json()


def test_readiness_fails_when_configured_redis_coordinator_is_degraded():
    class HealthyService:
        @staticmethod
        def readiness():
            return {"ok": True, "components": {}}

    class UnreadyRedis:
        @staticmethod
        def ping(*, force=False):
            assert force is True
            return False

    application = SimpleNamespace(
        state=SimpleNamespace(
            readiness_cache_lock=threading.Lock(),
            tenant_mode=False,
            search_service=HealthyService(),
            redis_required=True,
            redis_cache=UnreadyRedis(),
            usage_store=None,
            check_ollama_readiness=False,
        )
    )

    response = readiness_response(application)

    assert response.status_code == 503
    assert json.loads(response.body)["status"] == "not_ready"


def test_repeated_query_result_cache_is_reported_by_api():
    class ResultCachingEngine(FakeEngine):
        def search(self, query, limit=None):
            result = super().search(query, limit)
            result["result_cache_hit"] = len(self.calls) > 1
            result["result_cache_seconds"] = 0.002
            return result

    service = ProductSearchService(ResultCachingEngine(), max_results=20)

    first = service.search(SearchRequest(query="camera", page_size=2))
    repeated = service.search(SearchRequest(query="camera", page_size=2))

    assert first.cached is False
    assert first.interpreted_query["result_cache_hit"] is False
    assert repeated.cached is True
    assert repeated.interpreted_query["result_cache_hit"] is True
    assert repeated.timings_ms["result_cache"] == 2.0


def test_concurrent_identical_queries_wait_for_first_search():
    class CoalescingEngine(FakeEngine):
        def __init__(self):
            super().__init__()
            self.lock = threading.Lock()
            self.first_entered = threading.Event()
            self.release_first = threading.Event()
            self.first_finished = threading.Event()

        def search(self, query, limit=None):
            with self.lock:
                call_number = len(self.calls) + 1
                self.calls.append((query, limit))
            if call_number == 1:
                self.first_entered.set()
                self.release_first.wait(timeout=2)
                self.first_finished.set()
                return self._result(query, result_cache_hit=False)
            assert self.first_finished.is_set()
            return self._result(query, result_cache_hit=True)

        @staticmethod
        def _result(query, *, result_cache_hit):
            return {
                "query_plan": {
                    "semantic_query": query,
                    "keyword_query": query,
                    "target_ad_type": "offer",
                },
                "resolved_filters": {"categorical": {}},
                "unresolved_filters": {},
                "seconds": 0.0,
                "vector_seconds": 0.0,
                "bm25_seconds": 0.0,
                "reranker_load_seconds": 0.0,
                "reranker_seconds": 0.0,
                "related_tail_seconds": 0.0,
                "result_cache_seconds": 0.001 if result_cache_hit else 0.0,
                "result_cache_hit": result_cache_hit,
                "products": [{"id": 1, "title": "Product 1"}],
            }

    engine = CoalescingEngine()
    service = ProductSearchService(engine, max_results=20)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(
            service.search,
            SearchRequest(query="camera in Chennai", page_size=2),
        )
        assert engine.first_entered.wait(timeout=1)
        second = executor.submit(
            service.search,
            SearchRequest(query="camera in Chennai", page_size=2),
        )
        assert len(engine.calls) == 1
        engine.release_first.set()
        futures = [first, second]
        responses = [future.result() for future in futures]

    assert len(engine.calls) == 1
    assert [response.cached for response in responses] == [False, True]


def test_search_monitor_reports_safe_success_and_failure_summaries():
    service = ProductSearchService(FakeEngine(), max_results=20)

    service.search(SearchRequest(query="private customer query", page_size=2))

    status = service.monitor_status()
    assert status["active"] == 0
    assert status["started"] == 1
    assert status["completed"] == 1
    assert status["failed"] == 0
    assert status["recent"][0]["status"] == "success"
    assert status["recent"][0]["query_chars"] == len("private customer query")
    assert "private customer query" not in str(status)
    assert status["recent"][0]["timings_ms"]["vector_search"] == 20
    assert [item["step"] for item in status["recent"][0]["timeline"]] == [
        "plan",
        "retrieve",
        "rerank",
        "related_tail",
        "database_map",
        "search",
    ]

    class FailingEngine(FakeEngine):
        def search(self, query, limit=None):
            raise ValueError("private failure details")

    failing_service = ProductSearchService(FailingEngine(), max_results=20)
    try:
        failing_service.search(SearchRequest(query="secret", page_size=2))
    except ValueError:
        pass
    else:
        raise AssertionError("Expected the fake search to fail")

    failed = failing_service.monitor_status()
    assert failed["active"] == 0
    assert failed["started"] == 1
    assert failed["completed"] == 0
    assert failed["failed"] == 1
    assert failed["recent"][0]["error_type"] == "ValueError"
    assert failed["recent"][0]["timeline"][0]["status"] == "failed"
    assert "private failure details" not in str(failed)


def test_api_keeps_wanted_status_two_and_excludes_soft_deleted_products():
    engine = FakeEngine()
    original_search = engine.search

    def search_with_hidden_products(query, limit=None):
        result = original_search(query, limit)
        result["products"] = [
            {
                "id": 1,
                "type": "1",
                "title": "Offer",
                "status": "1",
                "deleted_at": None,
            },
            {
                "id": 2,
                "type": "2",
                "title": "Wanted",
                "status": "2",
                "deleted_at": None,
            },
            {
                "id": 3,
                "type": "2",
                "title": "Deleted",
                "status": "2",
                "deleted_at": "2025-01-01",
            },
        ]
        return result

    engine.search = search_with_hidden_products
    service = ProductSearchService(engine)

    response = service.search(SearchRequest(query="camera"))

    assert response.items == [
        {"id": 1, "type": "1", "title": "Offer"},
        {"id": 2, "type": "2", "title": "Wanted"},
    ]


def test_api_key_routes_to_isolated_company_service_and_binds_cursor(tmp_path):
    alpha = tenant_profile(tmp_path, "alpha")
    beta = tenant_profile(
        tmp_path,
        "beta",
        public_fields=("id", "name"),
        field_mapping={"name": "title"},
    )
    registry = TenantRegistry(
        {"alpha": alpha, "beta": beta},
        api_keys={"alpha": ["alpha-key"], "beta": ["beta-key"]},
    )

    def engine_factory(profile, _cache, _shared_reranker):
        engine = FakeEngine()
        original_search = engine.search

        def company_search(query, limit=None):
            result = original_search(query, limit)
            result["products"] = [
                {
                    "id": number,
                    "title": f"{profile.company_id}-{number}",
                }
                for number in range(1, 4)
            ]
            return result

        engine.search = company_search
        return engine

    app = create_app(
        tenant_registry=registry,
        tenant_engine_factory=engine_factory,
        preload_models=False,
    )
    with TestClient(app) as client:
        client.app.state.check_ollama_readiness = False
        public_ready = client.get("/api/v1/ready")
        missing = client.post("/api/v1/search", json={"query": "camera"})
        invalid = client.post(
            "/api/v1/search",
            headers={"X-API-Key": "wrong"},
            json={"query": "camera"},
        )
        alpha_result = client.post(
            "/api/v1/search",
            headers={"X-API-Key": "alpha-key"},
            json={"query": "camera", "page_size": 1},
        )
        beta_result = client.post(
            "/api/v1/search",
            headers={"X-API-Key": "beta-key"},
            json={"query": "camera", "page_size": 1},
        )
        cross_tenant_cursor = client.post(
            "/api/v1/search",
            headers={"X-API-Key": "beta-key"},
            json={
                "cursor": alpha_result.json()["pagination"]["next_cursor"],
                "page_size": 1,
            },
        )

    assert public_ready.status_code == 200
    assert public_ready.json()["configured_companies"] == 2
    assert "checks" not in public_ready.json()
    assert "alpha" not in public_ready.text
    assert "beta" not in public_ready.text
    assert missing.status_code == 401
    assert invalid.status_code == 401
    assert alpha_result.status_code == 200
    assert alpha_result.json()["company_id"] == "alpha"
    assert alpha_result.json()["items"] == [{"id": 1, "title": "alpha-1"}]
    assert beta_result.status_code == 200
    assert beta_result.json()["company_id"] == "beta"
    assert beta_result.json()["items"] == [{"id": 1, "name": "beta-1"}]
    assert cross_tenant_cursor.status_code == 400


def test_tenant_readiness_does_not_load_or_evict_inactive_engines(tmp_path):
    profiles = {
        company_id: tenant_profile(tmp_path, company_id)
        for company_id in ("alpha", "beta", "gamma")
    }
    registry = TenantRegistry(
        profiles,
        api_keys={company_id: [f"{company_id}-key"] for company_id in profiles},
    )
    builds = []

    def engine_factory(profile, _cache, _shared_reranker):
        builds.append(profile.company_id)
        return FakeEngine()

    app = create_app(
        tenant_registry=registry,
        tenant_engine_factory=engine_factory,
        preload_models=False,
    )
    with TestClient(app) as client:
        client.app.state.check_ollama_readiness = False
        client.app.state.tenant_service_pool.max_services = 1
        first_ready = client.get("/api/v1/ready")
        alpha = client.post(
            "/api/v1/alpha/search",
            headers={"X-API-Key": "alpha-key"},
            json={"query": "camera"},
        )
        second_ready = client.get("/api/v1/ready")

    assert first_ready.status_code == 200
    assert alpha.status_code == 200
    assert second_ready.status_code == 200
    assert builds == ["alpha"]


def test_expected_authentication_errors_are_not_logged_as_system_failures(
    tmp_path,
    caplog,
):
    profile = tenant_profile(tmp_path, "alpha")
    registry = TenantRegistry(
        {"alpha": profile},
        api_keys={"alpha": ["alpha-key"]},
    )
    app = create_app(
        tenant_registry=registry,
        tenant_engine_factory=lambda *_args: FakeEngine(),
        preload_models=False,
    )

    caplog.set_level("ERROR", logger="uvicorn.error")
    with TestClient(app) as client:
        response = client.post("/api/v1/alpha/search", json={"query": "camera"})

    assert response.status_code == 401
    assert not any(
        "search_request status=failed" in item.message for item in caplog.records
    )


def test_company_endpoint_routes_and_normalizes_company_payload(tmp_path):
    alpha = tenant_profile(tmp_path, "alpha")
    beta = tenant_profile(
        tmp_path,
        "beta",
        public_fields=("id", "name"),
        field_mapping={"name": "title"},
        request_mapping={
            "query": "search_text",
            "cursor": "continuation_token",
            "page_size": "limit",
        },
        endpoint_slug="beta-catalog",
    )
    registry = TenantRegistry(
        {"alpha": alpha, "beta": beta},
        api_keys={"alpha": ["alpha-key"], "beta": ["beta-key"]},
    )

    def engine_factory(profile, _cache, _shared_reranker):
        engine = FakeEngine()
        original_search = engine.search

        def company_search(query, limit=None):
            result = original_search(query, limit)
            result["products"] = [{"id": 1, "title": f"{profile.company_id}-1"}]
            return result

        engine.search = company_search
        return engine

    app = create_app(
        tenant_registry=registry,
        tenant_engine_factory=engine_factory,
        preload_models=False,
    )
    with TestClient(app) as client:
        alpha_result = client.post(
            "/api/v1/alpha/search",
            headers={"X-API-Key": "alpha-key"},
            json={"query": "camera", "page_size": 1},
        )
        beta_result = client.post(
            "/api/v1/beta-catalog/search",
            headers={"X-API-Key": "beta-key"},
            json={"search_text": "camera", "limit": 1},
        )
        wrong_company = client.post(
            "/api/v1/beta-catalog/search",
            headers={"X-API-Key": "alpha-key"},
            json={"search_text": "camera"},
        )
        wrong_payload = client.post(
            "/api/v1/beta-catalog/search",
            headers={"X-API-Key": "beta-key"},
            json={"query": "camera"},
        )
        verified = client.get(
            "/api/v1/beta-catalog/auth/verify",
            headers={"X-API-Key": "beta-key"},
        )
        verify_mismatch = client.get(
            "/api/v1/beta-catalog/auth/verify",
            headers={"X-API-Key": "alpha-key"},
        )

    assert alpha_result.status_code == 200
    assert alpha_result.json()["items"] == [{"id": 1, "title": "alpha-1"}]
    assert beta_result.status_code == 200
    assert beta_result.json()["items"] == [{"id": 1, "name": "beta-1"}]
    assert wrong_company.status_code == 403
    assert wrong_payload.status_code == 422
    assert verified.json() == {
        "authorized": True,
        "company_id": "beta",
        "endpoint_slug": "beta-catalog",
    }
    assert verify_mismatch.status_code == 403


def test_different_company_engines_can_search_concurrently(tmp_path):
    alpha = tenant_profile(tmp_path, "alpha")
    beta = tenant_profile(tmp_path, "beta")
    registry = TenantRegistry(
        {"alpha": alpha, "beta": beta},
        api_keys={"alpha": ["alpha-key"], "beta": ["beta-key"]},
    )
    barrier = threading.Barrier(2)

    class ConcurrentEngine(FakeEngine):
        def __init__(self, company_id):
            super().__init__()
            self.company_id = company_id

        def search(self, query, limit=None):
            barrier.wait(timeout=2)
            result = super().search(query, limit)
            result["products"] = [{"id": 1, "title": f"{self.company_id}-1"}]
            return result

    pool = TenantServicePool(
        registry,
        max_services=2,
        engine_factory=lambda profile, *_args: ConcurrentEngine(profile.company_id),
    )
    alpha_service = pool.get("alpha")
    beta_service = pool.get("beta")
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            alpha_future = executor.submit(
                alpha_service.search,
                SearchRequest(query="camera"),
            )
            beta_future = executor.submit(
                beta_service.search,
                SearchRequest(query="camera"),
            )
            alpha_result = alpha_future.result(timeout=3)
            beta_result = beta_future.result(timeout=3)
    finally:
        pool.close()

    assert alpha_result.company_id == "alpha"
    assert alpha_result.items == [{"id": 1, "title": "alpha-1"}]
    assert beta_result.company_id == "beta"
    assert beta_result.items == [{"id": 1, "title": "beta-1"}]


def test_six_company_endpoints_remain_isolated_across_pool_eviction(tmp_path):
    company_ids = tuple(f"tenant-{number}" for number in range(6))
    profiles = {
        company_id: tenant_profile(tmp_path, company_id) for company_id in company_ids
    }
    registry = TenantRegistry(
        profiles,
        api_keys={company_id: [f"{company_id}-key"] for company_id in company_ids},
    )

    def engine_factory(profile, _cache, _shared_reranker):
        engine = FakeEngine()
        original_search = engine.search

        def company_search(query, limit=None):
            result = original_search(query, limit)
            result["products"] = [{"id": 1, "title": f"{profile.company_id}-result"}]
            return result

        engine.search = company_search
        return engine

    app = create_app(
        tenant_registry=registry,
        tenant_engine_factory=engine_factory,
        preload_models=False,
    )
    responses = {}
    with TestClient(app) as client:
        for company_id in company_ids:
            response = client.post(
                f"/api/v1/{company_id}/search",
                headers={"X-API-Key": f"{company_id}-key"},
                json={"query": "same query", "page_size": 1},
            )
            responses[company_id] = response
        repeated = client.post(
            "/api/v1/tenant-0/search",
            headers={"X-API-Key": "tenant-0-key"},
            json={"query": "same query", "page_size": 1},
        )

    for company_id, response in responses.items():
        assert response.status_code == 200
        assert response.json()["company_id"] == company_id
        assert response.json()["items"] == [{"id": 1, "title": f"{company_id}-result"}]
    assert repeated.status_code == 200
    assert repeated.json()["items"] == [{"id": 1, "title": "tenant-0-result"}]


def test_cursor_survives_tenant_engine_pool_eviction(tmp_path):
    alpha = tenant_profile(tmp_path, "alpha")
    beta = tenant_profile(tmp_path, "beta")
    registry = TenantRegistry(
        {"alpha": alpha, "beta": beta},
        api_keys={"alpha": ["alpha-key"], "beta": ["beta-key"]},
    )

    def engine_factory(profile, _cache, _shared_reranker):
        engine = FakeEngine()
        original_search = engine.search

        def company_search(query, limit=None):
            result = original_search(query, limit)
            result["products"] = [
                {"id": number, "title": f"{profile.company_id}-{number}"}
                for number in range(1, 4)
            ]
            return result

        engine.search = company_search
        return engine

    pool = TenantServicePool(
        registry,
        max_services=1,
        engine_factory=engine_factory,
    )
    try:
        first = pool.get("alpha").search(SearchRequest(query="camera", page_size=1))
        pool.get("beta")
        continued = pool.get("alpha").search(
            SearchRequest(cursor=first.pagination.next_cursor, page_size=1)
        )
    finally:
        pool.close()

    assert first.items == [{"id": 1, "title": "alpha-1"}]
    assert continued.items == [{"id": 2, "title": "alpha-2"}]
    assert continued.pagination.offset == 1


def test_users_in_the_same_company_can_search_concurrently():
    barrier = threading.Barrier(2)

    class ConcurrentEngine(FakeEngine):
        def search(self, query, limit=None):
            barrier.wait(timeout=2)
            return super().search(query, limit)

    service = ProductSearchService(
        ConcurrentEngine(),
        company_id="alpha",
        max_concurrent_searches=2,
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(
            service.search,
            SearchRequest(query="camera"),
        )
        second = executor.submit(
            service.search,
            SearchRequest(query="bike"),
        )
        first_result = first.result(timeout=3)
        second_result = second.result(timeout=3)

    assert first_result.company_id == "alpha"
    assert second_result.company_id == "alpha"


def test_search_capacity_wait_is_bounded_and_reported():
    class BlockingEngine(FakeEngine):
        def __init__(self):
            super().__init__()
            self.entered = threading.Event()
            self.release = threading.Event()

        def search(self, query, limit=None):
            self.entered.set()
            self.release.wait(timeout=2)
            return super().search(query, limit)

    engine = BlockingEngine()
    service = ProductSearchService(
        engine,
        max_concurrent_searches=1,
        search_slot_timeout_seconds=0.01,
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(
            service.search,
            SearchRequest(query="camera"),
        )
        assert engine.entered.wait(timeout=1)
        second = executor.submit(
            service.search,
            SearchRequest(query="bike"),
        )
        try:
            second.result(timeout=1)
        except SearchCapacityError:
            pass
        else:
            raise AssertionError("Expected a bounded capacity rejection")
        engine.release.set()
        first.result(timeout=1)

    monitor = service.monitor_status()
    assert monitor["rejected"] == 1
    assert monitor["failed"] == 1


def test_company_rate_limit_is_enforced_before_search(tmp_path):
    alpha = tenant_profile(
        tmp_path,
        "alpha",
        requests_per_minute=1,
        burst=1,
    )
    registry = TenantRegistry(
        {"alpha": alpha},
        api_keys={"alpha": ["alpha-key"]},
    )
    limiter = TenantRateLimiter(redis_cache=None, clock=lambda: 100.0)
    app = create_app(
        tenant_registry=registry,
        tenant_engine_factory=lambda *_args: FakeEngine(),
        rate_limiter=limiter,
        preload_models=False,
    )
    with TestClient(app) as client:
        first = client.post(
            "/api/v1/search",
            headers={"X-API-Key": "alpha-key"},
            json={"query": "camera"},
        )
        limited = client.post(
            "/api/v1/search",
            headers={"X-API-Key": "alpha-key"},
            json={"query": "camera"},
        )

    assert first.status_code == 200
    assert limited.status_code == 429
    assert limited.headers["retry-after"] == "1"


def test_three_semantic_requests_per_minute_are_allowed_then_limited(tmp_path):
    alpha = tenant_profile(
        tmp_path,
        "alpha",
        requests_per_minute=3,
        burst=3,
    )
    registry = TenantRegistry(
        {"alpha": alpha},
        api_keys={"alpha": ["alpha-key"]},
    )
    limiter = TenantRateLimiter(redis_cache=None, clock=lambda: 100.0)
    app = create_app(
        tenant_registry=registry,
        tenant_engine_factory=lambda *_args: FakeEngine(),
        rate_limiter=limiter,
        preload_models=False,
    )

    with TestClient(app) as client:
        responses = [
            client.post(
                "/api/v1/search",
                headers={"X-API-Key": "alpha-key"},
                json={"query": "camera"},
            )
            for _ in range(4)
        ]

    assert [response.status_code for response in responses] == [200, 200, 200, 429]


def test_company_usage_endpoint_returns_only_that_company_totals(tmp_path):
    alpha = tenant_profile(tmp_path, "alpha")
    beta = tenant_profile(tmp_path, "beta")
    registry = TenantRegistry(
        {"alpha": alpha, "beta": beta},
        api_keys={"alpha": ["alpha-key"], "beta": ["beta-key"]},
    )
    usage_store = MonthlyUsageStore(tmp_path / "usage.sqlite3")

    class UsageEngine(FakeEngine):
        def search(self, query, limit=None):
            result = super().search(query, limit)
            result["query_model_metrics"] = {
                "model": "gemini-test",
                "attempts": [
                    {
                        "model": "gemini-test",
                        "status": "success",
                        "input_tokens": 100,
                        "output_tokens": 20,
                        "total_tokens": 120,
                    }
                ],
            }
            result["reranker_attempts"] = [
                {
                    "provider": "voyage",
                    "model": "rerank-2.5",
                    "status": "success",
                    "usage": {
                        "input_tokens": 500,
                        "output_tokens": 0,
                        "total_tokens": 500,
                    },
                }
            ]
            return result

    app = create_app(
        tenant_registry=registry,
        tenant_engine_factory=lambda *_args: UsageEngine(),
        preload_models=False,
        usage_store=usage_store,
    )
    try:
        with TestClient(app) as client:
            search = client.post(
                "/api/v1/alpha/search",
                headers={"X-API-Key": "alpha-key"},
                json={"query": "camera"},
            )
            alpha_usage = client.get(
                "/api/v1/alpha/usage",
                headers={"X-API-Key": "alpha-key"},
            )
            beta_usage = client.get(
                "/api/v1/beta/usage",
                headers={"X-API-Key": "beta-key"},
            )
            cross_company = client.get(
                "/api/v1/beta/usage",
                headers={"X-API-Key": "alpha-key"},
            )
    finally:
        usage_store.close()

    assert search.status_code == 200
    assert search.json()["usage"]["total_tokens"] == 620
    assert alpha_usage.status_code == 200
    assert alpha_usage.json()["total_tokens"] == 620
    assert alpha_usage.json()["searches"] == 1
    assert beta_usage.status_code == 200
    assert beta_usage.json()["total_tokens"] == 0
    assert cross_company.status_code == 403


def test_search_analytics_records_route_provider_calls_and_user_context():
    analytics = CaptureAnalyticsStore()
    service = ProductSearchService(
        FakeEngine(),
        company_id="gainr",
        analytics_store=analytics,
    )
    result = {
        "query_plan": {
            "execution_path": "semantic",
            "route_reason": "llm_required:subjective_language",
            "target_ad_type": "offer",
        },
        "resolved_filters": {
            "categorical": {
                "main_category_name": "Vehicles",
                "city_name": "Chennai",
                "city_id": 456,
            },
            "min_rental_fee": 500,
        },
        "query_model_metrics": {
            "attempts": [
                {
                    "provider": "groq",
                    "model": "groq:openai/gpt-oss-20b",
                    "status": "success",
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "total_tokens": 120,
                    "total_ms": 400,
                }
            ]
        },
        "embedding_model_metrics": {"total_ms": 90},
        "reranker_attempts": [
            {
                "provider": "voyage-2.5",
                "model": "rerank-2.5",
                "status": "success",
                "duration_ms": 300,
                "usage": {
                    "input_tokens": 500,
                    "total_tokens": 500,
                },
            }
        ],
        "result_cache_hit": False,
        "plan_cache_hit": True,
        "seconds": 0.2,
        "retrieval_seconds": 0.7,
        "reranker_seconds": 0.3,
    }

    submitted = service.record_search_analytics(
        "family car",
        result,
        duration_ms=1500,
        result_count=20,
        total_results=80,
    )

    assert submitted is True
    event = analytics.events[0]
    assert event.company_id == "gainr"
    assert event.execution_path == "semantic"
    assert event.api_call_count == 3
    assert event.total_tokens == 620
    assert event.plan_cache_hit is True
    assert event.result_cache_hit is False
    assert event.context == {
        "main_category": "Vehicles",
        "city_id": 456,
        "city": "Chennai",
        "min_rental_fee": 500,
        "target_ad_type": "offer",
        "route_reason": "llm_required:subjective_language",
        "retrieved_candidates": 0,
        "eligible_candidates": 80,
        "hydrated_results": 20,
        "returned_results": 20,
    }
    assert event.timings_ms == {
        "planning_ms": 200.0,
        "retrieval_ms": 700.0,
        "reranking_ms": 300.0,
        "query_model_ms": 400.0,
        "embedding_ms": 90.0,
        "total_server_ms": 1500.0,
    }
    assert [(item.provider, item.operation) for item in event.api_usage] == [
        ("groq", "query_planning"),
        ("ollama", "embedding"),
        ("voyage-2.5", "reranking"),
    ]


@pytest.mark.parametrize(
    "reason", ["local_rate_limit", "local_daily_limit", "local_token_limit"]
)
def test_search_analytics_does_not_count_locally_skipped_provider_calls(reason):
    analytics = CaptureAnalyticsStore()
    service = ProductSearchService(
        FakeEngine(),
        company_id="gainr",
        analytics_store=analytics,
    )
    result = {
        "query_plan": {"execution_path": "semantic"},
        "query_model_metrics": {
            "attempts": [
                {
                    "model": "groq:openai/gpt-oss-20b",
                    "status": "fallback",
                    "reason": reason,
                },
                {
                    "model": "gemini-3.1-flash-lite",
                    "status": "success",
                },
            ]
        },
    }

    service.record_search_analytics(
        "family car",
        result,
        duration_ms=1000,
        result_count=20,
        total_results=80,
    )

    event = analytics.events[0]
    assert [item.api_calls for item in event.api_usage] == [0, 1]
    assert event.api_call_count == 1


def test_search_records_full_server_workflow_duration_and_stages():
    analytics = CaptureAnalyticsStore()
    service = ProductSearchService(
        FakeEngine(),
        company_id="gainr",
        analytics_store=analytics,
    )

    response = service.search(SearchRequest(query="camera rent", page_size=20))

    assert len(response.items) == 5
    event = analytics.events[0]
    assert round(event.duration_ms, 3) == event.timings_ms["total_server_ms"]
    assert event.duration_ms >= event.timings_ms["engine_total_ms"]
    assert set(event.timings_ms) >= {
        "planning_ms",
        "vector_search_ms",
        "bm25_search_ms",
        "reranking_ms",
        "engine_total_ms",
        "usage_recording_ms",
        "response_mapping_ms",
        "session_storage_ms",
        "total_server_ms",
    }
    assert response.timings_ms["total"] == event.duration_ms


def test_search_processing_failure_is_recorded_without_exception_message():
    class FailingEngine(FakeEngine):
        def search(self, query, limit=None):
            raise RuntimeError("provider response with private details")

    analytics = CaptureAnalyticsStore()
    service = ProductSearchService(
        FailingEngine(),
        company_id="gainr",
        analytics_store=analytics,
    )
    usage_store = MonthlyUsageStore(":memory:")
    app = create_app(
        service=service,
        preload_models=False,
        usage_store=usage_store,
    )

    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post(
                "/api/v1/search",
                json={"query": "camera rent", "page_size": 20},
            )
    finally:
        usage_store.close()

    assert response.status_code == 503
    assert len(analytics.events) == 1
    event = analytics.events[0]
    assert event.query_text == "camera rent"
    assert event.status == "failure"
    assert event.result_count == 0
    assert event.total_results == 0
    assert event.duration_ms >= 0
    assert event.plan_cache_hit is None
    assert event.result_cache_hit is None
    assert abs(event.timings_ms["total_server_ms"] - event.duration_ms) <= 0.001
    assert event.api_call_count == 0
    assert event.total_tokens == 0
    assert len(event.api_usage) == 1
    assert event.api_usage[0].operation == "search"
    assert event.api_usage[0].failure_reason == "RuntimeError"
    assert "private details" not in str(event)


def test_gainr_compatibility_routes_are_enabled_only_by_tenant_config(
    tmp_path,
):
    gainr = tenant_profile(
        tmp_path,
        "gainr",
        compatibility=TenantCompatibilityConfig(
            adapter="gainr_legacy",
        ),
    )
    alpha = tenant_profile(tmp_path, "alpha")
    registry = TenantRegistry(
        {"gainr": gainr, "alpha": alpha},
        api_keys={"gainr": ["gainr-key"], "alpha": ["alpha-key"]},
    )

    class FakeCompatibility:
        def parse_search_suggestions(self, payload):
            class Request:
                term = payload["term"]

            return Request()

        def search_suggestions(self, request):
            return {"status": True, "data": [{"value": request.term}]}

        def parse_filter_data(self, payload):
            class Request:
                city_id = payload["city_id"]

            return Request()

        def filter_data(self, request):
            return {"data": {"city_id": request.city_id}}

        def parse_filter_result(self, payload):
            return GainrFilterResultRequest.model_validate(payload)

        def filter_results(self, request, *, user_id=None):
            return {
                "status": True,
                "message": "",
                "data": [],
                "current_page": request.page,
                "last_page": 1,
                "user_id": user_id,
            }

        def recent_searches(self, user_id):
            return {
                "status": True,
                "data": [{"id": 1, "value": user_id, "is_prosper": 0}],
            }

    app = create_app(
        tenant_registry=registry,
        tenant_engine_factory=lambda *_args: FakeEngine(),
        compatibility_factory=lambda *_args: FakeCompatibility(),
        preload_models=False,
    )
    with TestClient(app) as client:
        suggestions = client.post(
            "/api/v1/gainr/search-suggestions",
            headers={"X-API-Key": "gainr-key"},
            json={"term": "bike"},
        )
        filter_data = client.post(
            "/api/v1/gainr/filter-data",
            headers={"X-API-Key": "gainr-key"},
            json={"city_id": 456},
        )
        results = client.post(
            "/api/v1/gainr/filter-result",
            headers={
                "X-API-Key": "gainr-key",
                "X-User-ID": "user-7",
            },
            json={"searchTerm": "bike", "filter": {}, "page": 2},
        )
        recent = client.get(
            "/api/v1/gainr/recent-search",
            headers={
                "X-API-Key": "gainr-key",
                "X-User-ID": "user-7",
            },
        )
        disabled = client.post(
            "/api/v1/alpha/search-suggestions",
            headers={"X-API-Key": "alpha-key"},
            json={"term": "bike"},
        )
        mismatched = client.post(
            "/api/v1/gainr/filter-data",
            headers={"X-API-Key": "alpha-key"},
            json={"city_id": 456},
        )
        closed_generic = client.post(
            "/api/v1/gainr/search",
            headers={"X-API-Key": "gainr-key"},
            json={"query": "bike"},
        )
        alpha_generic = client.post(
            "/api/v1/alpha/search",
            headers={"X-API-Key": "alpha-key"},
            json={"query": "bike"},
        )

    assert suggestions.json()["data"] == [{"value": "bike"}]
    assert filter_data.json() == {"data": {"city_id": 456}}
    assert results.json()["current_page"] == 2
    assert results.json()["user_id"] == "user-7"
    assert recent.json()["data"][0]["value"] == "user-7"
    assert disabled.status_code == 404
    assert mismatched.status_code == 403
    assert closed_generic.status_code == 404
    assert alpha_generic.status_code == 200


def test_gainr_processing_failure_is_added_to_durable_query_history(
    tmp_path,
):
    gainr = tenant_profile(
        tmp_path,
        "gainr",
        compatibility=TenantCompatibilityConfig(
            adapter="gainr_legacy",
        ),
    )
    registry = TenantRegistry(
        {"gainr": gainr},
        api_keys={"gainr": ["gainr-key"]},
    )
    analytics = CaptureAnalyticsStore()

    class FailingCompatibility:
        def __init__(self, _profile, product_search_service, _cache):
            self.product_search_service = product_search_service
            self.product_search_service.analytics_store = analytics

        def parse_filter_result(self, payload):
            return GainrFilterResultRequest.model_validate(payload)

        def filter_results(self, request, *, user_id=None):
            raise RuntimeError("private database failure response")

    usage_store = MonthlyUsageStore(":memory:")
    app = create_app(
        tenant_registry=registry,
        tenant_engine_factory=lambda *_args: FakeEngine(),
        compatibility_factory=FailingCompatibility,
        preload_models=False,
        usage_store=usage_store,
    )
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post(
                "/api/v1/gainr/filter-result",
                headers={"X-API-Key": "gainr-key"},
                json={"searchTerm": "bike rent", "filter": {}, "page": 1},
            )
    finally:
        usage_store.close()

    assert response.status_code == 503
    assert len(analytics.events) == 1
    event = analytics.events[0]
    assert event.company_id == "gainr"
    assert event.query_text == "bike rent"
    assert event.status == "failure"
    assert event.api_usage[0].failure_reason == "RuntimeError"
    assert "private database" not in str(event)


def test_admin_status_requires_separate_key_and_hides_queries(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(api, "API_ADMIN_KEY", "admin-key-with-at-least-24-chars")
    gainr = tenant_profile(tmp_path, "gainr")
    registry = TenantRegistry(
        {"gainr": gainr},
        api_keys={"gainr": ["customer-key"]},
    )
    app = create_app(
        tenant_registry=registry,
        tenant_engine_factory=lambda *_args: FakeEngine(),
        preload_models=False,
    )

    with TestClient(app) as client:
        monkeypatch.setattr(
            app.state.tenant_service_pool,
            "activate_candidate",
            lambda company_id, *, slot, generation: {
                "status": "promoted",
                "company_id": company_id,
                "slot": slot,
                "generation": generation,
            },
        )
        monkeypatch.setattr(
            app.state.tenant_service_pool,
            "rollback_generation",
            lambda company_id: {
                "status": "rolled_back",
                "company_id": company_id,
                "slot": "a",
                "generation": "legacy-a",
            },
        )
        global_missing = client.get("/api/v1/admin/status")
        missing = client.get("/api/v1/gainr/admin/status")
        customer_key = client.get(
            "/api/v1/gainr/admin/status",
            headers={"X-Admin-Key": "customer-key"},
        )
        client.post(
            "/api/v1/gainr/search",
            headers={"X-API-Key": "customer-key"},
            json={"query": "private customer query", "page_size": 2},
        )
        status = client.get(
            "/api/v1/gainr/admin/status",
            headers={
                "X-Admin-Key": "admin-key-with-at-least-24-chars",
            },
        )
        global_status = client.get(
            "/api/v1/admin/status",
            headers={
                "X-Admin-Key": "admin-key-with-at-least-24-chars",
            },
        )
        logs_missing = client.get("/api/v1/admin/logs")
        api.LOGGER.warning("admin_log_test status=warning api_key=test-secret-value")
        logs = client.get(
            "/api/v1/admin/logs?limit=5&level=WARNING",
            headers={
                "X-Admin-Key": "admin-key-with-at-least-24-chars",
            },
        )
        logs_cursor = logs.json()["next_after_id"]
        api.LOGGER.error("admin_log_test status=error")
        incremental_logs = client.get(
            f"/api/v1/admin/logs?level=WARNING&after_id={logs_cursor}",
            headers={
                "X-Admin-Key": "admin-key-with-at-least-24-chars",
            },
        )
        events = client.get(
            "/api/v1/gainr/admin/search-events?limit=5",
            headers={
                "X-Admin-Key": "admin-key-with-at-least-24-chars",
            },
        )
        failed_events = client.get(
            "/api/v1/gainr/admin/search-events?status=failed",
            headers={
                "X-Admin-Key": "admin-key-with-at-least-24-chars",
            },
        )
        reload_missing = client.post(
            "/api/v1/gainr/admin/reload-index?slot=b&generation=run-1"
        )
        reload_index = client.post(
            "/api/v1/gainr/admin/reload-index?slot=b&generation=run-1",
            headers={
                "X-Admin-Key": "admin-key-with-at-least-24-chars",
            },
        )
        rollback_index = client.post(
            "/api/v1/gainr/admin/rollback-index",
            headers={
                "X-Admin-Key": "admin-key-with-at-least-24-chars",
            },
        )

    assert global_missing.status_code == 401
    assert missing.status_code == 401
    assert customer_key.status_code == 401
    assert reload_missing.status_code == 401
    assert reload_index.status_code == 200
    assert reload_index.json()["status"] == "promoted"
    assert rollback_index.status_code == 200
    assert rollback_index.json()["status"] == "rolled_back"
    assert status.status_code == 200
    payload = status.json()
    assert payload["status"] == "ok"
    assert payload["company_id"] == "gainr"
    assert payload["process"]["cpu_count"] >= 1
    assert payload["health"]["indexed_products"] == 12
    assert payload["searches"]["completed"] == 1
    assert "private customer query" not in status.text
    assert global_status.status_code == 200
    global_payload = global_status.json()
    assert global_payload["configured_companies"] == 1
    assert global_payload["loaded_companies"] == 1
    assert global_payload["companies"][0]["company_id"] == "gainr"
    assert global_payload["companies"][0]["loaded"] is True
    assert "private customer query" not in global_status.text
    assert logs_missing.status_code == 401
    assert logs.status_code == 200
    assert logs.headers["cache-control"] == "no-store"
    logs_payload = logs.json()
    assert logs_payload["ordering"] == "oldest_to_newest"
    assert logs_payload["retained"] >= 1
    assert logs_payload["events"][-1]["level"] == "WARNING"
    assert "test-secret-value" not in logs.text
    assert "[REDACTED]" in logs.text
    assert incremental_logs.status_code == 200
    assert incremental_logs.json()["events"][-1]["level"] == "ERROR"
    assert incremental_logs.json()["events"][-1]["id"] > logs_cursor
    assert events.status_code == 200
    events_payload = events.json()
    assert events_payload["company_id"] == "gainr"
    assert events_payload["retained"] == 1
    assert events_payload["events"][0]["timeline"][-1]["step"] == "search"
    assert "private customer query" not in events.text
    assert failed_events.status_code == 200
    assert failed_events.json()["events"] == []


def test_coalesce_key_ignores_speculative_future_and_plan_timings():
    from concurrent.futures import Future

    key_one = ProductSearchService._coalesce_key(
        "  Camera  ",
        {
            "limit": 200,
            "resolved_filters": {"categorical": {"city_id": 129}},
            "allowed_ad_types": {"1"},
            "speculative_embedding_future": Future(),
            "planned_result": {
                "query_plan": {"sort_order": None, "execution_path": "semantic"},
                "seconds": 0.123,
            },
        },
    )
    key_two = ProductSearchService._coalesce_key(
        "camera",
        {
            "limit": 200,
            "resolved_filters": {"categorical": {"city_id": 129}},
            "allowed_ad_types": {"1"},
            "speculative_embedding_future": Future(),
            "planned_result": {
                "query_plan": {"sort_order": None, "execution_path": "semantic"},
                "seconds": 0.987,
            },
        },
    )
    key_sorted = ProductSearchService._coalesce_key(
        "camera",
        {
            "limit": 200,
            "resolved_filters": {"categorical": {"city_id": 129}},
            "allowed_ad_types": {"1"},
            "planned_result": {
                "query_plan": {"sort_order": "price_asc", "execution_path": "semantic"},
            },
        },
    )
    assert key_one == key_two
    assert key_one != key_sorted


def test_company_search_authenticates_before_slug_or_schema_validation(tmp_path):
    alpha = tenant_profile(tmp_path, "alpha")
    registry = TenantRegistry({"alpha": alpha}, api_keys={"alpha": ["alpha-key"]})
    app = create_app(
        tenant_registry=registry,
        tenant_engine_factory=lambda *_args: FakeEngine(),
        preload_models=False,
    )
    with TestClient(app) as client:
        missing_key = client.post(
            "/api/v1/alpha/search",
            json={"unexpected_field": "probe"},
        )
        unknown_slug = client.post(
            "/api/v1/does-not-exist/search",
            json={"query": "bike"},
        )
    assert missing_key.status_code == 401
    assert unknown_slug.status_code == 401


def test_runtime_errors_hide_internal_details_and_usage_errors_do_not_crash():
    class FailingUsageStore:
        def record(self, **_kwargs):
            raise RuntimeError("sqlite disk full")

    service = ProductSearchService(
        FakeEngine(),
        max_results=20,
        usage_store=FailingUsageStore(),  # type: ignore[arg-type]
    )
    response = service.search(SearchRequest(query="camera", page_size=5))
    assert response.usage["tracked"] is False
    assert len(response.items) > 0

    class ExplodingEngine(FakeEngine):
        def search(self, query, limit=None):
            raise RuntimeError("secret internal url http://ollama:11434")

    app = create_app(
        service=ProductSearchService(ExplodingEngine(), max_results=20),
        preload_models=False,
    )
    with TestClient(app) as client:
        failed = client.post("/api/v1/search", json={"query": "camera"})
    assert failed.status_code == 503
    assert "ollama:11434" not in failed.text


def test_concurrent_readiness_probes_coalesce_inflight_check():
    import time

    calls = 0
    entered = threading.Event()
    release = threading.Event()

    class SlowReadinessService(ProductSearchService):
        def readiness(self):
            nonlocal calls
            calls += 1
            entered.set()
            assert release.wait(timeout=2)
            return {"ok": True, "components": {}}

    app = create_app(
        service=SlowReadinessService(FakeEngine()),
        preload_models=False,
    )
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(client.get, "/api/v1/ready")
        assert entered.wait(timeout=1)
        second = pool.submit(client.get, "/api/v1/ready")
        time.sleep(0.05)
        release.set()
        responses = [first.result(), second.result()]

    assert calls == 1
    assert [r.status_code for r in responses] == [200, 200]
