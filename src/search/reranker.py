import logging
import threading
import time
from contextlib import contextmanager

import requests

from core.request_limit import RequestWindowLimiter
from core.settings import (
    OPENROUTER_API_KEY,
    OPENROUTER_RERANK_MODEL,
    OPENROUTER_RERANK_RPD,
    OPENROUTER_RERANK_RPM,
    OPENROUTER_RERANK_URL,
    REDIS_ENABLED,
    REDIS_KEY_PREFIX,
    REDIS_URL,
    RERANK_API_TIMEOUT_SECONDS,
    RERANK_FAILURE_COOLDOWN_SECONDS,
    RERANK_MAX_DOCUMENT_CHARS,
    RERANK_MODEL,
    RERANK_PROVIDER_ORDER,
    RERANK_RATE_LIMIT_COOLDOWN_SECONDS,
    VOYAGE_API_KEY,
    VOYAGE_RERANK_LITE_MODEL,
    VOYAGE_RERANK_MODEL,
    VOYAGE_RERANK_RPM_PER_MODEL,
    VOYAGE_RERANK_URL,
)
from providers.query_transport import pooled_http_adapter, thread_http_session
from storage.redis import RedisJsonCache

LOGGER = logging.getLogger("uvicorn.error")
_ORIGINAL_REQUESTS_POST = requests.post


def _provider_rate_limit_cache():
    if not REDIS_ENABLED:
        return None
    try:
        return RedisJsonCache(REDIS_URL, REDIS_KEY_PREFIX)
    except RuntimeError as exc:
        LOGGER.warning("%s Provider limits will use process memory.", exc)
        return None


PROVIDER_RATE_LIMIT_CACHE = _provider_rate_limit_cache()


class SharedReranker:
    """Loads one reranker instance for every tenant engine in the process."""

    def __init__(self, loader=None):
        self.loader = loader or load_reranker
        self.ranker = None
        self._lock = threading.Lock()
        self._inference_lock = threading.Lock()

    def ensure(self):
        if self.ranker is not None:
            return self.ranker, 0.0
        with self._lock:
            if self.ranker is not None:
                return self.ranker, 0.0
            started = time.perf_counter()
            self.ranker = self.loader()
            return self.ranker, time.perf_counter() - started

    @contextmanager
    def inference_guard(self):
        if getattr(self.ranker, "supports_parallel", False):
            yield
            return
        with self._inference_lock:
            yield


class HostedReranker:
    def __init__(
        self,
        *,
        name: str,
        url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = RERANK_API_TIMEOUT_SECONDS,
        max_document_chars: int = RERANK_MAX_DOCUMENT_CHARS,
        requests_per_minute: int | None = None,
        requests_per_day: int | None = None,
        clock=time.monotonic,
        redis_cache=None,
        rate_limit_scope: str | None = None,
    ):
        self.name = name
        self.url = url
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_document_chars = max_document_chars
        self.request_limiters = []
        if requests_per_minute is not None:
            self.request_limiters.append(
                RequestWindowLimiter(
                    requests_per_minute,
                    clock=clock,
                    redis_cache=redis_cache,
                    scope=(f"{rate_limit_scope}:minute" if rate_limit_scope else None),
                )
            )
        if requests_per_day is not None:
            self.request_limiters.append(
                RequestWindowLimiter(
                    requests_per_day,
                    window_seconds=86400,
                    clock=clock,
                    redis_cache=redis_cache,
                    scope=(f"{rate_limit_scope}:day" if rate_limit_scope else None),
                    require_shared=redis_cache is not None,
                )
            )
        self.clock = clock
        self._cooldown_lock = threading.Lock()
        self._unavailable_until = 0.0
        self._state = threading.local()
        self._http_adapter = pooled_http_adapter()

    def _post(self, *args, **kwargs):
        if requests.post is _ORIGINAL_REQUESTS_POST:
            return thread_http_session(self._state, self._http_adapter).post(
                *args, **kwargs
            )
        return requests.post(*args, **kwargs)

    @property
    def last_usage(self) -> dict[str, int]:
        return dict(getattr(self._state, "last_usage", {}))

    def _payload(self, query: str, documents: list[str]) -> dict:
        return {
            "model": self.model,
            "query": query,
            "documents": documents,
            "return_documents": False,
            "truncation": True,
        }

    def _cooldown_retry_after(self) -> float:
        now = self.clock()
        with self._cooldown_lock:
            return max(self._unavailable_until - now, 0.0)

    def _set_cooldown(self, seconds: float) -> None:
        if seconds <= 0:
            return
        with self._cooldown_lock:
            self._unavailable_until = max(
                self._unavailable_until,
                self.clock() + seconds,
            )

    @staticmethod
    def _retry_after_seconds(response) -> float | None:
        if response is None:
            return None
        try:
            retry_after = response.headers.get("Retry-After")
        except AttributeError:
            return None
        if retry_after is None:
            return None
        try:
            return max(float(retry_after), 0.0)
        except ValueError:
            return None

    def compute_score(self, pairs):
        self._state.last_usage = {}
        if not pairs:
            return []
        retry_after = self._cooldown_retry_after()
        if retry_after > 0:
            raise RuntimeError(
                f"{self.name} provider cooldown active; retry_after={retry_after:.1f}s"
            )
        queries = {str(pair[0]) for pair in pairs}
        if len(queries) != 1:
            raise RuntimeError(f"{self.name} reranker requires one query per request.")
        query = str(pairs[0][0])
        documents = [str(pair[1])[: self.max_document_chars] for pair in pairs]
        for request_limiter in self.request_limiters:
            allowed, retry_after = request_limiter.allow()
            if not allowed:
                raise RuntimeError(
                    f"{self.name} provider request budget exhausted; "
                    f"retry_after={retry_after:.1f}s"
                )
        try:
            response = self._post(
                self.url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=self._payload(query, documents),
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
            usage = payload.get("usage") or {}
            total_tokens = int(usage.get("total_tokens", 0) or 0)
            self._state.last_usage = {
                "input_tokens": total_tokens,
                "output_tokens": 0,
                "total_tokens": total_tokens,
            }
        except requests.RequestException as exc:
            response = getattr(exc, "response", None)
            status = getattr(response, "status_code", None)
            reason = f"http_{status}" if status else type(exc).__name__
            if status == 429:
                retry_after = self._retry_after_seconds(response)
                self._set_cooldown(
                    retry_after
                    if retry_after is not None
                    else RERANK_RATE_LIMIT_COOLDOWN_SECONDS
                )
            elif (
                status is not None and (status >= 500 or status in {401, 403, 408})
            ) or isinstance(exc, (requests.Timeout, requests.ConnectionError)):
                self._set_cooldown(RERANK_FAILURE_COOLDOWN_SECONDS)
            raise RuntimeError(f"{self.name} reranker unavailable: {reason}") from exc
        except ValueError as exc:
            raise RuntimeError(f"{self.name} reranker returned invalid JSON") from exc
        results = payload.get("data") or payload.get("results")
        if not isinstance(results, list):
            raise RuntimeError(f"{self.name} reranker response has no result list")
        scores: list[float | None] = [None] * len(documents)
        for result in results:
            try:
                index = int(result["index"])
                score = float(
                    result.get(
                        "relevance_score",
                        result.get("score"),
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"{self.name} reranker returned an invalid result"
                ) from exc
            if 0 <= index < len(scores):
                scores[index] = score
        if any(score is None for score in scores):
            raise RuntimeError(f"{self.name} reranker did not score every document")
        return [float(score) for score in scores]


class FallbackReranker:
    supports_parallel = True

    def __init__(self, providers):
        if not providers:
            raise ValueError("At least one reranker provider is required.")
        self.providers = providers
        self._state = threading.local()

    @property
    def last_provider(self) -> str:
        return getattr(self._state, "last_provider", "")

    @property
    def last_attempts(self) -> list[dict]:
        return list(getattr(self._state, "last_attempts", []))

    @property
    def model_label(self) -> str:
        labels = []
        for provider in self.providers:
            model = getattr(provider, "model", RERANK_MODEL)
            labels.append(f"{provider.name}:{model}")
        return " -> ".join(labels)

    def compute_score(self, pairs):
        self._state.last_attempts = []
        self._state.last_provider = ""
        failures = []
        for provider in self.providers:
            started = time.perf_counter()
            try:
                scores = provider.compute_score(pairs)
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - started) * 1000
                reason = str(exc).split(":", 1)[-1].strip()
                self._state.last_attempts.append(
                    {
                        "provider": provider.name,
                        "model": getattr(provider, "model", RERANK_MODEL),
                        "status": "fallback",
                        "reason": reason,
                        "duration_ms": elapsed_ms,
                        "usage": getattr(provider, "last_usage", {}),
                    }
                )
                failures.append(f"{provider.name}={reason}")
                LOGGER.warning(
                    "step=reranker_provider status=fallback provider=%s "
                    "reason=%s duration_ms=%.0f",
                    provider.name,
                    reason,
                    elapsed_ms,
                )
                continue
            elapsed_ms = (time.perf_counter() - started) * 1000
            self._state.last_provider = provider.name
            self._state.last_attempts.append(
                {
                    "provider": provider.name,
                    "model": getattr(provider, "model", RERANK_MODEL),
                    "status": "success",
                    "duration_ms": elapsed_ms,
                    "usage": getattr(provider, "last_usage", {}),
                }
            )
            LOGGER.debug(
                "step=reranker_provider status=success provider=%s "
                "model=%s duration_ms=%.0f",
                provider.name,
                getattr(provider, "model", RERANK_MODEL),
                elapsed_ms,
            )
            return scores
        raise RuntimeError("All reranker providers failed: " + "; ".join(failures))


def load_reranker():
    providers = []
    for name in RERANK_PROVIDER_ORDER:
        if name in {"voyage", "voyage-2.5", "voyage-2.5-lite"}:
            if VOYAGE_API_KEY:
                model = (
                    VOYAGE_RERANK_LITE_MODEL
                    if name == "voyage-2.5-lite"
                    else VOYAGE_RERANK_MODEL
                )
                providers.append(
                    HostedReranker(
                        name=name,
                        url=VOYAGE_RERANK_URL,
                        api_key=VOYAGE_API_KEY,
                        model=model,
                        requests_per_minute=(VOYAGE_RERANK_RPM_PER_MODEL),
                        redis_cache=PROVIDER_RATE_LIMIT_CACHE,
                        rate_limit_scope=f"reranker:voyage:{model}",
                    )
                )
            else:
                LOGGER.info("Voyage reranker skipped because VOYAGE_API_KEY is unset.")
        elif name == "openrouter-nemotron":
            if OPENROUTER_API_KEY:
                providers.append(
                    HostedReranker(
                        name=name,
                        url=OPENROUTER_RERANK_URL,
                        api_key=OPENROUTER_API_KEY,
                        model=OPENROUTER_RERANK_MODEL,
                        requests_per_minute=OPENROUTER_RERANK_RPM,
                        requests_per_day=OPENROUTER_RERANK_RPD,
                        redis_cache=PROVIDER_RATE_LIMIT_CACHE,
                        rate_limit_scope=(
                            f"reranker:openrouter:{OPENROUTER_RERANK_MODEL}"
                        ),
                    )
                )
            else:
                LOGGER.info(
                    "OpenRouter reranker skipped because OPENROUTER_API_KEY is unset."
                )
    if not providers:
        raise RuntimeError(
            "No hosted reranker is configured. Set the API key required by "
            "a provider in RERANK_PROVIDER_ORDER."
        )
    return FallbackReranker(providers)


def rerank(
    query,
    candidates,
    ranker,
    top_k=6,
    diversity_top_k=None,
    *,
    supplemental_documents=None,
    supplemental_scores=None,
):
    if not candidates:
        return []

    pairs = [[query, candidate["text"]] for candidate in candidates]
    # Score supplemental documents in the same request. Never let them take
    # an organic slot, affect title diversity, or change the organic cutoff.
    supplemental_positions = {}
    if supplemental_documents:
        positions = {pair[1]: i for i, pair in enumerate(pairs)}
        for key, text in supplemental_documents.items():
            if text not in positions:
                positions[text] = len(pairs)
                pairs.append([query, text])
            supplemental_positions[key] = positions[text]
    scores = ranker.compute_score(pairs)
    if isinstance(scores, (int, float)):
        scores = [scores]

    if supplemental_scores is not None:
        supplemental_scores.update(
            (key, float(scores[i])) for key, i in supplemental_positions.items()
        )
    scores = scores[: len(candidates)]

    ranked = sorted(
        zip(candidates, scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    ranked = prioritize_verified_within_relevance_bands(ranked)
    diversity_top_k = top_k if diversity_top_k is None else diversity_top_k
    primary = []
    deferred = []
    seen_titles = set()
    for position, (candidate, score) in enumerate(ranked):
        metadata = candidate.get("metadata") or {}
        title = metadata.get("content_title") or metadata.get("title")
        normalized_title = " ".join(str(title).casefold().split()) if title else None
        if (
            len(primary) < diversity_top_k
            and normalized_title
            and normalized_title in seen_titles
        ):
            deferred.append((position, candidate, score))
            continue
        if normalized_title:
            seen_titles.add(normalized_title)
        if len(primary) < diversity_top_k:
            primary.append((position, candidate, score))
        else:
            deferred.append((position, candidate, score))

    ordered = primary + sorted(deferred, key=lambda item: item[0])
    results = []
    for _, candidate, score in ordered[:top_k]:
        results.append(
            {
                "id": candidate["id"],
                "text": candidate["text"],
                "metadata": candidate["metadata"],
                "score": float(score),
            }
        )
    return results


def _verified_candidate(candidate):
    metadata = candidate.get("metadata") or {}
    return str(metadata.get("user_is_aadhaar_gst_verified", "")).strip() == "1"


def prioritize_verified_within_relevance_bands(
    ranked,
    *,
    relative_band=0.05,
    is_verified=_verified_candidate,
):
    """Prefer verified owners only when relevance scores are close.

    The input must already be ordered by descending relevance. Reordering is
    limited to a five-percent score band so verification never replaces the
    primary semantic decision.
    """
    if not ranked:
        return []

    prioritized = []
    start = 0
    while start < len(ranked):
        anchor = float(ranked[start][1])
        tolerance = abs(anchor) * relative_band
        end = start + 1
        floor = anchor - tolerance
        while end < len(ranked) and float(ranked[end][1]) >= floor:
            end += 1
        band = ranked[start:end]
        band.sort(key=lambda item: is_verified(item[0]), reverse=True)
        prioritized.extend(band)
        start = end
    return prioritized
