"""Match live Gainr promotions without changing the organic candidate window."""

import re
from dataclasses import dataclass
from itertools import groupby
from operator import attrgetter

from ingestion.documents import prepare_content_document
from search.planner_rules import (
    FAST_PATH_DURATION_TOKENS,
    FAST_PATH_FILLER_TOKENS,
    FAST_PATH_PRICE_TOKENS,
    FAST_PATH_SORT_TOKENS,
    QUERY_FILTER_ALIASES,
)
from search.reranker import prioritize_verified_within_relevance_bands
from tenants.gainr.policy import GainrSearchPolicy

# Keep the extra hosted payload bounded even when many campaigns are active.
# Exact title/category matches remain eligible outside this scoring window.
_MAX_SCORED = 12
_MIN_RELATIVE_SCORE = 0.75
_POLICY = GainrSearchPolicy()


_CITY_ALIASES = QUERY_FILTER_ALIASES.get("city", {})
_CITY_ALIASES_BY_CANONICAL: dict[str, set[str]] = {}
for _alias, _canonical in _CITY_ALIASES.items():
    _CITY_ALIASES_BY_CANONICAL.setdefault(_canonical, set()).add(_alias)


def _terms(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", text.casefold()))


def _canonical_location_terms(text: str) -> set[str]:
    raw_terms = _terms(text)
    expanded = set(raw_terms)
    for token in raw_terms:
        canonical = _CITY_ALIASES.get(token)
        if canonical:
            expanded.update(_terms(canonical))
    return expanded


def _location_terms_with_aliases(row: dict) -> set[str]:
    locations = " ".join(
        str(row.get(key) or "") for key in ("city_name", "locality_name", "state_name")
    )
    terms = _terms(locations)
    city = " ".join(str(row.get("city_name") or "").casefold().split())
    for alias in _CITY_ALIASES_BY_CANONICAL.get(city, ()):
        terms.update(_terms(alias))
    return terms


def _safe_fee(value) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


@dataclass(frozen=True)
class Boost:
    id: str
    document: str
    exact: bool
    fee: float
    verified: bool


def promotion_filters(query: str, planned: dict, effective: dict) -> dict:
    """Use a stated city as promotion evidence only when the UI has no location."""
    categorical = effective.get("categorical", {})
    if categorical.get("city_id") or categorical.get("locality_id"):
        return effective
    city = planned["resolved_filters"].get("categorical", {}).get("city_name")
    if (
        isinstance(city, str)
        and city
        and _terms(city) <= _canonical_location_terms(query)
    ):
        return {**effective, "categorical": {**categorical, "city_name": city}}
    return effective


def match_boosts(rows, query, plan, effective, aliases, category_index) -> list[Boost]:
    """Require listing evidence, never promote solely on a shared location."""
    if not rows:
        return []
    normalized = _POLICY.normalize_query(query, aliases)
    terms = _terms(normalized) - FAST_PATH_FILLER_TOKENS
    if effective.get("categorical", {}).get("rental_duration"):
        terms -= FAST_PATH_DURATION_TOKENS
    if plan.get("sort_order"):
        terms -= FAST_PATH_SORT_TOKENS
    for field in ("min_rental_fee", "max_rental_fee"):
        if effective.get(field) is not None:
            terms -= FAST_PATH_PRICE_TOKENS
            terms.discard(str(effective[field]).removesuffix(".0"))
    if not terms - FAST_PATH_DURATION_TOKENS:
        return []
    inferred = (plan.get("inferred_categories") or {}).get("subcategory")
    child_hint = inferred or effective.get("categorical", {}).get("subcategory_name")
    concepts = _terms(plan.get("keyword_query") or "")
    # E.g. "bike" cannot promote "Bike Cargo Rider" just on one shared word.
    known_children = category_index.get("subcategory_name", {})
    matches = []
    for row in rows:
        child = str(row.get("subcategory_name") or "").casefold()
        title = str(row.get("title") or "")
        wanted = terms - _location_terms_with_aliases(row)
        if not wanted:
            continue
        if (
            len(wanted) == 1
            and next(iter(wanted)) in known_children
            and child not in wanted
        ):
            continue
        evidence = _terms(title) | _terms(child)
        overlap = wanted & evidence
        exact = wanted <= evidence
        # A shared generic category is insufficient for a specific model.
        # Let the reranker decide descriptive requests and translated queries.
        semantic_hint = child and (
            child == str(child_hint).casefold() or _terms(child) <= concepts
        )
        # Allow planner translations and concept rewrites (e.g. goods
        # transport -> mini truck) even without a literal title overlap.
        rewritten = semantic_hint and (not overlap or not normalized.isascii())
        if not exact and not rewritten:
            # For "Innova car", "car" by itself says nothing about the model.
            if len(overlap) == 1 and overlap == _terms(child):
                continue
            if not overlap or len(overlap) * 2 < len(wanted):
                continue
        document, _ = prepare_content_document(row.get("embedding_content"))
        candidate = {"metadata": row, "text": document or title}
        if not _POLICY.adjust_candidates(plan, [candidate]):
            continue
        matches.append(
            Boost(
                str(row["id"]),
                candidate["text"],
                exact,
                _safe_fee(row.get("rental_fee")),
                str(row.get("user_is_aadhaar_gst_verified", "")).strip() == "1",
            )
        )
    return sorted(matches, key=lambda item: not item.exact)


def scoring_documents(matches: list[Boost]) -> dict[str, str]:
    # Non-exact matches require a reranker score to qualify for promotion,
    # whereas exact matches are already unconditionally eligible. Score
    # non-exact candidates first so many exact campaigns cannot starve them.
    non_exact = [item for item in matches if not item.exact]
    exact = [item for item in matches if item.exact]
    selected = (non_exact + exact)[:_MAX_SCORED]
    return {item.id: item.document for item in selected}


def promote(matches: list[Boost], result: dict, sort_order, limit: int) -> list[str]:
    scores = result.get("supplemental_scores") or {}
    best = result.get("best_score") or 0
    eligible = [
        item
        for item in matches
        if item.exact
        or (best > 0 and scores.get(item.id, 0) >= _MIN_RELATIVE_SCORE * best)
    ]
    if sort_order in {"price_asc", "price_desc"}:
        direction = 1 if sort_order == "price_asc" else -1
        eligible.sort(key=lambda item: (item.fee <= 1, direction * item.fee))
    elif len(eligible) > 1:
        # Keep exact, partial and unscored matches in their own groups.
        # Unscored exact matches tie with each other only.
        def tier(item):
            return not item.exact, item.id not in scores

        eligible.sort(key=lambda item: (tier(item), -scores.get(item.id, 0)))
        ordered = []
        for _, group in groupby(eligible, key=tier):
            ranked = [(item, scores.get(item.id, 0)) for item in group]
            ordered.extend(
                item
                for item, _score in prioritize_verified_within_relevance_bands(
                    ranked, is_verified=attrgetter("verified")
                )
            )
        eligible = ordered
    promoted = [item.id for item in eligible]
    if promoted:
        # The engine and cache can return different ID types. Merge once,
        # before pagination, and retain the relative order of organic hits.
        ids = dict.fromkeys(promoted)
        ids.update(dict.fromkeys(str(i) for i in result["product_ids"]))
        result["product_ids"] = list(ids)[:limit]
    return promoted
