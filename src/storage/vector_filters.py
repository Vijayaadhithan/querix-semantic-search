"""Parameterized vector metadata filters and shadow-result comparisons."""

from __future__ import annotations

from typing import Any

from storage.vector_typed_filters import RENTAL_FEE_PATTERN, TYPED_FILTER_COLUMNS

FILTER_INDEX_KEYS = (
    "main_category_name",
    "subcategory_name",
    "state_name",
    "city_name",
    "locality_name",
    "rental_duration",
    "city_id",
    "subcategory_id",
    "locality_id",
    "user_gender",
)


COMPOUND_KEYS = (*FILTER_INDEX_KEYS, "main_category_id")
COMPOUND_INDEXED_KEYS = frozenset(
    {
        "city_id",
        "subcategory_name",
        "main_category_name",
        "subcategory_id",
        "rental_duration",
        "main_category_id",
    }
)


def _metadata_key_literal(key: str) -> str:
    if "\x00" in key:
        raise ValueError("PostgreSQL metadata keys cannot contain null bytes")
    return "'" + key.replace("'", "''") + "'"


def _has_rental_fee_range(where: dict[str, Any] | None) -> bool:
    if not where:
        return False
    if "$and" in where:
        return any(_has_rental_fee_range(child) for child in where["$and"])
    fee = where.get("rental_fee")
    return isinstance(fee, dict) and bool(fee.keys() & {"$gt", "$gte", "$lte"})


def _metadata_filter_sql(
    where: dict[str, Any] | None,
    *,
    typed_price_filters: bool = False,
    projected: bool = False,
) -> tuple[str, list[Any]]:
    if not where:
        return "", []
    if "$and" in where:
        clauses = []
        params: list[Any] = []
        for child in where["$and"]:
            clause, child_params = _metadata_filter_sql(
                child, typed_price_filters=typed_price_filters, projected=projected
            )
            if clause:
                clauses.append(f"({clause})")
                params.extend(child_params)
        return " AND ".join(clauses), params
    clauses = []
    params: list[Any] = []
    for key, expected in where.items():
        key_literal = _metadata_key_literal(str(key))
        json_expression = f"metadata ->> {key_literal}"
        column = TYPED_FILTER_COLUMNS.get(key) if typed_price_filters else None
        if projected:
            # SQL identifiers must come from this fixed allowlist only.
            if key not in (*COMPOUND_KEYS, "rental_fee"):
                raise ValueError("Unknown projected filter")
            column = key
        # Keep text equality and IN on the original JSON text for numeric fees.
        text_expression = column if column and key != "rental_fee" else json_expression
        if not isinstance(expected, dict):
            clauses.append(f"{text_expression} = %s")
            params.append(str(expected))
            continue
        for operator, value in expected.items():
            if operator == "$in":
                values = [str(item) for item in value]
                if not values:
                    clauses.append("FALSE")
                else:
                    placeholders = ", ".join(["%s"] * len(values))
                    clauses.append(f"{text_expression} IN ({placeholders})")
                    params.extend(values)
            elif operator in {"$gt", "$gte", "$lte"}:
                comparator = {
                    "$gt": ">",
                    "$gte": ">=",
                    "$lte": "<=",
                }[operator]
                if key == "rental_fee" and column:
                    clauses.append(f"{column} {comparator} %s")
                    params.append(float(value))
                    continue
                clauses.append(
                    f"({json_expression}) ~ %s "
                    f"AND ({json_expression})::double precision "
                    f"{comparator} %s"
                )
                params.extend(
                    (
                        RENTAL_FEE_PATTERN,
                        float(value),
                    )
                )
            else:
                raise ValueError(f"Unsupported pgvector metadata operator {operator!r}")
    return " AND ".join(clauses), params


def _filter_uses_index(where: dict[str, Any] | None) -> bool:
    if not where:
        return False
    if "$and" in where:
        return any(_filter_uses_index(child) for child in where["$and"])
    return any(str(key) in FILTER_INDEX_KEYS for key in where)


def _metadata_matches_where(
    metadata: dict[str, Any],
    where: dict[str, Any] | None,
) -> bool:
    if not where:
        return True
    if "$and" in where:
        return all(_metadata_matches_where(metadata, child) for child in where["$and"])
    for key, expected in where.items():
        actual = metadata.get(key)
        if not isinstance(expected, dict):
            if str(actual) != str(expected):
                return False
            continue
        if "$in" in expected:
            if str(actual) not in {str(value) for value in expected["$in"]}:
                return False
            continue
        try:
            numeric_actual = float(actual)
        except (TypeError, ValueError):
            return False
        if "$gt" in expected and numeric_actual <= float(expected["$gt"]):
            return False
        if "$gte" in expected and numeric_actual < float(expected["$gte"]):
            return False
        if "$lte" in expected and numeric_actual > float(expected["$lte"]):
            return False
    return True


def _shadow_rows(
    rows: list[dict[str, Any]],
    where: dict[str, Any] | None,
    limit: int,
) -> list[dict[str, Any]]:
    return [
        row for row in rows if _metadata_matches_where(row.get("metadata") or {}, where)
    ][:limit]


def _rows_equivalent(
    legacy_rows: list[dict[str, Any]],
    optimized_rows: list[dict[str, Any]],
) -> bool:
    if len(legacy_rows) != len(optimized_rows):
        return False
    for legacy, optimized in zip(legacy_rows, optimized_rows):
        if str(legacy.get("id")) != str(optimized.get("id")):
            return False
        if legacy.get("document") != optimized.get("document"):
            return False
        if legacy.get("metadata") != optimized.get("metadata"):
            return False
        if (
            abs(
                float(legacy.get("distance", 0.0))
                - float(optimized.get("distance", 0.0))
            )
            > 1e-9
        ):
            return False
    return True


def _has_indexed_compound_key(where: dict[str, Any]) -> bool:
    if "$and" in where:
        return any(_has_indexed_compound_key(child) for child in where["$and"])
    return any(key in COMPOUND_INDEXED_KEYS for key in where)


def _compound_predicates_supported(where: dict[str, Any]) -> bool:
    if "$and" in where:
        return all(_compound_predicates_supported(child) for child in where["$and"])
    for key, value in where.items():
        if key == "rental_fee":
            if not isinstance(value, dict) or not (
                value and value.keys() <= {"$gt", "$gte", "$lte"}
            ):
                return False
        elif key not in COMPOUND_KEYS or (
            isinstance(value, dict) and value.keys() != {"$in"}
        ):
            return False
    return True


def supports_compound_filters(where: dict[str, Any]) -> bool:
    """Only indexed text equality/membership and numeric fee ranges are projected."""
    return _compound_predicates_supported(where) and _has_indexed_compound_key(where)
