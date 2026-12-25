"""Replay only matching compact records, retaining snapshot-wide filter choices."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Iterator
from datetime import datetime
from itertools import batched
from typing import Any

from .activity_records import record_categories, record_datetime, record_request_kind
from .filters import DashboardFilters
from .serialization import json_dumps
from .store import QUERY_RECORD_BATCH_SIZE, AnalyticsSnapshotStore

INDEX_KEY = "activity-index:v1"


def _fold(value: Any) -> str:
    return str(value or "").casefold()


def _city_id(value: Any) -> str | None:
    try:
        return str(int(value))
    except (ValueError, TypeError, OverflowError):
        return None


def _index_row(record: dict[str, Any], internal: bool) -> tuple[Any, ...]:
    when = record_datetime(record)
    applied = record.get("filters") or {}
    path = (record.get("performance") or {}).get("execution_path") if internal else None
    attempts = [
        [_fold(a.get("provider")), _fold(a.get("operation"))]
        for a in (record.get("attempts") or ())
        if internal and isinstance(a, dict)
    ]
    return (
        when.isoformat(timespec="microseconds") if when else None,
        record_request_kind(record),
        _fold(path),
        _fold(record.get("outcome")),
        _fold(record.get("language")),
        _fold(applied.get("city")),
        _city_id(applied.get("city_id")),
        _fold(applied.get("target_ad_type")),
        json_dumps([v.casefold() for v in record_categories(record)]),
        json_dumps(attempts),
        json_dumps(record),
    )


def build_activity_index(
    store: AnalyticsSnapshotStore,
    company_id: str,
    version: str,
    *,
    internal: bool,
    records: Iterable[dict[str, Any]],
    available: dict[str, Any],
) -> dict[str, Any]:
    identity = (company_id, version, int(internal))
    count = 0
    with store._connection() as connection:
        # Release the writer lock between batches for portal session writes.
        for batch in batched(records, QUERY_RECORD_BATCH_SIZE):
            rows = [(*identity, *_index_row(r, internal)) for r in batch]
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.executemany(
                    """INSERT INTO analytics_activity
                       (company_id, snapshot_version, internal, created_utc, kind,
                        execution_path, outcome, language, city, city_id, ad_type,
                        categories, attempts, payload)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    rows,
                )
            count += len(rows)
    metadata = {"available": available, "total": count}
    store.save_prepared_view(
        company_id, version, internal=internal, view_key=INDEX_KEY, payload=metadata
    )
    return metadata


class IndexedActivity:
    """A replayable selection on one SQLite read transaction."""

    def __init__(
        self,
        connection: sqlite3.Connection,
        company_id: str,
        version: str,
        internal: bool,
        metadata: dict[str, Any],
    ):
        self.connection = connection
        self.identity = (company_id, version, int(internal))
        self.internal = internal
        self.available_filters = metadata["available"]
        self.total = metadata["total"]

    def __len__(self) -> int:
        return self.total

    def __iter__(self):
        return iter(self.select_activity(DashboardFilters(), None, None, "all"))

    def select_activity(
        self,
        filters: DashboardFilters,
        start: datetime | None,
        end: datetime | None,
        scope: str,
    ) -> Iterable[dict[str, Any]]:
        terms = ["company_id = ?", "snapshot_version = ?", "internal = ?"]
        args = list(self.identity)
        if start:
            terms.append("created_utc >= ?")
            args.append(start.isoformat(timespec="microseconds"))
        if end:
            terms.append("created_utc <= ?")
            args.append(end.isoformat(timespec="microseconds"))
        if scope == "text_search":
            terms.append("kind = 'text_search'")
        elif scope == "browse":
            terms.append("kind IN ('filtered_browse', 'catalogue_browse')")
        for field in ("outcome", "language", "city", "ad_type", "execution_path"):
            if field == "execution_path" and not self.internal:
                continue
            value = (getattr(filters, field) or "").strip()
            if value:
                terms.append(f"{field} = ?")
                args.append(value.casefold())
        if filters.city_id is not None:
            terms.append("city_id = ?")
            args.append(str(filters.city_id))
        category = (filters.category or "").strip()
        if category:
            terms.append("EXISTS (SELECT 1 FROM json_each(categories) WHERE value = ?)")
            args.append(category.casefold())
        if self.internal:
            # Both constraints must refer to the very same API attempt.
            attempt = []
            for i, value in enumerate((filters.provider, filters.operation)):
                if value and value.strip():
                    attempt.append(f"json_extract(value, '$[{i}]') = ?")
                    args.append(value.strip().casefold())
            if attempt:
                terms.append(
                    "EXISTS (SELECT 1 FROM json_each(attempts) WHERE "
                    + " AND ".join(attempt)
                    + ")"
                )
        # Order only integer keys. Sorting the payloads themselves can spill
        # hundreds of MB to temporary storage on a wide interval.
        sql = (
            "SELECT payload FROM analytics_activity WHERE sequence IN "
            "(SELECT sequence FROM analytics_activity WHERE "
            + " AND ".join(terms)
            + ") ORDER BY sequence"
        )
        return _Selection(self.connection, sql, args)


class _Selection:
    def __init__(self, connection: sqlite3.Connection, sql: str, args: list[Any]):
        self.connection = connection
        self.sql = sql
        self.args = args

    def __iter__(self) -> Iterator[dict[str, Any]]:
        rows = self.connection.execute(self.sql, self.args)
        while batch := rows.fetchmany(QUERY_RECORD_BATCH_SIZE):
            for row in batch:
                yield json.loads(row[0])
