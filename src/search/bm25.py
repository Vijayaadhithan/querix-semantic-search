import re
import sqlite3
import threading
from pathlib import Path

from core.settings import BM25_INDEX_PATH, UNPRICED_RENTAL_FEE_CEILING

FILTER_COLUMNS = (
    "main_category_name",
    "subcategory_name",
    "state_name",
    "city_name",
    "locality_name",
    "rental_duration",
)
STRUCTURED_FILTER_COLUMNS = {
    "main_category_name",
    "subcategory_name",
    "state_name",
    "city_name",
    "locality_name",
    "rental_duration",
    "main_category_id",
    "subcategory_id",
    "state_id",
    "city_id",
    "locality_id",
    "ad_type",
    "is_rent_negotiable",
    "user_gender",
    "user_is_aadhaar_gst_verified",
}
OPTIONAL_PRODUCT_COLUMNS = {
    "main_category_id": "INTEGER",
    "subcategory_id": "INTEGER",
    "state_id": "INTEGER",
    "city_id": "INTEGER",
    "locality_id": "INTEGER",
    "ad_type": "INTEGER",
    "is_rent_negotiable": "INTEGER",
    "user_gender": "INTEGER",
    "user_is_aadhaar_gst_verified": "INTEGER",
}


def tokenize_query(text: str) -> list[str]:
    return list(
        dict.fromkeys(re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE))
    )


class PersistentBM25Index:
    def __init__(self, path: Path | str = BM25_INDEX_PATH):
        self.path = Path(path)
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # The API creates the index during application startup and serves
        # synchronous requests from worker threads. Short SQLite operations
        # are serialized here while vector/model/database work stays parallel.
        self.connection = sqlite3.connect(
            self.path,
            check_same_thread=False,
            timeout=10,
        )
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA busy_timeout=10000")
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS products (
                rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL UNIQUE,
                product_id TEXT NOT NULL,
                content TEXT NOT NULL,
                main_category_name TEXT,
                subcategory_name TEXT,
                state_name TEXT,
                city_name TEXT,
                locality_name TEXT,
                rental_duration TEXT,
                rental_fee REAL,
                main_category_id INTEGER,
                subcategory_id INTEGER,
                state_id INTEGER,
                city_id INTEGER,
                locality_id INTEGER,
                ad_type INTEGER,
                is_rent_negotiable INTEGER,
                user_gender INTEGER,
                user_is_aadhaar_gst_verified INTEGER
            );

            CREATE TABLE IF NOT EXISTS index_metadata (
                key TEXT PRIMARY KEY,
                value INTEGER NOT NULL
            );

            INSERT OR IGNORE INTO index_metadata(key, value)
            VALUES ('revision', 0);

            CREATE VIRTUAL TABLE IF NOT EXISTS products_fts USING fts5(
                content,
                content='products',
                content_rowid='rowid',
                tokenize='unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS products_ai AFTER INSERT ON products BEGIN
                INSERT INTO products_fts(rowid, content)
                VALUES (new.rowid, new.content);
            END;

            CREATE TRIGGER IF NOT EXISTS products_ad AFTER DELETE ON products BEGIN
                INSERT INTO products_fts(products_fts, rowid, content)
                VALUES ('delete', old.rowid, old.content);
            END;

            CREATE TRIGGER IF NOT EXISTS products_au AFTER UPDATE ON products BEGIN
                INSERT INTO products_fts(products_fts, rowid, content)
                VALUES ('delete', old.rowid, old.content);
                INSERT INTO products_fts(rowid, content)
                VALUES (new.rowid, new.content);
            END;

            CREATE INDEX IF NOT EXISTS products_main_category
                ON products(main_category_name);
            CREATE INDEX IF NOT EXISTS products_subcategory
                ON products(subcategory_name);
            CREATE INDEX IF NOT EXISTS products_state
                ON products(state_name);
            CREATE INDEX IF NOT EXISTS products_city
                ON products(city_name);
            CREATE INDEX IF NOT EXISTS products_locality
                ON products(locality_name);
            CREATE INDEX IF NOT EXISTS products_rental_duration
                ON products(rental_duration);
            CREATE INDEX IF NOT EXISTS products_rental_fee
                ON products(rental_fee);
            """
        )
        existing_columns = {
            str(row["name"])
            for row in self.connection.execute("PRAGMA table_info(products)").fetchall()
        }
        for column, column_type in OPTIONAL_PRODUCT_COLUMNS.items():
            if column not in existing_columns:
                self.connection.execute(
                    f"ALTER TABLE products ADD COLUMN {column} {column_type}"
                )
        for column in OPTIONAL_PRODUCT_COLUMNS:
            self.connection.execute(
                f"CREATE INDEX IF NOT EXISTS products_{column} ON products({column})"
            )
        self.connection.commit()

    def close(self) -> None:
        with self._lock:
            self.connection.close()

    def count(self) -> int:
        with self._lock:
            row = self.connection.execute(
                "SELECT COUNT(*) AS row_count FROM products"
            ).fetchone()
        return int(row["row_count"])

    def doc_ids(self) -> set[str]:
        with self._lock:
            rows = self.connection.execute("SELECT doc_id FROM products").fetchall()
        return {str(row["doc_id"]) for row in rows}

    def revision(self) -> int:
        with self._lock:
            row = self.connection.execute(
                "SELECT value FROM index_metadata WHERE key = 'revision'"
            ).fetchone()
        return int(row["value"])

    def _increment_revision(self) -> None:
        self.connection.execute(
            "UPDATE index_metadata SET value = value + 1 WHERE key = 'revision'"
        )

    def clear(self) -> None:
        with self._lock, self.connection:
            self.connection.execute("DELETE FROM products")
            self._increment_revision()

    def delete_doc_ids(self, doc_ids: list[str] | set[str]) -> int:
        unique_ids = sorted({str(doc_id) for doc_id in doc_ids})
        if not unique_ids:
            return 0
        deleted = 0
        with self._lock, self.connection:
            for start in range(0, len(unique_ids), 500):
                batch = unique_ids[start : start + 500]
                placeholders = ", ".join("?" for _ in batch)
                cursor = self.connection.execute(
                    f"DELETE FROM products WHERE doc_id IN ({placeholders})",
                    batch,
                )
                deleted += max(cursor.rowcount, 0)
            if deleted:
                self._increment_revision()
        return deleted

    def upsert(self, rows: list[dict]) -> None:
        if not rows:
            return
        values = [
            (
                str(row["doc_id"]),
                str(row["product_id"]),
                row["content"],
                row.get("main_category_name"),
                row.get("subcategory_name"),
                row.get("state_name"),
                row.get("city_name"),
                row.get("locality_name"),
                row.get("rental_duration"),
                row.get("rental_fee"),
                row.get("main_category_id"),
                row.get("subcategory_id"),
                row.get("state_id"),
                row.get("city_id"),
                row.get("locality_id"),
                row.get("ad_type"),
                row.get("is_rent_negotiable"),
                row.get("user_gender"),
                row.get("user_is_aadhaar_gst_verified"),
            )
            for row in rows
        ]
        with self._lock, self.connection:
            changes_before = self.connection.total_changes
            self.connection.executemany(
                """
                    INSERT INTO products (
                        doc_id,
                        product_id,
                        content,
                        main_category_name,
                        subcategory_name,
                        state_name,
                        city_name,
                        locality_name,
                        rental_duration,
                        rental_fee,
                        main_category_id,
                        subcategory_id,
                        state_id,
                        city_id,
                        locality_id,
                        ad_type,
                        is_rent_negotiable,
                        user_gender,
                        user_is_aadhaar_gst_verified
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(doc_id) DO UPDATE SET
                        product_id = excluded.product_id,
                        content = excluded.content,
                        main_category_name = excluded.main_category_name,
                        subcategory_name = excluded.subcategory_name,
                        state_name = excluded.state_name,
                        city_name = excluded.city_name,
                        locality_name = excluded.locality_name,
                        rental_duration = excluded.rental_duration,
                        rental_fee = excluded.rental_fee,
                        main_category_id = excluded.main_category_id,
                        subcategory_id = excluded.subcategory_id,
                        state_id = excluded.state_id,
                        city_id = excluded.city_id,
                        locality_id = excluded.locality_id,
                        ad_type = excluded.ad_type,
                        is_rent_negotiable = excluded.is_rent_negotiable,
                        user_gender = excluded.user_gender,
                        user_is_aadhaar_gst_verified =
                            excluded.user_is_aadhaar_gst_verified
                    WHERE products.product_id IS NOT excluded.product_id
                       OR products.content IS NOT excluded.content
                       OR products.main_category_name IS NOT excluded.main_category_name
                       OR products.subcategory_name IS NOT excluded.subcategory_name
                       OR products.state_name IS NOT excluded.state_name
                       OR products.city_name IS NOT excluded.city_name
                       OR products.locality_name IS NOT excluded.locality_name
                       OR products.rental_duration IS NOT excluded.rental_duration
                       OR products.rental_fee IS NOT excluded.rental_fee
                       OR products.main_category_id IS NOT excluded.main_category_id
                       OR products.subcategory_id IS NOT excluded.subcategory_id
                       OR products.state_id IS NOT excluded.state_id
                       OR products.city_id IS NOT excluded.city_id
                       OR products.locality_id IS NOT excluded.locality_id
                       OR products.ad_type IS NOT excluded.ad_type
                       OR products.is_rent_negotiable IS NOT excluded.is_rent_negotiable
                       OR products.user_gender IS NOT excluded.user_gender
                       OR products.user_is_aadhaar_gst_verified IS NOT
                            excluded.user_is_aadhaar_gst_verified
                    """,
                values,
            )
            if self.connection.total_changes > changes_before:
                self._increment_revision()

    def filter_value_index(self) -> dict:
        value_index = {}
        with self._lock:
            for column in FILTER_COLUMNS:
                rows = self.connection.execute(
                    f"SELECT DISTINCT {column} AS value FROM products "
                    f"WHERE {column} IS NOT NULL AND TRIM({column}) <> ''"
                ).fetchall()
                value_index[column] = {
                    " ".join(str(row["value"]).casefold().split()): row["value"]
                    for row in rows
                }
        return value_index

    def category_id_index(self) -> dict[str, dict[str, int]]:
        """Return category name-to-ID mappings that are unique in the index."""
        result: dict[str, dict[str, int]] = {}
        for name_column, id_column in (
            ("main_category_name", "main_category_id"),
            ("subcategory_name", "subcategory_id"),
        ):
            with self._lock:
                rows = self.connection.execute(
                    f"SELECT DISTINCT {name_column} AS name, {id_column} AS id "
                    "FROM products "
                    f"WHERE {name_column} IS NOT NULL "
                    f"AND TRIM({name_column}) <> '' "
                    f"AND {id_column} IS NOT NULL"
                ).fetchall()
            candidates: dict[str, set[int]] = {}
            for row in rows:
                normalized = " ".join(str(row["name"]).casefold().split())
                candidates.setdefault(normalized, set()).add(int(row["id"]))
            result[name_column] = {
                name: next(iter(ids))
                for name, ids in candidates.items()
                if len(ids) == 1
            }
        return result

    def subcategory_paths(self) -> set[tuple[int, str, int]]:
        """Keep the parent identity for child names shared by multiple branches."""
        with self._lock:
            rows = self.connection.execute(
                "SELECT DISTINCT main_category_id, subcategory_name, subcategory_id "
                "FROM products WHERE main_category_id IS NOT NULL "
                "AND subcategory_name IS NOT NULL AND subcategory_id IS NOT NULL"
            ).fetchall()
        return {
            (int(parent), " ".join(str(name).casefold().split()), int(child))
            for parent, name, child in rows
        }

    def _unique_relationship_index(
        self,
        child_column: str,
        parent_columns: tuple[str, ...],
    ) -> dict[str, tuple[str, ...]]:
        allowed_columns = set(FILTER_COLUMNS)
        if (
            child_column not in allowed_columns
            or not set(parent_columns) <= allowed_columns
        ):
            raise ValueError("Unsupported BM25 relationship column")

        selected_columns = ", ".join((child_column, *parent_columns))
        required_values = " AND ".join(
            f"{column} IS NOT NULL AND TRIM({column}) <> ''"
            for column in (child_column, *parent_columns)
        )
        with self._lock:
            rows = self.connection.execute(
                f"SELECT DISTINCT {selected_columns} FROM products "
                f"WHERE {required_values}"
            ).fetchall()
        relationships: dict[str, set[tuple[str, ...]]] = {}
        for row in rows:
            normalized_child = " ".join(str(row[child_column]).casefold().split())
            relationships.setdefault(normalized_child, set()).add(
                tuple(row[column] for column in parent_columns)
            )
        return {
            child: next(iter(parents))
            for child, parents in relationships.items()
            if len(parents) == 1
        }

    def subcategory_parent_index(self) -> dict[str, str]:
        relationships = self._unique_relationship_index(
            "subcategory_name",
            ("main_category_name",),
        )
        return {subcategory: parent[0] for subcategory, parent in relationships.items()}

    def city_state_index(self) -> dict[str, str]:
        relationships = self._unique_relationship_index(
            "city_name",
            ("state_name",),
        )
        return {city: state[0] for city, state in relationships.items()}

    def locality_location_index(self) -> dict[str, dict[str, str]]:
        relationships = self._unique_relationship_index(
            "locality_name",
            ("city_name", "state_name"),
        )
        return {
            locality: {"city": location[0], "state": location[1]}
            for locality, location in relationships.items()
        }

    def search(
        self,
        query: str,
        resolved_filters: dict,
        top_k: int,
        *,
        include_unpriced: bool = False,
    ) -> list[dict]:
        tokens = tokenize_query(query)
        if not tokens or top_k <= 0:
            return []

        match_query = " OR ".join(f'"{token}"' for token in tokens)
        conditions = ["products_fts MATCH ?"]
        params: list = [match_query]

        for column, value in resolved_filters["categorical"].items():
            if column not in STRUCTURED_FILTER_COLUMNS:
                continue
            self._append_filter_condition(
                conditions,
                params,
                f"p.{column}",
                value,
            )
        self._append_price_conditions(
            conditions,
            params,
            "p.rental_fee",
            resolved_filters,
            include_unpriced=include_unpriced,
        )

        params.append(top_k)
        with self._lock:
            rows = self.connection.execute(
                f"""
                SELECT p.*, bm25(products_fts) AS rank
                FROM products_fts
                JOIN products AS p ON p.rowid = products_fts.rowid
                WHERE {" AND ".join(conditions)}
                ORDER BY rank
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [
            {
                "doc_id": row["doc_id"],
                "product_id": row["product_id"],
                "content": row["content"],
                "metadata": {
                    column: row[column]
                    for column in (*FILTER_COLUMNS, *OPTIONAL_PRODUCT_COLUMNS)
                    if row[column] is not None
                },
                "score": -float(row["rank"]),
            }
            for row in rows
        ]

    @staticmethod
    def _append_filter_condition(
        conditions: list[str],
        params: list,
        column: str,
        value,
    ) -> None:
        if isinstance(value, (list, tuple, set)):
            values = list(dict.fromkeys(value))
            if not values:
                return
            placeholders = ", ".join("?" for _ in values)
            conditions.append(f"{column} IN ({placeholders})")
            params.extend(values)
            return
        conditions.append(f"{column} = ?")
        params.append(value)

    @staticmethod
    def _append_price_conditions(
        conditions: list[str],
        params: list,
        column: str,
        resolved_filters: dict,
        *,
        include_unpriced: bool,
    ) -> None:
        minimum = resolved_filters.get("min_rental_fee")
        maximum = resolved_filters.get("max_rental_fee")
        if minimum is None and maximum is None:
            return

        priced_conditions = [f"{column} > ?"]
        priced_params = [UNPRICED_RENTAL_FEE_CEILING]
        if minimum is not None:
            priced_conditions.append(f"{column} >= ?")
            priced_params.append(minimum)
        if maximum is not None:
            priced_conditions.append(f"{column} <= ?")
            priced_params.append(maximum)

        priced_clause = " AND ".join(priced_conditions)
        if include_unpriced:
            conditions.append(
                f"(({column} IS NULL OR {column} <= ?) OR ({priced_clause}))"
            )
            params.append(UNPRICED_RENTAL_FEE_CEILING)
        else:
            conditions.append(f"({priced_clause})")
        params.extend(priced_params)

    def browse(
        self,
        resolved_filters: dict,
        top_k: int,
        category_filters: dict[str, str] | None = None,
        exclude_doc_ids: set[str] | None = None,
        offset: int = 0,
        sort_order: str | None = None,
        include_unpriced: bool = False,
        allowed_ad_types: set[str] | None = None,
    ) -> list[dict]:
        """Return filtered category rows without requiring a keyword match."""
        if top_k <= 0 or offset < 0:
            return []
        if sort_order not in {None, "price_asc", "price_desc"}:
            raise ValueError(f"Unsupported browse sort order: {sort_order}")

        conditions = []
        params: list = []
        categorical = dict(resolved_filters.get("categorical", {}))
        for column, value in (category_filters or {}).items():
            if column not in FILTER_COLUMNS:
                continue
            existing = categorical.get(column)
            if existing is not None and existing != value:
                return []
            categorical[column] = value

        for column, value in categorical.items():
            if column not in STRUCTURED_FILTER_COLUMNS:
                continue
            self._append_filter_condition(
                conditions,
                params,
                column,
                value,
            )
        self._append_price_conditions(
            conditions,
            params,
            "rental_fee",
            resolved_filters,
            include_unpriced=include_unpriced,
        )
        if allowed_ad_types is not None and "ad_type" not in categorical:
            numeric_types = sorted(
                {int(value) for value in allowed_ad_types if str(value).isdigit()}
            )
            if numeric_types:
                placeholders = ", ".join("?" for _ in numeric_types)
                conditions.append(f"(ad_type IS NULL OR ad_type IN ({placeholders}))")
                params.extend(numeric_types)

        excluded = sorted(exclude_doc_ids or set())
        if excluded:
            placeholders = ", ".join("?" for _ in excluded)
            conditions.append(f"doc_id NOT IN ({placeholders})")
            params.extend(excluded)

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        order_clause = {
            "price_asc": (
                "CASE WHEN rental_fee IS NULL OR rental_fee <= ? "
                "THEN 1 ELSE 0 END, rental_fee IS NULL, "
                "rental_fee ASC, rowid DESC"
            ),
            "price_desc": (
                "CASE WHEN rental_fee IS NULL OR rental_fee <= ? "
                "THEN 1 ELSE 0 END, rental_fee IS NULL, "
                "rental_fee DESC, rowid DESC"
            ),
        }.get(sort_order, "(user_is_aadhaar_gst_verified IS 1) DESC, rowid DESC")
        if sort_order in {"price_asc", "price_desc"}:
            params.append(UNPRICED_RENTAL_FEE_CEILING)
        params.extend((top_k, offset))
        with self._lock:
            rows = self.connection.execute(
                f"""
                SELECT doc_id, product_id
                FROM products
                {where_clause}
                ORDER BY {order_clause}
                LIMIT ? OFFSET ?
                """,
                params,
            ).fetchall()
        return [
            {
                "doc_id": row["doc_id"],
                "product_id": row["product_id"],
                "score": 0.0,
            }
            for row in rows
        ]
