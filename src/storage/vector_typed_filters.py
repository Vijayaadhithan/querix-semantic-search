"""Optional filter columns owned by a PostgreSQL vector generation."""

from storage.postgres import quote_postgres_identifier

RENTAL_FEE_PATTERN = r"^-?[0-9]+(\.[0-9]+)?$"
TYPED_FILTER_COLUMNS = {
    "city_id": "filter_city_id",
    "main_category_name": "filter_main_category",
    "subcategory_name": "filter_subcategory",
    "subcategory_id": "filter_subcategory_id",
    "rental_fee": "filter_rental_fee",
}


def has_typed_filter_columns(cursor, table_sql: str) -> bool:
    cursor.execute(
        """
        SELECT count(*) AS ready
        FROM pg_attribute
        WHERE attrelid = %s::regclass AND attgenerated = 's'
          AND NOT attisdropped AND attname = ANY(%s)
        """,
        (table_sql, list(TYPED_FILTER_COLUMNS.values())),
    )
    return cursor.fetchone()["ready"] == len(TYPED_FILTER_COLUMNS)


def prepare_typed_filter_columns(cursor, table_sql: str, index_name) -> None:
    """Prepare an inactive table inside the caller's transaction."""
    columns = []
    for key, column in TYPED_FILTER_COLUMNS.items():
        expression = f"(metadata ->> '{key}')"
        data_type = "text"
        if key == "rental_fee":
            expression = (
                f"CASE WHEN {expression} ~ '{RENTAL_FEE_PATTERN}' "
                f"THEN {expression}::double precision END"
            )
            data_type = "double precision"
        columns.append(
            f"ADD COLUMN IF NOT EXISTS {column} {data_type} "
            f"GENERATED ALWAYS AS ({expression}) STORED"
        )
    cursor.execute(f"ALTER TABLE {table_sql} " + ", ".join(columns))
    for key, fields in (
        ("price", "filter_rental_fee"),
        ("city_price", "filter_city_id, filter_rental_fee"),
        ("category_price", "filter_main_category, filter_rental_fee"),
    ):
        name = quote_postgres_identifier(index_name(f"typed_{key}"))
        cursor.execute(f"CREATE INDEX IF NOT EXISTS {name} ON {table_sql} ({fields})")


def analyze_typed_filter_columns(cursor, table_sql: str) -> None:
    columns = ", ".join(TYPED_FILTER_COLUMNS.values())
    cursor.execute(f"ANALYZE {table_sql} ({columns})")
