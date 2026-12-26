"""Compact metadata for filtering the existing generation-local inline vectors."""

from storage.index_layout import compound_filters_table_name
from storage.postgres import postgres_connection, qualified_table, require_psycopg
from storage.vector_filters import FILTER_INDEX_KEYS
from storage.vector_typed_filters import RENTAL_FEE_PATTERN

_TRIGGER = "sync_compound_filters"


def compound_filters_table(config, table: str) -> str:
    return qualified_table(config, compound_filters_table_name(table))


def has_compound_filters(cursor, source: str, projection: str) -> bool:
    cursor.execute(
        """
        SELECT COALESCE(has_table_privilege(to_regclass(%s), 'SELECT'), false)
          AND count(*) = 2 AS available
        FROM pg_trigger
        WHERE tgrelid = to_regclass(%s)
          AND tgfoid = to_regprocedure(%s)
          AND tgname IN (%s, %s) AND tgenabled IN ('O', 'A')
        """,
        (projection, source, projection + "()", _TRIGGER, _TRIGGER + "_truncate"),
    )
    return bool(cursor.fetchone()["available"])


def _values(prefix: str) -> str:
    fields = [f"{prefix}metadata ->> '{key}'" for key in FILTER_INDEX_KEYS]
    fee = f"({prefix}metadata ->> 'rental_fee')"
    fields.append(
        f"CASE WHEN {fee} ~ '{RENTAL_FEE_PATTERN}' THEN {fee}::double precision END"
    )
    return ", ".join(fields)


def ensure_compound_filters(config, table: str) -> None:
    """Backfill atomically. Cityless rows are retained to detect unsafe joins."""
    source = qualified_table(config, table)
    projection = compound_filters_table(config, table)
    psycopg, _ = require_psycopg()
    with (
        postgres_connection(config, dict_rows=True) as connection,
        connection.transaction(),
        connection.cursor() as cursor,
    ):
        if has_compound_filters(cursor, source, projection):
            return
        cursor.execute("SET LOCAL lock_timeout = '5s'")
        cursor.execute(f"LOCK TABLE {source} IN SHARE ROW EXCLUSIVE MODE")
        if has_compound_filters(cursor, source, projection):
            return
        columns = ", ".join(f"{key} text" for key in FILTER_INDEX_KEYS)
        fields = ", ".join(("id", *FILTER_INDEX_KEYS, "rental_fee"))
        cursor.execute(
            f"CREATE TABLE {projection} (id text PRIMARY KEY, {columns}, "
            "rental_fee double precision)"
        )
        cursor.execute(
            f"INSERT INTO {projection} ({fields}) SELECT id, {_values('')} "
            f"FROM {source} ORDER BY metadata ->> 'city_id', id"
        )
        for keys in (
            "city_id, rental_fee",
            "subcategory_name, main_category_name, rental_duration",
            "main_category_name, rental_duration",
            "subcategory_id",
            "rental_duration",
        ):
            cursor.execute(f"CREATE INDEX ON {projection} ({keys})")
        body = f"""
            BEGIN
                IF TG_OP = 'TRUNCATE' THEN
                    TRUNCATE TABLE {projection};
                    RETURN NULL;
                END IF;
                IF TG_OP <> 'INSERT' THEN
                    DELETE FROM {projection} WHERE id = OLD.id;
                END IF;
                IF TG_OP <> 'DELETE' THEN
                    INSERT INTO {projection} ({fields})
                    VALUES (NEW.id, {_values("NEW.")});
                END IF;
                RETURN NULL;
            END;
        """
        cursor.execute(
            psycopg.sql.SQL(
                "CREATE FUNCTION {}() RETURNS trigger LANGUAGE plpgsql AS {}"
            ).format(psycopg.sql.SQL(projection), psycopg.sql.Literal(body))
        )
        cursor.execute(
            f"CREATE TRIGGER {_TRIGGER} AFTER INSERT OR UPDATE OF id, metadata "
            f"OR DELETE ON {source} FOR EACH ROW EXECUTE FUNCTION {projection}()"
        )
        cursor.execute(
            f"CREATE TRIGGER {_TRIGGER}_truncate AFTER TRUNCATE ON {source} "
            f"FOR EACH STATEMENT EXECUTE FUNCTION {projection}()"
        )
        cursor.execute(f"ANALYZE {projection}")
