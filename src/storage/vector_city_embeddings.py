"""Generation-local exact cosine ranking for bounded, single-city searches."""

from storage.index_layout import city_embeddings_table_name
from storage.postgres import postgres_connection, qualified_table, require_psycopg

_TRIGGER = "sync_city_embeddings"


def city_embeddings_table(config, table: str) -> str:
    return qualified_table(config, city_embeddings_table_name(table))


def has_city_embeddings(cursor, source: str, projection: str) -> bool:
    # Both triggers must belong to this source and invoke this generation's
    # function. An incomplete migration must leave the old search path intact.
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


def ensure_city_embeddings(config, table: str, dimensions: int) -> None:
    """Backfill and install synchronization atomically without blocking reads."""
    source = qualified_table(config, table)
    projection = city_embeddings_table(config, table)
    psycopg, _ = require_psycopg()
    with (
        postgres_connection(config, dict_rows=True) as connection,
        connection.transaction(),
        connection.cursor() as cursor,
    ):
        if has_city_embeddings(cursor, source, projection):
            return
        cursor.execute("SET LOCAL lock_timeout = '5s'")
        cursor.execute(f"LOCK TABLE {source} IN SHARE ROW EXCLUSIVE MODE")
        if has_city_embeddings(cursor, source, projection):
            return
        # Inline storage avoids fetching a separate TOAST value per candidate.
        # Store each city contiguously for the initial load.
        cursor.execute(
            f"""
            CREATE TABLE {projection} (
                city_id text NOT NULL, id text NOT NULL,
                embedding vector({int(dimensions)}) STORAGE PLAIN NOT NULL
            )
            """
        )
        cursor.execute(
            f"""
            INSERT INTO {projection} (city_id, id, embedding)
            SELECT metadata ->> 'city_id', id, embedding FROM {source}
            WHERE metadata ->> 'city_id' IS NOT NULL
            ORDER BY 1, 2
            """
        )
        cursor.execute(f"ALTER TABLE {projection} ADD PRIMARY KEY (city_id, id)")
        body = f"""
            BEGIN
                IF TG_OP = 'TRUNCATE' THEN
                    TRUNCATE TABLE {projection};
                    RETURN NULL;
                END IF;
                IF TG_OP = 'UPDATE' THEN
                    IF OLD.id = NEW.id
                        AND (OLD.metadata ->> 'city_id') IS NOT DISTINCT FROM
                            (NEW.metadata ->> 'city_id')
                        AND OLD.embedding = NEW.embedding THEN
                        RETURN NULL;
                    END IF;
                END IF;
                IF TG_OP <> 'INSERT' THEN
                    DELETE FROM {projection}
                    WHERE city_id = OLD.metadata ->> 'city_id' AND id = OLD.id;
                END IF;
                IF TG_OP <> 'DELETE' AND NEW.metadata ->> 'city_id' IS NOT NULL THEN
                    INSERT INTO {projection} (city_id, id, embedding)
                    VALUES (NEW.metadata ->> 'city_id', NEW.id, NEW.embedding);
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
            f"CREATE TRIGGER {_TRIGGER} "
            f"AFTER INSERT OR UPDATE OF id, metadata, embedding OR DELETE ON {source} "
            f"FOR EACH ROW EXECUTE FUNCTION {projection}()"
        )
        cursor.execute(
            f"CREATE TRIGGER {_TRIGGER}_truncate AFTER TRUNCATE ON {source} "
            f"FOR EACH STATEMENT EXECUTE FUNCTION {projection}()"
        )
        cursor.execute(f"ANALYZE {projection} (city_id, id)")
