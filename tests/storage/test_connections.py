import pytest

from storage import database as database_store
from storage import mysql as mysql_store
from storage import postgres as postgres_store


def mysql_config(**overrides):
    values = {
        "host": "mysql.example",
        "port": 3306,
        "database": "catalog",
        "user": "search",
        "password": "secret",
        "search_table": "search_ready",
        "content_column": "embedding_content",
        "bm25_column": "bm25_content",
        "search_id_column": "id",
        "result_table": "products",
        "result_id_column": "id",
    }
    values.update(overrides)
    return mysql_store.MySQLRuntimeConfig(**values)


def test_mysql_index_namespace_is_stable_across_physical_databases():
    local = mysql_config(
        database="rag_ht_test",
        index_namespace="gainr_index_v1",
    )
    production = mysql_config(
        database="production_database",
        index_namespace="gainr_index_v1",
    )

    assert mysql_store.mysql_source_name(local) == ("mysql:gainr_index_v1.search_ready")
    assert mysql_store.mysql_source_name(production) == (
        "mysql:gainr_index_v1.search_ready"
    )


def test_mysql_connection_applies_timeouts_and_tls_disable(monkeypatch):
    captured = {}

    class FakePyMySQL:
        @staticmethod
        def connect(**options):
            captured.update(options)
            return object()

    monkeypatch.setattr(mysql_store, "require_pymysql", lambda: FakePyMySQL)

    mysql_store.mysql_connection(
        config=mysql_config(
            connect_timeout_seconds=7,
            read_timeout_seconds=11,
            write_timeout_seconds=13,
            statement_timeout_ms=9000,
        )
    )

    assert captured["connect_timeout"] == 7
    assert captured["read_timeout"] == 11
    assert captured["write_timeout"] == 13
    assert captured["ssl_disabled"] is True
    assert captured["init_command"] == "SET SESSION MAX_EXECUTION_TIME=9000"


def test_postgres_connection_applies_tls_and_statement_timeout(monkeypatch):
    captured = {}

    class FakePsycopg:
        @staticmethod
        def connect(**options):
            captured.update(options)
            return object()

    monkeypatch.setattr(
        postgres_store,
        "require_psycopg",
        lambda: (FakePsycopg, object()),
    )
    config = postgres_store.PostgresRuntimeConfig(
        host="postgres.example",
        port=5432,
        database="catalog",
        user="search",
        password="secret",
        connect_timeout_seconds=8,
        statement_timeout_ms=12000,
        tls_mode="verify-full",
        tls_ca_file="/run/secrets/postgres-ca.pem",
    )

    postgres_store.postgres_connection(config, dict_rows=True)

    assert captured["connect_timeout"] == 8
    assert captured["sslmode"] == "verify-full"
    assert captured["sslrootcert"] == "/run/secrets/postgres-ca.pem"
    assert captured["options"] == "-c statement_timeout=12000"
    assert "password" in captured


def test_database_pool_reuses_connections_and_enforces_bound(monkeypatch):
    created = []

    class FakeConnection:
        open = True

        def ping(self, reconnect=False):
            assert reconnect is False

        def close(self):
            self.open = False

    config = mysql_config(pool_max_size=1, pool_timeout_seconds=0.01)
    pool = database_store.DatabaseConnectionPool(config)

    def new_connection():
        connection = FakeConnection()
        created.append(connection)
        return connection

    monkeypatch.setattr(pool, "_new_connection", new_connection)

    with pool.connection() as first, pytest.raises(TimeoutError), pool.connection():
        pass
    with pool.connection() as second:
        assert second is first

    assert len(created) == 1
    pool.close()
    assert first.open is False


def test_mysql_pool_validates_only_after_an_idle_interval(monkeypatch):
    now = [100.0]
    ping_calls = []

    class FakeConnection:
        open = True

        def ping(self, reconnect=False):
            ping_calls.append(reconnect)

        def close(self):
            self.open = False

    config = mysql_config(pool_max_size=1)
    pool = database_store.DatabaseConnectionPool(config)
    connection = FakeConnection()
    monkeypatch.setattr(pool, "_new_connection", lambda: connection)
    monkeypatch.setattr(
        database_store.time,
        "monotonic",
        lambda: now[0],
    )

    with pool.connection():
        pass
    with pool.connection():
        pass
    assert ping_calls == []

    now[0] += pool.validation_interval_seconds + 1
    with pool.connection():
        pass
    assert ping_calls == [False]
    pool.close()


def test_pool_maintenance_validates_every_idle_connection(monkeypatch):
    now = [100.0]
    pinged = []

    class FakeConnection:
        open = True

        def __init__(self, name):
            self.name = name

        def ping(self, reconnect=False):
            assert reconnect is False
            pinged.append(self.name)

        def close(self):
            self.open = False

    connections = [FakeConnection("one"), FakeConnection("two")]
    monkeypatch.setattr(
        database_store.DatabaseConnectionPool,
        "_new_connection",
        lambda self: connections.pop(0),
    )
    monkeypatch.setattr(database_store.time, "monotonic", lambda: now[0])
    pool = database_store.DatabaseConnectionPool(
        mysql_config(
            pool_min_size=2,
            pool_max_size=2,
            pool_validation_interval_seconds=30,
        )
    )

    now[0] += 31
    status = pool.validate_idle_connections()

    assert sorted(pinged) == ["one", "two"]
    assert status == {
        "checked": 2,
        "healthy": 2,
        "discarded": 0,
        "created": 0,
    }
    pool.close()


def test_mysql_paged_iterator_closes_connection_before_yield(monkeypatch):
    pages = [
        [{"id": 1, "embedding_content": "one"}, {"id": 2, "embedding_content": "two"}],
        [{"id": 3, "embedding_content": "three"}],
    ]
    connections = []
    executions = []

    class FakeCursor:
        def __init__(self, rows):
            self.rows = rows

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, query, params):
            executions.append((query, list(params)))

        def fetchall(self):
            return self.rows

    class FakeConnection:
        def __init__(self, rows):
            self.rows = rows
            self.closed = False

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.closed = True

        def cursor(self):
            return FakeCursor(self.rows)

    class FakePyMySQL:
        class cursors:
            DictCursor = object()

    def fake_connection(**_kwargs):
        rows = pages.pop(0) if pages else []
        connection = FakeConnection(rows)
        connections.append(connection)
        return connection

    monkeypatch.setattr(mysql_store, "require_pymysql", lambda: FakePyMySQL)
    monkeypatch.setattr(mysql_store, "mysql_connection", fake_connection)

    iterator = mysql_store.iter_mysql_rows(
        "embedding_content",
        "id",
        config=mysql_config(active_column="is_search_active"),
        fetch_batch_size=2,
    )

    assert next(iterator)["id"] == 1
    assert connections[0].closed is True
    assert next(iterator)["id"] == 2
    assert len(connections) == 1
    assert next(iterator)["id"] == 3
    assert connections[1].closed is True
    with pytest.raises(StopIteration):
        next(iterator)

    assert "LIMIT %s" in executions[0][0]
    assert "`is_search_active` = 1" in executions[0][0]
    assert executions[0][1] == [2]
    assert "`id` > %s" in executions[1][0]
    assert executions[1][1] == [2, 2]


def test_mysql_paged_iterator_honors_limit_across_pages(monkeypatch):
    pages = [
        [{"id": 1}, {"id": 2}],
        [{"id": 3}],
    ]
    requested_page_sizes = []

    class FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, _query, params):
            requested_page_sizes.append(params[-1])

        def fetchall(self):
            return pages.pop(0)

    class FakeConnection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def cursor(self):
            return FakeCursor()

    class FakePyMySQL:
        class cursors:
            DictCursor = object()

    monkeypatch.setattr(mysql_store, "require_pymysql", lambda: FakePyMySQL)
    monkeypatch.setattr(
        mysql_store,
        "mysql_connection",
        lambda **_kwargs: FakeConnection(),
    )

    rows = list(
        mysql_store.iter_mysql_rows(
            "embedding_content",
            "id",
            limit=3,
            config=mysql_config(),
            fetch_batch_size=2,
        )
    )

    assert [row["id"] for row in rows] == [1, 2, 3]
    assert requested_page_sizes == [2, 1]


def test_closed_pool_fails_fast_and_validation_keeps_other_sockets_available(
    monkeypatch,
):
    now = [100.0]
    checked_out_during_ping = []

    class FakeConnection:
        open = True

        def __init__(self, name, pool_ref):
            self.name = name
            self.pool_ref = pool_ref

        def ping(self, reconnect=False):
            if self.name == "one":
                with self.pool_ref.connection() as live:
                    checked_out_during_ping.append(live.name)

        def close(self):
            self.open = False

    pool = database_store.DatabaseConnectionPool(
        mysql_config(
            pool_min_size=0,
            pool_max_size=2,
            pool_timeout_seconds=1.0,
            pool_validation_interval_seconds=30,
        )
    )
    names = ["one", "two"]
    monkeypatch.setattr(
        pool,
        "_new_connection",
        lambda: FakeConnection(names.pop(0), pool),
    )
    monkeypatch.setattr(database_store.time, "monotonic", lambda: now[0])

    with pool.connection() as first, pool.connection() as second:
        assert (first.name, second.name) == ("one", "two")

    now[0] += 31
    status = pool.validate_idle_connections()
    assert status["checked"] == 2
    assert checked_out_during_ping == ["two"]

    pool.close()
    with pytest.raises(RuntimeError, match="closed"), pool.connection():
        pass
