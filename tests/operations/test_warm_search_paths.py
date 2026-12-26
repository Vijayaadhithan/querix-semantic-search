import sqlite3
import subprocess
from pathlib import Path

import pytest

from scripts.warm_search_paths import prewarm_file, warm_bm25


def _bm25_index(path: Path) -> None:
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE VIRTUAL TABLE products_fts USING fts5(content)")
        connection.executemany(
            "INSERT INTO products_fts(content) VALUES (?)",
            [
                ("comfortable vehicle for long distance travel",),
                ("camera and equipment for an event",),
            ],
        )


def test_warm_bm25_runs_read_only_representative_queries(tmp_path):
    path = tmp_path / "bm25.sqlite3"
    _bm25_index(path)

    result = warm_bm25(
        path,
        [
            "comfortable vehicle",
            "camera event",
        ],
        candidates=20,
    )

    assert result["result_counts"] == [1, 1]
    assert len(result["query_ms"]) == 2
    assert result["file_bytes"] == path.stat().st_size
    assert result["file_read_ms"] >= 0


def test_warm_bm25_rejects_empty_results(tmp_path):
    path = tmp_path / "bm25.sqlite3"
    _bm25_index(path)

    with pytest.raises(RuntimeError, match="returned no rows"):
        warm_bm25(path, ["unfindableterm"], candidates=20)


def test_warm_bm25_requires_existing_index(tmp_path):
    with pytest.raises(RuntimeError, match="does not exist"):
        warm_bm25(tmp_path / "missing.sqlite3", ["vehicle"], candidates=20)


def test_prewarm_file_rejects_invalid_chunk_size(tmp_path):
    path = tmp_path / "bm25.sqlite3"
    path.write_bytes(b"index")

    with pytest.raises(ValueError, match="chunk_size"):
        prewarm_file(path, chunk_size=0)


@pytest.mark.parametrize(
    "company,enabled,relation,expected_calls,ok",
    [
        ("other", "1", "", 0, True),
        ("gainr", "0", "", 0, True),
        ("gainr", "1", "", 1, True),
        ("gainr", "1", "public.gainr_search_vectors", 2, True),
        ("gainr", "1", "public.gainr_search_vectors__b", 2, True),
        ("gainr", "1", "public.unrelated", 1, False),
    ],
)
def test_city_payload_warmup_is_scoped_and_read_only(
    tmp_path, company, enabled, relation, expected_calls, ok
):
    docker = tmp_path / "docker"
    docker.write_text(
        """#!/usr/bin/env bash
echo "$4 ${!#}" >> "$TEST_DIR/calls"
if [[ "$4" == api ]]; then
    cat > "$TEST_DIR/resolver"
    echo "$RELATION"
elif [[ "$4" == pgvector ]]; then
    cat > "$TEST_DIR/sql"
else
    exit 1
fi
"""
    )
    docker.chmod(0o700)
    result = subprocess.run(
        ["bash", "scripts/warm_city_payloads.sh", company],
        env={
            "PATH": f"{tmp_path}:/usr/bin:/bin",
            "RELATION": relation,
            "WARM_CITY_PAYLOADS": enabled,
            "TEST_DIR": str(tmp_path),
        },
        capture_output=True,
        text=True,
    )
    assert (result.returncode == 0) == ok
    calls = tmp_path / "calls"
    lines = calls.read_text().splitlines() if calls.exists() else []
    assert len(lines) == expected_calls
    if expected_calls == 2:
        assert lines[-1].endswith(f"pgvector {relation}")
        sql = (tmp_path / "sql").read_text()
        assert "BEGIN READ ONLY" in sql
        assert "statement_timeout" in sql
        assert "bytes <= 1536 * 1024 * 1024" in sql
        assert "public.pg_prewarm(oid, 'read')" in sql
        assert sql.count("BEGIN READ ONLY") == 2
        assert r"\set vectors :source '_city_embeddings'" in sql
        assert r"\set cities :source '_city_membership'" in sql
        assert "HAVING count(*) BETWEEN 500 AND 30000" in sql
        assert "LIMIT 64" in sql
        assert "WHERE city_id = c.city_id" in sql
        assert "ORDER BY embedding OPERATOR(public.<=>)" in sql
        assert "LIMIT 100" in sql
        assert "statement_timeout = '30s'" in sql
