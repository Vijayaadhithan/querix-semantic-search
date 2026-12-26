#!/usr/bin/env bash
# Run under the existing warm-up/ingestion lock, outside the API container.
set -Eeuo pipefail

company="${1:?company ID required}"
if [[ "$company" != gainr || "${WARM_CITY_PAYLOADS:-1}" == 0 ]]; then
  exit 0
fi

# Resolve the serving generation using the same manifest and config as search.
relation=$(docker compose exec -T api python - "$company" <<'PY'
import sys
from core.tenant_config import load_tenant_registry
from storage.index_generations import resolve_generation

tenant = load_tenant_registry(require_api_keys=False).get(sys.argv[1])
storage = resolve_generation(tenant).profile.storage
if (storage.pgvector_prewarm_on_startup and storage.pgvector_city_membership
        and storage.pgvector_city_inline_max_rows > 0):
    print(f"{storage.pgvector_database.schema}.{storage.pgvector_table}")
PY
)
[[ -n "$relation" ]] || exit 0
case "$relation" in
  public.gainr_search_vectors|public.gainr_search_vectors__b) ;;
  *) echo "Unexpected Gainr vector relation; skipping payload warm-up." >&2; exit 1 ;;
esac

# The search role has no access to pg_toast. Keep database owner privileges
# inside pgvector, bound the work, and never put TOAST into shared_buffers.
echo "Warming city result payloads for $relation"
docker compose exec -T pgvector sh -c '
  exec psql -X -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v source="$1"
' sh "$relation" <<'SQL'
\timing on
BEGIN READ ONLY;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '500ms';
SET LOCAL statement_timeout = '60s';
WITH payload AS (
    SELECT reltoastrelid AS oid FROM pg_class
    WHERE oid = :'source'::regclass AND reltoastrelid <> 0
), parts AS MATERIALIZED (
    SELECT oid FROM payload
    UNION ALL
    SELECT indexrelid FROM pg_index JOIN payload ON indrelid = payload.oid
    WHERE indisvalid
), sizes AS (
    SELECT sum(pg_relation_size(oid)) AS bytes FROM parts
)
SELECT pg_size_pretty(bytes) AS payload_size,
       CASE WHEN bytes <= 1536 * 1024 * 1024 THEN
           (SELECT sum(public.pg_prewarm(oid, 'read')) FROM parts)
       ELSE 0 END AS payload_blocks
FROM sizes;
COMMIT;
SQL
