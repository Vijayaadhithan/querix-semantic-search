#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
BACKUP_ROOT="${BACKUP_ROOT:-/root/backups/semantic-search}"
LOCK_FILE="${LOCK_FILE:-/tmp/semantic-search-production-backup.lock}"
BACKUP_KEEP_PREVIOUS="${BACKUP_KEEP_PREVIOUS:-1}"

cd "$PROJECT_DIR"
python3 scripts/render_service_env.py --production --check

for command_name in cp docker flock python3 sha256sum tar; do
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "Required backup command is missing: ${command_name}" >&2
    exit 1
  fi
done

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "Another production backup is already running."
  exit 0
fi
if [[ -n "${COMPANY_ID:-}" ]]; then
  exec 8>"/tmp/semantic-search-batch-${COMPANY_ID}.lock"
  if ! flock -w 600 8; then
    echo "Timed out waiting for scheduled batch jobs before backup." >&2
    exit 1
  fi
fi

mkdir -p "$BACKUP_ROOT"
chmod 700 "$BACKUP_ROOT"

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
final_dir="$BACKUP_ROOT/current"
previous_dir="$BACKUP_ROOT/.previous-${timestamp}"
work_dir="$(mktemp -d "$BACKUP_ROOT/.incomplete-${timestamp}-XXXXXX")"

cleanup() {
  if [[ -n "${work_dir:-}" && -d "$work_dir" ]]; then
    rm -rf -- "$work_dir"
  fi
  if [[ -d "$previous_dir" && ! -e "$final_dir" ]]; then
    mv "$previous_dir" "$final_dir"
  fi
}
trap cleanup EXIT

git rev-parse HEAD > "$work_dir/git-commit.txt"
docker compose config --quiet

docker compose exec -T pgvector sh -c \
  'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc' \
  > "$work_dir/pgvector.dump"
docker compose exec -T pgvector pg_restore --list \
  < "$work_dir/pgvector.dump" >/dev/null

sqlite_root="$work_dir/sqlite"
mkdir -p "$sqlite_root"
while IFS= read -r -d '' source_path; do
  relative_path="${source_path#./}"
  target_path="$sqlite_root/$relative_path"
  mkdir -p "$(dirname "$target_path")"
  python3 - "$source_path" "$target_path" <<'PY'
from contextlib import closing
import sqlite3
import sys

source_path, target_path = sys.argv[1:]
with closing(sqlite3.connect(source_path, timeout=30)) as source:
    source.execute("PRAGMA query_only=ON")
    with closing(sqlite3.connect(target_path, timeout=30)) as target:
        source.backup(target, pages=100, sleep=0.05)
        result = target.execute("PRAGMA quick_check").fetchone()
        if not result or result[0] != "ok":
            raise SystemExit(f"SQLite quick_check failed for {source_path}")
PY
done < <(find ./storage -type f \( -name '*.sqlite' -o -name '*.sqlite3' \) -print0)

# Generation selection is a tiny JSON control-plane artifact. Without it a
# restore could open the older slot even though both physical indexes were
# recovered successfully.
while IFS= read -r -d '' source_path; do
  relative_path="${source_path#./}"
  target_path="$sqlite_root/$relative_path"
  mkdir -p "$(dirname "$target_path")"
  cp -- "$source_path" "$target_path"
done < <(
  find ./storage -type f \
    \( -name 'index-generations.json' -o -name 'ingestion-manifest.json' \) \
    -print0
)

tar -C "$sqlite_root" -czf "$work_dir/storage-sqlite.tar.gz" storage
# Compare the archive with the staged snapshots before publishing it as
# the only SQLite copy. Any mismatch leaves the previous backup in place.
tar --compare --gzip --file="$work_dir/storage-sqlite.tar.gz" --directory="$sqlite_root"
rm -rf -- "$sqlite_root"
(
  cd "$work_dir"
  sha256sum pgvector.dump storage-sqlite.tar.gz > SHA256SUMS
)

chmod -R go-rwx "$work_dir"
if [[ -e "$final_dir" ]]; then
  if [[ ! -d "$final_dir" ]]; then
    echo "Backup target exists but is not a directory: ${final_dir}" >&2
    exit 1
  fi
  mv "$final_dir" "$previous_dir"
fi
if ! mv "$work_dir" "$final_dir"; then
  if [[ -d "$previous_dir" && ! -e "$final_dir" ]]; then
    mv "$previous_dir" "$final_dir"
  fi
  exit 1
fi
work_dir=""
retained_previous="$BACKUP_ROOT/previous"
if [[ "$BACKUP_KEEP_PREVIOUS" == "1" && -d "$previous_dir" ]]; then
  rm -rf -- "$retained_previous"
  mv "$previous_dir" "$retained_previous"
else
  rm -rf -- "$previous_dir"
fi
trap - EXIT

echo "Production backup complete: ${final_dir}"
