#!/usr/bin/env bash
# Project-local Postgres 18 + pgvector (no Docker, no global service). Data lives in .localdb/.
set -euo pipefail
export LC_ALL="${LC_ALL:-en_US.UTF-8}" LANG="${LANG:-en_US.UTF-8}"
cd "$(dirname "$0")/.."
PGBIN="${PGBIN:-/opt/homebrew/opt/postgresql@18/bin}"
DATA=.localdb/data18
PORT="${PGPORT:-5433}"
case "${1:-start}" in
  start)
    if [ ! -d "$DATA" ]; then
      mkdir -p .localdb
      "$PGBIN/initdb" -D "$DATA" -U tomato --auth=trust >/dev/null
    fi
    "$PGBIN/pg_ctl" -D "$DATA" -l .localdb/postgres.log -o "-p $PORT -k /tmp" status >/dev/null 2>&1 \
      || "$PGBIN/pg_ctl" -D "$DATA" -l .localdb/postgres.log -o "-p $PORT -k /tmp" -w start >/dev/null
    for db in tomato tomato_test; do
      "$PGBIN/psql" -h localhost -p "$PORT" -U tomato -d postgres -tAc \
        "select 1 from pg_database where datname='$db'" | grep -q 1 \
        || "$PGBIN/createdb" -h localhost -p "$PORT" -U tomato "$db"
    done
    echo "postgres up on localhost:$PORT (dbs: tomato, tomato_test)"
    ;;
  stop) "$PGBIN/pg_ctl" -D "$DATA" -w stop ;;
  *) echo "usage: $0 [start|stop]"; exit 1 ;;
esac
