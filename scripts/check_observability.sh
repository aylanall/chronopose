#!/usr/bin/env bash
# Isolated synthetic acceptance: no physical cameras or production volumes.
set -euo pipefail
export GRAFANA_ADMIN_PASSWORD="$(openssl rand -hex 24)"
export CHRONOPOSE_TRACE_SAMPLE_RATIO=1
export BACKUP_DIRECTORY="$(mktemp -d)"
compose=(docker compose -p "chronopose-ops-test-${RANDOM}-$$" -f compose.observability.yml -f compose.backup.yml)
cleanup() {
  rc=$?
  if [ "$rc" -ne 0 ]; then
    "${compose[@]}" ps || true
    "${compose[@]}" logs --tail=80 || true
  fi
  "${compose[@]}" down -v --remove-orphans || true
  # This is the unique directory allocated by mktemp above, not a deployment backup path.
  rm -rf -- "$BACKUP_DIRECTORY" || echo "Test backup directory retained: $BACKUP_DIRECTORY" >&2
  exit "$rc"
}
trap cleanup EXIT
wait_for() {
  local limit="$1"; shift
  local start=$SECONDS
  until "$@"; do
    if (( SECONDS - start >= limit )); then echo "Timed out: $1" >&2; return 1; fi
    sleep 3
  done
}
query() {
  curl -fsS --max-time 5 --get --data-urlencode "query=$1" http://localhost:9090/api/v1/query |
    python -c 'import json,sys; d=json.load(sys.stdin); assert d["status"]=="success"; assert any(float(r["value"][1]) == 1 for r in d["data"]["result"])'
}
ready() {
  query 'up{job="chronopose"} == 1' && query 'chronopose_ready == 1'
}
grafana_ready() {
  curl -fsS --max-time 5 -u "admin:$GRAFANA_ADMIN_PASSWORD"     http://localhost:3000/api/dashboards/uid/chronopose-ops |
    python -c 'import json,sys; d=json.load(sys.stdin); assert len(d["dashboard"]["panels"]) >= 10'
}
trace_ready() {
  curl -fsS --max-time 5 "http://localhost:16686/api/v3/traces/$1" |
    python -c 'import json,sys; d=json.load(sys.stdin)["result"]; spans=[s for r in d["resourceSpans"] for sc in r["scopeSpans"] for s in sc["spans"]]; commits={s["spanId"] for s in spans if s["name"]=="journal.commit"}; assert any(s["name"]=="outbox.storage" and s.get("parentSpanId") in commits for s in spans)'
}
event_id() {
  "${compose[@]}" exec -T app python -c 'import json,urllib.request; rows=json.load(urllib.request.urlopen("http://127.0.0.1:8000/api/events",timeout=5)); print(rows[0]["id"])'
}
event_available() {
  "${compose[@]}" exec -T app python -c 'import sys,urllib.request; assert urllib.request.urlopen("http://127.0.0.1:8000/api/events/"+sys.argv[1],timeout=5).status==200' "$1"
}
"${compose[@]}" config --quiet
"${compose[@]}" run --rm --no-deps --entrypoint promtool prometheus check config /etc/prometheus/prometheus.yml
"${compose[@]}" run --rm --no-deps --entrypoint promtool -w /etc/prometheus prometheus test rules alerts-test.yml
"${compose[@]}" up -d --build
wait_for 120 ready
wait_for 120 grafana_ready
wait_for 90 event_id
id="$(event_id)"
trace_id="$("${compose[@]}" exec -T app python -c 'import os,sqlite3,sys; db=sqlite3.connect(os.environ["EVENT_JOURNAL"],timeout=2); print(db.execute("SELECT traceparent FROM journal_trace WHERE event_id=?", (sys.argv[1],)).fetchone()[0].split("-")[1])' "$id")"
[[ "$trace_id" =~ ^[0-9a-f]{32}$ ]]
wait_for 90 trace_ready "$trace_id"
echo "Monitoring, dashboard and linked outbox trace verified"
"${compose[@]}" run --rm --no-deps backup create --source /app/data/event-journal.db --directory /backups
"${compose[@]}" exec -T backup python -c 'from pathlib import Path; import sys,sqlite3; from src.backup import restore; candidates=list(Path("/backups").glob("journal-*/manifest.json")); bundle=max(candidates,key=lambda p:p.stat().st_mtime).parent; restore(bundle,"/tmp/recovery-test.db"); db=sqlite3.connect("/tmp/recovery-test.db"); assert db.execute("SELECT id FROM journal_events WHERE id=?",(sys.argv[1],)).fetchone(); assert db.execute("SELECT traceparent FROM journal_trace WHERE event_id=?",(sys.argv[1],)).fetchone(); assert db.execute("SELECT COUNT(*) FROM journal_delivery WHERE event_id=?",(sys.argv[1],)).fetchone()[0]==2' "$id"
echo "Online backup and independent restore verified"
# Exporter loss must not prevent new accepted events. Use a distinct event ID.
"${compose[@]}" stop jaeger
before_collector_outage="$(event_id)"
new_event() {
  local latest
  latest="$(event_id)" || return 1
  [[ -n "$latest" && "$latest" != "$before_collector_outage" ]] && event_available "$latest"
}
wait_for 90 new_event
"${compose[@]}" up -d jaeger
echo "Collector outage: event journal remained operational"
# Stop the app independently; Prometheus must detect outage in less than 5 min.
start=$SECONDS
"${compose[@]}" stop app
wait_for 180 query 'ALERTS{alertname="ChronoposeServiceDown",alertstate="firing"} == 1'
echo "ServiceDown firing after $((SECONDS-start)) seconds"
"${compose[@]}" up -d app
wait_for 120 ready
wait_for 60 event_available "$id"
wait_for 90 query 'absent(ALERTS{alertname="ChronoposeServiceDown",alertstate="firing"})'
echo "Recovery and event persistence verified"
