#!/usr/bin/env bash
# Live chaos replay against the mock: restart, API outage, corrupted model pointer, hard kill.
set -u
cd /c/Users/DELL/Desktop/Mlops_Project
export MSYS_NO_PATHCONV=1
export DATA_MODE=replay MARKET_API_URL=http://mock-market:9000 MARKET_API_TOKEN=dev-token SESSION_ID=mock-01
export MOCK_EVENTS=24 MOCK_WINDOW=20 MOCK_GAP=3
P="docker compose -p chaos --profile dev"
log(){ echo "$(date +%H:%M:%S) $*"; }
ev(){ curl -s localhost:9000/mock/state | python -c "import sys,json;d=json.load(sys.stdin);print(d['event'],d['phase'],d['n_predictions'])" 2>/dev/null || echo "? ? ?"; }
wait_event(){ while :; do read e ph n < <(ev); [ "$e" != "?" ] && [ "$e" -ge "$1" ] 2>/dev/null && break; [ "$ph" = FINISHED ] && break; sleep 2; done; log "reached event=$e phase=$ph preds=$n"; }

log "build + up"; $P up --build -d 2>&1 | tail -2
wait_event 4
log "CHAOS 1: graceful restart of app mid-session"; $P restart app >/dev/null 2>&1
wait_event 8
log "CHAOS 2: market API outage 30s (mock paused)"; docker pause chaos-mock-market-1 >/dev/null; sleep 30; docker unpause chaos-mock-market-1 >/dev/null
wait_event 12
log "CHAOS 3: corrupt current.json + restart app"
docker run --rm -u root -v chaos_models:/m --entrypoint sh nvda-app:local -c 'cat /m/current.json; echo; echo garbage > /m/current.json'
$P restart app >/dev/null 2>&1
wait_event 16
log "CHAOS 4: hard kill app (SIGKILL) then start"; docker kill chaos-app-1 >/dev/null; sleep 5; $P up -d app >/dev/null 2>&1
wait_event 99
sleep 15
log "RESULT mock state:"; curl -s localhost:9000/mock/state | python -c "
import sys,json; d=json.load(sys.stdin); p=d['predictions']
print('events',d['event'],'predictions',d['n_predictions'],'evidence',d['n_evidence'])
from collections import Counter
print(Counter((v['status'],v.get('reason_code')) for v in p.values()))
print('missing', sorted(set(f'evt-{i:04d}' for i in range(1,d['event']+1))-set(p)))
print({k:v for k,v in d.items() if k not in ('predictions',)})"
log "agent status:"; curl -s localhost:8000/agent/status; echo
log "agent events of interest:"; docker exec chaos-app-1 sh -c "grep -hoE '\"action\": ?\"[A-Z_]+\", ?\"status\": ?\"[A-Z_0-9]+\"' /evidence/agent_events.jsonl | sort | uniq -c"
log "models:"; docker exec chaos-app-1 sh -c 'ls /models; cat /models/current.json'
log "receipts:"; docker exec chaos-app-1 wc -l /evidence/predictions.jsonl /evidence/agent_receipts.jsonl
log done
