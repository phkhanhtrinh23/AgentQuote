#!/usr/bin/env bash
# End-to-end run on logged sessions: fit and calibrate every method, run all analyses, draw figures.
#
#   bash run_all.sh                 # full run (10 assignments, 1,000 rollouts)
#   QUICK=1 bash run_all.sh         # a few minutes: 2 assignments, 200 rollouts
#
# Sessions are read from $DATA/<platform>/{requests,sessions}.jsonl, where <platform> is earthengine or bigquery
# (collect them with scripts/collect_sessions.py; see data/README.md). Sessions are not generated here.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-python}
DATA=${DATA:-data}
OUT=${OUT:-results}
if [[ "${QUICK:-0}" == "1" ]]; then
  ASSIGN=${ASSIGN:-2}; NROLL=${NROLL:-200}
else
  ASSIGN=${ASSIGN:-10}; NROLL=${NROLL:-1000}
fi
ARGS="--data $DATA --out $OUT --assign $ASSIGN --n-roll $NROLL"

echo "== tests"
$PY -m pytest -q tests

echo "== logged sessions"
FOUND=0
for p in earthengine bigquery; do
  if [[ -s "$DATA/$p/sessions.jsonl" && -s "$DATA/$p/requests.jsonl" ]]; then
    echo "   $p: $(wc -l < "$DATA/$p/sessions.jsonl" | tr -d ' ') sessions"
    FOUND=1
  else
    echo "   $p: missing $DATA/$p/sessions.jsonl or $DATA/$p/requests.jsonl, skipped"
  fi
done
if [[ "$FOUND" != "1" ]]; then
  echo "error: no logged sessions found under $DATA/." >&2
  echo "       Place them in $DATA/<platform>/{requests,sessions}.jsonl (<platform> = earthengine or bigquery)," >&2
  echo "       e.g. with: python scripts/collect_sessions.py --platform bigquery --out $DATA/bigquery --max-usd 50" >&2
  echo "       See data/README.md for the format." >&2
  exit 1
fi

echo "== fit, estimate and cache every assignment"
$PY -m agentquote.experiments prepare $ARGS

for task in breakdown quotes choice ablation shift efficiency sensitivity case figures; do
  echo "== $task"
  $PY -m agentquote.experiments "$task" $ARGS
done

$PY scripts/summarize.py --out "$OUT"
echo "== done: results in $OUT/, figures in $OUT/figures/"
