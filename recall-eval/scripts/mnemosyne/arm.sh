#!/bin/bash
# usage: arm.sh SNAPSHOT_RUNDIR TAG K "EXTRA_ENV..." [reverse]
# One Mnemosyne arm: copy the post-ingest data dir to a fresh run dir (recall() writes recall_count and
# last_recalled back, and they feed scoring), ask every funes-memory question with top_k=K, score.
# Needs: MN_HOME, MN_PY (see runenv.sh), DATA (the downloaded dataset). Optional: SCORE_PY (default python3).
set -e
: "${MN_HOME:?}" "${MN_PY:?}" "${DATA:?set DATA to the downloaded dataset directory}"
HERE="$(cd "$(dirname "$0")" && pwd)"
SNAP="$1"; TAG="$2"; K="$3"; EXTRA="$4"; REV="$5"
D="$MN_HOME/run/arms/$TAG"; rm -rf "$D"; mkdir -p "$D"
cp -Rp "$SNAP/data" "$D/data"
Q="$DATA/funes-memory/questions.jsonl"
MN_EXTRA_ENV="$EXTRA" "$HERE/runenv.sh" "$D" -- "$HERE/mn_ask.py" "$Q" "$SNAP/idmap.jsonl" "$K" \
  "$D/hits.jsonl" "$D/raw.jsonl" $REV > "$D/ask.log" 2>&1
(cd "$DATA" && "${SCORE_PY:-python3}" -I score.py funes-memory/questions.jsonl "$D/hits.jsonl" > "$D/score.txt")
echo "== $TAG (K=$K, extra: $EXTRA $REV)"; grep -E "done|hits per|tiers|netguard" "$D/ask.log"; cat "$D/score.txt"
rm -rf "$D/data"
