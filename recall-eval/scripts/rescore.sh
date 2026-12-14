#!/bin/bash
# usage: rescore.sh DATA
# Re-scores every published hits file with the dataset's official score.py and compares the output with the
# published score.txt beside it. Prints one line per arm; exits non-zero if any differs.
set -e
DATA="$1"; : "${DATA:?usage: rescore.sh DATA}"
RES="$(cd "$(dirname "$0")/../results" && pwd)"
bad=0
for h in "$RES"/*/*/hits.jsonl; do
  arm="$(dirname "$h")"; set_name="$(basename "$(dirname "$arm")")"
  case "$set_name" in
    funes-memory) q=funes-memory/questions.jsonl ;;
    sharegpt-en) q=sharegpt/questions-en.jsonl ;;
  esac
  got="$(cd "$DATA" && "${PY:-python3}" -I score.py "$q" "$h")"
  if [ "$got" = "$(cat "$arm/score.txt")" ]; then s=same; else s=DIFFERS; bad=1; fi
  printf '%-8s %-14s %-40s %s\n' "$s" "$set_name" "$(basename "$arm")" "$(printf '%s\n' "$got" | grep '^all')"
done
exit $bad
