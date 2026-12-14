#!/bin/bash
# usage: runenv.sh RUNDIR -- script.py args...
# Runs a script in a clean environment: Mnemosyne's state confined to RUNDIR, local embeddings, offline.
# Needs: MN_HOME (work directory holding fastembed/), MN_PY (the Mnemosyne venv's python).
# Optional: MN_THREADS (default 6), MN_SOURCE (conversation | document), MN_EXTRA_ENV ("VAR=value ...").
set -e
R="$1"; shift; [ "$1" = "--" ] && shift
: "${MN_HOME:?set MN_HOME to the Mnemosyne work directory}" "${MN_PY:?set MN_PY to the Mnemosyne venv python}"
mkdir -p "$R/data" "$R/hermes"
# MN_EXTRA_ENV is split on spaces on purpose: it holds VAR=value words for env.
# shellcheck disable=SC2086
exec env -i PATH=/usr/bin:/bin HOME="$HOME" TMPDIR="${TMPDIR:-/tmp}" LANG=en_US.UTF-8 \
  MNEMOSYNE_DATA_DIR="$R/data" HERMES_HOME="$R/hermes" \
  MNEMOSYNE_FASTEMBED_CACHE_DIR="$MN_HOME/fastembed" HF_HUB_OFFLINE=1 \
  MNEMOSYNE_EMBEDDING_THREADS="${MN_THREADS:-6}" OMP_NUM_THREADS="${MN_THREADS:-6}" \
  MNEMOSYNE_CROSS_SESSION=1 MN_SOURCE="${MN_SOURCE:-conversation}" \
  $MN_EXTRA_ENV \
  "$MN_PY" -I "$@"
