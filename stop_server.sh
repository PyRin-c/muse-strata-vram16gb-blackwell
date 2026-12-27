#!/usr/bin/env bash
# Gracefully stop ONLY this repository's Muse-Glimmer servers (Strata and llama-server).
# Strictly scopes process matching to this repository's root path so unrelated
# strata-glimmer / llama-server processes in other workspaces are never touched.
#
# Usage:
#   ./stop_server.sh
#   ./stop_server.sh --timeout 30

set -euo pipefail

TIMEOUT_SEC=20
while [[ $# -gt 0 ]]; do
  case "$1" in
    --timeout|-t) TIMEOUT_SEC="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: ./stop_server.sh [--timeout SEC]"
      exit 0
      ;;
    *) echo "[error] Unknown argument: $1" >&2; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STOPPED_ANY=0

stop_pid_gracefully() {
  local pid="$1"
  local label="$2"
  local wait_sec="$3"

  if ! kill -0 "${pid}" 2>/dev/null; then
    return
  fi

  echo "[stop] Stopping ${label} (PID=${pid}) gracefully..."
  kill -TERM "${pid}" 2>/dev/null || true

  local waited=0
  while kill -0 "${pid}" 2>/dev/null && [[ "${waited}" -lt "${wait_sec}" ]]; do
    sleep 1
    waited=$((waited + 1))
  done

  if kill -0 "${pid}" 2>/dev/null; then
    echo "[stop] ${label} (PID=${pid}) did not exit within ${wait_sec}s; forcing stop."
    kill -KILL "${pid}" 2>/dev/null || true
  else
    echo "[stop] ${label} (PID=${pid}) exited gracefully."
  fi
}

try_unload_strata() {
  local host="$1"
  local port="$2"
  [[ -z "${port}" ]] && return
  if [[ -z "${host}" || "${host}" == "0.0.0.0" || "${host}" == "::" ]]; then
    host="127.0.0.1"
  fi
  if command -v curl >/dev/null 2>&1; then
    curl -fsS -m 5 -X POST "http://${host}:${port}/unload?wait=1" >/dev/null 2>&1 || true
  elif command -v python3 >/dev/null 2>&1; then
    python3 -c "import urllib.request; urllib.request.urlopen(urllib.request.Request('http://${host}:${port}/unload?wait=1', method='POST'), timeout=5)" >/dev/null 2>&1 || true
  fi
}

# 1. Stop ONLY this repo's Strata HTTP server (try /unload?wait=1 first)
while IFS= read -r line; do
  [[ -z "${line}" ]] && continue
  pid="${line%% *}"
  cmd="${line#* }"
  [[ "${pid}" == "$$" ]] && continue
  if [[ "${cmd}" == *"${SCRIPT_DIR}"* && "${cmd}" == *"serve.server"* && "${cmd}" == *"--engine strata"* ]]; then
    port="$(printf '%s\n' "${cmd}" | sed -n 's/.*--port[[:space:]]\+\([0-9]\+\).*/\1/p')"
    host="$(printf '%s\n' "${cmd}" | sed -n 's/.*--host[[:space:]]\+\([^[:space:]]\+\).*/\1/p')"
    try_unload_strata "${host}" "${port}"
    stop_pid_gracefully "${pid}" "Strata HTTP server" "${TIMEOUT_SEC}"
    STOPPED_ANY=1
  fi
done < <(ps -eo pid=,args= | sed 's/^[[:space:]]*//')

# 2. Stop any residual strata-glimmer belonging ONLY to this repo
while IFS= read -r line; do
  [[ -z "${line}" ]] && continue
  pid="${line%% *}"
  cmd="${line#* }"
  [[ "${pid}" == "$$" ]] && continue
  if [[ "${cmd}" == *"${SCRIPT_DIR}"* && "${cmd}" == *"strata-glimmer"* && "${cmd}" != *"stop_server.sh"* ]]; then
    stop_pid_gracefully "${pid}" "strata-glimmer" 5
    STOPPED_ANY=1
  fi
done < <(ps -eo pid=,args= | sed 's/^[[:space:]]*//')

# 3. Stop ONLY this repo's llama-server gracefully (to flush SSD prompt cache)
while IFS= read -r line; do
  [[ -z "${line}" ]] && continue
  pid="${line%% *}"
  cmd="${line#* }"
  [[ "${pid}" == "$$" ]] && continue
  if [[ "${cmd}" == *"${SCRIPT_DIR}"* && "${cmd}" == *"llama-server"* && "${cmd}" != *"stop_server.sh"* ]]; then
    stop_pid_gracefully "${pid}" "llama-server" "${TIMEOUT_SEC}"
    STOPPED_ANY=1
  fi
done < <(ps -eo pid=,args= | sed 's/^[[:space:]]*//')

if [[ "${STOPPED_ANY}" -eq 0 ]]; then
  echo "[stop] No running Muse-Glimmer server found for repository: ${SCRIPT_DIR}"
fi
