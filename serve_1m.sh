#!/usr/bin/env bash
# Native NVFP4 prefill defaults to on for supported SM120 configurations. Pass --no-nvfp4-attn to disable it.
# Launch muse-strata-vram16gb-blackwell in 1M (1,048,576) context mode (Linux).
# Accepts all options supported by scripts/serve_core.sh (--build, --download, --disk-cache-dir, --port, --dry-run, etc.).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CORE="${SCRIPT_DIR}/scripts/serve_core.sh"

HAS_CTX=0
HAS_HELP=0
for arg in "$@"; do
  case "${arg}" in
    --ctx|--ctx=*) HAS_CTX=1 ;;
    -h|--help)     HAS_HELP=1 ;;
  esac
done

if [[ "${HAS_CTX}" -eq 1 || "${HAS_HELP}" -eq 1 ]]; then
  exec "${CORE}" "$@"
else
  exec "${CORE}" --ctx 1048576 "$@"
fi
