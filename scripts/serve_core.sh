#!/usr/bin/env bash
# Full-kit Linux launcher for muse-strata-vram16gb-blackwell.
#
# One-command workflow for RTX 5080 (Blackwell sm_120a, 16 GB VRAM) and
# PyRin/muse-glimmer-1.5-pyrin-custom-v9:
#   1. Optionally applies patches and builds strata-glimmer (or llama-server) (--build)
#   2. Optionally downloads companion V9 GGUF, bundled Q8_0 mmproj, and Meta DFlash-2 (--download)
#   3. Automatically prepares a local Python .venv for Strata's OpenAI/Anthropic HTTP server
#   4. Launches the OpenAI-compatible (+ Anthropic /v1/messages & Web Chat UI) server
#
# Examples:
#   ./serve_1m.sh --build --download
#   ./serve_512k.sh --build --download
#   ./serve_1m.sh --no-disk-cache --port 8080
#   ./serve_1m.sh --engine llama --ctx 262144

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
MODELS_DIR="${SCRIPT_DIR}/models"

HF_MODEL_REPO="PyRin/muse-glimmer-1.5-pyrin-custom-v9"
HF_DRAFT_REPO="meta-models/Muse-Glimmer-1.5-30B-GGUF"

DEFAULT_MODEL_FILE="muse-glimmer-1.5-pyrin-custom-v9.gguf"
DEFAULT_MMPROJ_FILE="mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
DEFAULT_DRAFT_FILE="dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"

ENGINE="strata"
MODEL_PATH=""
MMPROJ_PATH=""
DRAFT_PATH=""
HOST_ADDR="127.0.0.1"
PORT="8080"
CTX="0"
KV_GLOBAL="auto"
PREFILL_CHUNK="0"
PARALLEL="1"
DRAFT_TREE=""
REASONING_EFFORT="xhigh"
DISK_CACHE_DIR=""
DISK_CACHE_MAX_MIB="10240"
DISK_CACHE_MIN_TOKENS="1024"
CACHE_RETENTION_DAYS="7"
RAM_CACHE_MIB="16384"
CUDA_ARCHS=""
PYTHON_EXE=""

DO_BUILD=0
DO_DOWNLOAD=0
NO_DISK_CACHE=0
NO_VISION=0
NO_DRAFT=0
NO_SUFFIX=0
NO_ELASTIC=0
NO_SM120_OPT=0
NO_NVFP4_ATTN=0
RAW_ENGINE=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: ./serve_1m.sh [options]  |  ./serve_512k.sh [options]

Options:
  --engine strata|llama        Inference engine (default: strata)
  --build                      Apply patches to vendor/ submodule and build engine
  --download                   Download V9 model, mmproj (Q8_0), and Meta DFlash-2
  --models-dir DIR             Model directory (default: ./models)
  --model-path FILE            Explicit path to main GGUF
  --mmproj-path FILE           Explicit path to vision mmproj GGUF
  --draft-path FILE            Explicit path to DFlash-2 drafter GGUF
  --host ADDR                  Bind address (default: 127.0.0.1)
  --port PORT                  HTTP port (default: 8080)
  --ctx N                      Context length (default: 1048576 strata / 262144 llama)
  --kv FMT                     Global KV format (default: auto -> nvfp4_v2 for >512K, nvfp4 for <=512K)
  --prefill-chunk N            Strata prefill chunk size (default: auto -> 512 for >512K, 1024 for <=512K)
  --parallel N                 Concurrent slots (default: 1)
  --draft-tree pastree|chain   DFlash-2 verification topology (default: pastree, or GLIMMER_DRAFT_TREE)
  --effort low|medium|high|xhigh  Default reasoning effort (default: xhigh)
  --disk-cache-dir DIR         SSD persistent KV cache dir (default: ./kv_cache, ON by default)
  --disk-cache-max-mib N       Max SSD cache size in MiB (default: 10240; 0 disables)
  --disk-cache-min-tokens N    Min prompt tokens to cache on SSD (default: 1024)
  --cache-retention-days N     Auto-purge SSD cache files older than N days (default: 7; 0 disables)
  --ram-cache-mib N            llama.cpp RAM prompt cache MiB (default: 16384)
  --no-disk-cache              Disable SSD persistent KV cache
  --cuda-archs ARCH            CUDA architecture (default: 120a strata / 120 llama)
  --python PATH                Explicit Python 3.10+ interpreter for Strata HTTP server
  --no-vision                  Disable Vision encoder
  --no-draft                   Disable DFlash-2 speculative decoding
  --no-suffix                  Disable Strata Suffix speculative decoding
  --no-elastic                 Disable Strata elastic KV allocation
  --no-sm120-opt               Disable Blackwell SM120 optimizations including native attention
  --no-nvfp4-attn              Disable native NVFP4 Global Prefill (default: ON when supported)
  --raw-engine                 Launch raw strata-glimmer --serve without Python HTTP server
  --dry-run                    Print resolved configuration/command without launching
  -h, --help                   Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --engine)                ENGINE="$2"; shift 2 ;;
    --build)                 DO_BUILD=1; shift ;;
    --download)              DO_DOWNLOAD=1; shift ;;
    --models-dir)            MODELS_DIR="$2"; shift 2 ;;
    --model-path)            MODEL_PATH="$2"; shift 2 ;;
    --mmproj-path)           MMPROJ_PATH="$2"; shift 2 ;;
    --draft-path)            DRAFT_PATH="$2"; shift 2 ;;
    --host)                  HOST_ADDR="$2"; shift 2 ;;
    --port)                  PORT="$2"; shift 2 ;;
    --ctx)                   CTX="$2"; shift 2 ;;
    --kv)                    KV_GLOBAL="$2"; shift 2 ;;
    --prefill-chunk)         PREFILL_CHUNK="$2"; shift 2 ;;
    --parallel)              PARALLEL="$2"; shift 2 ;;
    --draft-tree)            DRAFT_TREE="$2"; shift 2 ;;
    --effort)                REASONING_EFFORT="$2"; shift 2 ;;
    --disk-cache-dir)        DISK_CACHE_DIR="$2"; shift 2 ;;
    --disk-cache-max-mib)    DISK_CACHE_MAX_MIB="$2"; shift 2 ;;
    --disk-cache-min-tokens) DISK_CACHE_MIN_TOKENS="$2"; shift 2 ;;
    --cache-retention-days)  CACHE_RETENTION_DAYS="$2"; shift 2 ;;
    --ram-cache-mib)         RAM_CACHE_MIB="$2"; shift 2 ;;
    --no-disk-cache)         NO_DISK_CACHE=1; shift ;;
    --cuda-archs)            CUDA_ARCHS="$2"; shift 2 ;;
    --python)                PYTHON_EXE="$2"; shift 2 ;;
    --no-vision)             NO_VISION=1; shift ;;
    --no-draft)              NO_DRAFT=1; shift ;;
    --no-suffix)             NO_SUFFIX=1; shift ;;
    --no-elastic)            NO_ELASTIC=1; shift ;;
    --no-sm120-opt)          NO_SM120_OPT=1; shift ;;
    --no-nvfp4-attn)         NO_NVFP4_ATTN=1; shift ;;
    --raw-engine)            RAW_ENGINE=1; shift ;;
    --dry-run)               DRY_RUN=1; shift ;;
    -h|--help)               usage; exit 0 ;;
    *) echo "[error] Unknown argument: $1" >&2; usage >&2; exit 1 ;;
  esac
done

if [[ "${ENGINE}" != "strata" && "${ENGINE}" != "llama" ]]; then
  echo "[error] --engine must be 'strata' or 'llama' (got '${ENGINE}')" >&2
  exit 1
fi

if [[ -n "${DRAFT_TREE}" && "${DRAFT_TREE}" != "chain" && "${DRAFT_TREE}" != "pastree" ]]; then
  echo "[error] --draft-tree must be 'chain' or 'pastree' (got '${DRAFT_TREE}')" >&2
  exit 1
fi

if [[ "${CTX}" -le 0 ]]; then
  CTX="$([[ "${ENGINE}" == "strata" ]] && echo 1048576 || echo 262144)"
fi
if [[ "${KV_GLOBAL}" == "auto" ]]; then
  KV_GLOBAL="$([[ "${CTX}" -gt 524288 ]] && echo nvfp4_v2 || echo nvfp4)"
fi
if [[ "${PREFILL_CHUNK}" -le 0 ]]; then
  PREFILL_CHUNK="$([[ "${CTX}" -gt 524288 ]] && echo 512 || echo 1024)"
fi
if [[ -z "${CUDA_ARCHS}" ]]; then
  CUDA_ARCHS="$([[ "${ENGINE}" == "strata" ]] && echo 120a || echo 120)"
fi

resolve_abs() {
  local p="$1"
  if [[ -z "${p}" ]]; then
    echo ""
  elif [[ "${p}" = /* ]]; then
    echo "${p}"
  else
    echo "${SCRIPT_DIR}/${p#./}"
  fi
}

apply_series_patches() {
  local sub_dir="$1"
  local patch_dir="$2"
  local series_file="${patch_dir}/series.txt"

  if [[ ! -e "${sub_dir}/.git" ]]; then
    echo "[error] Submodule not initialized at ${sub_dir}. Run: git submodule update --init --recursive" >&2
    exit 1
  fi

  echo "[patch] Resetting ${sub_dir} to pristine upstream HEAD..."
  git -C "${sub_dir}" reset --hard HEAD >/dev/null
  git -C "${sub_dir}" clean -fd >/dev/null

  if [[ ! -f "${series_file}" ]]; then
    return
  fi

  while IFS= read -r raw_line || [[ -n "${raw_line}" ]]; do
    local line
    line="$(printf '%s' "${raw_line}" | tr -d '\r' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
    [[ -z "${line}" || "${line}" == \#* ]] && continue
    local patch_file="${patch_dir}/${line}"
    if [[ ! -f "${patch_file}" ]]; then
      echo "[error] Patch not found: ${patch_file}" >&2
      exit 1
    fi
    git -C "${sub_dir}" apply "${patch_file}"
    echo "[patch] Applied ${line}"
  done < "${series_file}"
}

hf_download_files() {
  local repo_id="$1"
  local dest_dir="$2"
  shift 2
  mkdir -p "${dest_dir}"

  local missing=()
  for f in "$@"; do
    if [[ ! -f "${dest_dir}/${f}" ]]; then
      missing+=("${f}")
    fi
  done
  if [[ ${#missing[@]} -eq 0 ]]; then
    echo "[download] Already present in ${dest_dir}: $*"
    return
  fi

  echo "[download] Fetching from ${repo_id}: ${missing[*]}"
  if command -v hf >/dev/null 2>&1; then
    hf download "${repo_id}" "${missing[@]}" --local-dir "${dest_dir}"
  elif command -v uvx >/dev/null 2>&1; then
    uvx --from huggingface_hub hf download "${repo_id}" "${missing[@]}" --local-dir "${dest_dir}"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "${repo_id}" "${missing[@]}" --local-dir "${dest_dir}"
  else
    echo "[error] No Hugging Face CLI found ('hf', 'uvx', or 'huggingface-cli'). Install uv or pip install -U huggingface_hub" >&2
    exit 1
  fi
}

resolve_strata_python() {
  local req_file="$1"
  if [[ -n "${PYTHON_EXE}" ]]; then
    echo "${PYTHON_EXE}"
    return
  fi

  local venv_py="${SCRIPT_DIR}/.venv/bin/python"
  local candidates=()
  [[ -x "${venv_py}" ]] && candidates+=("${venv_py}")
  command -v python3 >/dev/null 2>&1 && candidates+=("$(command -v python3)")
  command -v python  >/dev/null 2>&1 && candidates+=("$(command -v python)")

  for py in "${candidates[@]}"; do
    if "${py}" -c "import jinja2, regex, PIL" >/dev/null 2>&1; then
      echo "${py}"
      return
    fi
  done

  if [[ ${#candidates[@]} -eq 0 ]]; then
    echo "[error] Python 3.10+ not found. Install python3 or pass --python <path> (or --raw-engine)." >&2
    exit 1
  fi

  echo "[python] Creating local .venv and installing Strata terminal dependencies..." >&2
  if [[ ! -x "${venv_py}" ]]; then
    if command -v uv >/dev/null 2>&1; then
      uv venv "${SCRIPT_DIR}/.venv" >&2
    else
      "${candidates[0]}" -m venv "${SCRIPT_DIR}/.venv" >&2
    fi
  fi
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "${venv_py}" -r "${req_file}" >&2
  else
    "${venv_py}" -m pip install -r "${req_file}" >&2
  fi
  echo "${venv_py}"
}

# 1. Resolve asset paths
MODELS_DIR_ABS="$(resolve_abs "${MODELS_DIR}")"
RESOLVED_MODEL="$([[ -n "${MODEL_PATH}" ]] && resolve_abs "${MODEL_PATH}" || echo "${MODELS_DIR_ABS}/${DEFAULT_MODEL_FILE}")"
if [[ "${NO_VISION}" -eq 1 ]]; then
  RESOLVED_MMPROJ=""
elif [[ -n "${MMPROJ_PATH}" ]]; then
  RESOLVED_MMPROJ="$(resolve_abs "${MMPROJ_PATH}")"
else
  RESOLVED_MMPROJ="${MODELS_DIR_ABS}/${DEFAULT_MMPROJ_FILE}"
fi
if [[ "${NO_DRAFT}" -eq 1 ]]; then
  RESOLVED_DRAFT=""
elif [[ -n "${DRAFT_PATH}" ]]; then
  RESOLVED_DRAFT="$(resolve_abs "${DRAFT_PATH}")"
else
  RESOLVED_DRAFT="${MODELS_DIR_ABS}/${DEFAULT_DRAFT_FILE}"
fi

# 2. Optional build step
if [[ "${DO_BUILD}" -eq 1 ]]; then
  NPROC="$(nproc 2>/dev/null || echo 8)"
  if [[ "${ENGINE}" == "strata" ]]; then
    apply_series_patches "${SCRIPT_DIR}/vendor/Strata" "${SCRIPT_DIR}/patches/strata"
    cmake -S "${SCRIPT_DIR}/vendor/Strata/engine/src/glimmer" \
          -B "${BUILD_DIR}/strata" \
          -DCMAKE_BUILD_TYPE=Release \
          -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
          -DSTRATA_BUILD_TESTS=OFF
    cmake --build "${BUILD_DIR}/strata" --target strata-glimmer --parallel "${NPROC}"
  else
    apply_series_patches "${SCRIPT_DIR}/vendor/llama.cpp" "${SCRIPT_DIR}/patches/llama.cpp"
    cmake -S "${SCRIPT_DIR}/vendor/llama.cpp" \
          -B "${BUILD_DIR}/llama.cpp" \
          -DCMAKE_BUILD_TYPE=Release \
          -DGGML_CUDA=ON \
          -DGGML_CUDA_FA=ON \
          -DGGML_CUDA_FA_ALL_QUANTS=OFF \
          -DGGML_CUDA_FA_QUANTS="f16-f16;bf16-bf16;q4_0-q4_0;q8_0-q8_0;q4_1-q4_1" \
          -DGGML_CUDA_GRAPHS=ON \
          -DGGML_CUDA_COMPRESSION_MODE=size \
          -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
          -DLLAMA_BUILD_TESTS=OFF
    cmake --build "${BUILD_DIR}/llama.cpp" --target llama-server --parallel "${NPROC}"
  fi
fi

# 3. Optional download step
if [[ "${DO_DOWNLOAD}" -eq 1 ]]; then
  model_files=()
  [[ -z "${MODEL_PATH}" ]] && model_files+=("${DEFAULT_MODEL_FILE}")
  [[ "${NO_VISION}" -eq 0 && -z "${MMPROJ_PATH}" ]] && model_files+=("${DEFAULT_MMPROJ_FILE}")
  if [[ ${#model_files[@]} -gt 0 ]]; then
    hf_download_files "${HF_MODEL_REPO}" "${MODELS_DIR_ABS}" "${model_files[@]}"
  fi
  if [[ "${NO_DRAFT}" -eq 0 && -z "${DRAFT_PATH}" ]]; then
    hf_download_files "${HF_DRAFT_REPO}" "${MODELS_DIR_ABS}" "${DEFAULT_DRAFT_FILE}"
  fi
fi

# 4. Validate binary & models
if [[ "${ENGINE}" == "strata" ]]; then
  ENGINE_BIN="${BUILD_DIR}/strata/strata-glimmer"
  [[ ! -x "${ENGINE_BIN}" && -x "${BUILD_DIR}/strata/Release/strata-glimmer" ]] && ENGINE_BIN="${BUILD_DIR}/strata/Release/strata-glimmer"
  if [[ ! -x "${ENGINE_BIN}" ]]; then
    echo "[error] strata-glimmer not found at ${ENGINE_BIN}. Run: ./serve_1m.sh --build" >&2
    exit 1
  fi
else
  ENGINE_BIN="${BUILD_DIR}/llama.cpp/bin/llama-server"
  [[ ! -x "${ENGINE_BIN}" && -x "${BUILD_DIR}/llama.cpp/bin/Release/llama-server" ]] && ENGINE_BIN="${BUILD_DIR}/llama.cpp/bin/Release/llama-server"
  if [[ ! -x "${ENGINE_BIN}" ]]; then
    echo "[error] llama-server not found at ${ENGINE_BIN}. Run: ./serve_1m.sh --engine llama --build" >&2
    exit 1
  fi
fi

if [[ ! -f "${RESOLVED_MODEL}" ]]; then
  echo "[error] Model GGUF not found at ${RESOLVED_MODEL}. Run: ./serve_1m.sh --download (or pass --model-path FILE)" >&2
  exit 1
fi

HAS_VISION=0
if [[ -n "${RESOLVED_MMPROJ}" && -f "${RESOLVED_MMPROJ}" ]]; then
  HAS_VISION=1
elif [[ "${NO_VISION}" -eq 0 ]]; then
  echo "[warn] mmproj not found at ${RESOLVED_MMPROJ}; starting in text-only mode (run with --download to fetch)."
fi

HAS_DRAFT=0
if [[ -n "${RESOLVED_DRAFT}" && -f "${RESOLVED_DRAFT}" ]]; then
  HAS_DRAFT=1
elif [[ "${NO_DRAFT}" -eq 0 ]]; then
  echo "[warn] DFlash-2 drafter not found at ${RESOLVED_DRAFT}; starting without speculative decoding (run with --download to fetch)."
fi

RESOLVED_DISK_CACHE=""
if [[ "${NO_DISK_CACHE}" -eq 0 && "${DISK_CACHE_MAX_MIB}" -gt 0 ]]; then
  if [[ -n "${DISK_CACHE_DIR}" ]]; then
    RESOLVED_DISK_CACHE="$(resolve_abs "${DISK_CACHE_DIR}")"
  else
    RESOLVED_DISK_CACHE="${SCRIPT_DIR}/kv_cache"
  fi
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    mkdir -p "${RESOLVED_DISK_CACHE}"
    if [[ "${CACHE_RETENTION_DAYS}" -gt 0 ]]; then
      if [[ "${ENGINE}" == "strata" ]]; then
        find "${RESOLVED_DISK_CACHE}" -maxdepth 1 -type f \( -name 'glmkv_*.glmkv' -o -name 'glmkv_*.tmp' \) -mtime +"${CACHE_RETENTION_DAYS}" -delete 2>/dev/null || true
      else
        find "${RESOLVED_DISK_CACHE}" -maxdepth 1 -type f \( -name '*.bin' -o -name '*.cache' \) -mtime +"${CACHE_RETENTION_DAYS}" -delete 2>/dev/null || true
      fi
    fi
  fi
fi

if [[ "${CTX}" -ge 1048576 ]]; then
  CTX_LABEL="1M"
elif [[ "${CTX}" -ge 524288 ]]; then
  CTX_LABEL="512K"
elif [[ "${CTX}" -ge 262144 ]]; then
  CTX_LABEL="256K"
elif [[ "${CTX}" -ge 131072 ]]; then
  CTX_LABEL="128K"
else
  CTX_LABEL="${CTX}"
fi

# ==============================================================================
# Engine: Strata (Blackwell 1M 13/13 GPU Zero-Spill)
# ==============================================================================
if [[ "${ENGINE}" == "strata" ]]; then
  if [[ -n "${DRAFT_TREE}" ]]; then
    DRAFT_TREE_EFFECTIVE="${DRAFT_TREE}"
  elif [[ -n "${GLIMMER_DRAFT_TREE:-}" ]]; then
    case "$(printf '%s' "${GLIMMER_DRAFT_TREE}" | tr '[:upper:]' '[:lower:]')" in
      0|off|false|chain) DRAFT_TREE_EFFECTIVE="chain" ;;
      *)                 DRAFT_TREE_EFFECTIVE="pastree" ;;
    esac
  else
    DRAFT_TREE_EFFECTIVE="pastree"
  fi

  SPILL_DIR="${BUILD_DIR}/strata_kv_spill"
  ENGINE_ARGS=(
    --model "${RESOLVED_MODEL}"
    --ctx "${CTX}"
    --kv "${KV_GLOBAL}"
    --kv-swa q8_0
    --elastic "$([[ "${NO_ELASTIC}" -eq 1 ]] && echo 0 || echo 1)"
    --prefill-chunk "${PREFILL_CHUNK}"
    --suffix "$([[ "${NO_SUFFIX}" -eq 1 ]] && echo 0 || echo 1)"
    --host-selector 1
    --kv-spill-dir "${SPILL_DIR}"
  )
  [[ "${NO_ELASTIC}" -eq 0 ]] && ENGINE_ARGS+=(--kv-init 65536)
  [[ "${HAS_VISION}" -eq 1 ]] && ENGINE_ARGS+=(--mmproj "${RESOLVED_MMPROJ}" --vision-mode cpu)
  if [[ "${HAS_DRAFT}" -eq 1 ]]; then
    ENGINE_ARGS+=(--draft "${RESOLVED_DRAFT}" --draft-tree "${DRAFT_TREE_EFFECTIVE}")
  fi
  if [[ -n "${RESOLVED_DISK_CACHE}" ]]; then
    ENGINE_ARGS+=(
      --disk-cache-dir "${RESOLVED_DISK_CACHE}"
      --disk-cache-max-mib "${DISK_CACHE_MAX_MIB}"
      --disk-cache-min-tokens "${DISK_CACHE_MIN_TOKENS}"
    )
  fi
  [[ "${PARALLEL}" -gt 1 ]] && ENGINE_ARGS+=(--parallel "${PARALLEL}")

  # Blackwell SM120 optimizations (patches 0008-0011, 0013):
  # Enable by default in the launcher while honoring explicit caller overrides.
  # Each patch safely falls back when preconditions are not met (e.g., M1 at <=512K).
  if [[ "${NO_SM120_OPT}" -eq 1 ]]; then
    SM120_S1_LUT="0"
    SM120_S2_PAIR="0"
    SM120_S4_GLOBAL="0"
    SM120_M1_POOL="0"
    SM120_NVFP4_ATTN="0"
    SM120_LABEL="OFF (--no-sm120-opt)"
  else
    SM120_S1_LUT="${GLIMMER_S1_LUT:-1}"
    SM120_S2_PAIR="${GLIMMER_S2_PAIR:-1}"
    SM120_S4_GLOBAL="${GLIMMER_S4_GLOBAL:-1}"
    SM120_M1_POOL="${GLIMMER_M1_POOL:-1}"
    SM120_NVFP4_ATTN="${GLIMMER_NVFP4_ATTN:-1}"
    if [[ "${NO_NVFP4_ATTN}" -eq 1 ]]; then SM120_NVFP4_ATTN="0"; fi
    SM120_LABEL="S1=${SM120_S1_LUT} S2=${SM120_S2_PAIR} S4=${SM120_S4_GLOBAL} M1=${SM120_M1_POOL} NVFP4-attn=${SM120_NVFP4_ATTN} (auto-guard)"
  fi
  export GLIMMER_NVFP4_ATTN="${SM120_NVFP4_ATTN}"

  if [[ "${RAW_ENGINE}" -eq 1 ]]; then
    echo "[serve] Raw Strata engine mode: ${ENGINE_BIN} --serve ${ENGINE_ARGS[*]}"
    echo "[serve] SM120 Opt: ${SM120_LABEL}"
    [[ "${DRY_RUN}" -eq 1 ]] && exit 0
    mkdir -p "${SPILL_DIR}"
    export GLIMMER_S1_LUT="${SM120_S1_LUT}"
    export GLIMMER_S2_PAIR="${SM120_S2_PAIR}"
    export GLIMMER_S4_GLOBAL="${SM120_S4_GLOBAL}"
    export GLIMMER_M1_POOL="${SM120_M1_POOL}"
    exec "${ENGINE_BIN}" --serve "${ENGINE_ARGS[@]}"
  fi

  STRATA_TERMINAL="${SCRIPT_DIR}/vendor/Strata/terminal"
  REQ_FILE="${STRATA_TERMINAL}/requirements.txt"
  TOK_DIR="${BUILD_DIR}/strata_tokenizer"
  SLOT_SAVE_DIR="${BUILD_DIR}/strata_sessions"
  LOG_DIR="${BUILD_DIR}/logs"
  CFG_PATH="${BUILD_DIR}/strata_serve_cfg.json"

  PY_BIN="$(resolve_strata_python "${REQ_FILE}")"
  MODEL_ALIAS="$(basename "${RESOLVED_MODEL}" .gguf)"

  echo "========================================================================"
  echo " muse-strata-vram16gb-blackwell :: Strata ${CTX_LABEL} Full-Kit Server (Linux)"
  echo "  Endpoint : http://${HOST_ADDR}:${PORT}/v1  (Web Chat: http://${HOST_ADDR}:${PORT}/)"
  echo "  Model    : $(basename "${RESOLVED_MODEL}") (ctx=${CTX}, kv=${KV_GLOBAL}, chunk=${PREFILL_CHUNK}, effort=${REASONING_EFFORT})"
  echo "  DFlash-2 : $([[ "${HAS_DRAFT}" -eq 1 ]] && echo "$(basename "${RESOLVED_DRAFT}") (tree=${DRAFT_TREE_EFFECTIVE})" || echo OFF)"
  echo "  Vision   : $([[ "${HAS_VISION}" -eq 1 ]] && echo "$(basename "${RESOLVED_MMPROJ}") (CPU, 0 VRAM)" || echo OFF)"
  if [[ -n "${RESOLVED_DISK_CACHE}" ]]; then
    RET_TEXT="$([[ "${CACHE_RETENTION_DAYS}" -gt 0 ]] && echo "${CACHE_RETENTION_DAYS}d auto-purge" || echo "no expiry")"
    echo "  SSD Cache: ${RESOLVED_DISK_CACHE} (${DISK_CACHE_MAX_MIB} MiB, min=${DISK_CACHE_MIN_TOKENS} tok, ${RET_TEXT})"
  else
    echo "  SSD Cache: OFF"
  fi
  echo "  SM120 Opt: ${SM120_LABEL}"
  echo "========================================================================"

  if [[ "${DRY_RUN}" -eq 0 ]]; then
    mkdir -p "${SPILL_DIR}" "${TOK_DIR}" "${SLOT_SAVE_DIR}" "${LOG_DIR}"
    if [[ ! -f "${TOK_DIR}/tokenizer.json" ]]; then
      echo "[serve] Exporting tokenizer from $(basename "${RESOLVED_MODEL}")..."
      "${ENGINE_BIN}" --export-tokenizer "${RESOLVED_MODEL}" "${TOK_DIR}"
    fi
  fi

  CFG_JSON="$("${PY_BIN}" - "${ENGINE_BIN}" "${STRATA_TERMINAL}" "${TOK_DIR}" "${MODEL_ALIAS}" "${LOG_DIR}/strata_serve.log" "${PORT}" "${HOST_ADDR}" "${SLOT_SAVE_DIR}" "${REASONING_EFFORT}" "${HAS_VISION}" "${RESOLVED_MMPROJ}" "${HAS_DRAFT}" "${RESOLVED_DRAFT}" "${ENGINE_ARGS[@]}" <<'PYEOF'
import json, sys
exe, cwd, tok, alias, logp, port, host, slots, effort, has_vis, mmproj, has_dr, draft = sys.argv[1:14]
args = sys.argv[14:]
cfg = {
    "exe": exe,
    "args": args,
    "cwd": cwd,
    "tokenizer": tok,
    "model_name": alias,
    "arch": "muse-glimmer",
    "log": logp,
    "port": int(port),
    "host": host,
    "family": "glimmer",
    "slot_save_path": slots,
    "reasoning_effort": effort,
    "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
    "any_model": True,
    "open_browser": False,
}
if has_vis == "1":
    cfg["glimmer_mmproj"] = mmproj
    cfg["glimmer_vision_device"] = "cpu"
if has_dr == "1":
    cfg["glimmer_draft"] = draft
print(json.dumps(cfg, indent=2))
PYEOF
)"

  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[dry-run] Python: ${PY_BIN}"
    echo "[dry-run] SM120 Env: GLIMMER_S1_LUT=${SM120_S1_LUT} GLIMMER_S2_PAIR=${SM120_S2_PAIR} GLIMMER_S4_GLOBAL=${SM120_S4_GLOBAL} GLIMMER_M1_POOL=${SM120_M1_POOL} GLIMMER_NVFP4_ATTN=${SM120_NVFP4_ATTN}"
    echo "${CFG_JSON}"
    exit 0
  fi

  printf '%s\n' "${CFG_JSON}" > "${CFG_PATH}"
  export GLIMMER_S1_LUT="${SM120_S1_LUT}"
  export GLIMMER_S2_PAIR="${SM120_S2_PAIR}"
  export GLIMMER_S4_GLOBAL="${SM120_S4_GLOBAL}"
  export GLIMMER_M1_POOL="${SM120_M1_POOL}"
  export PYTHONPATH="${STRATA_TERMINAL}${PYTHONPATH:+:${PYTHONPATH}}"
  export PYTHONUTF8=1
  exec "${PY_BIN}" -m serve.server --engine strata --config "${CFG_PATH}" --host "${HOST_ADDR}" --port "${PORT}"
fi

# ==============================================================================
# Engine: llama.cpp (Hybrid SWA-Q8_0 / Global-Q4_0, up to 256K)
# ==============================================================================
LLAMA_ARGS=(
  -m "${RESOLVED_MODEL}"
  --host "${HOST_ADDR}"
  --port "${PORT}"
  -c "${CTX}"
  -np "${PARALLEL}"
  -ngl 999
  -fa on
  -ot "token_embd.weight=CPU"
  --cache-type-k q4_0
  --cache-type-v q4_0
  --cache-type-k-swa q8_0
  --cache-type-v-swa q8_0
  --cache-ram "${RAM_CACHE_MIB}"
  --jinja
  --temp 1.0
  --top-p 0.95
  --top-k 64
)
[[ "${HAS_VISION}" -eq 1 ]] && LLAMA_ARGS+=(--mmproj "${RESOLVED_MMPROJ}" --no-mmproj-offload)
if [[ "${HAS_DRAFT}" -eq 1 ]]; then
  LLAMA_ARGS+=(
    --model-draft "${RESOLVED_DRAFT}"
    --spec-type draft-dflash
    --spec-draft-n-max 15
    -ngld 999
    -ctkd q4_1
    -ctvd q4_1
    --spec-draft-n-ubatch 64
  )
fi
if [[ -n "${RESOLVED_DISK_CACHE}" ]]; then
  LLAMA_ARGS+=(
    --cache-disk "${RESOLVED_DISK_CACHE}"
    --cache-disk-max-size "${DISK_CACHE_MAX_MIB}"
    --cache-disk-min-tokens "${DISK_CACHE_MIN_TOKENS}"
  )
fi

echo "========================================================================"
echo " muse-strata-vram16gb-blackwell :: llama.cpp Server (Linux)"
echo "  Endpoint : http://${HOST_ADDR}:${PORT}/v1"
echo "  Model    : $(basename "${RESOLVED_MODEL}") (ctx=${CTX}, Global Q4_0 + SWA Q8_0)"
echo "========================================================================"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[dry-run] ${ENGINE_BIN} ${LLAMA_ARGS[*]}"
  exit 0
fi

exec "${ENGINE_BIN}" "${LLAMA_ARGS[@]}"
