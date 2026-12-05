#!/usr/bin/env bash
#
# setup_env.sh -- one-shot Python environment setup for game_saddle.
#
# `pip install -r requirements.txt` is necessary but NOT sufficient: spaCy
# and GLiNER need model *weights* that pip cannot install:
#   * spaCy needs a language model downloaded via `python -m spacy download ...`.
#   * GLiNER lazily fetches its weights from HuggingFace on first use; we
#     pre-fetch them here so a later extraction re-enable isn't a surprise
#     network stall, and so an offline/gated box fails loudly at setup.
#
# Auto-NER is currently OFF (`ExtractorType.NONE` in agent/memory.py).
# Keeping the downloads is cheap and leaves the extractors importable.
#
# Safe to re-run (pip + the downloaders are all idempotent).
#
# Usage:
#   bash scripts/setup_env.sh
#
# Env overrides (NAMS ExtractionConfig defaults, used if extraction is
# re-enabled -- keep them in sync with agent/memory.py if you change models):
#   SPACY_MODEL     (default en_core_web_sm)
#   GLINER_MODEL    (default urchade/gliner_medium-v2.1)
#   SKIP_TORCH      (unset)  -- if set, do NOT let requirements.txt pull torch
#                              or torchvision. torchaudio is still force-reinstalled
#                              afterwards from the index that matches the installed
#                              torch (a version pin cannot see +cu128 vs +cu130).

set -euo pipefail

SPACY_MODEL="${SPACY_MODEL:-en_core_web_sm}"
GLINER_MODEL="${GLINER_MODEL:-urchade/gliner_medium-v2.1}"

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

log() { printf '[setup-env] %s\n' "$*"; }
die() { printf '[setup-env] ERROR: %s\n' "$*" >&2; exit 1; }

command -v python >/dev/null 2>&1 || die "python not found on PATH"

# ------------------------------------------------------------- 1. pip install
REQ_FILE="${REPO_ROOT}/requirements.txt"
if [ -n "${SKIP_TORCH:-}" ]; then
  # Honour a pre-installed CUDA-specific torch stack: strip torch, torchvision,
  # and torchaudio so pip can't pull a wheel that overrides it. Those three
  # come from one index (see the CUDA note at the top of requirements.txt).
  # A cu130 torch with a leftover cu128 torchaudio fails at `import torchaudio`,
  # which transformers does while loading a model.
  log "SKIP_TORCH set: excluding torch/torchvision/torchaudio from the install"
  REQ_FILE="$(mktemp)"
  grep -viE '^\s*(torch|torchvision|torchaudio)\b' "${REPO_ROOT}/requirements.txt" > "${REQ_FILE}"
fi
log "installing Python dependencies from ${REQ_FILE}"
python -m pip install -r "${REQ_FILE}"

# GLiNER 0.2.28 caps transformers<5.14. A resolver that honors that cap
# downgrades the pin this branch needs (qwen4_moe, inkling2_loop, qwen3_5,
# gemma4 are all in 5.26.0). Put the pin back. Auto-NER stays off.
_transformers_ok() {
  python - <<'PY'
from packaging.version import Version
import transformers
installed = Version(transformers.__version__)
low, high = Version("5.26.0"), Version("5.27")
print("[setup-env] transformers %s" % transformers.__version__, flush=True)
raise SystemExit(0 if low <= installed < high else 1)
PY
}
log "checking the transformers pin"
if ! _transformers_ok; then
  log "transformers pin drifted; reinstalling transformers>=5.26.0,<5.27"
  python -m pip install -U --force-reinstall 'transformers>=5.26.0,<5.27'
  _transformers_ok
fi

# A version pin cannot see the CUDA local tag. Vast images ship
# torchaudio +cu128, and 2.11.0+cu128 satisfies torchaudio>=2.11,<2.12, so
# the requirements install leaves it in place next to a cu130 torch.
# transformers imports torchaudio while loading a model (the GLiNER step).
# Reinstall 2.11 from the index that matches this torch. --no-deps so pip
# does not touch the torch wheel that was just installed.
log "reinstalling torchaudio to match torch's CUDA build"
python - <<'PY'
import subprocess
import sys

import torch

cuda = torch.version.cuda
if not cuda:
    print("[setup-env] torch has no CUDA build; leaving torchaudio alone",
          flush=True)
    sys.exit(0)
tag = "cu" + cuda.replace(".", "")
cmd = [
    sys.executable, "-m", "pip", "install",
    "-U", "--force-reinstall", "--no-deps",
    "torchaudio>=2.11.0,<2.12",
    "--index-url", f"https://download.pytorch.org/whl/{tag}",
]
print("[setup-env] " + " ".join(cmd), flush=True)
subprocess.check_call(cmd)
import torchaudio
print(
    f"[setup-env] torch {torch.__version__} cuda {cuda}; "
    f"torchaudio {torchaudio.__version__}",
    flush=True,
)
PY

# -------------------------------------------------------- 2. spaCy model dl
# `spacy download` fetches the model wheel matching the installed spaCy version.
log "downloading spaCy model: ${SPACY_MODEL}"
python -m spacy download "${SPACY_MODEL}"

# ------------------------------------------------------- 3. GLiNER weights dl
# Instantiating from_pretrained pulls the weights into the HF cache; nothing
# else is needed at runtime. This is the "python command for loading the model
# weights" that pip can't express.
log "pre-fetching GLiNER weights: ${GLINER_MODEL}"
log "  (HF credentials: ${REPO_ROOT}/.env is loaded via python-dotenv first --"
log "   set HF_TOKEN there; no shell export / huggingface-cli login needed)"
# Load repo .env into os.environ first so HF_TOKEN (and any other HF auth
# vars) reach huggingface_hub during from_pretrained -- this script never
# imports agent.config, so bare shell env alone would miss a copied-over .env.
python - "${GLINER_MODEL}" "${REPO_ROOT}/.env" <<'PY'
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(sys.argv[2]))

from gliner import GLiNER

model_id = sys.argv[1]
print(f"[setup-env] GLiNER.from_pretrained({model_id!r}) ...", flush=True)
GLiNER.from_pretrained(model_id)
print("[setup-env] GLiNER weights cached.", flush=True)
PY

# ------------------------------------------------- 4. weights checkpoint dir
# Trained LoRA adapter checkpoints live in weights/<architecture>/<name>/
# (see training/TRAINING_OVERVIEW.md). -p tolerates an existing dir OR a
# symlink to one (the owner's local box symlinks weights/ onto removable
# storage).
log "ensuring checkpoint directory exists: ${REPO_ROOT}/weights"
mkdir -p "${REPO_ROOT}/weights"

# Generated self-eval game traces (training/generate_game_traces.py) live in
# data_game/<label>/; gitignored, symlinked onto removable storage on the
# owner's local box.
log "ensuring game-trace directory exists: ${REPO_ROOT}/data_game"
mkdir -p "${REPO_ROOT}/data_game"

# Per-run logs, DB dumps, train/datagen dirs (agent.run_logging, TrainLogger,
# neo4j_db.sh save logs/...). Created lazily on first use too, but pre-creating
# it here matches weights/ and data_game/ and lets a dump land before any run.
# -p honors a symlink onto removable storage.
log "ensuring log directory exists: ${REPO_ROOT}/logs"
mkdir -p "${REPO_ROOT}/logs"

# ------------------------------------------------ 5. external replay datasets
# Materialize the replay datasets described in training/datasets.json into
# data_external/ (gitignored; on the owner's local box it is a symlink onto
# removable storage). Download mode is decided ONCE from free disk space and
# persisted in data_external/settings.json: "full" (default -- whole datasets
# stay in the HF cache, no network dependence afterwards) or "stream" (below
# the threshold -- only the consumed shards ever hit disk). An existing
# settings file is preserved so a manual choice survives re-runs.
DATA_EXTERNAL="${REPO_ROOT}/data_external"
log "ensuring external-data directory exists: ${DATA_EXTERNAL}"
mkdir -p "${DATA_EXTERNAL}"

SETTINGS_FILE="${DATA_EXTERNAL}/settings.json"
if [ -f "${SETTINGS_FILE}" ]; then
  log "keeping existing ${SETTINGS_FILE}: $(cat "${SETTINGS_FILE}")"
else
  FREE_GB="$(df -BG --output=avail "${REPO_ROOT}" | tail -1 | tr -dc '0-9')"
  DOWNLOAD_MODE="full"
  if [ "${FREE_GB}" -lt 60 ]; then
    DOWNLOAD_MODE="stream"
    log "only ${FREE_GB} GB free (< 60 GB): using streaming downloads"
  else
    log "${FREE_GB} GB free: using full downloads (HF cache keeps the datasets)"
  fi
  printf '{"download_mode": "%s", "free_gb_at_setup": %s}\n' \
    "${DOWNLOAD_MODE}" "${FREE_GB}" > "${SETTINGS_FILE}"
  log "wrote ${SETTINGS_FILE}"
fi

log "materializing external datasets (idempotent; HF token from .env)"
(cd "${REPO_ROOT}" && python -m training.download_external)

# --------------------------------------------------------------- 6. verify
log "verifying extractors import cleanly"
python - "${SPACY_MODEL}" <<'PY'
import sys
import spacy

spacy.load(sys.argv[1])
from neo4j_agent_memory.extraction import SpacyEntityExtractor  # noqa: F401
print("[setup-env] spaCy model loads and SpacyEntityExtractor imports OK.", flush=True)
PY

# Packages only. The analyst's local checkpoints download on first Load.
log "verifying analyst model dependencies import"
python - <<'PY'
import anthropic  # noqa: F401
import kernels  # noqa: F401
import openai  # noqa: F401
import tiktoken  # noqa: F401
import transformers
import xgrammar  # noqa: F401
from packaging.version import Version
from transformers import AutoModelForMultimodalLM  # noqa: F401

installed = Version(transformers.__version__)
if not (Version("5.26.0") <= installed < Version("5.27")):
    raise SystemExit(
        "transformers %s is outside >=5.26.0,<5.27" % transformers.__version__
    )
print(
    "[setup-env] openai, anthropic, tiktoken, xgrammar, kernels, AutoModelForMultimodalLM import OK "
    "(transformers %s)." % transformers.__version__,
    flush=True,
)
PY

log "done. spaCy/GLiNER weights cached (auto-NER is off; see agent/memory.py)."
log ""
log "NOTE: credentials/config live in ${REPO_ROOT}/.env (cp .env.example .env)."
log "Every Python entry point -- this script's downloads, the runner, and the"
log "notebooks -- loads it via python-dotenv, so setting HF_TOKEN / NEO4J_*"
log "there is enough; no OS env variables need to be exported."
log ""
log "NOTE: this script sets up the PYTHON environment only. Neo4j is a separate"
log "server and is NOT started here. Bring it up next, THEN seed:"
log "  bash scripts/vast_neo4j_launch.sh          # install + start Neo4j (+ APOC, .env)"
log "  python scripts/neo4j_connect_diagnostic.py # verify connectivity (optional)"
log "  python -m agent.runner seed                # seed entities + tips (incl. core prompt tips)"
