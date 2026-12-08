#!/usr/bin/env bash
# Trains Angkor-2.1: Angkor-2.0 trained on Virgo's chat data, and makes it a GGUF that Virgo's llama.cpp service runs.
#
#   bash scripts/train_local.sh angkor-2.1                 # train → merge → GGUF (Q4_K_M) → upload Angkor-2.1
#   bash scripts/train_local.sh angkor-2.1 --dry-run       # checks this machine and prints the steps, changes nothing
#   bash scripts/train_local.sh angkor-2.1 --export-only   # redo merge → GGUF → upload from the last trained adapter
#   bash scripts/train_local.sh angkor-2.1 --epochs 1      # other options go to chat/train.py
#
# Angkor-2.0 today is Gemma 4 26B A4B used as it comes (docker-compose.yml, unsloth's GGUF): it has never learned
# from chat/data. This makes Angkor-2.1: the same model with a LoRA trained on chat/data (attention layers
# only: Gemma 4 26B A4B is a mixture-of-experts model), merged and quantized to 4 bits like the one Virgo runs.
# The untrained backup (scripts/backup_gguf.py → Angkor-2.0) is left alone.
#
# Needs: an NVIDIA GPU with 24 GB+ (more is safer: Gemma 4's experts may not load in 4 bits), ~64 GB of RAM (or
# swap) for the merge, ~130 GB of free disk, and the Gemma 4 license accepted on Hugging Face. First run of this
# pipeline anywhere: watch it, and send the log (in <data>/logs) to Claude if a step fails.
set -euo pipefail
CODE="$(cd "$(dirname "$0")/.." && pwd)"
source "$CODE/scripts/env_auto.sh"
cd "$CODE"
ROOT="$VIRGO_HOME"
BASE="${ANGKOR2_BASE:-google/gemma-4-26b-a4b-it}"
NAME=Angkor-2.1
SELF=Angkor-2.1        # what the model calls itself (set VIRGO_LLAMA_NAME=Angkor-2.1 so the website shows it too)
OUT="$ROOT/out/$NAME"
DRY=0; EXPORT_ONLY=0; TRAIN_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    --export-only) EXPORT_ONLY=1 ;;
    *) TRAIN_ARGS+=("$arg") ;;
  esac
done

# ---- Checks: say what's missing before hours of work ----
RAM_GB=$(awk '/MemTotal/ {print int($2/1e6)}' /proc/meminfo)
SWAP_GB=$(awk '/SwapTotal/ {print int($2/1e6)}' /proc/meminfo)
mkdir -p "$ROOT/logs" "$ROOT/out"
DISK_GB=$(df -P -BG "$ROOT" | awk 'NR==2 {gsub("G","",$4); print $4}')
echo "GPU: ${GPU_GB} GB · RAM: ${RAM_GB} GB (+${SWAP_GB} GB swap) · free disk in $ROOT: ${DISK_GB} GB"
PROBLEMS=0
if [ "$EXPORT_ONLY" = 0 ] && [ "${GPU_GB:-0}" -lt 22 ]; then
  echo "❌ Training needs a GPU with 24 GB or more (this one: ${GPU_GB} GB)."; PROBLEMS=1
fi
if [ $(( RAM_GB + SWAP_GB )) -lt 56 ]; then
  echo "❌ The merge needs about 55 GB of RAM + swap (this machine: $(( RAM_GB + SWAP_GB )) GB). Add swap, e.g.:"
  echo "   sudo fallocate -l 32G /swapfile-virgo && sudo chmod 600 /swapfile-virgo && sudo mkswap /swapfile-virgo && sudo swapon /swapfile-virgo"
  PROBLEMS=1
fi
if [ "${DISK_GB:-0}" -lt 130 ]; then
  echo "❌ About 130 GB of free disk is needed in $ROOT (free: ${DISK_GB} GB). Set VIRGO_HOME to a bigger disk."; PROBLEMS=1
fi
if [ "$DRY" = 1 ]; then
  [ "$PROBLEMS" = 1 ] && echo "(dry run: fix the ❌ above before the real run)"
  echo "== Steps =="
  [ "$EXPORT_ONLY" = 0 ] && echo "+ python chat/train.py --base $BASE --data chat/data_angkor21/*.jsonl --out $OUT --targets attention --epochs 2 ${TRAIN_ARGS[*]:-}"
  exec python scripts/export_gguf.py --base "$BASE" --adapter "$OUT" --name "$NAME" --dry-run
fi
[ "$PROBLEMS" = 1 ] && exit 1
# This transformers must know the base model (Gemma 4 needs a recent one): checked from its small config file,
# before the ~50 GB download and hours of work.
python - "$BASE" <<'PY'
import sys
sys.path.insert(0, "chat")
import transformers
from virgo_chat import model_type
kind = model_type(sys.argv[1])
if not kind:
    sys.exit(f"❌ Can't read {sys.argv[1]}'s config from Hugging Face: check HF_TOKEN and that its license is accepted.")
if kind not in transformers.CONFIG_MAPPING.keys():
    sys.exit(f"❌ transformers {transformers.__version__} doesn't know {kind!r} ({sys.argv[1]}). Update it, then run this again:\n"
             "   python -m pip install -U transformers peft accelerate bitsandbytes")
print(f"✅ transformers {transformers.__version__} knows {kind}")
PY

LOG="$ROOT/logs/$NAME-$(date +%Y%m%d-%H%M).log"
git pull -q || echo "(git pull failed: training with the code and data already here)"
{
  if [ "$EXPORT_ONLY" = 0 ]; then
    echo "== Training $NAME on $BASE ($(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)) =="
    # The model's own copy of the data, where Virgo calls itself Angkor-2.1.
    rm -rf chat/data_angkor21 && mkdir -p chat/data_angkor21
    for f in chat/data/*.jsonl; do
      sed "s/Virgo-1\.0-Angkor/$SELF/g; s/Virgo-1\.0-Bayon/$SELF/g; s/(model: Angkor-1\.0)/(model: $SELF)/g" "$f" \
        > "chat/data_angkor21/$(basename "$f")"
    done
    python scripts/check_data.py "chat/data_angkor21/*.jsonl"
    python -u chat/train.py --base "$BASE" --data "chat/data_angkor21/*.jsonl" --out "$OUT" --targets attention \
      --epochs 2 "${TRAIN_ARGS[@]}"
  fi
  [ -f "$OUT/adapter_config.json" ] || { echo "❌ No trained adapter in $OUT"; exit 1; }
  echo "== Make the GGUF =="
  python -u scripts/export_gguf.py --base "$BASE" --adapter "$OUT" --name "$NAME" --llama-cpp "$ROOT/llama.cpp"
  echo "Next: put the VIRGO_LLAMA_MODEL line above in .env, with VIRGO_LLAMA_NAME=Angkor-2.1 (the name the website shows), restart the llama service (docker compose up -d llama),"
  echo "then score it: bash scripts/train_local.sh score"
} 2>&1 | tee "$LOG"
