#!/usr/bin/env bash
# Resumable end-to-end Colab pipeline for JEPA-Flow-50 on RoboTwin 2.0 (All 50 Tasks).
# Designed to run detached inside Colab (via nohup) with zero LLM polling needed.
set -euo pipefail

WORK_DIR="/content/jepa_work"
CODE_DIR="$WORK_DIR/src"
DATA_DIR="$WORK_DIR/data/robotwin_v21"
CACHE_DIR="$WORK_DIR/cache_vjepa21"
CKPT_DIR="$WORK_DIR/checkpoints"
DRIVE_MIRROR="/content/drive/MyDrive/jepa_flow_robotwin"

mkdir -p "$WORK_DIR" "$DATA_DIR" "$CACHE_DIR" "$CKPT_DIR"
export PYTHONUNBUFFERED=1
export HF_HUB_ENABLE_HF_TRANSFER=1

set_stage() {
  echo "$1" > "$WORK_DIR/STAGE.txt"
  echo "============================================================"
  echo "[$(date '+%F %T')] STAGE: $1"
  echo "============================================================"
}

# Stage 1: Install fast deps
set_stage "1_INSTALL_DEPS"
pip install -q --upgrade huggingface_hub hf_transfer pyarrow transformers timm av decord einops sentencepiece protobuf || \
  pip install -q huggingface_hub pyarrow transformers timm av einops sentencepiece protobuf

# Stage 2: Download official RoboTwin 2.0 LeRobot v2.1 (all 50 tasks x 50 clean demos = 2.4GB)
set_stage "2_DOWNLOAD_DATA"
ZIP_PATH="$WORK_DIR/RoboTwin_lerobot_v21.zip"
if [ ! -f "$DATA_DIR/.unzipped" ]; then
  if [ ! -f "$ZIP_PATH" ]; then
    python3 -c "
from huggingface_hub import hf_hub_download
p = hf_hub_download(
    repo_id='TianxingChen/RoboTwin2.0',
    filename='lerobot_dataset/RoboTwin_lerobot_v21.zip',
    repo_type='dataset',
    local_dir='$WORK_DIR/hf_dl',
)
import shutil; shutil.move(p, '$ZIP_PATH')
print('Downloaded:', '$ZIP_PATH')
"
  fi
  unzip -q -o "$ZIP_PATH" -d "$DATA_DIR"
  rm -f "$ZIP_PATH"
  touch "$DATA_DIR/.unzipped"
fi
echo "[DATA] Ready at $DATA_DIR"

# Stage 3: Pre-extract frozen V-JEPA 2 ViT-L dense multi-view tokens (resumable!)
set_stage "3_EXTRACT_VJEPA2_FEATURES"
if [ ! -f "$CACHE_DIR/meta.pt" ]; then
  python3 "$CODE_DIR/extract_features.py" \
    --data_dir "$DATA_DIR" \
    --cache_dir "$CACHE_DIR" \
    --variant "facebook/vjepa2-vitl-fpc64-256" \
    --img_size 256 \
    --batch_size 64 \
    --dt_tubelet 2
fi

# Stage 4: Train JEPA-Flow-50 (12L DiT Flow Matching + FLARE, all 50 tasks, 40k steps)
set_stage "4_TRAIN_JEPA_FLOW_50"
MIRROR_ARG=""
if [ -d "/content/drive/MyDrive" ]; then
  MIRROR_ARG="--mirror_dir $DRIVE_MIRROR"
fi
python3 "$CODE_DIR/train.py" \
  --cache_dir "$CACHE_DIR" \
  --out_dir "$CKPT_DIR" \
  $MIRROR_ARG \
  --steps 40000 \
  --batch_size 256 \
  --lr 3e-4 \
  --warmup_steps 1000 \
  --flare_weight 0.2 \
  --save_every 5000

set_stage "4_TRAIN_DONE"
echo "[$(date '+%F %T')] Training finished! Checkpoint ready at $CKPT_DIR/ema_step_40000.pt"
touch "$WORK_DIR/TRAIN_DONE"
