#!/usr/bin/env bash
# Official RoboTwin 2.0 Evaluation Runner for JEPA-Flow-50 (Headless Vulkan + SAPIEN + MPLib, NO CuRobo).
# Runs 10 flagship bimanual tasks FIRST (Easy + Hard), then optionally scales to all 50 tasks!
# Usage:
#   bash scripts/run_eval.sh flagship   # 10 flagship tasks (Easy c2c + Hard c2r, 100 trials each)
#   bash scripts/run_eval.sh all50      # All 50 official RoboTwin 2.0 tasks
set -euo pipefail

MODE="${1:-flagship}"
WORK_DIR="/content/jepa_work"
RT_DIR="$WORK_DIR/RoboTwin"
CKPT_PATH="${2:-$WORK_DIR/checkpoints/ema_step_40000.pt}"

export PYTHONUNBUFFERED=1
export JEPA_FLOW_SRC="$WORK_DIR/src"
export JEPA_FLOW_CKPT="$CKPT_PATH"
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json

# 1. Setup SAPIEN + Headless Vulkan + MPLib + RoboTwin repo if needed
bash "$WORK_DIR/scripts/setup_eval_env.sh"

# 2. Download RoboTwin 2.0 simulation assets (embodiments, objects, textures) if missing
cd "$RT_DIR"
if [ ! -d "$RT_DIR/assets/embodiments" ] || [ ! -d "$RT_DIR/assets/objects" ]; then
  echo "[EVAL] Downloading official RoboTwin 2.0 SAPIEN assets..."
  if [ -f "$RT_DIR/script/_download_assets.sh" ]; then
    bash "$RT_DIR/script/_download_assets.sh" || true
  fi
  # Fallback direct HF download for core asset zips if script didn't fetch them
  python3 -c "
import os, subprocess
from huggingface_hub import hf_hub_download
os.makedirs('$RT_DIR/assets', exist_ok=True)
for fn in ['embodiments.zip', 'objects.zip', 'background_texture.zip']:
    target = os.path.join('$RT_DIR/assets', fn.replace('.zip', ''))
    if not os.path.exists(target):
        p = hf_hub_download(repo_id='TianxingChen/RoboTwin2.0', filename=fn, repo_type='dataset', local_dir='$WORK_DIR/hf_assets')
        subprocess.run(f'unzip -q -o \"{p}\" -d \"$RT_DIR/assets\"', shell=True, check=True)
        os.remove(p)
        print('Extracted asset:', fn, flush=True)
"
fi

# 3. Install our JEPA-Flow policy plugin into RoboTwin/policy/jepa_flow/
mkdir -p "$RT_DIR/policy/jepa_flow"
cp "$WORK_DIR/robotwin_plugin/deploy_policy.py" "$RT_DIR/policy/jepa_flow/deploy_policy.py"
cp "$WORK_DIR/robotwin_plugin/deploy_policy.yml" "$RT_DIR/policy/jepa_flow/deploy_policy.yml"

# 4. Build task list (10 flagship diverse bimanual tasks first!)
FLAGSHIP_TASKS=(
  handover_block
  stack_blocks_two
  beat_block_hammer
  open_laptop
  place_dual_shoes
  blocks_ranking_rgb
  place_empty_cup
  click_bell
  lift_pot
  grab_roller
)

if [ "$MODE" = "all50" ]; then
  # Discover all official tasks from envs/*.py, putting flagship tasks first
  ALL_TASKS=("${FLAGSHIP_TASKS[@]}")
  for f in "$RT_DIR"/envs/*.py; do
    t="$(basename "$f" .py)"
    case "$t" in
      _*|base_task|robot|camera|utils) continue ;;
    esac
    if [[ ! " ${ALL_TASKS[*]} " =~ " ${t} " ]]; then
      ALL_TASKS+=("$t")
    fi
  done
  TASKS=("${ALL_TASKS[@]}")
else
  TASKS=("${FLAGSHIP_TASKS[@]}")
fi

echo "5_EVAL_ROBOTWIN_${MODE}" > "$WORK_DIR/STAGE.txt"
echo "[EVAL] Evaluating ${#TASKS[@]} tasks (Easy demo_clean + Hard demo_randomized) with $CKPT_PATH"

for task in "${TASKS[@]}"; do
  for cfg in demo_clean demo_randomized; do
    # Skip if already completed (resumable!)
    if find "$RT_DIR/eval_result/$task/jepa_flow" -path "*${cfg}*" -name "_result.txt" 2>/dev/null | grep -q .; then
      echo "[EVAL] Skipping completed: $task / $cfg"
      continue
    fi
    echo "------------------------------------------------------------"
    echo "[$(date '+%F %T')] Running official RoboTwin 2.0 eval: task=$task | cfg=$cfg"
    echo "------------------------------------------------------------"
    python3 "$RT_DIR/script/eval_policy.py" \
      --config "$RT_DIR/policy/jepa_flow/deploy_policy.yml" \
      --overrides \
      --task_name "$task" \
      --task_config "$cfg" \
      --ckpt_setting "ema_step_40000" \
      --seed 0 \
      --policy_name "jepa_flow" \
      --ckpt_path "$CKPT_PATH" || echo "[EVAL] WARNING: $task/$cfg failed, continuing..."

    python3 "$WORK_DIR/src/summarize_eval.py" \
      --eval_root "$RT_DIR/eval_result" \
      --policy_name "jepa_flow" \
      --out_json "$WORK_DIR/eval_summary.json" \
      --out_md "$WORK_DIR/EVAL_LEADERBOARD.md" || true
  done
done

echo "5_EVAL_DONE" > "$WORK_DIR/STAGE.txt"
touch "$WORK_DIR/PIPELINE_DONE"
echo "[EVAL] ALL DONE! See $WORK_DIR/EVAL_LEADERBOARD.md"
