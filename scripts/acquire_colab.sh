#!/usr/bin/env bash
# Zero-token local Colab GPU acquirer.
# Cycles through A100 -> G4 (RTX PRO 6000 Blackwell) -> H100 until one allocates.
# Exits 0 immediately once the session is ready, waking up the agent or caller automatically.

set -u
SESSION="${1:-jepa-flow}"
GPUS=("A100" "G4" "H100")
RETRY_DELAY=20
MAX_ROUNDS=30

# First check if session already exists and responds
if colab exec -s "$SESSION" "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader" 2>/dev/null; then
  echo "[ACQUIRE] Session '$SESSION' is already alive and ready!"
  exit 0
fi

for ((round=1; round<=MAX_ROUNDS; round++)); do
  for gpu in "${GPUS[@]}"; do
    echo "[$(date '+%F %T')] Round $round/$MAX_ROUNDS: requesting $gpu for session '$SESSION'..."
    if colab start -s "$SESSION" --gpu "$gpu"; then
      echo "[$(date '+%F %T')] SUCCESS! Acquired $gpu on session '$SESSION'."
      colab exec -s "$SESSION" "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && free -h | grep Mem && df -h /content | tail -n 1" || true
      exit 0
    fi
    echo "[$(date '+%F %T')] $gpu unavailable, trying next in 5s..."
    sleep 5
  done
  echo "[$(date '+%F %T')] All GPUs busy this round; sleeping ${RETRY_DELAY}s..."
  sleep "$RETRY_DELAY"
done

echo "[ACQUIRE] Failed after $MAX_ROUNDS rounds."
exit 1
