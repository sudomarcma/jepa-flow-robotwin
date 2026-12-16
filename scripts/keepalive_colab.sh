#!/usr/bin/env bash
# Zero-token local Colab keepalive + status logger (with hard per-command timeout so it NEVER hangs).
# Monitor:
#   tail -f colab_monitor.log
# Stop:
#   kill $(cat colab_keepalive.pid)

SESSION="${1:-jepa-flow}"
INTERVAL="${2:-360}"   # 6 minutes
DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_FILE="$DIR/colab_monitor.log"
PID_FILE="$DIR/colab_keepalive.pid"
PING_PY="$DIR/scripts/ping_status.py"

run_with_timeout() {
  local secs="$1"
  shift
  perl -e 'alarm shift; exec @ARGV' "$secs" "$@"
}

echo $$ > "$PID_FILE"
echo "[$(date '+%F %T')] Zero-token keepalive restarted for session='$SESSION' every ${INTERVAL}s (PID=$$)" >> "$LOG_FILE"

while true; do
  TS="$(date '+%F %T')"
  OUT=$(run_with_timeout 75 colab exec -s "$SESSION" --timeout 45 -f "$PING_PY" 2>&1)
  RC=$?

  {
    echo "=========================================="
    echo "[$TS] ping rc=$RC"
    echo "$OUT"
  } >> "$LOG_FILE"

  if echo "$OUT" | grep -q "__TRAIN_DONE__" && [ ! -f "$DIR/.train_notified" ]; then
    mkdir -p "$DIR/checkpoints"
    run_with_timeout 180 colab download -s "$SESSION" /content/jepa_work/checkpoints/train_history.json "$DIR/checkpoints/train_history.json" >/dev/null 2>&1 || true
    run_with_timeout 300 colab download -s "$SESSION" /content/jepa_work/checkpoints/ema_step_40000.pt "$DIR/checkpoints/ema_step_40000.pt" >/dev/null 2>&1 || true
    touch "$DIR/.train_notified"
    osascript -e 'display notification "JEPA-Flow-50 (40k steps) finished & backed up! Ready for RoboTwin 2.0 eval." with title "Colab A100 Done"' 2>/dev/null || true
    echo "[$TS] TRAINING DONE & BACKED UP TO $DIR/checkpoints/ema_step_40000.pt" >> "$LOG_FILE"
  fi

  if echo "$OUT" | grep -q "__EVAL10_ALL_DONE__" && [ ! -f "$DIR/.eval10_notified" ]; then
    touch "$DIR/.eval10_notified"
    osascript -e 'display notification "All 10 RoboTwin 2.0 tasks + Best Videos DONE!" with title "JEPA-Flow-50 Eval Done"' 2>/dev/null || true
    echo "[$TS] ALL 10 TASKS + BEST VIDEOS COMPLETED!" >> "$LOG_FILE"
  fi

  if echo "$OUT" | grep -q "__PIPELINE_DONE__"; then
    echo "[$TS] Pipeline completed! Exiting keepalive cleanly." >> "$LOG_FILE"
    rm -f "$PID_FILE"
    exit 0
  fi

  if [ $RC -ne 0 ] && ! colab sessions 2>/dev/null | grep -q "$SESSION"; then
    echo "[$TS] Session '$SESSION' confirmed absent from colab sessions. Exiting keepalive." >> "$LOG_FILE"
    rm -f "$PID_FILE"
    exit 1
  fi

  sleep "$INTERVAL"
done
