import os, glob, subprocess
try:
    gpu = subprocess.check_output(
        "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader",
        shell=True, text=True
    ).strip()
except Exception:
    gpu = "NO_GPU"
print("GPU:", gpu)
stage_p = "/content/jepa_work/STAGE.txt"
stage = open(stage_p).read().strip() if os.path.exists(stage_p) else "INIT"
print("STAGE:", stage)

if stage.startswith("5_EVAL") or stage.startswith("6_"):
    print("--- EVAL LOG TAILS ---")
    for lp in sorted(glob.glob("/content/jepa_work/eval_logs/*.log")):
        name = os.path.basename(lp)
        lines = [ln for ln in open(lp, errors="ignore").read().splitlines() if ln.strip() and "step:" not in ln]
        tail = lines[-1] if lines else "(starting)"
        print(f"  {name}: {tail}")
else:
    log_p = "/content/jepa_work/pipeline.log"
    if os.path.exists(log_p):
        lines = open(log_p, errors="ignore").read().splitlines()
        print("--- LOG TAIL ---")
        for ln in lines[-5:]:
            print(ln)

if os.path.exists("/content/jepa_work/TRAIN_DONE"):
    print("__TRAIN_DONE__")
if os.path.exists("/content/jepa_work/EVAL10_ALL_DONE"):
    print("__EVAL10_ALL_DONE__")
if os.path.exists("/content/jepa_work/PIPELINE_DONE"):
    print("__PIPELINE_DONE__")
