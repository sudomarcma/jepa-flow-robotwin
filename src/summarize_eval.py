import os
import re
import glob
import json
import argparse

OFFICIAL_BASELINES = {
    "DP (2D Diffusion)": {"easy": 28.0, "hard": 0.6, "params": "~100M (scratch)"},
    "ACT (Chunking)": {"easy": 29.7, "hard": 1.7, "params": "~80M (scratch)"},
    "DP3 (3D PointCloud)": {"easy": 55.2, "hard": 5.0, "params": "~100M (scratch)"},
    "RDT-1B (VLA)": {"easy": 34.5, "hard": 13.7, "params": "1.2B (pretrained)"},
    "pi0 (VLA Flow)": {"easy": 46.4, "hard": 16.3, "params": "3.0B (pretrained)"},
}


def parse_result_file(path: str) -> float | None:
    txt = open(path, "r", errors="ignore").read().strip()
    if not txt:
        return None
    # RoboTwin _result.txt typically stores success rate as float (0..1 or 0..100) on last non-empty line
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    for ln in reversed(lines):
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*%?", ln)
        if m:
            val = float(m.group(1))
            return val * 100.0 if val <= 1.0 else val
    return None


def main():
    parser = argparse.ArgumentParser(description="Aggregate RoboTwin 2.0 eval results for JEPA-Flow-50")
    parser.add_argument("--eval_root", type=str, default="/content/jepa_work/RoboTwin/eval_result")
    parser.add_argument("--policy_name", type=str, default="jepa_flow")
    parser.add_argument("--out_json", type=str, default="/content/jepa_work/eval_summary.json")
    parser.add_argument("--out_md", type=str, default="/content/jepa_work/EVAL_LEADERBOARD.md")
    args = parser.parse_args()

    results = {}  # task -> {"easy": pct, "hard": pct}
    pattern = os.path.join(args.eval_root, "*", args.policy_name, "**", "_result.txt")
    for fp in sorted(glob.glob(pattern, recursive=True)):
        rel = os.path.relpath(fp, args.eval_root)
        parts = rel.split(os.sep)
        task = parts[0]
        setting = "hard" if "random" in rel.lower() else "easy"
        val = parse_result_file(fp)
        if val is None:
            continue
        results.setdefault(task, {})[setting] = round(val, 2)

    easy_vals = [v["easy"] for v in results.values() if "easy" in v]
    hard_vals = [v["hard"] for v in results.values() if "hard" in v]
    easy_mean = round(sum(easy_vals) / len(easy_vals), 2) if easy_vals else None
    hard_mean = round(sum(hard_vals) / len(hard_vals), 2) if hard_vals else None

    summary = {
        "policy": "JEPA-Flow-50 (V-JEPA2-L + Flan-T5 + DiT-Flow + FLARE)",
        "tasks_evaluated_easy": len(easy_vals),
        "tasks_evaluated_hard": len(hard_vals),
        "easy_mean_sr": easy_mean,
        "hard_mean_sr": hard_mean,
        "per_task": results,
        "official_50task_baselines": OFFICIAL_BASELINES,
    }
    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2)

    md = [
        "# JEPA-Flow-50 vs. RoboTwin 2.0 Official Leaderboard",
        "",
        f"- **Evaluated Tasks**: Easy = `{len(easy_vals)}` tasks, Hard = `{len(hard_vals)}` tasks (100 trials/task)",
        f"- **JEPA-Flow-50 Mean SR**: Easy = **`{easy_mean}%`** | Hard = **`{hard_mean}%`**",
        "",
        "## Headline Comparison (50 Clean Demos → Easy `c2c` & Hard `c2r`)",
        "",
        "| Model | Scale | Easy (`clean2clean`) | Hard (`clean2random`) |",
        "| :--- | :--- | :---: | :---: |",
    ]
    for name, b in OFFICIAL_BASELINES.items():
        md.append(f"| {name} | {b['params']} | {b['easy']:.1f}% | {b['hard']:.1f}% |")
    md.append(
        f"| **JEPA-Flow-50 (Ours)** | **507M (93M trainable)** | **{easy_mean}%** ({len(easy_vals)}t) | **{hard_mean}%** ({len(hard_vals)}t) |"
    )
    md += [
        "",
        "## Per-Task Breakdown",
        "",
        "| Task | Easy (`c2c`) | Hard (`c2r`) |",
        "| :--- | :---: | :---: |",
    ]
    for task in sorted(results.keys()):
        e = results[task].get("easy", "—")
        h = results[task].get("hard", "—")
        md.append(f"| `{task}` | {e}% | {h}% |")

    with open(args.out_md, "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"[SUMMARY] Wrote {args.out_json} & {args.out_md} (Easy={easy_mean}% [{len(easy_vals)}t], Hard={hard_mean}% [{len(hard_vals)}t])", flush=True)


if __name__ == "__main__":
    main()
