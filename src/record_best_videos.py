import os
import sys
import json
import glob
import argparse
import subprocess
from pathlib import Path
import numpy as np
import yaml

ROBOTWIN_ROOT = Path("/content/jepa_work/RoboTwin")
JEPA_SRC = Path("/content/jepa_work/src")
for p in (str(ROBOTWIN_ROOT), str(ROBOTWIN_ROOT / "scripts"), str(ROBOTWIN_ROOT / "description" / "utils"), str(JEPA_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.chdir(str(ROBOTWIN_ROOT))

import eval_policy_xpolicylab as rt_eval
from eval_robotwin import infer_episode_info, extract_obs_14d
from policy_wrapper import JEPAFlowRuntimePolicy


def record_seed(
    policy: JEPAFlowRuntimePolicy,
    task_name: str,
    task_config: str,
    seed: int,
    out_mp4: Path,
):
    usr_args = {
        "task_name": task_name,
        "task_config": task_config,
        "ckpt_setting": "ema_step_40000",
        "policy_name": "jepa_flow",
        "seed": 0,
    }
    args, _ = rt_eval.load_task_args(usr_args)
    instruction_type = rt_eval.resolve_eval_instruction(usr_args, args)
    args["eval_instruction"] = instruction_type
    args["eval_mode"] = True
    args["eval_video_log"] = True
    args["eval_video_save_dir"] = out_mp4.parent
    args["render_freq"] = 0

    with open(ROBOTWIN_ROOT / "env_cfg" / "task_config" / "_eval_step_limit.yml") as f:
        step_lim = int(yaml.safe_load(f).get(task_name, 400))

    cam_cfg = rt_eval.get_camera_config(args["camera"]["head_camera_type"])
    video_size = f"{cam_cfg['w']}x{cam_cfg['h']}"

    task_env = rt_eval.class_decorator(task_name)
    task_env.step_lim = step_lim
    task_env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)

    episode_info = infer_episode_info(task_env, task_name)
    instruction = rt_eval.build_instruction(args, episode_info, instruction_type, 10, seed)
    task_env.set_instruction(instruction=instruction)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", video_size, "-framerate", "15", "-i", "-",
            "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", "20", str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    task_env._set_eval_video_ffmpeg(ffmpeg)

    policy.reset()
    steps = 0
    succ = False
    while not rt_eval.is_episode_end(task_env):
        obs = task_env.get_obs()
        h_rgb, l_rgb, r_rgb, s_14d = extract_obs_14d(obs)
        action = policy.act(h_rgb, l_rgb, r_rgb, s_14d, instruction)
        task_env.take_action(action, action_type="qpos")
        steps += 1
        if task_env.eval_success:
            succ = True
            break

    task_env._del_eval_video_ffmpeg()
    task_env.close_env(clear_cache=True)
    print(f"[VIDEO] {task_name}/{task_config} seed={seed} -> {'PASS' if succ else 'FAIL'} ({steps} st) saved {out_mp4}", flush=True)
    return succ, steps


def main():
    parser = argparse.ArgumentParser(description="Replay and record the best (fastest PASS) run of each evaluated task")
    parser.add_argument("--eval_dir", type=str, default="/content/jepa_work/eval_flagship10")
    parser.add_argument("--ckpt", type=str, default="/content/jepa_work/checkpoints/ema_step_40000.pt")
    parser.add_argument("--out_dir", type=str, default="/content/jepa_work/best_videos")
    args = parser.parse_args()

    policy = JEPAFlowRuntimePolicy(ckpt_path=args.ckpt, device="cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for rj in sorted(glob.glob(f"{args.eval_dir}/*/*/result.json")):
        d = json.load(open(rj))
        task, cfg = d["task"], d["config"]
        eps = d.get("episodes", [])
        if not eps:
            continue
        passed = [e for e in eps if e.get("success")]
        best = min(passed, key=lambda e: e["steps"]) if passed else eps[0]
        tag = "best_pass" if passed else "sample_fail"
        mp4 = out_dir / f"{task}__{cfg}__{tag}_seed{best['seed']}.mp4"
        if mp4.exists():
            continue
        record_seed(policy, task, cfg, int(best["seed"]), mp4)


if __name__ == "__main__":
    main()
