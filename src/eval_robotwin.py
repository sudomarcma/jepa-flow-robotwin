import os
import sys
import json
import time
import random
import argparse
import traceback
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
from envs.utils.create_actor import UnStableError
from policy_wrapper import JEPAFlowRuntimePolicy


def _arm_for_actor(env, attr_name: str, default: str = "left") -> str:
    obj = getattr(env, attr_name, None)
    if obj is None:
        return default
    try:
        x = float(obj.get_pose().p[0])
        return "left" if x < 0 else "right"
    except Exception:
        return default


def infer_episode_info(task_env, task_name: str) -> dict:
    """
    Build exact RoboTwin 2.0 `episode_info["info"]` directly from live spawned actors
    so `generate_episode_descriptions` produces 100% verbatim official `seen`/`unseen`
    language instructions without needing CuRobo `play_once()`.
    """
    info = {}
    if task_name == "handover_block":
        info = {}
    elif task_name == "beat_block_hammer":
        info = {"{A}": "020_hammer/base0", "{a}": _arm_for_actor(task_env, "block", "right")}
    elif task_name == "click_bell":
        bid = getattr(task_env, "bell_id", 0)
        info = {"{A}": f"050_bell/base{bid}", "{a}": _arm_for_actor(task_env, "bell", "left")}
    elif task_name == "lift_pot":
        mname = getattr(task_env, "model_name", "060_kitchenpot")
        mid = getattr(task_env, "model_id", 0)
        info = {"{A}": f"{mname}/base{mid}"}
    elif task_name == "grab_roller":
        mid = getattr(task_env, "model_id", 0)
        info = {"{A}": f"102_roller/base{mid}"}
    elif task_name == "place_empty_cup":
        info = {"{A}": "021_cup/base0", "{B}": "019_coaster/base0"}
    elif task_name == "place_dual_shoes":
        sid = getattr(task_env, "shoe_id", 0)
        info = {"{A}": f"041_shoe/base{sid}", "{B}": "007_shoe-box/base0"}
    elif task_name == "open_laptop":
        mname = getattr(task_env, "model_name", "015_laptop")
        mid = getattr(task_env, "model_id", 0)
        info = {"{A}": f"{mname}/base{mid}", "{a}": _arm_for_actor(task_env, "laptop", "right")}
    elif task_name == "stack_blocks_two":
        info = {
            "{A}": "red block",
            "{B}": "green block",
            "{a}": _arm_for_actor(task_env, "block1", "left"),
            "{b}": _arm_for_actor(task_env, "block2", "right"),
        }
    elif task_name == "blocks_ranking_rgb":
        info = {
            "{A}": "red block",
            "{B}": "green block",
            "{C}": "blue block",
            "{a}": _arm_for_actor(task_env, "block1", "left"),
            "{b}": _arm_for_actor(task_env, "block2", "left"),
            "{c}": _arm_for_actor(task_env, "block3", "right"),
        }
    else:
        # Generic fallback for remaining tasks
        mname = getattr(task_env, "model_name", None)
        mid = getattr(task_env, "model_id", 0)
        if mname:
            info["{A}"] = f"{mname}/base{mid}"
    return {"info": info}


def extract_obs_14d(obs: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cams = obs.get("observation", obs)
    head_rgb = cams["head_camera"]["rgb"]
    left_rgb = cams["left_camera"]["rgb"]
    right_rgb = cams["right_camera"]["rgb"]
    if "joint_action" in obs and "vector" in obs["joint_action"]:
        state = np.asarray(obs["joint_action"]["vector"], dtype=np.float32)
    elif "joint_action" in obs and "left_arm" in obs["joint_action"]:
        ja = obs["joint_action"]
        state = np.concatenate([
            np.asarray(ja["left_arm"], dtype=np.float32),
            np.atleast_1d(np.asarray(ja["left_gripper"], dtype=np.float32)),
            np.asarray(ja["right_arm"], dtype=np.float32),
            np.atleast_1d(np.asarray(ja["right_gripper"], dtype=np.float32)),
        ])
    else:
        state = np.asarray(obs["qpos"], dtype=np.float32)
    return head_rgb, left_rgb, right_rgb, state


def fast_joint_state_14d(task_env) -> np.ndarray:
    """Zero-render 14-DoF proprioception read directly from SAPIEN robot articulation."""
    lj = task_env.robot.get_left_arm_jointState()
    rj = task_env.robot.get_right_arm_jointState()
    return np.asarray(list(lj) + list(rj), dtype=np.float32)


def eval_single_task(
    policy: JEPAFlowRuntimePolicy,
    task_name: str,
    task_config: str,
    test_num: int,
    seed: int,
    save_videos: int,
    out_dir: Path,
) -> dict:
    usr_args = {
        "task_name": task_name,
        "task_config": task_config,
        "ckpt_setting": "ema_step_40000",
        "policy_name": "jepa_flow",
        "seed": seed,
    }
    args, embodiment_name = rt_eval.load_task_args(usr_args)
    instruction_type = rt_eval.resolve_eval_instruction(usr_args, args)
    args["eval_instruction"] = instruction_type
    args["eval_mode"] = True
    args["eval_video_log"] = (save_videos > 0)

    step_lim_path = ROBOTWIN_ROOT / "env_cfg" / "task_config" / "_eval_step_limit.yml"
    with open(step_lim_path, "r") as f:
        step_limits = yaml.safe_load(f)
    step_lim = int(step_limits.get(task_name, 400))

    task_dir = out_dir / task_name / task_config
    task_dir.mkdir(parents=True, exist_ok=True)
    args["eval_video_save_dir"] = task_dir

    cam_cfg = rt_eval.get_camera_config(args["camera"]["head_camera_type"])
    video_size = f"{cam_cfg['w']}x{cam_cfg['h']}"

    task_env = rt_eval.class_decorator(task_name)
    task_env.step_lim = step_lim
    clear_cache_freq = int(args.get("clear_cache_freq", 5))

    st_seed = 100000 * (1 + seed)
    now_seed = st_seed
    now_id = 0
    done_eps = 0
    suc_num = 0
    t0 = time.time()
    max_attempts = max(test_num * 20, 40)
    attempts = 0
    ep_logs = []

    print(f"\n=== [EVAL] task={task_name} | cfg={task_config} ({instruction_type}) | trials={test_num} | step_lim={step_lim} ===", flush=True)

    while done_eps < test_num and attempts < max_attempts:
        attempts += 1
        try:
            args["render_freq"] = 0
            task_env.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
        except UnStableError:
            rt_eval.safe_close_env(task_env)
            now_seed += 1
            continue
        except Exception as e:
            rt_eval.safe_close_env(task_env)
            print(f"[EVAL] setup_demo skip seed={now_seed}: {type(e).__name__}: {e}", flush=True)
            now_seed += 1
            continue

        episode_info = infer_episode_info(task_env, task_name)
        instruction = rt_eval.build_instruction(args, episode_info, instruction_type, test_num, now_seed)
        task_env.set_instruction(instruction=instruction)

        record_vid = (done_eps < save_videos) and (getattr(task_env, "eval_video_path", None) is not None)
        if record_vid:
            vid_file = str(task_dir / f"ep_{done_eps:03d}_seed{now_seed}.mp4")
            ffmpeg = subprocess.Popen(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "rawvideo", "-pixel_format", "rgb24",
                    "-video_size", video_size, "-framerate", "15", "-i", "-",
                    "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", "23", vid_file,
                ],
                stdin=subprocess.PIPE,
            )
            task_env._set_eval_video_ffmpeg(ffmpeg)
        else:
            task_env.eval_video_path = None

        policy.reset()
        succ = False
        steps_taken = 0
        ep_t0 = time.time()
        dt_t = policy.dt_tubelet

        try:
            while not rt_eval.is_episode_end(task_env):
                # Render cameras ONLY when needed:
                #   - when action queue is empty (need I_t to solve ODE chunk)
                #   - when len(queue) == dt_t (need I_{t-dt} for V-JEPA 2 temporal tubelet)
                #   - when recording video (take_action needs now_obs head frame)
                q_len = len(policy._action_queue)
                need_render = (q_len == 0) or (q_len == dt_t) or record_vid

                if need_render:
                    obs = task_env.get_obs()
                    h_rgb, l_rgb, r_rgb, s_14d = extract_obs_14d(obs)
                    action = policy.act(h_rgb, l_rgb, r_rgb, s_14d, instruction)
                else:
                    # Fast path: pop queued action + keep prev_state fresh for exact dq_t (0 Vulkan render cost!)
                    s_14d = fast_joint_state_14d(task_env)
                    policy._prev_state = policy._prev_state if policy._prev_state is not None else None
                    import torch
                    policy._prev_state = torch.as_tensor(s_14d, dtype=torch.float32, device=policy.device)
                    action = policy._action_queue.popleft()

                task_env.take_action(action, action_type="qpos")
                steps_taken += 1
                if task_env.eval_success:
                    succ = True
                    break
        except Exception as e:
            print(f"[EVAL] Rollout exception seed={now_seed}: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()

        if record_vid:
            task_env._del_eval_video_ffmpeg()

        done_eps += 1
        now_id += 1
        if succ:
            suc_num += 1
        ep_sec = time.time() - ep_t0
        ep_logs.append({
            "ep": done_eps, "seed": now_seed, "success": succ,
            "steps": steps_taken, "sec": round(ep_sec, 1), "instruction": instruction,
        })

        task_env.close_env(clear_cache=(done_eps % clear_cache_freq == 0))
        sr = 100.0 * suc_num / done_eps
        elapsed = (time.time() - t0) / 60.0
        print(
            f"  [{task_name} | {task_config}] ep {done_eps:3d}/{test_num} | "
            f"{'PASS' if succ else 'FAIL'} ({steps_taken:3d} st, {ep_sec:4.1f}s) | "
            f"SR={suc_num}/{done_eps} ({sr:.1f}%) | {elapsed:.1f}m | instr='{instruction[:65]}'",
            flush=True,
        )
        now_seed += 1

    sr_pct = round(100.0 * suc_num / max(done_eps, 1), 2)
    res = {
        "task": task_name,
        "config": task_config,
        "instruction_type": instruction_type,
        "trials": done_eps,
        "successes": suc_num,
        "success_rate": sr_pct,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "episodes": ep_logs,
    }
    with open(task_dir / "result.json", "w") as f:
        json.dump(res, f, indent=2)
    with open(task_dir / "_result.txt", "w") as f:
        f.write(f"Task: {task_name}\nConfig: {task_config}\nInstruction: {instruction_type}\n{suc_num / max(done_eps, 1):.6f}\n")
    print(f">>> FINISHED {task_name} ({task_config}): {suc_num}/{done_eps} = {sr_pct:.2f}% in {res['elapsed_min']:.1f}m", flush=True)
    return res


def main():
    parser = argparse.ArgumentParser(description="Official RoboTwin 2.0 In-Process Evaluator for JEPA-Flow-50")
    parser.add_argument("--ckpt", type=str, default="/content/jepa_work/checkpoints/ema_step_40000.pt")
    parser.add_argument("--tasks", type=str, default="handover_block", help="Comma-separated tasks, 'flagship', or 'all50'")
    parser.add_argument("--configs", type=str, default="demo_clean,demo_randomized")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exec_steps", type=int, default=8)
    parser.add_argument("--ode_steps", type=int, default=10)
    parser.add_argument("--cfg_scale", type=float, default=1.5)
    parser.add_argument("--save_videos", type=int, default=2)
    parser.add_argument("--out_dir", type=str, default="/content/jepa_work/eval_results")
    args = parser.parse_args()

    flagship = [
        "handover_block", "stack_blocks_two", "beat_block_hammer", "open_laptop", "place_dual_shoes",
        "blocks_ranking_rgb", "place_empty_cup", "click_bell", "lift_pot", "grab_roller",
    ]
    if args.tasks == "flagship":
        task_list = flagship
    elif args.tasks == "all50":
        with open(ROBOTWIN_ROOT / "env_cfg" / "eval" / "all_tasks.yml") as f:
            all_t = yaml.safe_load(f)["tasks"]
        task_list = flagship + [t for t in all_t if t not in flagship]
    else:
        task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    policy = JEPAFlowRuntimePolicy(
        ckpt_path=args.ckpt,
        variant="facebook/vjepa2-vitl-fpc64-256",
        img_size=256,
        dt_tubelet=2,
        exec_steps=args.exec_steps,
        ode_steps=args.ode_steps,
        cfg_scale=args.cfg_scale,
        device="cuda",
    )

    summary_path = out_dir / "summary.json"
    summary = json.load(open(summary_path)) if summary_path.exists() else {}

    for task in task_list:
        for cfg in configs:
            res_file = out_dir / task / cfg / "result.json"
            if res_file.exists():
                prev = json.load(open(res_file))
                if prev.get("trials", 0) >= args.trials:
                    print(f"[EVAL] Skipping completed {task}/{cfg} ({prev['success_rate']}%)", flush=True)
                    summary.setdefault(task, {})[cfg] = prev["success_rate"]
                    continue
            res = eval_single_task(
                policy=policy,
                task_name=task,
                task_config=cfg,
                test_num=args.trials,
                seed=args.seed,
                save_videos=args.save_videos,
                out_dir=out_dir,
            )
            summary.setdefault(task, {})[cfg] = res["success_rate"]
            with open(summary_path, "w") as f:
                json.dump(summary, f, indent=2)

    easy_s = [v["demo_clean"] for v in summary.values() if "demo_clean" in v]
    hard_s = [v["demo_randomized"] for v in summary.values() if "demo_randomized" in v]
    print("\n================ FINAL SUMMARY ================", flush=True)
    if easy_s:
        print(f"Easy (demo_clean)      mean over {len(easy_s):2d} tasks: {np.mean(easy_s):.2f}%", flush=True)
    if hard_s:
        print(f"Hard (demo_randomized) mean over {len(hard_s):2d} tasks: {np.mean(hard_s):.2f}%", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
