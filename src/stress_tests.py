import os
import sys
import json
import time
import argparse
import subprocess
from pathlib import Path
import numpy as np
import torch
import cv2
import yaml

ROBOTWIN_ROOT = Path("/content/jepa_work/RoboTwin")
JEPA_SRC = Path("/content/jepa_work/src")
for p in (str(ROBOTWIN_ROOT), str(ROBOTWIN_ROOT / "scripts"), str(ROBOTWIN_ROOT / "description" / "utils"), str(JEPA_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.chdir(str(ROBOTWIN_ROOT))

import eval_policy_xpolicylab as rt_eval
from eval_robotwin import extract_obs_14d
from policy_wrapper import JEPAFlowRuntimePolicy


def draw_hud(rgb: np.ndarray, line1: str, line2: str, color=(255, 255, 255), bar_col=(15, 23, 42)) -> np.ndarray:
    img = rgb.copy()
    H, W = img.shape[:2]
    cv2.rectangle(img, (0, 0), (W, 34), bar_col, -1)
    cv2.putText(img, line1[:46], (6, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1, cv2.LINE_AA)
    cv2.putText(img, line2[:48], (6, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (203, 213, 225), 1, cv2.LINE_AA)
    return img


def write_mp4(frames_rgb: list[np.ndarray], out_path: Path, fps: int = 15):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    H, W = frames_rgb[0].shape[:2]
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{W}x{H}", "-framerate", str(fps), "-i", "-",
            "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", "20", str(out_path),
        ],
        stdin=subprocess.PIPE,
    )
    for fr in frames_rgb:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()


def make_side_by_side(clips: list[list[np.ndarray]]) -> list[np.ndarray]:
    max_len = max(len(c) for c in clips)
    out = []
    for i in range(max_len):
        row = [c[min(i, len(c) - 1)] for c in clips]
        out.append(np.concatenate(row, axis=1))
    return out


def compute_kinematics(qpos_traj: np.ndarray, eef_traj: np.ndarray, fps: float = 15.0) -> dict:
    """Compute exact 3D EEF linear speed (cm/s), joint angular speed (rad/s), and trajectory jerk."""
    dt = 1.0 / fps
    # EEF: [T, 6] (left_xyz + right_xyz) -> compute active-arm max speed & combined speed
    if len(eef_traj) < 4:
        return {"eef_speed_cm_s": 0.0, "eef_jerk": 0.0, "joint_speed_rad_s": 0.0, "joint_jerk": 0.0}
    dl = np.diff(eef_traj[:, :3], axis=0) / dt
    dr = np.diff(eef_traj[:, 3:6], axis=0) / dt
    vl = np.linalg.norm(dl, axis=-1)
    vr = np.linalg.norm(dr, axis=-1)
    v_active = np.maximum(vl, vr) * 100.0  # cm/s

    # 3D EEF jerk (m/s^3)
    al = np.diff(dl, axis=0) / dt
    ar = np.diff(dr, axis=0) / dt
    jl = np.linalg.norm(np.diff(al, axis=0) / dt, axis=-1)
    jr = np.linalg.norm(np.diff(ar, axis=0) / dt, axis=-1)
    eef_jerk = float(np.mean(np.maximum(jl, jr)))

    # 14-DoF joint speed & jerk (arm joints only, exclude grippers [6, 13])
    arm_idx = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    dq = np.diff(qpos_traj[:, arm_idx], axis=0) / dt
    ddq = np.diff(dq, axis=0) / dt
    dddq = np.diff(ddq, axis=0) / dt
    return {
        "eef_speed_cm_s": round(float(np.mean(v_active)), 3),
        "eef_peak_cm_s": round(float(np.max(v_active)), 3),
        "eef_jerk": round(eef_jerk, 3),
        "joint_speed_rad_s": round(float(np.mean(np.linalg.norm(dq, axis=-1))), 4),
        "joint_jerk": round(float(np.mean(np.linalg.norm(dddq, axis=-1))), 3),
    }


def get_eef_6d(task_env) -> np.ndarray:
    try:
        lp = np.asarray(task_env.robot.get_left_tcp_pose()[:3], dtype=np.float32)
        rp = np.asarray(task_env.robot.get_right_tcp_pose()[:3], dtype=np.float32)
        return np.concatenate([lp, rp])
    except Exception:
        return np.zeros(6, dtype=np.float32)


def run_controlled_episode(
    policy: JEPAFlowRuntimePolicy,
    task_name: str,
    task_config: str,
    seed: int,
    instruction_fn,
    label_fn,
    max_steps: int,
    torch_seed: int = 1234,
) -> dict:
    """
    Runs a deterministic-noise rollout (fixed torch_seed) on an identical initial scene (seed)
    so any trajectory divergence is 100% causally attributable to the language instruction!
    """
    usr_args = {
        "task_name": task_name,
        "task_config": task_config,
        "ckpt_setting": "ema_step_40000",
        "policy_name": "jepa_flow",
        "seed": 0,
    }
    args, _ = rt_eval.load_task_args(usr_args)
    args["eval_mode"] = True
    args["eval_video_log"] = False
    args["render_freq"] = 0

    task_env = rt_eval.class_decorator(task_name)
    task_env.step_lim = max_steps
    task_env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)

    torch.manual_seed(torch_seed)
    torch.cuda.manual_seed_all(torch_seed)
    policy.reset()

    frames = []
    qpos_list = []
    eef_list = []
    succ = False

    for step in range(max_steps):
        instr = instruction_fn(step)
        obs = task_env.get_obs()
        h_rgb, l_rgb, r_rgb, s_14d = extract_obs_14d(obs)
        eef = get_eef_6d(task_env)
        qpos_list.append(s_14d.copy())
        eef_list.append(eef.copy())

        l1, l2, col, bcol = label_fn(step, instr, succ)
        frames.append(draw_hud(h_rgb, l1, l2, color=col, bar_col=bcol))

        # Force immediate replan at an in-flight switch boundary
        if step > 0 and instruction_fn(step) != instruction_fn(step - 1):
            policy._action_queue.clear()

        action = policy.act(h_rgb, l_rgb, r_rgb, s_14d, instr)
        task_env.take_action(action, action_type="qpos")
        if task_env.eval_success:
            succ = True
            obs_end = task_env.get_obs()
            h_end = obs_end["observation"]["head_camera"]["rgb"]
            l1, l2, col, bcol = label_fn(step + 1, instr, True)
            frames.append(draw_hud(h_end, l1, l2, color=(134, 239, 172), bar_col=(6, 78, 59)))
            break

    task_env.close_env(clear_cache=True)
    qpos_arr = np.stack(qpos_list, axis=0)
    eef_arr = np.stack(eef_list, axis=0)
    kin = compute_kinematics(qpos_arr, eef_arr, fps=15.0)
    return {
        "success": succ,
        "steps": len(qpos_list),
        "kinematics": kin,
        "qpos": qpos_arr,
        "eef": eef_arr,
        "frames": frames,
    }


def main():
    parser = argparse.ArgumentParser(description="Zero-Shot Adverb Speed & In-Flight Counterfactual Stress Suite")
    parser.add_argument("--ckpt", type=str, default="/content/jepa_work/checkpoints/ema_step_40000.pt")
    parser.add_argument("--out_dir", type=str, default="/content/jepa_work/stress_results")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    policy = JEPAFlowRuntimePolicy(
        ckpt_path=args.ckpt,
        variant="facebook/vjepa2-vitl-fpc64-256",
        img_size=256,
        dt_tubelet=2,
        exec_steps=8,
        ode_steps=10,
        cfg_scale=1.5,
        device="cuda",
    )

    report = {}

    # =========================================================================
    # TEST 1: Zero-Shot Unseen Conversational Adverb Speed & Smoothness Control
    # =========================================================================
    print("\n=== TEST 1: Zero-Shot Unseen Conversational Adverb Speed & Smoothness ===", flush=True)
    adverb_cases = [
        ("place_empty_cup", "demo_clean", 100002, 220, "place the blue cup onto the coaster"),
        ("click_bell", "demo_clean", 100008, 120, "click the top center of the bell"),
    ]
    adverb_prompts = [
        ("gentle_slow", "carefully and gently, very slowly {base}"),
        ("neutral", "steadily, {base}"),
        ("urgent_fast", "hurry, rapidly and quickly {base}!"),
    ]
    t1_res = {}
    for task, cfg, seed, max_st, base in adverb_cases:
        clips = []
        case_out = {}
        for tag, tmpl in adverb_prompts:
            prompt = tmpl.format(base=base)
            r = run_controlled_episode(
                policy, task, cfg, seed,
                instruction_fn=lambda st, p=prompt: p,
                label_fn=lambda st, p, ok, tg=tag: (
                    f"[{tg.upper()}] t={st} {'PASS' if ok else ''}",
                    p,
                    (125, 211, 252) if tg == "gentle_slow" else ((253, 186, 116) if tg == "urgent_fast" else (255, 255, 255)),
                    (15, 23, 42),
                ),
                max_steps=max_st,
                torch_seed=1234,
            )
            clips.append(r["frames"])
            case_out[tag] = {
                "prompt": prompt,
                "success": r["success"],
                "steps": r["steps"],
                **r["kinematics"],
            }
            print(f"  [{task} | {tag:11s}] PASS={r['success']} st={r['steps']:3d} | eef_spd={r['kinematics']['eef_speed_cm_s']:.2f} cm/s | jerk={r['kinematics']['eef_jerk']:.1f} | j_spd={r['kinematics']['joint_speed_rad_s']:.3f}", flush=True)

        spd_slow = max(case_out["gentle_slow"]["eef_speed_cm_s"], 1e-6)
        spd_fast = case_out["urgent_fast"]["eef_speed_cm_s"]
        case_out["fast_over_slow_ratio"] = round(spd_fast / spd_slow, 3)
        t1_res[task] = case_out
        write_mp4(make_side_by_side(clips), out_dir / f"stress1_adverb_speed_{task}.mp4")
    report["test1_adverb_speed"] = t1_res

    # =========================================================================
    # TEST 2: In-Flight Counterfactual Motor Reversal (Live Mid-Episode Switch)
    # =========================================================================
    print("\n=== TEST 2: In-Flight Counterfactual Motor Reversal ===", flush=True)
    cf_cases = [
        (
            "place_empty_cup", "demo_clean", 100002, 180, 55,
            "Lift the blue cup and place it onto the wooden coaster.",
            "Stop! Pull your arm back away from the cup and return to rest.",
        ),
        (
            "grab_roller", "demo_clean", 100005, 140, 35,
            "Grab the smooth wooden roller on the table with both arms.",
            "Stop! Release the roller and pull both arms back away from it.",
        ),
    ]
    t2_res = {}
    for task, cfg, seed, max_st, t_sw, p_fwd, p_rev in cf_cases:
        # 2a. Control rollout (no switch)
        r_ctrl = run_controlled_episode(
            policy, task, cfg, seed,
            instruction_fn=lambda st, p=p_fwd: p,
            label_fn=lambda st, p, ok: (f"CONTROL (NO SWITCH) t={st} {'PASS' if ok else ''}", p, (134, 239, 172), (15, 23, 42)),
            max_steps=max_st, torch_seed=1234,
        )
        # 2b. Counterfactual mid-flight switch at step t_sw
        r_sw = run_controlled_episode(
            policy, task, cfg, seed,
            instruction_fn=lambda st, sw=t_sw, pf=p_fwd, pr=p_rev: pf if st < sw else pr,
            label_fn=lambda st, p, ok, sw=t_sw: (
                (f"PRE-SWITCH (FWD) t={st}" if st < sw else f"IN-FLIGHT REVERSAL t={st} (sw@{sw})"),
                p,
                (255, 255, 255) if st < sw else (254, 202, 202),
                (15, 23, 42) if st < sw else (127, 29, 29),
            ),
            max_steps=max_st, torch_seed=1234,
        )

        # Measure displacement BEFORE switch [t_sw-25 : t_sw] vs AFTER switch [t_sw : t_sw+25]
        eef_sw = r_sw["eef"]
        eef_ctrl = r_ctrl["eef"]
        t0_pre = max(0, t_sw - 25)
        t1_post = min(len(eef_sw) - 1, t_sw + 25)
        d_pre = eef_sw[min(t_sw, len(eef_sw) - 1)] - eef_sw[t0_pre]
        d_post = eef_sw[t1_post] - eef_sw[min(t_sw, len(eef_sw) - 1)]
        cos_rev = float(np.dot(d_pre, d_post) / (np.linalg.norm(d_pre) * np.linalg.norm(d_post) + 1e-8))

        # L2 divergence vs unswitched control after t_sw
        n_cmp = min(len(eef_sw), len(eef_ctrl))
        post_l2_cm = float(np.mean(np.linalg.norm(eef_sw[t_sw:n_cmp] - eef_ctrl[t_sw:n_cmp], axis=-1)) * 100.0) if n_cmp > t_sw else 0.0

        t2_res[task] = {
            "switch_step": t_sw,
            "prompt_fwd": p_fwd,
            "prompt_rev": p_rev,
            "control_success": r_ctrl["success"],
            "control_steps": r_ctrl["steps"],
            "switched_completed_original_task": r_sw["success"],
            "switched_steps": r_sw["steps"],
            "pre_vs_post_eef_cosine": round(cos_rev, 4),
            "post_switch_eef_l2_vs_control_cm": round(post_l2_cm, 2),
            "aborted_original_task": (r_ctrl["success"] and not r_sw["success"]),
            "true_motor_reversal": (cos_rev < -0.2),
        }
        print(
            f"  [{task}] ctrl_pass={r_ctrl['success']} | sw_pass={r_sw['success']} | "
            f"pre/post cos={cos_rev:+.3f} | L2_vs_ctrl={post_l2_cm:.2f} cm",
            flush=True,
        )
        write_mp4(make_side_by_side([r_ctrl["frames"], r_sw["frames"]]), out_dir / f"stress2_counterfactual_{task}.mp4")
    report["test2_counterfactual_reversal"] = t2_res

    # =========================================================================
    # TEST 3: Identical-Room Semantic Branching (Zero Pixel Diff -> 2 Prompts)
    # =========================================================================
    print("\n=== TEST 3: Identical-Scene Semantic Branching (stack_blocks_two) ===", flush=True)
    b1_p = "Grab the red block and move it to the center, then stack green block on top."
    b2_p = "Grab the green block with the left arm and move it to the left."
    r_b1 = run_controlled_episode(
        policy, "stack_blocks_two", "demo_clean", 100006,
        instruction_fn=lambda st: b1_p,
        label_fn=lambda st, p, ok: (f"BRANCH A (RED FIRST) t={st} {'PASS' if ok else ''}", p, (252, 165, 165), (15, 23, 42)),
        max_steps=160, torch_seed=1234,
    )
    r_b2 = run_controlled_episode(
        policy, "stack_blocks_two", "demo_clean", 100006,
        instruction_fn=lambda st: b2_p,
        label_fn=lambda st, p, ok: (f"BRANCH B (GREEN ONLY) t={st} {'PASS' if ok else ''}", p, (134, 239, 172), (15, 23, 42)),
        max_steps=160, torch_seed=1234,
    )
    n_b = min(len(r_b1["eef"]), len(r_b2["eef"]))
    init_l1 = float(np.abs(r_b1["frames"][0][36:].astype(float) - r_b2["frames"][0][36:].astype(float)).mean())
    branch_div_cm = float(np.mean(np.linalg.norm(r_b1["eef"][:n_b] - r_b2["eef"][:n_b], axis=-1)) * 100.0)
    branch_max_cm = float(np.max(np.linalg.norm(r_b1["eef"][:n_b] - r_b2["eef"][:n_b], axis=-1)) * 100.0)
    report["test3_identical_scene_branching"] = {
        "task": "stack_blocks_two",
        "seed": 100006,
        "initial_pixel_l1_diff": round(init_l1, 6),
        "branch_a_prompt": b1_p,
        "branch_b_prompt": b2_p,
        "mean_eef_divergence_cm": round(branch_div_cm, 2),
        "max_eef_divergence_cm": round(branch_max_cm, 2),
    }
    print(f"  [stack_blocks_two] init_L1={init_l1:.6f} | mean_div={branch_div_cm:.2f} cm | max_div={branch_max_cm:.2f} cm", flush=True)
    write_mp4(make_side_by_side([r_b1["frames"], r_b2["frames"]]), out_dir / "stress3_identical_scene_branching.mp4")

    with open(out_dir / "stress_metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nSTRESS_TESTS_ALL_DONE!", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
