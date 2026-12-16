import os
import sys
import numpy as np

# Ensure JEPA-Flow source dir is importable from inside RoboTwin
JEPA_SRC = os.environ.get("JEPA_FLOW_SRC", "/content/jepa_work/src")
if JEPA_SRC not in sys.path:
    sys.path.insert(0, JEPA_SRC)

from policy_wrapper import JEPAFlowRuntimePolicy


def encode_obs(observation: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract synchronized (head_rgb, left_rgb, right_rgb, state_14d) from RoboTwin 2.0 observation dict.
    Matches the exact camera + 14-DoF Aloha-AgileX joint state schema used in RoboTwin_lerobot_v21.
    """
    cam_dict = observation.get("observation", observation)
    head_rgb = cam_dict["head_camera"]["rgb"]
    left_rgb = cam_dict["left_camera"]["rgb"]
    right_rgb = cam_dict["right_camera"]["rgb"]

    if "joint_action" in observation and "vector" in observation["joint_action"]:
        state = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
    elif "joint_action" in observation and "left_arm" in observation["joint_action"]:
        ja = observation["joint_action"]
        state = np.concatenate([
            np.asarray(ja["left_arm"], dtype=np.float32),
            np.atleast_1d(np.asarray(ja["left_gripper"], dtype=np.float32)),
            np.asarray(ja["right_arm"], dtype=np.float32),
            np.atleast_1d(np.asarray(ja["right_gripper"], dtype=np.float32)),
        ])
    elif "qpos" in observation:
        state = np.asarray(observation["qpos"], dtype=np.float32)
    else:
        raise KeyError(f"Could not extract 14-DoF joint state from observation keys: {list(observation.keys())}")

    return head_rgb, left_rgb, right_rgb, state


def get_model(usr_args: dict) -> JEPAFlowRuntimePolicy:
    ckpt_path = usr_args.get("ckpt_path") or os.environ.get(
        "JEPA_FLOW_CKPT", "/content/jepa_work/checkpoints/ema_step_40000.pt"
    )
    variant = usr_args.get("vjepa_variant", "facebook/vjepa2-vitl-fpc64-256")
    img_size = int(usr_args.get("img_size", 256))
    dt_tubelet = int(usr_args.get("dt_tubelet", 2))
    exec_steps = int(usr_args.get("exec_steps", 8))
    ode_steps = int(usr_args.get("ode_steps", 10))
    cfg_scale = float(usr_args.get("cfg_scale", 1.5))

    print(
        f"[JEPA-Flow] Loading {ckpt_path} | variant={variant} | exec_steps={exec_steps} | "
        f"ode_steps={ode_steps} | cfg_scale={cfg_scale}",
        flush=True,
    )
    return JEPAFlowRuntimePolicy(
        ckpt_path=ckpt_path,
        variant=variant,
        img_size=img_size,
        dt_tubelet=dt_tubelet,
        exec_steps=exec_steps,
        ode_steps=ode_steps,
        cfg_scale=cfg_scale,
        device="cuda",
    )


def reset_model(model: JEPAFlowRuntimePolicy):
    model.reset()


def eval(TASK_ENV, model: JEPAFlowRuntimePolicy, observation: dict):
    """
    Official RoboTwin 2.0 closed-loop evaluation step.
    Executes up to `model.exec_steps` actions from one 10-step ODE flow solve,
    updating the 2-frame V-JEPA ring buffer after every environment step.
    """
    instruction = TASK_ENV.get_instruction()
    head_rgb, left_rgb, right_rgb, state_14d = encode_obs(observation)

    # First action triggers ODE chunk generation if queue is empty
    action = model.act(head_rgb, left_rgb, right_rgb, state_14d, instruction)
    TASK_ENV.take_action(action)

    # Drain remaining actions in the planned chunk while keeping visual ring buffer fresh
    steps_left = len(model._action_queue)
    for _ in range(steps_left):
        if getattr(TASK_ENV, "eval_success", False):
            break
        if getattr(TASK_ENV, "take_action_cnt", 0) >= getattr(TASK_ENV, "step_lim", 1000):
            break
        obs = TASK_ENV.get_obs()
        h_rgb, l_rgb, r_rgb, s_14d = encode_obs(obs)
        act = model.act(h_rgb, l_rgb, r_rgb, s_14d, instruction)
        TASK_ENV.take_action(act)
