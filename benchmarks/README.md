# Benchmarks Directory

All structured benchmark outputs and raw per-episode closed-loop evaluation logs for **JEPA-Flow-50** on **RoboTwin 2.0** (`Aloha-AgileX` bimanual manipulation in SAPIEN).

## Structure

- [`leaderboard.json`](leaderboard.json): Canonical comparison against the published RoboTwin 2.0 official baselines (`DP`, `ACT`, `DP3`, `RDT-1B`, `pi0`).
- [`01_robotwin_flagship10/summary.json`](01_robotwin_flagship10/summary.json): Aggregated Easy (`demo_clean`) and Hard (`demo_randomized`) metrics across all 10 flagship tasks (`200` live SAPIEN rollouts).
- [`01_robotwin_flagship10/per_task_results.json`](01_robotwin_flagship10/per_task_results.json): Full per-episode seed, instruction string, step count, wall-clock duration, and pass/fail verdict for every one of the `200` episodes.
- [`01_robotwin_flagship10/video_replay_audit.txt`](01_robotwin_flagship10/video_replay_audit.txt): Unedited replay verification log auditing which stochastic ODE replays passed vs. missed when rendering showcase videos.
- [`02_zero_shot_stress_tests/stress_metrics.json`](02_zero_shot_stress_tests/stress_metrics.json): Exact quantitative kinematics & trajectory-divergence metrics across `12` controlled fixed-noise-seed (`torch_seed=1234`) SAPIEN rollouts covering Unseen Conversational Adverb Speed Control (`1.001×` / `1.073×`), In-Flight Counterfactual Motor Reversal (`pre/post cos = +0.423` / `+0.563`, no reversal), and Identical-Scene Semantic Branching (`init_L1 = 0.0`, `mean_div = 2.74 cm`).

## Evaluation Protocol Fidelity

- **Simulator**: Official [`RoboTwin-Platform/RoboTwin`](https://github.com/RoboTwin-Platform/RoboTwin) SAPIEN 3.0 + MPLib 0.2.1 + hardware NVIDIA Vulkan headless rendering.
- **Configs**: Official `env_cfg/task_config/demo_clean.yml` (`seen` instructions) and `demo_randomized.yml` (5-axis DR: cluttered table, random background textures, random lighting, random tabletop height `±3 cm`, and `unseen` paraphrased instructions), plus official `_eval_step_limit.yml`.
- **Action Space**: 14-DoF continuous `qpos` (`left 6 + left gripper + right 6 + right gripper`), `exec_steps = 8`, `ode_steps = 10`, `cfg_scale = 1.5`.
- **Scope Disclosure**: Published baseline averages (`DP`, `ACT`, `DP3`, `RDT-1B`, `pi0`) are over 50 tasks × 100 trials; our evaluation covers 10 diverse flagship bimanual tasks × 10 trials per setting (`200` total live episodes).
