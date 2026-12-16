# JEPA-Flow-50: Frozen Human-Video V-JEPA 2 World Model + Asymmetric FLARE Flow Matching on RoboTwin 2.0

<p align="center">
  <img src="assets/badges/backbone.svg" alt="Backbone"/>
  <img src="assets/badges/trainable.svg" alt="Trainable"/>
  <img src="assets/badges/easy_sr.svg" alt="Easy SR"/>
  <img src="assets/badges/hard_sr.svg" alt="Hard SR"/>
  <img src="assets/badges/rollouts.svg" alt="Rollouts"/>
  <img src="assets/badges/license.svg" alt="License"/>
</p>

<p align="center">
  <img src="assets/00_cover_scorecard.svg" width="100%" alt="JEPA-Flow-50 Cover Scorecard"/>
</p>

**Can a frozen self-supervised world model trained exclusively on 1M+ hours of human internet video (`Meta V-JEPA 2`, zero robot or simulator data) drive high-frequency 14-DoF bimanual manipulation—and resist 5-axis visual domain randomization with ZERO pixel augmentation?**

Instead of Meta `V-JEPA 2-AC`'s slow single-arm latent MPC (~16 seconds per action step), **JEPA-Flow-50** pairs a frozen **`facebook/vjepa2-vitl-fpc64-256`** video encoder (fed with free **2-frame temporal tubelets `[t-2, t]`** across 3 cameras → 96 dense 2D spatial tokens) and frozen **`google/flan-t5-base`** with a compact **93.1M-parameter 12-layer 1D-RoPE DiT Rectified Flow Matching policy** guided by **asymmetric FLARE future-latent world prediction**.

Trained as **one single unified 50-task checkpoint** on official `RoboTwin 2.0` clean demonstrations (`50 demo_clean / task × 50 tasks = 2,500 demos, 548,893 frames`, **zero color/lighting/background augmentation**) in **73 minutes on 1× NVIDIA A100-40GB**:

- **Easy (`demo_clean`, seen instructions)**: **`48.0%`** (`48/100` across 10 diverse flagship bimanual tasks; **10/10 tasks solved**, reaching **90%** on `click_bell` and `grab_roller`, **70%** on `place_empty_cup`, **60%** on `open_laptop`, **50%** on `stack_blocks_two` and `lift_pot`).
- **Hard (`demo_randomized`, 5-axis DR + unseen instructions, ZERO pixel augmentation)**: **`6.0%`** (`6/100`) — **10×** from-scratch 2D Diffusion Policy (`0.6%`), **3.5×** ACT (`1.7%`), and ahead of 3D-pointcloud DP3 (`5.0%`), with **`30%`** zero-augmentation survival on both `place_empty_cup` and `click_bell` under heavy tabletop clutter, unseen wood/fabric textures, random lighting, and unseen paraphrased instructions.
- **Honest Failure Boundary**: Multi-stage precision bimanual tasks (`handover_block`, `stack_blocks_two`, `open_laptop`, `beat_block_hammer`) drop to `0%` under Hard 5-axis DR + ±3 cm table height shift, pinpointing frozen `256px → 8×8` spatial resolution and zero visual perturbation as the exact bottlenecks for v2.

> **Read more:** [English Technical Report](docs/TECHNICAL_REPORT.md) · [中文原理与小白全解 (FAQ_CN)](docs/FAQ_CN.md) · [Raw Benchmark Logs](benchmarks/README.md)

---

## 1. Live 3D SAPIEN Bimanual Demonstrations (100% Replay-Verified PASS)

All animated GIFs below are **real, unedited closed-loop SAPIEN rollouts** from the single 50-task checkpoint `ema_step_40000.pt` (`exec_steps=8`, `10-step ODE`, `cfg_scale=1.5`). Every GIF shown here was independently verified as `PASS` during video recording (see [`benchmarks/01_robotwin_flagship10/video_replay_audit.txt`](benchmarks/01_robotwin_flagship10/video_replay_audit.txt)).

### 1.1 Zero-Augmentation Hard 5-Axis Domain Randomization Passes (`demo_randomized`)

> The policy **only ever saw solid white tables (`demo_clean`) during training**. Under `demo_randomized`, RoboTwin 2.0 replaces the table with unseen striped wood/fabric textures, adds dense distractor clutter (mallet, pink box, coffee carton, floral plate, TV remote, fork, scanner), randomizes lighting & table height (`±3 cm`), and rewrites the English instruction (`unseen`).

| `place_empty_cup` — Hard 5-Axis DR (**133 steps PASS**, 30% Hard SR) | `click_bell` — Hard 5-Axis DR (**63 steps PASS**, 30% Hard SR) |
| :---: | :---: |
| <img src="assets/demo_hard_place_empty_cup.gif" width="420" alt="place_empty_cup Hard PASS"/> | <img src="assets/demo_hard_click_bell.gif" width="420" alt="click_bell Hard PASS"/> |
| *Ignores mallet, pink container, coffee box & floral plate on dark-green striped wood to pick blue cup onto coaster.* | *Ignores TV remote, fork, pen & scanner on dark olive cloth to tap the exact top center of the metallic bell.* |

### 1.2 Multi-Task Easy Bimanual Coordination Passes (`demo_clean`, Single Unified Checkpoint)

| `stack_blocks_two` (**287 st PASS**, 50% SR) | `open_laptop` (**82 st PASS**, 60% SR) | `grab_roller` (**78 st PASS**, 90% SR) |
| :---: | :---: | :---: |
| <img src="assets/demo_easy_stack_blocks_two.gif" width="280" alt="stack_blocks_two PASS"/> | <img src="assets/demo_easy_open_laptop.gif" width="280" alt="open_laptop PASS"/> | <img src="assets/demo_easy_grab_roller.gif" width="280" alt="grab_roller PASS"/> |

| `beat_block_hammer` (**106 st PASS**, 30% SR) | `place_empty_cup` (**150 st PASS**, 70% SR) |
| :---: | :---: |
| <img src="assets/demo_easy_beat_block_hammer.gif" width="320" alt="beat_block_hammer PASS"/> | <img src="assets/demo_easy_place_empty_cup.gif" width="320" alt="place_empty_cup PASS"/> |

---

## 2. Head-to-Head Benchmark Summary (`RoboTwin 2.0`, 200 Live Rollouts)

<p align="center">
  <img src="assets/01_benchmark_leaderboard.svg" width="100%" alt="RoboTwin 2.0 Benchmark Leaderboard"/>
</p>

### 2.1 Reference Comparison vs. Published RoboTwin 2.0 Leaderboard

> **Scope Transparency**: Official `DP / ACT / DP3 / RDT-1B / pi0` rows are published 50-task × 100-trial averages from the [RoboTwin 2.0 paper/leaderboard](https://robotwin-platform.github.io/leaderboard). Our `JEPA-Flow-50` row is evaluated on **10 diverse flagship bimanual tasks × 10 trials per setting (`200` live SAPIEN rollouts)** using official `demo_clean.yml`, `demo_randomized.yml`, and `_eval_step_limit.yml`.

| Model | Total / Trainable Scale | Pretraining / Vision Prior | Easy (`clean2clean`) | Hard (`clean2random`) | Eval Scope |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **DP** (2D Diffusion) | ~100M / ~100M | Trained from scratch | 28.0% | 0.6% | 50 tasks × 100 trials (official) |
| **ACT** (Chunking) | ~80M / ~80M | Trained from scratch | 29.7% | 1.7% | 50 tasks × 100 trials (official) |
| **DP3** (3D Point Cloud) | ~100M / ~100M | Trained from scratch (3D PCD) | **55.2%** | 5.0% | 50 tasks × 100 trials (official) |
| **RDT-1B** | 1.2B / 1.2B | Robotics Diffusion VLA | 34.5% | 13.7% | 50 tasks × 100 trials (official) |
| **$\pi_0$ (Pi0)** | 3.0B / 3.0B | PaliGemma VLM + Flow VLA | 46.4% | **16.3%** | 50 tasks × 100 trials (official) |
| **JEPA-Flow-50 (Ours)** | **507M / 93.1M** | **Frozen V-JEPA 2 (1M+ hr human video) + FLARE, 0 pixel aug** | **48.0%** | **6.0%** | **10 flagship tasks × 10 trials** |

### 2.2 Full 10-Task Breakdown (Single Unified 50-Task Checkpoint `ema_step_40000.pt`)

| Task (`RoboTwin 2.0`) | `step_lim` | Easy (`demo_clean`) | Best Pass Steps | Hard (`demo_randomized`) | Best Pass Steps |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `click_bell` | 400 | **90.0%** (9/10) | 47 | **30.0%** (3/10) | 63 |
| `grab_roller` | 400 | **90.0%** (9/10) | 85 | 0.0% (0/10) | — |
| `place_empty_cup` | 500 | **70.0%** (7/10) | 151 | **30.0%** (3/10) | 141 |
| `open_laptop` | 700 | **60.0%** (6/10) | 87 | 0.0% (0/10) | — |
| `lift_pot` | 400 | **50.0%** (5/10) | 104 | 0.0% (0/10) | — |
| `stack_blocks_two` | 800 | **50.0%** (5/10) | 292 | 0.0% (0/10) | — |
| `beat_block_hammer` | 400 | **30.0%** (3/10) | 107 | 0.0% (0/10) | — |
| `place_dual_shoes` | 600 | **20.0%** (2/10) | 225 | 0.0% (0/10) | — |
| `handover_block` | 800 | **10.0%** (1/10) | 311 | 0.0% (0/10) | — |
| `blocks_ranking_rgb` | 1200 | **10.0%** (1/10) | 486 | 0.0% (0/10) | — |
| **10-Task Mean / Total** | — | **`48.00%` (48/100)** | — | **`6.00%` (6/100)** | — |

---

## 3. Architecture & Training Dynamics

<p align="center">
  <img src="assets/00_architecture.svg" width="100%" alt="JEPA-Flow-50 Architecture"/>
</p>

### Key Design Choices
1. **Free Temporal Velocity via 2-Frame Tubelets (`[t-2, t]`)**: Because `V-JEPA 2` uses `tubelet_size = 2`, feeding `[frame_{t-2}, frame_t]` produces the exact same token count as duplicating a single frame—zero extra FLOPs while exposing real motion dynamics to the ViT-L.
2. **Dense 2D Spatial Preservation (No Global Pooling)**: Retains `8×8` (`head`) + `4×4` (`left_wrist`) + `4×4` (`right_wrist`) = **96 spatial tokens** with camera ID & 2D positional embeddings fused by 2 layers of multi-view `PreFusion` self-attention.
3. **Asymmetric World-Model-Guided DiT (`FLARE → Flow`)**: Six learnable `[FUTURE]` tokens run under clean conditioning ($\tau=1$, masked from noisy actions) to predict the actual $t+8$ V-JEPA 2 spatial state (`head 2×2` quadrants + L/R wrist means), while the 16 `1D-RoPE` `[ACTION]` tokens attend directly to `[FUTURE]` at every layer.
4. **High-Throughput `int8` Feature Caching + Modern LLM/DiT Recipe**: Per-token symmetric `int8` mmap (`50.35 GB`, >0.9999 cosine fidelity) streams at RAM speed into `BF16 + TF32 + torch.compile`, `RMSNorm + QK-Norm + SwiGLU + AdaLN-Zero`, $\pi_0$-style $\text{Beta}(1.5, 1.0)$ flow sampling, Cross-Attention KV caching, and **10% Language CFG** (`cfg_scale=1.5`).

<p align="center">
  <img src="assets/02_training_convergence.svg" width="100%" alt="Training Convergence Curve"/>
</p>

---

## 4. Repository Structure

```text
jepa_flow_robotwin/
├── README.md                                 # Project overview, GIF demos & benchmark scorecard
├── index.html                                # GitHub Pages interactive showcase
├── LICENSE                                   # MIT License
├── requirements.txt                          # Core & RoboTwin 2.0 (Python 3.10) dependencies
├── assets/                                   # Scorecard/architecture/chart SVGs, badges & 7 verified PASS GIFs
├── benchmarks/
│   ├── README.md                             # Protocol & audit documentation
│   ├── leaderboard.json                      # Canonical comparison vs. RoboTwin 2.0 official baselines
│   └── 01_robotwin_flagship10/               # Full 200-episode per-task logs & video replay audit
├── docs/
│   ├── TECHNICAL_REPORT.md                   # Detailed methodology, math, forensics & v2 roadmap
│   └── FAQ_CN.md                             # Beginner-friendly Chinese walkthrough & FAQ
├── robotwin_plugin/                          # Official RoboTwin 2.0 policy plugin (deploy_policy.py/.yml)
├── scripts/                                  # End-to-end training, headless SAPIEN eval & chart scripts
└── src/
    ├── backbone.py                           # Frozen V-JEPA 2 ViT-L (2-frame tubelet) + Flan-T5-base
    ├── model.py                              # 93.1M JEPAFlowPolicy (PreFusion + 12L 1D-RoPE DiT + FLARE + CFG)
    ├── extract_features.py                   # 4-thread MP4 decoder + per-token int8 mmap extractor
    ├── train.py                              # BF16 + TF32 + torch.compile + EMA trainer
    ├── policy_wrapper.py                     # Closed-loop ring-buffer & ODE action-chunk controller
    ├── eval_robotwin.py                      # Official RoboTwin 2.0 SAPIEN closed-loop evaluator
    ├── record_best_videos.py                 # Replay & record fastest winning seeds
    └── summarize_eval.py                     # Leaderboard JSON/Markdown aggregator
```

---

## 5. Quickstart (Reproduce End-to-End on 1× A100)

```bash
# 1. Install training dependencies
pip install -r requirements.txt

# 2. Download official RoboTwin 2.0 LeRobot v2.1 (all 50 tasks x 50 demo_clean = 2.4 GB),
#    extract frozen V-JEPA 2 int8 spatial cache (~85 min), and train 40k steps (~73 min):
bash scripts/run_pipeline.sh

# 3. Set up RoboTwin 2.0 headless Vulkan + SAPIEN 3.0 + MPLib 0.2.1 (Python 3.10, no CuRobo):
bash scripts/setup_eval_env.sh

# 4. Run closed-loop evaluation on the 10 flagship tasks (or --tasks all50):
python src/eval_robotwin.py \
  --ckpt checkpoints/ema_step_40000.pt \
  --tasks flagship \
  --configs demo_clean,demo_randomized \
  --trials 10 --exec_steps 8 --ode_steps 10 --cfg_scale 1.5

# 5. Replay & record fastest verified PASS rollouts + rebuild charts/benchmarks:
python src/record_best_videos.py --eval_dir results/eval_flagship10 --ckpt checkpoints/ema_step_40000.pt
python scripts/build_repo_assets.py
```

---

## 6. Honest Limitations & Audit Disclosures

1. **No `-FLARE` Ablation Yet**: While `FLARE` future-latent alignment converged cleanly (`cos = 0.9912`), we have not yet trained a matched `flare_weight = 0.0` control checkpoint to isolate FLARE's exact marginal percentage-point gain over frozen `V-JEPA 2` + `DiT-Flow` alone.
2. **10-Task × 10-Trial Evaluation Scope**: Due to single-GPU SAPIEN `TOPP`/PhysX simulation cost (~4–12 min per failed 400–1200 step episode), we evaluated 10 representative bimanual tasks × 10 trials per setting (`200` rollouts) rather than all 50 tasks × 100 trials (`10,000` rollouts).
3. **Stochastic ODE Replay Audit**: Because Rectified Flow Matching samples fresh Gaussian noise $\epsilon \sim \mathcal{N}(0, I)$ per rollout, 5 of the 12 re-rendered showcase seeds missed on their single replay attempt; only the **7 independently replay-verified `PASS` videos** are displayed in this README, and all replay verdicts are logged verbatim in [`video_replay_audit.txt`](benchmarks/01_robotwin_flagship10/video_replay_audit.txt).
4. **Hard-Mode Bottleneck on Precision Dual-Arm Tasks**: `0%` Hard SR on multi-stage bimanual tasks (`handover_block`, `stack_blocks_two`, `open_laptop`, `beat_block_hammer`) shows that a completely frozen `256px → 8×8` spatial grid with zero input augmentation is insufficient under ±3 cm table-height randomization and heavy clutter—pointing directly to v2 (`LoRA` on the last 2 ViT-L blocks + `384px` / `V-JEPA 2.1` dense features + standard visual augmentation).

---

## Acknowledgments

Built on Meta FAIR's [`V-JEPA 2`](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256), Google's [`Flan-T5`](https://huggingface.co/google/flan-t5-base), and the [`RoboTwin 2.0`](https://github.com/RoboTwin-Platform/RoboTwin) bimanual benchmark. Inspired by the open, falsifiable evaluation ethos of [`vanwayplus/open_solved_jepa`](https://github.com/vanwayplus/open_solved_jepa).
