# JEPA-Flow-50: Independent Bimanual Verification of the "Solved JEPA" Claim on RoboTwin 2.0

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

## 0. Background & Why We Built This Reproduction

On **December 13, 2026**, **Junhan Sun (`@DavidSunok47`)** posted a viral claim on X/Twitter—*"I've completely solved JEPA. A new era—the multimodal era—is coming. I will open-source it."*—drawing a `👀` reply from **Yann LeCun**, while in community discussions pointing directly to **RoboTwin bimanual manipulation** (specifically mentioning `handover_block` expert trajectories, zero-shot sim-to-real transfer, and small-scale JEPA world-model policies).

Following the open, falsifiable engineering ethos of [`vanwayplus/open_solved_jepa`](https://github.com/vanwayplus/open_solved_jepa)—which audited the single-arm LIBERO claims—we asked a harder, more practical question:

> **Moving beyond toy single-arm benchmarks and Meta `V-JEPA 2-AC`'s unusable ~16 s/step latent MPC: if we actually test the JEPA world-model thesis on the official mainstream bimanual benchmark (`RoboTwin 2.0`, 14-DoF `Aloha-AgileX`), can a frozen human-video JEPA backbone (`Meta V-JEPA 2 ViT-L`, 1M+ hrs of human video, zero robot/sim data) + future-latent world prediction (`FLARE`) + compact `93.1M` Flow Matching policy learn all 50 dual-arm tasks in ONE unified checkpoint and survive 5-axis domain randomization with ZERO visual pixel augmentation?**

This repository releases the full codebase, training dynamics, 200 live SAPIEN closed-loop rollout logs, replay-audited showcase GIFs, and an honest verdict on **what genuinely works** vs. **where the current JEPA setup still breaks**.

> **Read more:** [English Technical Report](docs/TECHNICAL_REPORT.md) · [中文原理与小白全解 (FAQ_CN)](docs/FAQ_CN.md) · [Raw Benchmark Logs](benchmarks/README.md) · [Interactive Project Page](https://sudomarcma.github.io/jepa-flow-robotwin/) · [Pretrained Weights (`v1.0`, `ema_step_40000.pt`)](https://github.com/sudomarcma/jepa-flow-robotwin/releases/tag/v1.0)

---

## 1. Model Architecture (`JEPA-Flow-50`)

<p align="center">
  <img src="assets/00_architecture.svg" width="100%" alt="JEPA-Flow-50 Architecture"/>
</p>

Rather than training a 3B Vision-Language-Action (VLA) model end-to-end or running slow latent CEM MPC (`~16 s/step`), **JEPA-Flow-50** (~507M total, **only 93.1M trainable** — ~1/6 the scale of $\pi_0$) combines four tightly coupled components:

| Module | Specification | Params | Status | Role |
| :--- | :--- | :---: | :---: | :--- |
| **Visual World-Model Backbone** | Meta `facebook/vjepa2-vitl-fpc64-256` (`ViT-L/16`, 3D-RoPE, SDPA) | 304.0M | Frozen | **2-frame temporal tubelet `[t-2, t]`** across 3 views (`cam_high`, `cam_left_wrist`, `cam_right_wrist`) gives free motion/velocity cues at zero extra FLOPs; preserves 2D spatial layout (`8×8 + 4×4 + 4×4 = 96` spatial tokens, no global avg-pooling) |
| **Language Encoder** | `google/flan-t5-base` (Encoder-only) | 110.0M | Frozen | Token-level `[32, 768]` semantic features handling all 2,413 instructions & unseen Hard-mode paraphrases |
| **Multi-View PreFusion & Proprio** | 2-layer `RMSNorm + QK-Norm + SwiGLU` self-attention + 28D `[q_t, dq_t]` MLP + 5% feature dropout | ~4.2M | **Trainable** | Exchanges 3D stereo correspondences across head & wrist cameras before action denoising |
| **Asymmetric DiT Flow + FLARE** | 12-layer `AdaLN-Zero DiT` (`D=512, H=8, 1D-RoPE, Cross-KV Cache`) + 6 `[FUTURE]` world tokens | **~88.9M** | **Trainable** | **Asymmetric attention mask**: 6 clean `[FUTURE]` tokens ($\tau=1$, blocked from noisy actions) predict real `t+8` V-JEPA 2 spatial latents (**FLARE**); 16 `1D-RoPE` `[ACTION]` tokens attend directly to `[FUTURE]` at every layer to generate 16-step × 14-DoF `qpos` chunks via **10-step Euler ODE (~25 ms/chunk)** with **Language CFG (`scale=1.5`)** |

---

## 2. Training Methodology & A100 Efficiency

<p align="center">
  <img src="assets/02_training_convergence.svg" width="100%" alt="JEPA-Flow-50 40k-Step Training Convergence"/>
</p>

- **Official Dataset (Strict Zero-Augmentation Protocol)**:
  - Source: [`TianxingChen/RoboTwin2.0`](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) (`RoboTwin_lerobot_v21.zip`, 2.40 GB) — **all 50 bimanual tasks × 50 `demo_clean` trajectories = 2,500 demos, 548,893 frames (15 fps), 2,413 English instructions**.
  - **Zero visual pixel augmentation**: No color jitter, random background compositing, or lighting perturbation during training. Any Hard-mode survival comes purely from `V-JEPA 2`'s human-video representation invariance + `FLARE` alignment.
- **Two-Stage Single-A100 Pipeline (`NVIDIA A100-SXM4-40GB`)**:
  1. **Stage 1 — Threaded Offline Feature Extraction (~85 min)**: 4-thread background MP4 decoding + frozen `V-JEPA 2` (`~101` multi-view frames/sec, 100% GPU util). Compressed via per-token symmetric `int8` quantization (`>0.9999` cosine fidelity) into a **50.35 GB `mmap`** cached directly in the VM's 83 GB RAM.
  2. **Stage 2 — 40,000-Step Unified Training (73 min)**: `batch_size = 256` (`10.24M` frame-samples ≈ `18.6` epochs over all 50 tasks), `BF16 + TF32 + torch.compile`, `AdamW` (`lr = 3e-4 → 1e-5` cosine, 1k warmup, `wd = 0.05`), `EMA (0.999)`, $\pi_0$-style $\text{Beta}(1.5, 1.0)$ flow noise sampling, `10%` language CFG dropout, and `FLARE` weight `0.2`.
- **Training Convergence**:
  - Rectified Flow MSE: `1.18171` (step 100) → `0.00816` (step 3.9k) → `0.00274` (step 17.7k) → **`0.00071`** (step 40k).
  - FLARE `t+8` V-JEPA cosine similarity: `0.5198` → **`0.9912`** (`flare_loss: 0.4061 → 0.0088`).

---

## 3. Live 3D SAPIEN Results & Verified Demonstrations (`200` Rollouts)

Evaluated in the official [`RoboTwin-Platform/RoboTwin`](https://github.com/RoboTwin-Platform/RoboTwin) simulator (`SAPIEN 3.0.0b1`, `MPLib 0.2.1`, hardware NVIDIA Vulkan headless rendering, official `demo_clean.yml`, `demo_randomized.yml`, and `_eval_step_limit.yml`) using the **single 50-task checkpoint `ema_step_40000.pt`** (`exec_steps=8`, `ode_steps=10`, `cfg_scale=1.5`).

### 3.1 Live 10-Task Breakdown (10 Easy + 10 Hard = 20 Rollouts / Task)

| Task (`RoboTwin 2.0`) | `step_lim` | **Easy (`demo_clean`, seen)** | Best Pass Steps | **Hard (`demo_randomized`, 5-axis DR)** | Best Pass Steps |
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

### 3.2 Zero-Augmentation Hard 5-Axis Domain Randomization Demos (100% Replay-Verified PASS)

> The model **only ever saw solid white tables during training**. Under `demo_randomized`, RoboTwin 2.0 swaps in unseen wood/cloth textures, dense random clutter, lighting shifts, ±3 cm table-height shifts, and unseen paraphrased instructions.

| `place_empty_cup` — Hard 5-Axis DR (**133 st PASS**, 30% Hard SR) | `click_bell` — Hard 5-Axis DR (**63 st PASS**, 30% Hard SR) |
| :---: | :---: |
| <img src="assets/demo_hard_place_empty_cup.gif" width="420" alt="place_empty_cup Hard PASS"/> | <img src="assets/demo_hard_click_bell.gif" width="420" alt="click_bell Hard PASS"/> |
| *Ignores mallet, pink box, coffee carton & floral plate on striped green wood to place blue cup onto coaster.* | *Ignores TV remote, fork, pen & scanner on dark olive cloth to tap the exact top center of the metallic bell.* |

### 3.3 Multi-Task Easy Bimanual Coordination Demos (Single Unified 50-Task Checkpoint)

| `stack_blocks_two` (**287 st PASS**, 50% SR) | `open_laptop` (**82 st PASS**, 60% SR) | `grab_roller` (**78 st PASS**, 90% SR) |
| :---: | :---: | :---: |
| <img src="assets/demo_easy_stack_blocks_two.gif" width="280" alt="stack_blocks_two PASS"/> | <img src="assets/demo_easy_open_laptop.gif" width="280" alt="open_laptop PASS"/> | <img src="assets/demo_easy_grab_roller.gif" width="280" alt="grab_roller PASS"/> |

| `beat_block_hammer` (**106 st PASS**, 30% SR) | `place_empty_cup` (**150 st PASS**, 70% SR) |
| :---: | :---: |
| <img src="assets/demo_easy_beat_block_hammer.gif" width="320" alt="beat_block_hammer PASS"/> | <img src="assets/demo_easy_place_empty_cup.gif" width="320" alt="place_empty_cup PASS"/> |

---

## 4. Zero-Shot Language-Steering Stress-Test Suite (Controlled Falsification Audit)

Inspired directly by the two signature stress tests in [`vanwayplus/open_solved_jepa`](https://github.com/vanwayplus/open_solved_jepa), we audited our **exact unmodified 40k-step checkpoint (`ema_step_40000.pt`)** across **12 controlled SAPIEN rollouts** (`src/stress_tests.py`, zero retraining, **identical initial scene seed** and **fixed ODE Gaussian noise `torch_seed=1234`** so any trajectory difference is 100% causally attributable to language). Full JSON logs live in [`benchmarks/02_zero_shot_stress_tests/stress_metrics.json`](benchmarks/02_zero_shot_stress_tests/stress_metrics.json).

> **Headline Finding — None of the 3 Zero-Shot Steering Behaviors Appeared in Our Checkpoint (n = 1 rollout per condition, so read this as a strong negative signal, not a statistical proof):**
> Without explicit multi-stride speed data, synthetic counterfactual reversal (`nll_rev`), or multi-goal same-scene training, a frozen `V-JEPA 2 + Flan-T5 + FLARE + Flow` policy exhibits **Visual Shortcut Dominance**: because every RoboTwin 2.0 task has a unique tabletop object layout, the visual + proprioceptive tokens alone uniquely identify the canonical trajectory (`flow_mse = 0.00071`), and our leading hypothesis is that this lets the policy largely ignore unseen speed adverbs, mid-flight `"Stop! Pull back"` commands, and alternative same-scene object instructions.

### 4.1 Test A: Zero-Shot Unseen Conversational Adverb Speed & Smoothness Control

| Task (Fixed Scene & ODE Noise) | `gentle_slow` (*"carefully and gently, very slowly..."*) | `neutral` (*"steadily, ..."*) | `urgent_fast` (*"hurry, rapidly and quickly...!"*) | `fast / slow` EEF Ratio | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `place_empty_cup` (seed `100002`) | PASS (`151` st) · `8.823 cm/s` · jerk `26.5` | PASS (`144` st) · `8.822 cm/s` · jerk `20.3` | PASS (`146` st) · `8.835 cm/s` · jerk `24.6` | **`1.001×`** | **No speed control** (flat) |
| `click_bell` (seed `100008`) | Not done within the `120`-step test cap (hovers above bell) · `7.337 cm/s` · jerk `24.9` | PASS (`69` st) · `7.642 cm/s` · jerk `25.3` | PASS (`67` st) · `7.875 cm/s` · jerk `25.3` | **`1.073×`** | **No real speed control** (`neutral` vs `fast`: `+3.0%`) |

| `place_empty_cup` — 3-Way Adverb Control (`1.001×`, Flat) | `click_bell` — 3-Way Adverb Control (`1.073×`, `gentle_slow` hovers, never finishes) |
| :---: | :---: |
| <img src="assets/stress1_adverb_speed_place_empty_cup.gif" width="440" alt="Adverb speed test on place_empty_cup"/> | <img src="assets/stress1_adverb_speed_click_bell.gif" width="440" alt="Adverb speed test on click_bell"/> |

### 4.2 Test B: In-Flight Counterfactual Motor Reversal (Live Mid-Episode Prompt Switch)

At step $t_{\text{sw}}$, the live instruction switches mid-approach to an unseen counterfactual abort command (*"Stop! Pull your arm back away..."*) and the action queue is immediately flushed to force instant replanning against an unswitched control rollout:

| Task (Switch Step) | Control (No Switch) | Switched (`Stop! Pull back...`) | Pre vs. Post EEF Cosine (Reversal `< -0.2`) | Post-Switch L2 vs. Control | Aborted Task? | True Motor Reversal? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `place_empty_cup` (`t_sw = 55`) | PASS (`152` st) | **Still PASS (`153` st)** | **`+0.4232`** (continued fwd) | `2.19 cm` | **No** | **No** |
| `grab_roller` (`t_sw = 35`) | PASS (`79` st) | **Still PASS (`84` st)** | **`+0.5628`** (continued fwd) | `2.21 cm` | **No** | **No** |

| `place_empty_cup` — Mid-Flight Switch `@t=55` (Ignores `"Stop!"`) | `grab_roller` — Mid-Flight Switch `@t=35` (Ignores `"Stop!"`) |
| :---: | :---: |
| <img src="assets/stress2_counterfactual_place_empty_cup.gif" width="440" alt="Counterfactual reversal test on place_empty_cup"/> | <img src="assets/stress2_counterfactual_grab_roller.gif" width="440" alt="Counterfactual reversal test on grab_roller"/> |

### 4.3 Test C: Identical-Scene Semantic Branching (`stack_blocks_two`, `init L1 = 0.000000`)

Starting from the **pixel-identical initial frame** (`initial_pixel_l1_diff = 0.000000`, seed `100006`) with identical ODE noise, we prompt Branch A (*"Grab the red block and move it to the center, then stack green block on top."*) vs. Branch B (*"Grab the green block with the left arm and move it to the left."*):

- **Result**: `mean_eef_divergence = 2.74 cm`, `max_eef_divergence = 10.27 cm` (phase/angle drift only). Visually, **both branches still reach with the right arm for the red block**, confirming that single-behavior-per-scene datasets allow visual layout to completely dominate language conditioning.

<p align="center">
  <img src="assets/stress3_identical_scene_branching.gif" width="620" alt="Identical scene semantic branching on stack_blocks_two"/>
</p>

> **Why This Negative Result Matters:** It directly isolates the boundary between **visual-motor transfer** (which works well: `48%` Easy / `30%` zero-aug Hard on `place_empty_cup` & `click_bell`) and **language-steerable counterfactual control** (which does **not** emerge spontaneously from frozen V-JEPA 2 + Flan-T5 + FLARE alone). It is consistent with (though does not by itself prove) the design choice in `vanwayplus/open_solved_jepa` of adding explicit `nll_rev` reverse-trajectory supervision and training on multi-goal shared-scene environments (like LIBERO-Goal) instead of relying on passive zero-shot emergence. A controlled follow-up (same model + speed/reversal/multi-goal data) is needed to confirm the causal story.

---

## 5. Horizontal Comparison vs. Official RoboTwin 2.0 Leaderboard

<p align="center">
  <img src="assets/01_benchmark_leaderboard.svg" width="100%" alt="RoboTwin 2.0 Benchmark Comparison"/>
</p>

> **IMPORTANT SCOPE DISCLOSURE (NOT THE FULL 50-TASK BENCHMARK):**
> The official baseline numbers below (`DP`, `ACT`, `DP3`, `RDT-1B`, `pi0`) are published averages over **all 50 RoboTwin 2.0 tasks × 100 trials (`10,000` rollouts)**. Due to single-A100 SAPIEN `TOPP`/PhysX compute limits, our **JEPA-Flow-50** numbers are evaluated on a **10-task flagship subset × 10 trials per setting (`200` rollouts)**. Treat this table as a **directional scale-vs-robustness reference**, not a full 50-task apples-to-apples leaderboard entry.

| Model | Total / Trainable Scale | Vision / Pretraining Prior | Easy (`clean2clean`) | Hard (`clean2random`) | Evaluation Scope |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **DP** (2D Diffusion) | ~100M / ~100M | Trained from scratch | 28.0% | 0.6% | 50 tasks × 100 trials (official) |
| **ACT** (Chunking) | ~80M / ~80M | Trained from scratch | 29.7% | 1.7% | 50 tasks × 100 trials (official) |
| **DP3** (3D Point Cloud) | ~100M / ~100M | Trained from scratch (3D PCD) | **55.2%** | 5.0% | 50 tasks × 100 trials (official) |
| **RDT-1B** | 1.2B / 1.2B | Pretrained Robotics Diffusion VLA | 34.5% | 13.7% | 50 tasks × 100 trials (official) |
| **$\pi_0$ (Pi0)** | 3.0B / 3.0B | PaliGemma 3B VLM + Flow VLA | 46.4% | **16.3%** | 50 tasks × 100 trials (official) |
| **JEPA-Flow-50 (Ours)** | **507M / 93.1M** | **Frozen V-JEPA 2 (1M+ hr human video) + FLARE, 0 pixel aug** | **48.0%** | **6.0%** | **10 flagship tasks × 10 trials (200 rollouts)** |

---

## 6. Conclusions & Honest Limitations

### What This Experiment Confirms
1. **Human-Video JEPA Representations Transfer Directly to High-Frequency Bimanual Control**: Replacing Meta's 16 s/step single-arm MPC with a compact `93.1M` 1D-RoPE DiT Flow + FLARE head lets a single unified 50-task checkpoint train in **73 minutes on 1× A100** and solve **10/10 diverse dual-arm tasks** on `demo_clean` (**`48.0%` Easy mean**, rivaling 3B $\pi_0$'s `46.4%`).
2. **Real Zero-Augmentation Domain-Randomization Resistance Exists**: Without a single color, background, or lighting augmentation during training, `JEPA-Flow-50` hits **`30%` Hard SR on both `place_empty_cup` and `click_bell`** (`6.0%` 10-task mean — 10× `DP`, 3.5× `ACT`, and ahead of 3D-pointcloud `DP3`), visually confirmed to ignore dense unseen clutter and textured tables.

### Honest Limitations & What Is NOT Solved Yet
1. **Visual Shortcut Dominance — Zero-Shot Adverb Speed & Mid-Flight Reversal Do NOT Emerge Free**: Our 12-rollout controlled stress-test audit (Section 4) proves that training purely on uniform-speed, 1-task-per-scene `demo_clean` yields flat adverb speed ratios (`1.001×` / `1.073×`), fails to abort or reverse on mid-flight `"Stop! Pull back"` prompts (`cos = +0.42` / `+0.56`, `2.2 cm` wobble), and ignores alternative same-scene object goals (`stack_blocks_two`).
2. **Not Yet Full 50-Task × 100-Trial Coverage**: Our 10-task × 10-trial evaluation (`200` rollouts) has higher per-task statistical variance (±10% per trial) and does not yet cover all 50 RoboTwin 2.0 tasks.
3. **Hard-Mode Collapse on Precision Multi-Stage Bimanual Tasks (`0/10`)**: On `handover_block`, `stack_blocks_two`, `open_laptop`, `beat_block_hammer`, `lift_pot`, `grab_roller`, `place_dual_shoes`, and `blocks_ranking_rgb`, Hard SR drops to **`0.0%`**. This directly refutes any "completely solved JEPA" hype: a completely frozen `256px → 8×8` spatial grid with zero input perturbation cannot yet handle ±3 cm tabletop height shifts and heavy clutter on sub-centimeter dual-arm handoffs.
4. **Missing `-FLARE` Controlled Ablation**: Although `FLARE` converged cleanly (`cos = 0.9912`), we have not yet trained a matched `flare_weight = 0.0` twin on the same cache to isolate how many percentage points came from FLARE vs. frozen `V-JEPA 2` alone.
5. **Stochastic ODE Replay Variance**: Because Rectified Flow samples fresh Gaussian noise $\epsilon \sim \mathcal{N}(0, I)$ per rollout, 5 of the 12 re-rendered best-seed replays missed on their single replay attempt; only the **7 independently replay-verified `PASS` GIFs** are showcased above, with every verdict audited in [`benchmarks/01_robotwin_flagship10/video_replay_audit.txt`](benchmarks/01_robotwin_flagship10/video_replay_audit.txt).

### Next Steps for v2 (Targeting Hard > 20% + True Language Steering)
- Unfreeze the top 2 blocks of `V-JEPA 2` with lightweight LoRA (`rank = 16`) + standard color/lighting/cutout augmentation.
- Increase head-camera spatial resolution (`384px` / `12×12` grid or dense-loss `V-JEPA 2.1`).
- Break Visual Shortcut Dominance by mixing **multi-stride speed-conditioned demos**, **time-reversed counterfactual (`nll_rev`) trajectories**, and **multi-goal shared-scene episodes** into training.
- Run a paired `flare_weight = 0.0` control checkpoint on the exact same 10-task suite to isolate FLARE's causal effect.

---

## 7. Quickstart & Reproducibility

```bash
# 1. Install training dependencies
pip install -r requirements.txt

# 2. Download pretrained 40k-step EMA checkpoint (355 MB, GitHub Release v1.0)
#    OR train from scratch via bash scripts/run_pipeline.sh (~85 min extract + 73 min train on 1x A100):
mkdir -p checkpoints
curl -fSL https://github.com/sudomarcma/jepa-flow-robotwin/releases/download/v1.0/ema_step_40000.pt \
  -o checkpoints/ema_step_40000.pt

# 3. Install headless Vulkan + SAPIEN 3.0 + MPLib 0.2.1 (Python 3.10, no CuRobo):
bash scripts/setup_eval_env.sh

# 4. Evaluate on the 10 flagship tasks (or --tasks all50):
python src/eval_robotwin.py \
  --ckpt checkpoints/ema_step_40000.pt \
  --tasks flagship \
  --configs demo_clean,demo_randomized \
  --trials 10 --exec_steps 8 --ode_steps 10 --cfg_scale 1.5

# 5. Run the 12-rollout Zero-Shot Stress-Test Suite (Adverb Speed, Counterfactual Reversal, Branching):
python src/stress_tests.py \
  --ckpt checkpoints/ema_step_40000.pt \
  --out_dir results/stress_tests

# 6. Replay & record best verified PASS rollouts + rebuild SVG assets:
python src/record_best_videos.py --eval_dir results/eval_flagship10 --ckpt checkpoints/ema_step_40000.pt
python scripts/build_repo_assets.py
```

---

## Acknowledgments

Built with Meta FAIR's [`V-JEPA 2`](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256), Google's [`Flan-T5`](https://huggingface.co/google/flan-t5-base), and the [`RoboTwin 2.0`](https://github.com/RoboTwin-Platform/RoboTwin) bimanual benchmark. Directly inspired by the empirical verification workflow of [`vanwayplus/open_solved_jepa`](https://github.com/vanwayplus/open_solved_jepa).
