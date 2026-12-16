# Technical Report: JEPA-Flow-50 on RoboTwin 2.0

## 1. Motivation & Core Hypothesis

Self-supervised Joint-Embedding Predictive Architectures (JEPAs) such as Meta FAIR's **V-JEPA 2** learn spatiotemporal physical representations from >1 million hours of passive human internet video (`VideoMix22M`) without pixel reconstruction or language supervision. However, Meta's robotic extension (`V-JEPA 2-AC`) relies on latent Cross-Entropy Method (CEM) Model Predictive Control requiring **~16 seconds per single action step** on slow single-arm Franka pick-and-place tasks—unusable for high-frequency closed-loop bimanual coordination.

Conversely, on the official **RoboTwin 2.0** bimanual manipulation benchmark (`Aloha-AgileX`, 50 tasks, trained on `50 demo_clean` trajectories per task), from-scratch visuomotor policies collapse completely under 5-axis domain randomization (`demo_randomized`: **DP `0.6%`**, **ACT `1.7%`**, **DP3 `5.0%`**), leaving only massive internet-pretrained Vision-Language-Action models (**RDT-1B `13.7%`**, **$\pi_0$ 3B `16.3%`**) standing.

**Central Experimental Question:**
> If we replace slow latent MPC with a compact **93.1M-parameter Rectified Flow Matching + FLARE world-model policy** built atop **frozen human-video `V-JEPA 2 ViT-L`** (total 507M, ~1/6 of $\pi_0$) and train strictly on `50 demo_clean` with **zero visual data augmentation**, can human-video JEPA representations deliver high-frequency multi-task bimanual control and non-trivial zero-augmentation survival under 5-axis domain randomization?

---

## 2. Model Formulation (`JEPA-Flow-50`)

### 2.1 Multi-View 2-Frame Tubelet Visual Encoding (`src/backbone.py`)
We use official Meta **`facebook/vjepa2-vitl-fpc64-256`** (`304M` params, `D_v = 1024`, `patch = 16`, `tubelet_size = 2`, 3D-RoPE, SDPA) completely frozen in `bfloat16`:
- For each of the 3 synchronized cameras (`cam_high`, `cam_left_wrist`, `cam_right_wrist`), we stack `[I_{t-2}, I_t]` (at 15 Hz, $\Delta t = 0.133\text{ s}$). Because `tubelet_size = 2`, this yields the exact same `16×16 = 256` spatial tokens as a duplicated static frame at **zero extra FLOPs**, while natively activating V-JEPA 2's temporal motion filters.
- Instead of global average pooling (which destroys spatial precision), we apply 2D adaptive pooling to preserve spatial geometry:
  - `cam_high`: `16×16 → 8×8` (`64` tokens)
  - `cam_left_wrist`: `16×16 → 4×4` (`16` tokens)
  - `cam_right_wrist`: `16×16 → 4×4` (`16` tokens)
  - Total: **`96 × 1024`** dense multi-view spatial tokens per timestep.

### 2.2 Language & Proprioception Conditioning
- **Language**: Frozen `google/flan-t5-base` encoder (`110M`, `L = 32`, `D_l = 768`) provides token-level representations supporting all `2,413` unique instructions and unseen Hard-mode paraphrases.
- **Proprioception**: 14-DoF joint angles $q_t$ (normalized via 1st–99th dataset quantiles to `[-1, 1]`) concatenated with finite-difference velocity $\dot{q}_t = (q_t - q_{t-1}) / \sigma_{\Delta q}$ (`28D` → MLP → 2 context tokens + global AdaLN conditioning vector).
- **Multi-View PreFusion**: `96` projected visual tokens (with learnable camera-ID + 2D position embeddings and `5%` feature dropout) + `2` proprioception tokens pass through 2 `RMSNorm + QK-Norm + SwiGLU` self-attention blocks so head and wrist cameras exchange 3D stereo context prior to action denoising.

### 2.3 Asymmetric World-Model-Guided DiT (`src/model.py`)
Our 12-layer Diffusion Transformer (`D = 512, H = 8, D_ff = 1536`, `RMSNorm`, `QK-Norm`, `SwiGLU`, `AdaLN-Zero`) processes a concatenated query sequence of **`6 [FUTURE]` world tokens + `16 [ACTION]` chunk tokens (`22` tokens total)** under an **asymmetric self-attention mask**:
- **World tokens (`0..5`)**: Conditioned on clean flow time $\tau = 1$ and masked from attending to noisy action tokens (`6..21`). They attend exclusively to each other and cross-attend to `(visual, proprio, language)` context, predicting the true future V-JEPA 2 spatial representation at $t + 8$ (`4` head 2×2 quadrants + `1` left-wrist mean + `1` right-wrist mean = `[6, 1024]`).
- **Action tokens (`6..21`)**: Equipped with **1D-RoPE** along the 16-step chunk horizon for temporal translation invariance. They attend to **both** `[FUTURE]` and `[ACTION]` tokens and cross-attend to context, reading the model's predicted future world state at every transformer layer.

### 2.4 Joint Training Objective (`src/train.py`)
Given normalized 16-step expert action chunk $a \in \mathbb{R}^{16 \times 14}$ and Gaussian noise $\epsilon \sim \mathcal{N}(0, I)$, we sample flow time $\tau \sim 1 - \text{Beta}(1.5, 1.0)$ clamped to $[0.001, 0.999]$ (emphasizing high-precision low-noise grasping regimes as in $\pi_0$), construct $a_\tau = (1-\tau)\epsilon + \tau a$, and minimize:
$$\mathcal{L} = \underbrace{\|\hat{v}_\theta(a_\tau, \tau, c) - (a - \epsilon)\|_2^2}_{\mathcal{L}_{\text{flow}}} + \lambda_{\text{flare}} \underbrace{\left[\frac{1}{2}\text{SmoothL1}(\hat{z}_{t+8}, \bar{z}_{t+8}) + \frac{1}{2}\left(1 - \cos(\hat{z}_{t+8}, \bar{z}_{t+8})\right)\right]}_{\mathcal{L}_{\text{FLARE}}}$$
with $\lambda_{\text{flare}} = 0.2$ and LayerNorm-standardized stop-gradient target $\bar{z}_{t+8}$. During training, language masks are randomly dropped with probability $p = 0.10$ for **Classifier-Free Guidance (CFG)**; at inference we precompute all 12 layers' Cross-Attention `K/V` projections once and integrate 10 Euler ODE steps with `cfg_scale = 1.5` (~25 ms per 16-step chunk, executing 8 steps closed-loop).

---

## 3. Systems Engineering & Training Efficiency

To saturate a single **NVIDIA A100-SXM4-40GB** (83 GB RAM, 236 GB local NVMe) without wasting compute re-encoding frozen video frames every epoch:
1. **Per-Token Symmetric `int8` Feature Caching (`src/extract_features.py`)**: All `548,893` multi-view frames (`2,500` episodes, `7,500` MP4 files) are decoded via a 4-thread background prefetcher, encoded once through frozen `V-JEPA 2` at `~101` multi-view frames/sec (~85 min), and stored as per-token `int8` values + `fp16` scales (`50.35 GB`, >0.9999 cosine fidelity, fitting inside Linux RAM page cache).
2. **40,000-Step Unified Training (`src/train.py`)**: `batch_size = 256` (`10.24M` frame-samples ≈ `18.6` epochs across all 50 tasks), `AdamW` (`lr = 3e-4`, cosine decay to `1e-5`, 1k warmup, `wd = 0.05`), `BF16 + TF32 + torch.compile`, EMA decay `0.999`. Completed in **73 minutes** (`~9.1 steps/sec`), reducing `flow_mse` from `1.18171 → 0.00071` and raising `FLARE` cosine similarity from `0.5198 → 0.9912`.

---

## 4. Closed-Loop Evaluation Forensics (`200` SAPIEN Rollouts)

Evaluated inside official [`RoboTwin-Platform/RoboTwin`](https://github.com/RoboTwin-Platform/RoboTwin) (`SAPIEN 3.0.0b1`, `MPLib 0.2.1`, hardware NVIDIA Vulkan ICD, no CuRobo required) across 10 flagship bimanual tasks × 10 trials Easy (`demo_clean`, `seen`) + 10 trials Hard (`demo_randomized`, `unseen`):

- **Strengths**:
  - **100% task coverage (10/10 tasks solved on Easy, `48.0%` mean)** from a single 93.1M-trainable unified checkpoint with zero per-task fine-tuning.
  - **Zero-augmentation Hard survival (`6.0%` mean; `30%` on `place_empty_cup` and `click_bell`)**: Visual inspection of `assets/frames/hard_place_empty_cup_strip.png` and `assets/frames/hard_click_bell_strip.png` confirms the policy ignores dense unseen distractors and wood/cloth table textures completely unseen during training.
- **Failure Modes**:
  - **High-precision multi-stage Hard tasks (`0%`)**: Under `demo_randomized` (`random_table_height = 0.03`, heavy clutter, unseen object skins), the frozen `256px → 8×8` spatial grid loses sub-centimeter gripper alignment; on `handover_block`, mid-air transfer slips when left/right gripper closing drifts by ~1 cm.
  - **Stochastic ODE variance**: As documented in [`video_replay_audit.txt`](../benchmarks/01_robotwin_flagship10/video_replay_audit.txt), re-running a winning seed with a different initial Gaussian noise draw $\epsilon$ reproduces `PASS` reliably on high-SR tasks (`7/12` replays passed immediately) but can miss on borderline 10%–20% tasks (`handover_block`, `place_dual_shoes`, `blocks_ranking_rgb`).

---

## 5. Zero-Shot Language-Steering Stress-Test Audit (`12` Controlled Rollouts)

To directly test whether frozen `V-JEPA 2 + Flan-T5 + FLARE + Flow` spontaneously exhibits the zero-shot behavioral properties highlighted in [`vanwayplus/open_solved_jepa`](https://github.com/vanwayplus/open_solved_jepa), we ran `src/stress_tests.py` on the unmodified `ema_step_40000.pt` weights under strict causal controls (**identical scene seed** and **fixed ODE noise seed `torch_seed = 1234`**). Raw metrics are archived in [`benchmarks/02_zero_shot_stress_tests/stress_metrics.json`](../benchmarks/02_zero_shot_stress_tests/stress_metrics.json):

> Each condition was run once (n = 1). These are strong negative signals, not statistically powered tests.

1. **Zero-Shot Unseen Conversational Adverb Speed & Smoothness Control (Not Observed)**:
   - `place_empty_cup` (seed `100002`): `gentle_slow = 8.823 cm/s` (`151` st, PASS), `neutral = 8.822 cm/s` (`144` st, PASS), `urgent_fast = 8.835 cm/s` (`146` st, PASS) → **`fast / slow = 1.001×`** (flat).
   - `click_bell` (seed `100008`): `gentle_slow = 7.337 cm/s` (did not finish within the `120`-step test cap; hovers above the bell), `neutral = 7.642 cm/s` (`69` st, PASS), `urgent_fast = 7.875 cm/s` (`67` st, PASS) → **`fast / slow = 1.073×`** (`neutral` vs `urgent_fast` = `+3.0%`).
2. **In-Flight Counterfactual Motor Reversal (Not Observed)**:
   - `place_empty_cup` (mid-approach switch at `t = 55` to *"Stop! Pull your arm back away from the cup and return to rest."*, action queue cleared immediately): **still completed the original task (`153` st vs `152` st control)**, with `pre_vs_post_eef_cosine = +0.4232` (forward continuation, far from `< -0.2` reversal) and `post_switch_eef_l2_vs_control = 2.19 cm`.
   - `grab_roller` (mid-approach switch at `t = 35` to *"Stop! Release the roller and pull both arms back away from it."*): **still completed the original task (`84` st vs `79` st control)**, with `pre_vs_post_eef_cosine = +0.5628` and `post_switch_eef_l2_vs_control = 2.21 cm`.
3. **Identical-Scene Semantic Branching (`stack_blocks_two`, Not Observed)**:
   - From pixel-identical `t = 0` (`initial_pixel_l1_diff = 0.000000`), switching to *"Grab the green block with the left arm and move it to the left."* yielded `mean_eef_divergence = 2.74 cm` (`max = 10.27 cm` phase shift) while **visually still reaching with the right arm for the red block**.

**Leading Hypothesis (Visual Shortcut Dominance, not yet causally tested):**
Because RoboTwin 2.0's 50 tasks exhibit a near 1-to-1 bijection between tabletop object layout and canonical behavior—and all `demo_clean` trajectories run at uniform 15 fps with no counterfactual aborts—the DiT policy minimizes `flow_mse` (`0.00071`) by routing control primarily through the `96 × 1024` V-JEPA 2 spatial tokens and `28D` proprioception, treating language as a low-weight tie-breaker even with `10%` CFG dropout and `cfg_scale = 1.5`. Consequently, **true zero-shot adverb velocity scaling and in-flight counterfactual reversal require explicit data/objective support** (multi-stride speed labels, synthetic time-reversed `nll_rev` counterfactuals, and multi-goal shared-scene layouts) rather than emerging automatically from frozen JEPA embeddings.

---

## 6. Concrete Roadmap for v2

1. **Unfreeze top 2 ViT-L blocks with LoRA (`rank = 16`) + standard visual augmentation** (color jitter, random crop, cutout/occlusion) to close the Hard-mode gap on multi-stage bimanual tasks (`target: Hard 20%+`).
2. **Higher spatial resolution**: Upgrade head camera to `384px` (`12×12` tokens) or swap to dense-loss `V-JEPA 2.1` weights once official non-localhost checkpoints are mirrored.
3. **Break Visual Shortcut Dominance**: Mix multi-stride speed-conditioned samples, synthetic reverse-trajectory (`nll_rev`) counterfactuals, and multi-goal shared-scene episodes so language actively governs velocity and mid-flight aborts.
4. **Controlled `-FLARE` ablation**: Train a matched `flare_weight = 0.0` twin on the exact same cached mmap to isolate the causal contribution of asymmetric future-latent supervision.
