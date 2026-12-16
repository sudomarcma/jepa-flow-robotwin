import os
import sys
import math
import time
import json
import copy
import shutil
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from model import JEPAFlowPolicy, compute_flare_targets


class CachedRoboTwinDataset(Dataset):
    """
    Zero-copy mmap dataset over pre-extracted V-JEPA 2.1 multi-view spatial tokens.
    Reads [96, 1024] float16 visual tokens from NVMe/RAM mmap at >3 GB/s so A100 stays >90% utilized.
    """
    def __init__(self, cache_dir: str, chunk_size: int = 16, flare_horizon: int = 8):
        self.cache_dir = cache_dir
        self.chunk_size = chunk_size
        self.flare_horizon = flare_horizon

        meta = torch.load(os.path.join(cache_dir, "meta.pt"), map_location="cpu", weights_only=False)
        self.num_frames = int(meta["num_frames"])
        self.vis_dim = int(meta["vis_dim"])
        self.num_vis_tokens = int(meta["num_vis_tokens"])
        self.states = meta["states"].float()                 # [N, 14]
        self.actions = meta["actions"].float()               # [N, 14]
        self.ep_starts = meta["ep_starts"].long()            # [E]
        self.ep_lengths = meta["ep_lengths"].long()          # [E]
        self.ep_instr_ids = meta["ep_instr_ids"].long()      # [E]
        self.lang_tokens = meta["lang_tokens"].float()       # [U, L, 768]
        self.lang_mask = meta["lang_mask"].bool()            # [U, L]
        self.task_names = meta["task_names"]

        # Robust quantile normalization to [-1, 1] (as in pi0)
        self.state_q01 = meta["state_q01"].float()
        self.state_q99 = meta["state_q99"].float()
        self.action_q01 = meta["action_q01"].float()
        self.action_q99 = meta["action_q99"].float()
        self.dq_std = meta["dq_std"].float().clamp(min=1e-4)

        # Build flat index: (ep_idx, local_t) for every frame
        ep_ids = []
        local_ts = []
        for ep_i in range(len(self.ep_starts)):
            L = int(self.ep_lengths[ep_i].item())
            ep_ids.append(np.full(L, ep_i, dtype=np.int32))
            local_ts.append(np.arange(L, dtype=np.int32))
        self.sample_ep = np.concatenate(ep_ids)
        self.sample_t = np.concatenate(local_ts)

        self.quantized_int8 = bool(meta.get("quantized_int8", False))
        self.vis_path = os.path.join(cache_dir, "vis_tokens.int8.bin" if self.quantized_int8 else "vis_tokens.fp16.bin")
        self.scale_path = os.path.join(cache_dir, "vis_scales.fp16.bin")
        self._vis_mmap = None
        self._scale_mmap = None

    def _get_mmap(self):
        if self._vis_mmap is None:
            if self.quantized_int8:
                self._vis_mmap = np.memmap(
                    self.vis_path,
                    dtype=np.int8,
                    mode="r",
                    shape=(self.num_frames, self.num_vis_tokens, self.vis_dim),
                )
                self._scale_mmap = np.memmap(
                    self.scale_path,
                    dtype=np.float16,
                    mode="r",
                    shape=(self.num_frames, self.num_vis_tokens, 1),
                )
            else:
                self._vis_mmap = np.memmap(
                    self.vis_path,
                    dtype=np.float16,
                    mode="r",
                    shape=(self.num_frames, self.num_vis_tokens, self.vis_dim),
                )
        return self._vis_mmap, self._scale_mmap

    def _read_vis(self, idx: int) -> torch.Tensor:
        mm, sm = self._get_mmap()
        if self.quantized_int8:
            q = torch.from_numpy(np.array(mm[idx], copy=True)).to(torch.float16)
            s = torch.from_numpy(np.array(sm[idx], copy=True))
            return q * s
        return torch.from_numpy(np.array(mm[idx], copy=True))

    def _norm(self, x: torch.Tensor, q01: torch.Tensor, q99: torch.Tensor) -> torch.Tensor:
        denom = (q99 - q01).clamp(min=1e-4)
        return ((x - q01) / denom * 2.0 - 1.0).clamp(-1.5, 1.5)

    def __len__(self) -> int:
        return len(self.sample_ep)

    def __getitem__(self, idx: int):
        ep_i = int(self.sample_ep[idx])
        local_t = int(self.sample_t[idx])
        ep_start = int(self.ep_starts[ep_i].item())
        ep_len = int(self.ep_lengths[ep_i].item())

        g_t = ep_start + local_t
        g_prev = ep_start + max(0, local_t - 1)
        g_fut = ep_start + min(ep_len - 1, local_t + self.flare_horizon)

        vis_now = self._read_vis(g_t)                                  # [96, 1024] fp16
        vis_fut = self._read_vis(g_fut)                                # [96, 1024] fp16

        s_now = self.states[g_t]
        s_prev = self.states[g_prev]
        s_norm = self._norm(s_now, self.state_q01, self.state_q99)
        dq_norm = ((s_now - s_prev) / self.dq_std).clamp(-5.0, 5.0)
        proprio = torch.cat([s_norm, dq_norm], dim=-1)                 # [28]

        # Action chunk [16, 14], clamped at episode end
        offsets = torch.arange(self.chunk_size, dtype=torch.long)
        a_idx = ep_start + (local_t + offsets).clamp(max=ep_len - 1)
        act_chunk = self._norm(self.actions[a_idx], self.action_q01, self.action_q99)

        instr_id = int(self.ep_instr_ids[ep_i].item())
        return {
            "vis_now": vis_now,
            "vis_fut": vis_fut,
            "proprio": proprio,
            "actions": act_chunk,
            "lang_tokens": self.lang_tokens[instr_id],
            "lang_mask": self.lang_mask[instr_id],
        }


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.999):
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def lr_schedule(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float = 1e-5) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def main():
    parser = argparse.ArgumentParser(description="Train JEPA-Flow-50 (DiT Flow Matching + FLARE)")
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--mirror_dir", type=str, default="")
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--flare_weight", type=float, default=0.2)
    parser.add_argument("--flare_horizon", type=int, default=8)
    parser.add_argument("--cfg_drop_prob", type=float, default=0.10, help="Language dropout prob for CFG")
    parser.add_argument("--chunk_size", type=int, default=16)
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--save_every", type=int, default=5000)
    parser.add_argument("--no_compile", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    ds = CachedRoboTwinDataset(args.cache_dir, chunk_size=args.chunk_size, flare_horizon=args.flare_horizon)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4 if args.num_workers > 0 else None,
    )

    model = JEPAFlowPolicy(
        vis_dim=ds.vis_dim,
        lang_dim=ds.lang_tokens.shape[-1],
        state_dim=14,
        action_dim=14,
        chunk_size=args.chunk_size,
        dim=args.dim,
        depth=args.depth,
        num_heads=8,
        ffn_dim=args.dim * 3,
        pre_fusion_layers=2,
        num_vis_tokens=ds.num_vis_tokens,
        num_future_tokens=6,
    ).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"[TRAIN] JEPA-Flow-50 | trainable={n_params:.2f}M | frames={len(ds):,} | "
        f"tasks={len(ds.task_names)} | bs={args.batch_size} | steps={args.steps}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)

    start_step = 0
    history = []
    latest_path = os.path.join(args.out_dir, "latest.pt")
    hist_path = os.path.join(args.out_dir, "train_history.json")
    if os.path.exists(latest_path):
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        print(f"[TRAIN] Resuming from step {start_step}", flush=True)
    if os.path.exists(hist_path):
        with open(hist_path, "r") as f:
            history = json.load(f)

    train_model = model
    if not args.no_compile:
        train_model = torch.compile(model, mode="default")

    norm_stats = {
        "state_q01": ds.state_q01,
        "state_q99": ds.state_q99,
        "action_q01": ds.action_q01,
        "action_q99": ds.action_q99,
        "dq_std": ds.dq_std,
        "model_cfg": {
            "vis_dim": ds.vis_dim,
            "lang_dim": int(ds.lang_tokens.shape[-1]),
            "state_dim": 14,
            "action_dim": 14,
            "chunk_size": args.chunk_size,
            "dim": args.dim,
            "depth": args.depth,
            "num_heads": 8,
            "ffn_dim": args.dim * 3,
            "pre_fusion_layers": 2,
            "num_vis_tokens": ds.num_vis_tokens,
            "num_future_tokens": 6,
        },
    }

    # pi0-style Beta(1.5, 1.0) flow timestep sampler (higher precision near clean actions)
    beta_dist = torch.distributions.Beta(1.5, 1.0)

    train_model.train()
    data_iter = iter(loader)
    t0 = time.time()
    running_flow = 0.0
    running_flare = 0.0
    running_cos = 0.0
    log_every = 100

    for step in range(start_step, args.steps):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        cur_lr = lr_schedule(step, args.steps, args.warmup_steps, args.lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        vis_now = batch["vis_now"].to(device, dtype=torch.bfloat16, non_blocking=True)
        vis_fut = batch["vis_fut"].to(device, dtype=torch.bfloat16, non_blocking=True)
        proprio = batch["proprio"].to(device, dtype=torch.bfloat16, non_blocking=True)
        actions = batch["actions"].to(device, dtype=torch.bfloat16, non_blocking=True)
        lang_tokens = batch["lang_tokens"].to(device, dtype=torch.bfloat16, non_blocking=True)
        lang_mask = batch["lang_mask"].to(device, non_blocking=True)

        B = actions.shape[0]
        # 10% Language Classifier-Free Guidance (CFG) dropout (visual+proprio remain active)
        if args.cfg_drop_prob > 0.0:
            drop_lang = torch.rand((B,), device=device) < args.cfg_drop_prob
            lang_mask = lang_mask & (~drop_lang.unsqueeze(1))
        # Rectified Flow Matching interpolation
        tau = (1.0 - beta_dist.sample((B,)).to(device)) * 0.998 + 0.001  # emphasize tau close to 1
        noise = torch.randn_like(actions)
        tau_b = tau.view(B, 1, 1).to(actions.dtype)
        noisy_actions = (1.0 - tau_b) * noise + tau_b * actions
        target_v = actions - noise

        with torch.no_grad():
            z_fut_tgt = compute_flare_targets(vis_fut.float())  # [B, 6, 1024]
            z_fut_tgt_norm = F.layer_norm(z_fut_tgt, (z_fut_tgt.shape[-1],))

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_pred, z_fut_pred = train_model(vis_now, lang_tokens, lang_mask, proprio, noisy_actions, tau.to(torch.bfloat16))
            loss_flow = F.mse_loss(v_pred.float(), target_v.float())

            z_pred_f = z_fut_pred.float()
            z_pred_norm = F.layer_norm(z_pred_f, (z_pred_f.shape[-1],))
            cos_sim = F.cosine_similarity(z_pred_norm, z_fut_tgt_norm, dim=-1).mean()
            loss_flare = 0.5 * F.smooth_l1_loss(z_pred_norm, z_fut_tgt_norm) + 0.5 * (1.0 - cos_sim)
            loss = loss_flow + args.flare_weight * loss_flare

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        ema_decay = min(0.999, (1.0 + step) / (10.0 + step))
        update_ema(ema_model, model, decay=ema_decay)

        running_flow += loss_flow.item()
        running_flare += loss_flare.item()
        running_cos += cos_sim.item()

        step_done = step + 1
        if step_done % log_every == 0 or step_done == args.steps:
            elapsed = (time.time() - t0) / 60.0
            sps = (step_done - start_step) / max(time.time() - t0, 1e-3)
            af = running_flow / log_every
            afl = running_flare / log_every
            ac = running_cos / log_every
            running_flow = running_flare = running_cos = 0.0
            rec = {
                "step": step_done,
                "lr": round(cur_lr, 6),
                "flow_mse": round(af, 5),
                "flare_loss": round(afl, 5),
                "flare_cos": round(ac, 4),
                "steps_per_sec": round(sps, 2),
                "elapsed_min": round(elapsed, 2),
            }
            history.append(rec)
            print(
                f"[Step {step_done:6d}/{args.steps}] flow_mse={af:.5f} | flare={afl:.4f} (cos={ac:.4f}) "
                f"| lr={cur_lr:.2e} | {sps:.1f} step/s | {elapsed:.1f}m",
                flush=True,
            )

        if step_done % args.save_every == 0 or step_done == args.steps:
            payload = {
                "step": step_done,
                "model": model.state_dict(),
                "ema": ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                **norm_stats,
            }
            tmp_path = latest_path + ".tmp"
            torch.save(payload, tmp_path)
            os.replace(tmp_path, latest_path)
            with open(hist_path, "w") as f:
                json.dump(history, f, indent=2)

            # Save compact EMA inference checkpoint
            ema_ckpt = os.path.join(args.out_dir, f"ema_step_{step_done}.pt")
            torch.save({"step": step_done, "ema": ema_model.state_dict(), **norm_stats}, ema_ckpt)

            if args.mirror_dir:
                os.makedirs(args.mirror_dir, exist_ok=True)
                shutil.copy2(ema_ckpt, os.path.join(args.mirror_dir, "ema_latest.pt"))
                shutil.copy2(hist_path, os.path.join(args.mirror_dir, "train_history.json"))
            print(f">>> Saved checkpoint @ step {step_done} -> {ema_ckpt}", flush=True)

    print("[TRAIN] Completed all steps!", flush=True)


if __name__ == "__main__":
    main()
