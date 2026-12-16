import os
import re
import glob
import json
import time
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

from backbone import VJEPA21VisionEncoder, FrozenFlanT5Encoder


def read_video_frames_rgb(video_path: str) -> np.ndarray:
    """Fast MP4 -> [T, H, W, 3] uint8 RGB decoder (decord -> av -> cv2)."""
    try:
        from decord import VideoReader, cpu
        vr = VideoReader(video_path, ctx=cpu(0))
        return vr.get_batch(range(len(vr))).asnumpy()
    except Exception:
        pass
    try:
        import av
        frames = []
        with av.open(video_path) as container:
            for frame in container.decode(video=0):
                frames.append(frame.to_ndarray(format="rgb24"))
        return np.stack(frames, axis=0)
    except Exception:
        pass
    import cv2
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"Failed to decode any frames from {video_path}")
    return np.stack(frames, axis=0)


def find_lerobot_root(data_dir: str) -> str:
    if os.path.exists(os.path.join(data_dir, "meta", "info.json")):
        return data_dir
    for root, dirs, files in os.walk(data_dir):
        if "info.json" in files and os.path.basename(root) == "meta":
            return os.path.dirname(root)
    raise FileNotFoundError(f"Could not locate LeRobot meta/info.json under {data_dir}")


def detect_camera_keys(info: dict) -> tuple[str, str, str]:
    features = info.get("features", {})
    vid_keys = [
        k for k, v in features.items()
        if v.get("dtype") in ("video", "image") or "image" in k.lower() or "cam" in k.lower()
    ]
    head = next((k for k in vid_keys if any(w in k.lower() for w in ("head", "high", "front", "top"))), None)
    left = next((k for k in vid_keys if "left" in k.lower()), None)
    right = next((k for k in vid_keys if "right" in k.lower()), None)
    if head is None or left is None or right is None:
        sorted_k = sorted(vid_keys)
        head = head or sorted_k[0]
        left = left or sorted_k[min(1, len(sorted_k) - 1)]
        right = right or sorted_k[min(2, len(sorted_k) - 1)]
    return head, left, right


def load_tasks_map(root: str) -> dict[int, str]:
    tasks_jsonl = os.path.join(root, "meta", "tasks.jsonl")
    tasks = {}
    if os.path.exists(tasks_jsonl):
        with open(tasks_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                tasks[int(obj["task_index"])] = str(obj["task"])
    return tasks


def quantize_per_token_int8(feats_bf16: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """
    Per-token symmetric int8 quantization (>0.9999 cosine fidelity, 2x smaller & faster).
    Input:  [B, N, D] bfloat16/float32 on GPU
    Output: (q_int8 [B, N, D] int8 numpy, scales [B, N, 1] float16 numpy)
    """
    f = feats_bf16.float()
    scales = f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    q = torch.round(f / scales).clamp(-127, 127).to(torch.int8)
    return q.cpu().numpy(), scales.to(torch.float16).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description="Pre-extract V-JEPA 2 multi-view spatial tokens (int8 mmap)")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--variant", type=str, default="facebook/vjepa2-vitl-fpc64-256")
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--dt_tubelet", type=int, default=2)
    parser.add_argument("--decode_workers", type=int, default=4)
    parser.add_argument("--max_episodes", type=int, default=0)
    args = parser.parse_args()

    import pyarrow.parquet as pq

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(args.cache_dir, exist_ok=True)
    root = find_lerobot_root(args.data_dir)
    with open(os.path.join(root, "meta", "info.json"), "r") as f:
        info = json.load(f)

    head_key, left_key, right_key = detect_camera_keys(info)
    chunks_size = int(info.get("chunks_size", 1000))
    video_path_tmpl = info.get("video_path", "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4")
    tasks_map = load_tasks_map(root)

    parquet_files = sorted(glob.glob(os.path.join(root, "data", "**", "episode_*.parquet"), recursive=True))
    if args.max_episodes > 0:
        parquet_files = parquet_files[:args.max_episodes]

    print(
        f"[EXTRACT] root={root} | episodes={len(parquet_files)} | "
        f"instructions={len(tasks_map)} | cams=({head_key}, {left_key}, {right_key})",
        flush=True,
    )

    all_states, all_actions = [], []
    ep_starts, ep_lengths, ep_indices, ep_task_ids, ep_instr_texts = [], [], [], [], []
    cursor = 0

    for pf in parquet_files:
        tbl = pq.read_table(pf)
        cols = tbl.column_names
        state_col = "observation.state" if "observation.state" in cols else next(c for c in cols if "state" in c)
        act_col = "action" if "action" in cols else next(c for c in cols if "action" in c)

        s_arr = np.asarray(tbl[state_col].to_pylist(), dtype=np.float32)
        a_arr = np.asarray(tbl[act_col].to_pylist(), dtype=np.float32)
        T = len(s_arr)
        ep_idx = int(tbl["episode_index"][0].as_py()) if "episode_index" in cols else len(ep_indices)
        t_idx = int(tbl["task_index"][0].as_py()) if "task_index" in cols else 0
        instr = tasks_map.get(t_idx, f"task_{t_idx}")

        all_states.append(s_arr)
        all_actions.append(a_arr)
        ep_starts.append(cursor)
        ep_lengths.append(T)
        ep_indices.append(ep_idx)
        ep_task_ids.append(t_idx)
        ep_instr_texts.append(instr)
        cursor += T

    total_frames = cursor
    states_np = np.concatenate(all_states, axis=0)
    actions_np = np.concatenate(all_actions, axis=0)

    state_q01 = torch.from_numpy(np.quantile(states_np, 0.01, axis=0).astype(np.float32))
    state_q99 = torch.from_numpy(np.quantile(states_np, 0.99, axis=0).astype(np.float32))
    action_q01 = torch.from_numpy(np.quantile(actions_np, 0.01, axis=0).astype(np.float32))
    action_q99 = torch.from_numpy(np.quantile(actions_np, 0.99, axis=0).astype(np.float32))
    dqs = [np.diff(s, axis=0) for s in all_states if len(s) > 1]
    dq_std = torch.from_numpy(np.concatenate(dqs, axis=0).std(axis=0).astype(np.float32))

    unique_instrs = sorted(set(ep_instr_texts))
    instr_to_id = {s: i for i, s in enumerate(unique_instrs)}
    ep_instr_ids = [instr_to_id[s] for s in ep_instr_texts]

    print(f"[EXTRACT] Total frames={total_frames:,} | Unique instructions={len(unique_instrs)} | Encoding Flan-T5-base...", flush=True)
    t5 = FrozenFlanT5Encoder(device="cuda")
    lang_tok_list, lang_mask_list = [], []
    for i in range(0, len(unique_instrs), 64):
        lt, lm = t5.encode_texts(unique_instrs[i:i + 64])
        lang_tok_list.append(lt.cpu())
        lang_mask_list.append(lm.cpu())
    lang_tokens = torch.cat(lang_tok_list, dim=0)
    lang_mask = torch.cat(lang_mask_list, dim=0)
    del t5
    torch.cuda.empty_cache()

    vision = VJEPA21VisionEncoder(variant=args.variant, img_size=args.img_size, device="cuda", dtype=torch.bfloat16)
    vis_dim = vision.hidden_dim
    num_vis_tokens = 96

    vis_path = os.path.join(args.cache_dir, "vis_tokens.int8.bin")
    scale_path = os.path.join(args.cache_dir, "vis_scales.fp16.bin")
    prog_path = os.path.join(args.cache_dir, "extract_progress.json")
    meta_path = os.path.join(args.cache_dir, "meta.pt")

    est_gb = (total_frames * num_vis_tokens * vis_dim + total_frames * num_vis_tokens * 2) / (1024 ** 3)
    print(f"[EXTRACT] Allocating int8 mmap {vis_path}: shape=({total_frames}, {num_vis_tokens}, {vis_dim}) (~{est_gb:.2f} GB)", flush=True)

    done_eps = set()
    if os.path.exists(vis_path) and os.path.exists(scale_path) and os.path.exists(prog_path):
        with open(prog_path, "r") as f:
            done_eps = set(json.load(f).get("done_episodes", []))
        vis_mm = np.memmap(vis_path, dtype=np.int8, mode="r+", shape=(total_frames, num_vis_tokens, vis_dim))
        scale_mm = np.memmap(scale_path, dtype=np.float16, mode="r+", shape=(total_frames, num_vis_tokens, 1))
        print(f"[EXTRACT] Resuming: {len(done_eps)}/{len(ep_indices)} episodes already cached.", flush=True)
    else:
        vis_mm = np.memmap(vis_path, dtype=np.int8, mode="w+", shape=(total_frames, num_vis_tokens, vis_dim))
        scale_mm = np.memmap(scale_path, dtype=np.float16, mode="w+", shape=(total_frames, num_vis_tokens, 1))

    def _resolve_video(ep_idx: int, cam_key: str) -> str:
        chunk_id = ep_idx // chunks_size
        rel = video_path_tmpl.format(episode_chunk=chunk_id, video_key=cam_key, episode_index=ep_idx)
        return os.path.join(root, rel)

    def _decode_episode(item):
        i_ep, ep_idx, T = item
        fh = read_video_frames_rgb(_resolve_video(ep_idx, head_key))
        fl = read_video_frames_rgb(_resolve_video(ep_idx, left_key))
        fr = read_video_frames_rgb(_resolve_video(ep_idx, right_key))
        def _fit(arr):
            if len(arr) >= T:
                return arr[:T]
            return np.concatenate([arr, np.repeat(arr[-1:], T - len(arr), axis=0)], axis=0)
        return i_ep, ep_idx, _fit(fh), _fit(fl), _fit(fr)

    pending = [(i_ep, ep_indices[i_ep], ep_lengths[i_ep]) for i_ep in range(len(ep_indices)) if ep_indices[i_ep] not in done_eps]
    t0 = time.time()
    processed_frames = 0
    done_frames_total = sum(ep_lengths[j] for j, e in enumerate(ep_indices) if e in done_eps)

    with ThreadPoolExecutor(max_workers=args.decode_workers) as pool:
        # Prefetch window of 8 episodes so A100 never stalls on CPU decoding
        in_flight = []
        p_iter = iter(pending)
        for _ in range(min(8, len(pending))):
            in_flight.append(pool.submit(_decode_episode, next(p_iter)))

        while in_flight:
            fut = in_flight.pop(0)
            try:
                in_flight.append(pool.submit(_decode_episode, next(p_iter)))
            except StopIteration:
                pass

            i_ep, ep_idx, fh, fl, fr = fut.result()
            start = ep_starts[i_ep]
            T = ep_lengths[i_ep]
            prev_idx = np.clip(np.arange(T) - args.dt_tubelet, 0, T - 1)

            q_ep = np.empty((T, num_vis_tokens, vis_dim), dtype=np.int8)
            s_ep = np.empty((T, num_vis_tokens, 1), dtype=np.float16)

            for b0 in range(0, T, args.batch_size):
                b1 = min(b0 + args.batch_size, T)
                sl = np.arange(b0, b1)
                psl = prev_idx[sl]

                h_pair = np.stack([fh[psl], fh[sl]], axis=1).transpose(0, 1, 4, 2, 3)
                l_pair = np.stack([fl[psl], fl[sl]], axis=1).transpose(0, 1, 4, 2, 3)
                r_pair = np.stack([fr[psl], fr[sl]], axis=1).transpose(0, 1, 4, 2, 3)

                ht = torch.from_numpy(h_pair).to("cuda", non_blocking=True)
                lt = torch.from_numpy(l_pair).to("cuda", non_blocking=True)
                rt = torch.from_numpy(r_pair).to("cuda", non_blocking=True)

                feats = vision.encode_multiview(ht, lt, rt)
                qb, sb = quantize_per_token_int8(feats)
                q_ep[b0:b1] = qb
                s_ep[b0:b1] = sb

            vis_mm[start:start + T] = q_ep
            scale_mm[start:start + T] = s_ep
            done_eps.add(ep_idx)
            processed_frames += T
            done_frames_total += T

            if (len(done_eps) == 5) or (len(done_eps) % 50 == 0) or (len(done_eps) == len(ep_indices)):
                vis_mm.flush()
                scale_mm.flush()
                with open(prog_path, "w") as f:
                    json.dump({"done_episodes": sorted(done_eps)}, f)
                fps = processed_frames / max(time.time() - t0, 1e-3)
                rem_frames = total_frames - done_frames_total
                eta_min = (rem_frames / max(fps, 1e-3)) / 60.0
                print(
                    f"[EXTRACT] {len(done_eps):4d}/{len(ep_indices)} eps ({done_frames_total:,}/{total_frames:,} fr) "
                    f"| {fps:.1f} multi-view fr/s | ETA {eta_min:.1f}m",
                    flush=True,
                )

    vis_mm.flush()
    scale_mm.flush()
    meta = {
        "quantized_int8": True,
        "num_frames": total_frames,
        "vis_dim": vis_dim,
        "num_vis_tokens": num_vis_tokens,
        "img_size": args.img_size,
        "variant": args.variant,
        "dt_tubelet": args.dt_tubelet,
        "states": torch.from_numpy(states_np),
        "actions": torch.from_numpy(actions_np),
        "ep_starts": torch.tensor(ep_starts, dtype=torch.long),
        "ep_lengths": torch.tensor(ep_lengths, dtype=torch.long),
        "ep_task_ids": torch.tensor(ep_task_ids, dtype=torch.long),
        "ep_instr_ids": torch.tensor(ep_instr_ids, dtype=torch.long),
        "unique_instrs": unique_instrs,
        "task_names": [tasks_map.get(k, f"task_{k}") for k in sorted(set(ep_task_ids))],
        "lang_tokens": lang_tokens,
        "lang_mask": lang_mask,
        "state_q01": state_q01,
        "state_q99": state_q99,
        "action_q01": action_q01,
        "action_q99": action_q99,
        "dq_std": dq_std,
    }
    torch.save(meta, meta_path)
    print(f"[EXTRACT] DONE! Saved {meta_path} + int8 mmap ({est_gb:.2f} GB) in {(time.time()-t0)/60:.1f}m.", flush=True)


if __name__ == "__main__":
    main()
