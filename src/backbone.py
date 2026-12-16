import math
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class VJEPA21VisionEncoder(nn.Module):
    """
    Frozen Meta V-JEPA 2.1 ViT-L/16 (or V-JEPA 2 ViT-L/16 fallback) multi-view encoder.
    Uses 2-frame temporal tubelets ([I_{t-k}, I_t]) so velocity/motion cues are captured
    at ZERO extra token cost (tubelet_size = 2 -> 1 temporal step).
    Outputs 96 dense 2D spatial tokens: head (8x8=64) + left_wrist (4x4=16) + right_wrist (4x4=16).
    """
    def __init__(
        self,
        variant: str = "facebook/vjepa2-vitl-fpc64-256",
        img_size: int = 256,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.variant = variant
        self.img_size = img_size
        self.device_str = device
        self.dtype = dtype
        self.backend = None
        self.hidden_dim = 1024

        self.register_buffer(
            "mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1, 1),
            persistent=False,
        )

        self._load_backbone(variant)
        self.to(device)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def _load_backbone(self, variant: str):
        from transformers import AutoModel
        if "/" in variant:
            self.encoder = AutoModel.from_pretrained(
                variant, dtype=self.dtype, attn_implementation="sdpa"
            )
            self.backend = "hf_vjepa2"
            self.hidden_dim = self.encoder.config.hidden_size
            print(f"[VJEPA] Loaded official HF '{variant}' (dim={self.hidden_dim}, sdpa)", flush=True)
            return

        # Optional torch.hub path if explicitly requested
        try:
            loaded = torch.hub.load("facebookresearch/vjepa2", variant, trust_repo=True)
            self.encoder = loaded[0] if isinstance(loaded, (tuple, list)) else loaded
            self.backend = "vjepa2_hub"
            self.hidden_dim = getattr(self.encoder, "embed_dim", 1024)
            print(f"[VJEPA] Loaded torch.hub '{variant}' (dim={self.hidden_dim})", flush=True)
            return
        except Exception as e:
            print(f"[VJEPA] torch.hub '{variant}' failed ({e}); falling back to official facebook/vjepa2-vitl-fpc64-256", flush=True)
            self.encoder = AutoModel.from_pretrained(
                "facebook/vjepa2-vitl-fpc64-256", dtype=self.dtype, attn_implementation="sdpa"
            )
            self.backend = "hf_vjepa2"
            self.hidden_dim = self.encoder.config.hidden_size
            print(f"[VJEPA] Loaded HF 'facebook/vjepa2-vitl-fpc64-256' (dim={self.hidden_dim}, sdpa)", flush=True)

    def _prep_video(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, 2, 3, H, W] (uint8 0..255 or float 0..1)
        returns: [B, 3, 2, S, S] float32 normalized
        """
        if x.dtype == torch.uint8:
            x = x.float().div_(255.0)
        else:
            x = x.float()
        B, T, C, H, W = x.shape
        if H != self.img_size or W != self.img_size:
            x = F.interpolate(
                x.reshape(B * T, C, H, W),
                size=(self.img_size, self.img_size),
                mode="bilinear",
                align_corners=False,
            ).reshape(B, T, C, self.img_size, self.img_size)
        x = x.permute(0, 2, 1, 3, 4).contiguous()  # [B, 3, 2, S, S]
        return (x - self.mean) / self.std

    @torch.no_grad()
    def _forward_tokens(self, vid_bcthw: torch.Tensor) -> torch.Tensor:
        """Returns [B, Hp*Wp, D] dense spatial tokens for a 2-frame tubelet clip."""
        with torch.amp.autocast("cuda", dtype=self.dtype):
            if self.backend == "vjepa2_hub":
                out = self.encoder(vid_bcthw)
                if isinstance(out, (tuple, list)):
                    out = out[-1]
            else:
                # HF VJEPA2Model expects pixel_values_videos: [B, T, C, H, W]
                pv = vid_bcthw.permute(0, 2, 1, 3, 4).contiguous()
                res = self.encoder(pixel_values_videos=pv)
                out = res.last_hidden_state
        return out

    def _spatial_pool(self, tokens: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
        """tokens: [B, N, D] -> adaptive 2D avg pool -> [B, grid[0]*grid[1], D]"""
        B, N, D = tokens.shape
        side = int(round(math.sqrt(N)))
        if side * side != N:
            # Handle rare case where tubelet > 1 temporal tokens are returned (take last temporal slice)
            s_expected = self.img_size // 16
            if N % (s_expected * s_expected) == 0:
                t_steps = N // (s_expected * s_expected)
                tokens = tokens.view(B, t_steps, s_expected * s_expected, D)[:, -1, :, :]
                side = s_expected
            else:
                raise ValueError(f"Unexpected token count N={N} for img_size={self.img_size}")
        feat_2d = tokens.transpose(1, 2).reshape(B, D, side, side)
        pooled = F.adaptive_avg_pool2d(feat_2d, grid)
        return pooled.flatten(2).transpose(1, 2).contiguous()

    @torch.no_grad()
    def encode_multiview(
        self,
        head_2f: torch.Tensor,   # [B, 2, 3, H, W]
        left_2f: torch.Tensor,   # [B, 2, 3, H, W]
        right_2f: torch.Tensor,  # [B, 2, 3, H, W]
    ) -> torch.Tensor:
        """
        Batches all 3 cameras into a single (3*B) forward pass for maximum A100 TensorCore utilization.
        Returns: [B, 96, 1024] in self.dtype
        """
        B = head_2f.shape[0]
        all_vids = torch.cat([
            self._prep_video(head_2f),
            self._prep_video(left_2f),
            self._prep_video(right_2f),
        ], dim=0)  # [3*B, 3, 2, S, S]

        all_toks = self._forward_tokens(all_vids)  # [3*B, Hp*Wp, D]
        t_head, t_left, t_right = all_toks.chunk(3, dim=0)

        p_head = self._spatial_pool(t_head, (8, 8))    # [B, 64, D]
        p_left = self._spatial_pool(t_left, (4, 4))    # [B, 16, D]
        p_right = self._spatial_pool(t_right, (4, 4))  # [B, 16, D]
        return torch.cat([p_head, p_left, p_right], dim=1).to(self.dtype)  # [B, 96, D]


class FrozenFlanT5Encoder(nn.Module):
    """Frozen Flan-T5-base text encoder outputting token-level semantic representations [B, L, 768]."""
    def __init__(self, model_name: str = "google/flan-t5-base", max_len: int = 32, device: str = "cuda"):
        super().__init__()
        from transformers import AutoTokenizer, T5EncoderModel
        self.max_len = max_len
        self.device_str = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = T5EncoderModel.from_pretrained(model_name, dtype=torch.bfloat16).to(device)
        self.encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.hidden_dim = self.encoder.config.d_model

    @torch.no_grad()
    def encode_texts(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        enc = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(self.device_str)
        attn_mask = enc["attention_mask"].to(self.device_str)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hidden = self.encoder(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
        return hidden, attn_mask.bool()
