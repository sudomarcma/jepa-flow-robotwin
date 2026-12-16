import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x * norm.to(x.dtype)) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = x.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        return emb.to(x.dtype)


def build_1d_rope(seq_len: int, head_dim: int, base: float = 100.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute 1D RoPE (cos, sin) for short temporal action chunks (seq_len=16)."""
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)  # [T, Dh/2]
    return angles.cos()[None, None, :, :], angles.sin()[None, None, :, :]  # [1, 1, T, Dh/2]


def apply_action_rope(
    x: torch.Tensor,         # [B, H, n_fut + T, Dh]
    cos: torch.Tensor,       # [1, 1, T, Dh/2]
    sin: torch.Tensor,       # [1, 1, T, Dh/2]
    n_fut: int,
) -> torch.Tensor:
    """Apply 1D-RoPE strictly to the temporal action tokens (indices n_fut..end)."""
    x_fut = x[:, :, :n_fut, :]
    x_act = x[:, :, n_fut:, :]
    x1, x2 = x_act[..., 0::2], x_act[..., 1::2]
    c = cos.to(x.dtype)
    s = sin.to(x.dtype)
    rot = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)
    return torch.cat([x_fut, rot], dim=2)


class QKNormAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def precompute_kv(self, kv_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, Nkv, _ = kv_in.shape
        k = self.wk(kv_in).view(B, Nkv, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.wv(kv_in).view(B, Nkv, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_norm(k)
        return k, v

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        rope: tuple[torch.Tensor, torch.Tensor, int] | None = None,
        cached_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        B, Nq, D = q_in.shape
        q = self.wq(q_in).view(B, Nq, self.num_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)

        if cached_kv is not None:
            k, v = cached_kv
        else:
            if kv_in is None:
                kv_in = q_in
            Nkv = kv_in.shape[1]
            k = self.wk(kv_in).view(B, Nkv, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.wv(kv_in).view(B, Nkv, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_norm(k)

        if rope is not None:
            cos, sin, n_fut = rope
            q = apply_action_rope(q, cos, sin, n_fut)
            k = apply_action_rope(k, cos, sin, n_fut)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        return self.wo(out.transpose(1, 2).contiguous().view(B, Nq, D))


class PreFusionBlock(nn.Module):
    """Lightweight multi-view self-attention so head + left/right wrists exchange 3D geometry."""
    def __init__(self, dim: int, num_heads: int = 8, ffn_dim: int = 1536):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = QKNormAttention(dim, num_heads=num_heads)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class DiTBlock(nn.Module):
    """AdaLN-Zero DiT block with 1D-RoPE asymmetric self-attention + KV-cached cross-attention."""
    def __init__(self, dim: int, num_heads: int = 8, ffn_dim: int = 1536):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.self_attn = QKNormAttention(dim, num_heads=num_heads)
        self.norm2 = RMSNorm(dim)
        self.cross_attn = QKNormAttention(dim, num_heads=num_heads)
        self.norm3 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_dim)

        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 9 * dim, bias=True),
        )
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        context: torch.Tensor | None = None,
        self_mask: torch.Tensor | None = None,
        cross_mask: torch.Tensor | None = None,
        rope: tuple[torch.Tensor, torch.Tensor, int] | None = None,
        cached_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        mods = self.adaLN(cond).chunk(9, dim=-1)
        sh1, sc1, g1, sh2, sc2, g2, sh3, sc3, g3 = mods

        h1 = self.norm1(x) * (1.0 + sc1) + sh1
        x = x + g1 * self.self_attn(h1, attn_mask=self_mask, rope=rope)

        h2 = self.norm2(x) * (1.0 + sc2) + sh2
        x = x + g2 * self.cross_attn(h2, context, attn_mask=cross_mask, cached_kv=cached_kv)

        h3 = self.norm3(x) * (1.0 + sc3) + sh3
        x = x + g3 * self.ffn(h3)
        return x


def compute_flare_targets(vis_tokens: torch.Tensor) -> torch.Tensor:
    """
    Derive 6 spatial-aware future V-JEPA targets directly from the 96 cached spatial tokens:
      - head (64 = 8x8) -> 2x2 quadrants (4 tokens)
      - left_wrist (16 = 4x4) -> mean (1 token)
      - right_wrist (16 = 4x4) -> mean (1 token)
    """
    B, N, Dv = vis_tokens.shape
    assert N == 96, f"Expected 96 visual tokens (64+16+16), got {N}"
    head = vis_tokens[:, :64, :].transpose(1, 2).reshape(B, Dv, 8, 8)
    head_2x2 = F.adaptive_avg_pool2d(head, (2, 2)).flatten(2).transpose(1, 2)
    left_mean = vis_tokens[:, 64:80, :].mean(dim=1, keepdim=True)
    right_mean = vis_tokens[:, 80:96, :].mean(dim=1, keepdim=True)
    return torch.cat([head_2x2, left_mean, right_mean], dim=1)


class JEPAFlowPolicy(nn.Module):
    """
    JEPA-Flow-50: Multi-Task Bimanual Flow Matching Policy conditioned on:
      - Frozen Meta V-JEPA 2 ViT-L dense multi-view spatial tokens (96 x 1024)
      - Frozen Flan-T5-base token-level language features (L x 768) with CFG support
      - 14-DoF bimanual proprioception + velocity (28 -> 2 tokens)
    Includes:
      - 1D-RoPE on temporal action chunk tokens
      - Asymmetric DiT self-attention (FLARE future world state -> Action Flow)
      - Cross-Attention KV caching across ODE denoising steps
    """
    def __init__(
        self,
        vis_dim: int = 1024,
        lang_dim: int = 768,
        state_dim: int = 14,
        action_dim: int = 14,
        chunk_size: int = 16,
        dim: int = 512,
        depth: int = 12,
        num_heads: int = 8,
        ffn_dim: int = 1536,
        pre_fusion_layers: int = 2,
        num_vis_tokens: int = 96,
        num_future_tokens: int = 6,
        vis_drop: float = 0.05,
    ):
        super().__init__()
        self.vis_dim = vis_dim
        self.lang_dim = lang_dim
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.dim = dim
        self.num_vis_tokens = num_vis_tokens
        self.num_future_tokens = num_future_tokens

        # 1. Visual spatial projection + camera/position embeddings + light feature dropout
        self.vis_norm_in = RMSNorm(vis_dim)
        self.vis_proj = nn.Linear(vis_dim, dim, bias=False)
        self.vis_dropout = nn.Dropout(vis_drop)
        self.vis_pos_emb = nn.Parameter(torch.randn(1, num_vis_tokens, dim) * 0.02)
        self.cam_emb = nn.Parameter(torch.randn(3, dim) * 0.02)
        self.pre_fusion = nn.ModuleList([
            PreFusionBlock(dim, num_heads=num_heads, ffn_dim=ffn_dim)
            for _ in range(pre_fusion_layers)
        ])
        self.vis_norm_out = RMSNorm(dim)

        # 2. Language projection
        self.lang_norm_in = RMSNorm(lang_dim)
        self.lang_proj = nn.Linear(lang_dim, dim, bias=False)

        # 3. Proprioception (q_t + dq_t -> 2 context tokens + global cond)
        self.proprio_mlp = nn.Sequential(
            nn.Linear(state_dim * 2, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.proprio_tokens_proj = nn.Linear(dim, dim * 2)

        # 4. Flow timestep embedding
        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

        # 5. Action tokens + FLARE [FUTURE] query tokens (1D-RoPE handles action relative positions)
        self.action_in = nn.Linear(action_dim, dim)
        self.action_pos_emb = nn.Parameter(torch.randn(1, chunk_size, dim) * 0.02)
        self.future_queries = nn.Parameter(torch.randn(1, num_future_tokens, dim) * 0.02)

        rope_cos, rope_sin = build_1d_rope(chunk_size, dim // num_heads, base=100.0)
        self.register_buffer("rope_cos", rope_cos, persistent=False)
        self.register_buffer("rope_sin", rope_sin, persistent=False)

        # 6. 12-layer DiT trunk
        self.blocks = nn.ModuleList([
            DiTBlock(dim, num_heads=num_heads, ffn_dim=ffn_dim)
            for _ in range(depth)
        ])

        # 7. Output heads
        self.final_norm = RMSNorm(dim)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        self.action_out = nn.Linear(dim, action_dim)

        self.flare_head = nn.Sequential(
            RMSNorm(dim),
            nn.Linear(dim, vis_dim),
            nn.SiLU(),
            nn.Linear(vis_dim, vis_dim),
        )

        total_q = num_future_tokens + chunk_size
        mask = torch.ones((total_q, total_q), dtype=torch.bool)
        mask[:num_future_tokens, num_future_tokens:] = False
        self.register_buffer("asym_self_mask", mask, persistent=False)

    def encode_context(
        self,
        vis_tokens: torch.Tensor,
        lang_tokens: torch.Tensor,
        lang_mask: torch.Tensor,
        proprio: torch.Tensor,
    ):
        B = vis_tokens.shape[0]
        v = self.vis_dropout(self.vis_proj(self.vis_norm_in(vis_tokens))) + self.vis_pos_emb
        cam_ids = torch.cat([
            self.cam_emb[0].expand(64, -1),
            self.cam_emb[1].expand(16, -1),
            self.cam_emb[2].expand(16, -1),
        ], dim=0).unsqueeze(0)
        v = v + cam_ids

        p_global = self.proprio_mlp(proprio)
        p_toks = self.proprio_tokens_proj(p_global).view(B, 2, self.dim)

        vp = torch.cat([v, p_toks], dim=1)
        for blk in self.pre_fusion:
            vp = blk(vp)
        vp = self.vis_norm_out(vp)

        l_toks = self.lang_proj(self.lang_norm_in(lang_tokens))
        context = torch.cat([vp, l_toks], dim=1)

        vp_mask = torch.ones((B, vp.shape[1]), device=vis_tokens.device, dtype=torch.bool)
        ctx_mask = torch.cat([vp_mask, lang_mask.bool()], dim=1)
        cross_mask = ctx_mask[:, None, None, :]
        return context, cross_mask, p_global

    def precompute_all_cross_kv(self, context: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [blk.cross_attn.precompute_kv(context) for blk in self.blocks]

    def forward_with_context(
        self,
        noisy_actions: torch.Tensor,
        tau: torch.Tensor,
        context: torch.Tensor | None,
        cross_mask: torch.Tensor,
        p_global: torch.Tensor,
        cached_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ):
        B = noisy_actions.shape[0]
        t_act = self.time_emb(tau) + p_global
        t_fut = self.time_emb(torch.ones_like(tau)) + p_global

        cond = torch.cat([
            t_fut.unsqueeze(1).expand(-1, self.num_future_tokens, -1),
            t_act.unsqueeze(1).expand(-1, self.chunk_size, -1),
        ], dim=1)

        q_fut = self.future_queries.expand(B, -1, -1)
        q_act = self.action_in(noisy_actions) + self.action_pos_emb
        x = torch.cat([q_fut, q_act], dim=1)

        self_mask = self.asym_self_mask[None, None, :, :]
        rope = (self.rope_cos, self.rope_sin, self.num_future_tokens)
        for i, blk in enumerate(self.blocks):
            ckv = cached_kvs[i] if cached_kvs is not None else None
            x = blk(
                x, cond, context=context,
                self_mask=self_mask, cross_mask=cross_mask,
                rope=rope, cached_kv=ckv,
            )

        x_fut = x[:, :self.num_future_tokens, :]
        x_act = x[:, self.num_future_tokens:, :]

        sh, sc = self.final_adaLN(t_act).chunk(2, dim=-1)
        x_act = self.final_norm(x_act) * (1.0 + sc.unsqueeze(1)) + sh.unsqueeze(1)
        v_pred = self.action_out(x_act)
        z_fut_pred = self.flare_head(x_fut)
        return v_pred, z_fut_pred

    def forward(
        self,
        vis_tokens: torch.Tensor,
        lang_tokens: torch.Tensor,
        lang_mask: torch.Tensor,
        proprio: torch.Tensor,
        noisy_actions: torch.Tensor,
        tau: torch.Tensor,
    ):
        context, cross_mask, p_global = self.encode_context(vis_tokens, lang_tokens, lang_mask, proprio)
        return self.forward_with_context(noisy_actions, tau, context, cross_mask, p_global)

    @torch.no_grad()
    def sample_actions(
        self,
        vis_tokens: torch.Tensor,
        lang_tokens: torch.Tensor,
        lang_mask: torch.Tensor,
        proprio: torch.Tensor,
        num_steps: int = 10,
        cfg_scale: float = 1.5,
    ) -> torch.Tensor:
        """
        Fast 10-step Euler ODE sampler with:
          - Precomputed Cross-Attention K/V cache (computed ONCE before ODE loop)
          - Optional Language Classifier-Free Guidance (cfg_scale > 1.0)
        """
        B = vis_tokens.shape[0]
        device = vis_tokens.device
        dtype = vis_tokens.dtype
        use_cfg = (cfg_scale > 1.0 + 1e-4)

        if use_cfg:
            vis_cat = torch.cat([vis_tokens, vis_tokens], dim=0)
            lang_cat = torch.cat([lang_tokens, lang_tokens], dim=0)
            mask_cat = torch.cat([lang_mask, torch.zeros_like(lang_mask)], dim=0)
            prop_cat = torch.cat([proprio, proprio], dim=0)
            context, cross_mask, p_global = self.encode_context(vis_cat, lang_cat, mask_cat, prop_cat)
        else:
            context, cross_mask, p_global = self.encode_context(vis_tokens, lang_tokens, lang_mask, proprio)

        cached_kvs = self.precompute_all_cross_kv(context)
        x = torch.randn((B, self.chunk_size, self.action_dim), device=device, dtype=dtype)
        dt = 1.0 / num_steps

        for i in range(num_steps):
            if use_cfg:
                x_in = torch.cat([x, x], dim=0)
                tau = torch.full((2 * B,), i / num_steps, device=device, dtype=dtype)
                v_all, _ = self.forward_with_context(x_in, tau, None, cross_mask, p_global, cached_kvs=cached_kvs)
                v_cond, v_uncond = v_all.chunk(2, dim=0)
                v_pred = v_uncond + cfg_scale * (v_cond - v_uncond)
            else:
                tau = torch.full((B,), i / num_steps, device=device, dtype=dtype)
                v_pred, _ = self.forward_with_context(x, tau, None, cross_mask, p_global, cached_kvs=cached_kvs)
            x = x + dt * v_pred
        return x
