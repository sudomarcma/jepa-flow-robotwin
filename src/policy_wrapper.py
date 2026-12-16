import collections
import numpy as np
import torch

from backbone import VJEPA21VisionEncoder, FrozenFlanT5Encoder
from model import JEPAFlowPolicy


class JEPAFlowRuntimePolicy:
    """
    Closed-loop inference wrapper for RoboTwin 2.0 evaluation.
    Maintains a 2-frame ring buffer per camera (for V-JEPA 2.1 temporal tubelet)
    and an action chunk queue (executing `exec_steps` actions per 10-step ODE solve).
    """
    def __init__(
        self,
        ckpt_path: str,
        variant: str = "vjepa2_1_vit_large_384",
        img_size: int = 256,
        dt_tubelet: int = 2,
        exec_steps: int = 8,
        ode_steps: int = 10,
        cfg_scale: float = 1.5,
        device: str = "cuda",
    ):
        self.device = torch.device(device)
        self.dt_tubelet = dt_tubelet
        self.exec_steps = exec_steps
        self.ode_steps = ode_steps
        self.cfg_scale = cfg_scale

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        cfg = ckpt["model_cfg"]
        self.policy = JEPAFlowPolicy(**cfg).to(self.device)
        self.policy.load_state_dict(ckpt["ema"])
        self.policy.eval()

        self.state_q01 = ckpt["state_q01"].to(self.device).float()
        self.state_q99 = ckpt["state_q99"].to(self.device).float()
        self.action_q01 = ckpt["action_q01"].to(self.device).float()
        self.action_q99 = ckpt["action_q99"].to(self.device).float()
        self.dq_std = ckpt["dq_std"].to(self.device).float().clamp(min=1e-4)

        self.vision = VJEPA21VisionEncoder(
            variant=variant, img_size=img_size, device=device, dtype=torch.bfloat16
        )
        self.text_enc = FrozenFlanT5Encoder(device=device)
        self._text_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        self.reset()

    def reset(self):
        self._head_buf = collections.deque(maxlen=self.dt_tubelet + 1)
        self._left_buf = collections.deque(maxlen=self.dt_tubelet + 1)
        self._right_buf = collections.deque(maxlen=self.dt_tubelet + 1)
        self._prev_state = None
        self._action_queue = collections.deque()

    def _get_lang(self, instruction: str) -> tuple[torch.Tensor, torch.Tensor]:
        if instruction not in self._text_cache:
            lt, lm = self.text_enc.encode_texts([instruction])
            self._text_cache[instruction] = (lt.to(torch.bfloat16), lm)
        return self._text_cache[instruction]

    def _norm(self, x: torch.Tensor, q01: torch.Tensor, q99: torch.Tensor) -> torch.Tensor:
        denom = (q99 - q01).clamp(min=1e-4)
        return ((x - q01) / denom * 2.0 - 1.0).clamp(-1.5, 1.5)

    def _unnorm(self, x: torch.Tensor, q01: torch.Tensor, q99: torch.Tensor) -> torch.Tensor:
        denom = (q99 - q01).clamp(min=1e-4)
        return (x + 1.0) * 0.5 * denom + q01

    @staticmethod
    def _to_chw_uint8(img: np.ndarray) -> np.ndarray:
        if img.ndim == 3 and img.shape[-1] == 3:
            return np.transpose(img, (2, 0, 1))
        return img

    @torch.no_grad()
    def act(
        self,
        head_rgb: np.ndarray,
        left_rgb: np.ndarray,
        right_rgb: np.ndarray,
        state_14d: np.ndarray,
        instruction: str,
    ) -> np.ndarray:
        """
        Inputs:
          head_rgb, left_rgb, right_rgb: [H, W, 3] uint8 RGB
          state_14d: [14] float32 joint state
          instruction: English task prompt (clean or unseen paraphrased)
        Returns:
          action_14d: [14] float32 next joint action
        """
        self._head_buf.append(self._to_chw_uint8(head_rgb))
        self._left_buf.append(self._to_chw_uint8(left_rgb))
        self._right_buf.append(self._to_chw_uint8(right_rgb))

        s_now = torch.as_tensor(state_14d, dtype=torch.float32, device=self.device)
        s_prev = s_now if self._prev_state is None else self._prev_state
        self._prev_state = s_now.clone()

        if len(self._action_queue) > 0:
            return self._action_queue.popleft()

        # Build 2-frame tubelet [oldest_in_buf, newest_in_buf]
        h2 = torch.from_numpy(np.stack([self._head_buf[0], self._head_buf[-1]], axis=0)).unsqueeze(0).to(self.device)
        l2 = torch.from_numpy(np.stack([self._left_buf[0], self._left_buf[-1]], axis=0)).unsqueeze(0).to(self.device)
        r2 = torch.from_numpy(np.stack([self._right_buf[0], self._right_buf[-1]], axis=0)).unsqueeze(0).to(self.device)

        vis_toks = self.vision.encode_multiview(h2, l2, r2)  # [1, 96, 1024] bf16
        lang_toks, lang_mask = self._get_lang(instruction)

        s_norm = self._norm(s_now, self.state_q01, self.state_q99)
        dq_norm = ((s_now - s_prev) / self.dq_std).clamp(-5.0, 5.0)
        proprio = torch.cat([s_norm, dq_norm], dim=-1).unsqueeze(0).to(torch.bfloat16)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            act_norm = self.policy.sample_actions(
                vis_toks, lang_toks, lang_mask, proprio,
                num_steps=self.ode_steps, cfg_scale=self.cfg_scale,
            )  # [1, 16, 14]
        act_chunk = self._unnorm(act_norm[0].float(), self.action_q01, self.action_q99).cpu().numpy()

        for k in range(min(self.exec_steps, len(act_chunk))):
            self._action_queue.append(act_chunk[k])
        return self._action_queue.popleft()
