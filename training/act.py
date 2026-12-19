"""Action Chunking with Transformers (ACT) — strict alignment with Zhao et al. (RSS 2023) / LeRobot ACTPolicy.

Pure PyTorch + torchvision implementation matching SonoGym's `train_{guidance,surgery}_act_cfg.json`:
  - ResNet18 visual backbone (ImageNet for guidance, scratch for surgery) + cached 2D sinusoidal pos emb
  - Faithful ACT Transformer Encoder/Decoder (pos_embed injected into Q & K at every layer; Decoder starts from zeros)
  - 4-layer CVAE encoder (`latent_dim=32`, `kl_weight=10.0`), 4-layer policy encoder, 1-layer policy decoder
  - Supports SonoGym single-modality setups cleanly:
      * Task 1 (`guidance`): `cameras=["ultrasound"]` (200x150), `state_slice=None` (`state_dim=0`)
      * Task 3 (`surgery`):  `cameras=["ultrasound"]` (50x185 -> 5x 50x37 batched), `state_slice=(14, 21)` (7D task_state)
  - Zero per-step GPU->CPU syncs; accepts either `uint8` [0,255] or `float` [0,1] image inputs.
  - Self-contained `.pt` checkpoints load directly on AutoDL 4090 `sg6` without `lerobot` or a policy server.
"""
from collections import deque
from dataclasses import asdict, dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class ACTConfig:
    state_dim: int  # Effective state dim after optional state_slice (0 -> no state token)
    action_dim: int
    cameras: list[str]
    cam_shapes: dict[str, tuple[int, int]]
    chunk_size: int = 50
    n_action_steps: int = 50
    dim_model: int = 512
    n_heads: int = 8
    dim_feedforward: int = 3200
    n_encoder_layers: int = 4
    n_decoder_layers: int = 1
    n_vae_encoder_layers: int = 4
    latent_dim: int = 32
    dropout: float = 0.1
    kl_weight: float = 10.0
    use_vae: bool = True
    pretrained_backbone: bool = True
    state_slice: tuple[int, int] | None = None
    split_us_slices: int = 1  # >1 splits horizontally tiled ultrasound of shape (H, W) into N slices of (H, W//N)
    temporal_ensemble_coeff: float | None = None


def _sinusoid_1d(length: int, dim: int, device: torch.device) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)  # (1, L, D)


def _sinusoid_2d(h: int, w: int, dim: int, device: torch.device) -> torch.Tensor:
    half = dim // 2
    y = torch.arange(1, h + 1, device=device, dtype=torch.float32).unsqueeze(1).repeat(1, w)
    x = torch.arange(1, w + 1, device=device, dtype=torch.float32).unsqueeze(0).repeat(h, 1)
    eps = 1e-6
    y = y / (y[-1:, :] + eps) * (2.0 * math.pi)
    x = x / (x[:, -1:] + eps) * (2.0 * math.pi)
    dim_t = torch.arange(half, device=device, dtype=torch.float32)
    dim_t = 10000.0 ** (2.0 * torch.div(dim_t, 2, rounding_mode="floor") / half)
    pos_x = x.unsqueeze(-1) / dim_t
    pos_y = y.unsqueeze(-1) / dim_t
    pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()), dim=-1).flatten(2)
    pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()), dim=-1).flatten(2)
    return torch.cat((pos_y, pos_x), dim=-1).reshape(1, h * w, dim)  # (1, H*W, D)


class ACTEncoderLayer(nn.Module):
    """Post-norm Transformer encoder layer adding `pos_embed` to Q and K (Zhao et al. / LeRobot ACT)."""

    def __init__(self, d_model: int, n_heads: int, dim_feedforward: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.drop_ff = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pos: torch.Tensor | None = None, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        q = k = x if pos is None else x + pos
        attn_out = self.self_attn(q, k, value=x, key_padding_mask=key_padding_mask, need_weights=False)[0]
        x = self.norm1(x + self.drop1(attn_out))
        ff = self.linear2(self.drop_ff(F.relu(self.linear1(x))))
        return self.norm2(x + self.drop2(ff))


class ACTDecoderLayer(nn.Module):
    """Post-norm Transformer decoder layer injecting `query_pos` and `pos` into Q/K (Zhao et al. / LeRobot ACT)."""

    def __init__(self, d_model: int, n_heads: int, dim_feedforward: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.drop3 = nn.Dropout(dropout)
        self.drop_ff = nn.Dropout(dropout)

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor, query_pos: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        q = k = tgt + query_pos
        tgt = self.norm1(tgt + self.drop1(self.self_attn(q, k, value=tgt, need_weights=False)[0]))
        tgt = self.norm2(
            tgt + self.drop2(self.cross_attn(query=tgt + query_pos, key=memory + pos, value=memory, need_weights=False)[0])
        )
        ff = self.linear2(self.drop_ff(F.relu(self.linear1(tgt))))
        return self.norm3(tgt + self.drop3(ff))


class ACTPolicy(nn.Module):
    def __init__(self, cfg: ACTConfig, stats: dict):
        super().__init__()
        self.cfg = cfg
        weights = ResNet18_Weights.IMAGENET1K_V1 if cfg.pretrained_backbone else None
        res = resnet18(weights=weights)
        self.backbone = nn.Sequential(res.conv1, res.bn1, res.relu, res.maxpool, res.layer1, res.layer2, res.layer3, res.layer4)
        self.input_proj = nn.Conv2d(512, cfg.dim_model, kernel_size=1)

        d = cfg.dim_model
        self.latent_out_proj = nn.Linear(cfg.latent_dim, d)
        self.has_state = cfg.state_dim > 0
        if self.has_state:
            self.state_proj = nn.Linear(cfg.state_dim, d)
        self.prefix_pos = nn.Embedding(2 if self.has_state else 1, d)  # [latent] or [latent, state]

        if cfg.use_vae:
            self.cls_embed = nn.Embedding(1, d)
            if self.has_state:
                self.vae_state_proj = nn.Linear(cfg.state_dim, d)
            self.vae_action_proj = nn.Linear(cfg.action_dim, d)
            self.vae_layers = nn.ModuleList(
                [ACTEncoderLayer(d, cfg.n_heads, cfg.dim_feedforward, cfg.dropout) for _ in range(cfg.n_vae_encoder_layers)]
            )
            self.latent_proj = nn.Linear(d, cfg.latent_dim * 2)

        self.encoder_layers = nn.ModuleList(
            [ACTEncoderLayer(d, cfg.n_heads, cfg.dim_feedforward, cfg.dropout) for _ in range(cfg.n_encoder_layers)]
        )
        self.decoder_layers = nn.ModuleList(
            [ACTDecoderLayer(d, cfg.n_heads, cfg.dim_feedforward, cfg.dropout) for _ in range(cfg.n_decoder_layers)]
        )
        self.query_embed = nn.Embedding(cfg.chunk_size, d)
        self.action_head = nn.Linear(d, cfg.action_dim)

        # Precompute fixed 1D VAE positional embedding as a buffer (avoids per-step recomputation)
        vae_len = cfg.chunk_size + (2 if self.has_state else 1)
        self.register_buffer("vae_pos_embed", _sinusoid_1d(vae_len, d, torch.device("cpu")), persistent=False)

        # Precompute fixed 2D sinusoidal positional embeddings per camera feature map size
        for cam in cfg.cameras:
            th, tw = cfg.cam_shapes[cam]
            if cam == "ultrasound" and cfg.split_us_slices > 1:
                sh, sw = th, tw // cfg.split_us_slices
                hf, wf = math.ceil(sh / 32), math.ceil(sw / 32)
                pe = _sinusoid_2d(hf, wf, d, torch.device("cpu")).repeat(1, cfg.split_us_slices, 1)
            else:
                hf, wf = math.ceil(th / 32), math.ceil(tw / 32)
                pe = _sinusoid_2d(hf, wf, d, torch.device("cpu"))
            self.register_buffer(f"pos_2d_{cam}", pe, persistent=False)

        # Normalization buffers (constant zero dims clamped to std=1 to prevent NaN)
        if self.has_state:
            st_mean_all = torch.as_tensor(stats["state"]["mean"], dtype=torch.float32)
            st_std_all = torch.as_tensor(stats["state"]["std"], dtype=torch.float32)
            if cfg.state_slice is not None and len(st_mean_all) > cfg.state_dim:
                s0, s1 = cfg.state_slice
                st_mean = st_mean_all[s0:s1]
                st_std = st_std_all[s0:s1]
            else:
                st_mean, st_std = st_mean_all, st_std_all
            assert len(st_mean) == cfg.state_dim, f"State stats len {len(st_mean)} != state_dim {cfg.state_dim}"
            st_std = torch.where(st_std < 1e-6, torch.ones_like(st_std), st_std)
            self.register_buffer("state_mean", st_mean)
            self.register_buffer("state_std", st_std)
        else:
            self.register_buffer("state_mean", torch.zeros(0, dtype=torch.float32))
            self.register_buffer("state_std", torch.ones(0, dtype=torch.float32))

        ac_mean = torch.as_tensor(stats["action"]["mean"], dtype=torch.float32)
        ac_std = torch.as_tensor(stats["action"]["std"], dtype=torch.float32)
        ac_std = torch.where(ac_std < 1e-6, torch.ones_like(ac_std), ac_std)
        self.register_buffer("action_mean", ac_mean)
        self.register_buffer("action_std", ac_std)
        self.register_buffer("img_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))

        self._action_queue: deque[torch.Tensor] = deque()
        self._ens_actions: torch.Tensor | None = None
        self._ens_counts: torch.Tensor | None = None
        self._ens_weights: torch.Tensor | None = None
        self._ens_cumsum: torch.Tensor | None = None

    def _slice_state(self, s: torch.Tensor) -> torch.Tensor:
        if self.cfg.state_slice is not None and s.shape[-1] > self.cfg.state_dim:
            s0, s1 = self.cfg.state_slice
            return s[..., s0:s1]
        return s

    def _norm_state(self, s: torch.Tensor) -> torch.Tensor:
        return (self._slice_state(s) - self.state_mean) / self.state_std

    def _norm_action(self, a: torch.Tensor) -> torch.Tensor:
        return (a - self.action_mean) / self.action_std

    def _unnorm_action(self, a: torch.Tensor) -> torch.Tensor:
        return a * self.action_std + self.action_mean

    def _encode_images(self, images: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        tokens, poses = [], []
        for cam in self.cfg.cameras:
            x = images[cam]
            if x.ndim == 5:
                x = x[:, -1]
            if x.dtype == torch.uint8:
                x = x.float().div_(255.0)
            th, tw = self.cfg.cam_shapes[cam]
            if x.shape[-2] != th or x.shape[-1] != tw:
                x = F.interpolate(x, size=(th, tw), mode="bilinear", align_corners=False)

            if cam == "ultrasound" and self.cfg.split_us_slices > 1:
                n_sl = self.cfg.split_us_slices
                # x is already (B, 3, th, tw) where tw = n_sl * slice_w (e.g. 50 x 185 -> 5x 50x37)
                slices = torch.stack(torch.chunk(x, n_sl, dim=-1), dim=1)  # (B, n_sl, 3, hs, ws)
                bsz, _, c, hs, ws = slices.shape
                flat = (slices.reshape(bsz * n_sl, c, hs, ws) - self.img_mean) / self.img_std
                feat = self.input_proj(self.backbone(flat))  # (B*n_sl, D, Hf, Wf)
                _, d, hf, wf = feat.shape
                feat = feat.reshape(bsz, n_sl, d, hf * wf).permute(0, 1, 3, 2).reshape(bsz, n_sl * hf * wf, d)
                tokens.append(feat)
            else:
                v = (x - self.img_mean) / self.img_std
                feat = self.input_proj(self.backbone(v))  # (B, D, Hf, Wf)
                tokens.append(feat.flatten(2).transpose(1, 2))
            poses.append(getattr(self, f"pos_2d_{cam}"))
        return torch.cat(tokens, dim=1), torch.cat(poses, dim=1)

    def forward_model(
        self,
        state: torch.Tensor | None,
        images: dict[str, torch.Tensor],
        actions: torch.Tensor | None = None,
        action_is_pad: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        first_img = next(iter(images.values()))
        bsz, device = first_img.shape[0], first_img.device
        st_n = self._norm_state(state) if self.has_state else None

        mu = logvar = None
        if self.cfg.use_vae and actions is not None:
            ac_n = self._norm_action(actions)
            vae_parts = [self.cls_embed.weight.unsqueeze(0).expand(bsz, -1, -1)]
            if self.has_state:
                vae_parts.append(self.vae_state_proj(st_n).unsqueeze(1))
            vae_parts.append(self.vae_action_proj(ac_n))
            vae_x = torch.cat(vae_parts, dim=1)
            pad_mask = None
            if action_is_pad is not None:
                n_prefix = 2 if self.has_state else 1
                prefix_pad = torch.zeros((bsz, n_prefix), dtype=torch.bool, device=device)
                pad_mask = torch.cat([prefix_pad, action_is_pad], dim=1)
            for layer in self.vae_layers:
                vae_x = layer(vae_x, pos=self.vae_pos_embed, key_padding_mask=pad_mask)
            mu, logvar = self.latent_proj(vae_x[:, 0]).chunk(2, dim=-1)
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
        else:
            z = torch.zeros((bsz, self.cfg.latent_dim), device=device, dtype=torch.float32)

        prefix_parts = [self.latent_out_proj(z).unsqueeze(1)]
        if self.has_state:
            prefix_parts.append(self.state_proj(st_n).unsqueeze(1))
        prefix_tok = torch.cat(prefix_parts, dim=1)
        prefix_pos = self.prefix_pos.weight.unsqueeze(0)  # (1, 1|2, D)

        vis_tok, vis_pos = self._encode_images(images)
        enc_x = torch.cat([prefix_tok, vis_tok], dim=1)
        enc_pos = torch.cat([prefix_pos, vis_pos], dim=1)
        for layer in self.encoder_layers:
            enc_x = layer(enc_x, pos=enc_pos)

        query_pos = self.query_embed.weight.unsqueeze(0).expand(bsz, -1, -1)
        tgt = torch.zeros_like(query_pos)
        for layer in self.decoder_layers:
            tgt = layer(tgt, memory=enc_x, query_pos=query_pos, pos=enc_pos)
        pred_actions_n = self.action_head(tgt)  # (B, chunk_size, act_dim)
        return pred_actions_n, mu, logvar

    def forward(self, batch: dict) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Forward returning `(loss, detached_gpu_metrics)` — zero `.item()` syncs, `torch.compile`-ready."""
        state = batch["state"][:, -1] if self.has_state else None
        images = {cam: batch[f"image.{cam}"] for cam in self.cfg.cameras}
        actions = batch["action"]
        action_is_pad = batch["action_is_pad"]

        pred_n, mu, logvar = self.forward_model(state, images, actions=actions, action_is_pad=action_is_pad)
        target_n = self._norm_action(actions)
        valid = (~action_is_pad).unsqueeze(-1).float()
        l1 = (F.l1_loss(pred_n, target_n, reduction="none") * valid).sum() / valid.sum().clamp_min(1.0)
        if mu is not None and logvar is not None:
            kl = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()
        else:
            kl = torch.zeros((), device=actions.device)
        loss = l1 + self.cfg.kl_weight * kl
        return loss, {"loss": loss.detach(), "l1": l1.detach(), "kl": kl.detach()}

    def compute_loss(self, batch: dict) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self.forward(batch)

    def reset(self) -> None:
        self._action_queue.clear()
        self._ens_actions = None
        self._ens_counts = None

    @torch.inference_mode()
    def select_action(
        self,
        state: torch.Tensor | None,
        images: dict[str, torch.Tensor],
        n_action_steps: int | None = None,
        temporal_ensemble_coeff: float | None = None,
    ) -> torch.Tensor:
        coeff = self.cfg.temporal_ensemble_coeff if temporal_ensemble_coeff is None else temporal_ensemble_coeff
        if coeff is not None:
            pred_n, _, _ = self.forward_model(state, images, actions=None)
            chunk = self._unnorm_action(pred_n)  # (B, K, act_dim)
            k_len = chunk.shape[1]
            if self._ens_weights is None or self._ens_weights.device != chunk.device or len(self._ens_weights) != k_len:
                self._ens_weights = torch.exp(-coeff * torch.arange(k_len, device=chunk.device, dtype=torch.float32))
                self._ens_cumsum = torch.cumsum(self._ens_weights, dim=0)
            if self._ens_actions is None:
                self._ens_actions = chunk.clone()
                self._ens_counts = torch.ones((k_len,), device=chunk.device, dtype=torch.long)
            else:
                cnt = self._ens_counts[:-1]
                w_prev = self._ens_cumsum[cnt - 1].view(1, -1, 1)
                w_new = self._ens_weights[cnt].view(1, -1, 1)
                self._ens_actions[:, :-1] = (self._ens_actions[:, :-1] * w_prev + chunk[:, :-1] * w_new) / (w_prev + w_new)
                self._ens_actions[:, -1] = chunk[:, -1]
                self._ens_counts[:-1] = (cnt + 1).clamp(max=k_len)
                self._ens_counts[-1] = 1
            action = self._ens_actions[:, 0].clone()
            self._ens_actions = torch.cat([self._ens_actions[:, 1:], torch.zeros_like(self._ens_actions[:, :1])], dim=1)
            self._ens_counts = torch.cat([self._ens_counts[1:], torch.zeros_like(self._ens_counts[:1])], dim=0)
            return action

        if not self._action_queue:
            pred_n, _, _ = self.forward_model(state, images, actions=None)
            chunk = self._unnorm_action(pred_n)  # (B, K, act_dim)
            k = n_action_steps or self.cfg.n_action_steps
            assert 1 <= k <= chunk.shape[1], f"n_action_steps={k} exceeds chunk_size={chunk.shape[1]}"
            for i in range(k):
                self._action_queue.append(chunk[:, i, :])
        return self._action_queue.popleft()

    def export_checkpoint(self, extra: dict | None = None) -> dict:
        ckpt = {
            "policy_type": "act",
            "config": asdict(self.cfg),
            "stats": {
                "state": {"mean": self.state_mean.cpu().tolist(), "std": self.state_std.cpu().tolist()},
                "action": {"mean": self.action_mean.cpu().tolist(), "std": self.action_std.cpu().tolist()},
            },
            "state_dict": self.state_dict(),
        }
        if extra:
            ckpt.update(extra)
        return ckpt

    @classmethod
    def from_checkpoint(cls, path: str, device: str = "cuda") -> "ACTPolicy":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        assert ckpt["policy_type"] == "act", f"Expected act checkpoint, got {ckpt.get('policy_type')}"
        cfg_dict = dict(ckpt["config"])
        cfg_dict["cam_shapes"] = {k: tuple(v) for k, v in cfg_dict["cam_shapes"].items()}
        if cfg_dict.get("state_slice") is not None:
            cfg_dict["state_slice"] = tuple(cfg_dict["state_slice"])
        cfg_dict["pretrained_backbone"] = False  # Weights come from checkpoint
        model = cls(ACTConfig(**cfg_dict), ckpt["stats"])
        model.load_state_dict(ckpt["state_dict"])
        return model.to(device).eval()
