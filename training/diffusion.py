"""Diffusion Policy — pure PyTorch + torchvision implementation (zero diffusers dependency).

Faithful to Chi et al. (RSS 2023) and SonoGym's LeRobot Diffusion Policy configuration:
  - ResNet18 visual encoder with BatchNorm -> GroupNorm + SpatialSoftmax (32 keypoints/camera)
  - Random crop during training / center crop at eval (90% spatial crop)
  - Conditional 1D UNet (`down_dims=[512, 1024, 2048]`, `kernel_size=5`, `n_groups=8`, FiLM scale+bias)
  - Cosine (`squaredcos_cap_v2`) 100-step DDPM noise schedule (exact match to diffusers.DDPMScheduler)
  - MIN_MAX [-1, 1] state/action normalization baked into checkpoint for direct 4090 `sg6` evaluation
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
class DiffusionConfig:
    state_dim: int
    action_dim: int
    cameras: list[str]
    cam_shapes: dict[str, tuple[int, int]]
    n_obs_steps: int = 2
    horizon: int = 16
    n_action_steps: int = 8
    down_dims: tuple[int, ...] = (512, 1024, 2048)
    kernel_size: int = 5
    n_groups: int = 8
    diffusion_step_embed_dim: int = 128
    spatial_softmax_num_keypoints: int = 32
    use_group_norm: bool = True
    pretrained_backbone: bool = False
    crop_ratio: float = 0.9
    num_train_timesteps: int = 100
    num_inference_steps: int = 100
    clip_sample_range: float = 1.0


def _replace_bn_with_gn(module: nn.Module) -> nn.Module:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            num_ch = child.num_features
            groups = 32 if num_ch % 32 == 0 else (16 if num_ch % 16 == 0 else 8)
            setattr(module, name, nn.GroupNorm(groups, num_ch))
        else:
            _replace_bn_with_gn(child)
    return module


class SpatialSoftmax(nn.Module):
    def __init__(self, in_channels: int, num_kp: int):
        super().__init__()
        self.nets = nn.Conv2d(in_channels, num_kp, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.nets(x)  # (B, K, H, W)
        b, k, h, w = x.shape
        attn = F.softmax(x.reshape(b * k, h * w), dim=-1).reshape(b, k, h, w)
        pos_x = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype)
        pos_y = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype)
        exp_x = (attn.sum(dim=2) * pos_x.view(1, 1, w)).sum(dim=-1)
        exp_y = (attn.sum(dim=3) * pos_y.view(1, 1, h)).sum(dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)  # (B, 2*K)


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        scale = math.log(10000.0) / (half - 1)
        emb = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * -scale)
        emb = t.float().unsqueeze(-1) * emb.unsqueeze(0)
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class Conv1dBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, n_groups: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(n_groups, out_ch),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConditionalResidualBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, kernel_size: int, n_groups: int):
        super().__init__()
        self.blocks = nn.ModuleList([
            Conv1dBlock(in_ch, out_ch, kernel_size, n_groups),
            Conv1dBlock(out_ch, out_ch, kernel_size, n_groups),
        ])
        self.cond_encoder = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, out_ch * 2))
        self.residual_conv = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        out = self.blocks[0](x)
        scale, bias = self.cond_encoder(cond).unsqueeze(-1).chunk(2, dim=1)
        out = (scale + 1.0) * out + bias
        out = self.blocks[1](out)
        return out + self.residual_conv(x)


class ConditionalUnet1D(nn.Module):
    def __init__(self, input_dim: int, global_cond_dim: int, down_dims: tuple[int, ...], kernel_size: int, n_groups: int, step_dim: int):
        super().__init__()
        cond_dim = step_dim + global_cond_dim
        self.step_encoder = nn.Sequential(
            SinusoidalPosEmb(step_dim),
            nn.Linear(step_dim, step_dim * 4),
            nn.Mish(),
            nn.Linear(step_dim * 4, step_dim),
        )
        all_dims = [input_dim, *down_dims]
        in_out = list(zip(all_dims[:-1], all_dims[1:]))

        self.down_modules = nn.ModuleList()
        for idx, (d_in, d_out) in enumerate(in_out):
            is_last = idx == len(in_out) - 1
            self.down_modules.append(
                nn.ModuleList([
                    ConditionalResidualBlock1D(d_in, d_out, cond_dim, kernel_size, n_groups),
                    ConditionalResidualBlock1D(d_out, d_out, cond_dim, kernel_size, n_groups),
                    nn.Identity() if is_last else nn.Conv1d(d_out, d_out, 3, stride=2, padding=1),
                ])
            )

        mid_dim = down_dims[-1]
        self.mid_modules = nn.ModuleList([
            ConditionalResidualBlock1D(mid_dim, mid_dim, cond_dim, kernel_size, n_groups),
            ConditionalResidualBlock1D(mid_dim, mid_dim, cond_dim, kernel_size, n_groups),
        ])

        self.up_modules = nn.ModuleList()
        for d_in, d_out in reversed(in_out[1:]):
            self.up_modules.append(
                nn.ModuleList([
                    nn.ConvTranspose1d(d_out, d_out, 4, stride=2, padding=1),
                    ConditionalResidualBlock1D(d_out + d_in, d_in, cond_dim, kernel_size, n_groups),
                    ConditionalResidualBlock1D(d_in, d_in, cond_dim, kernel_size, n_groups),
                ])
            )

        self.final_conv = nn.Sequential(
            Conv1dBlock(down_dims[0], down_dims[0], kernel_size, n_groups),
            nn.Conv1d(down_dims[0], input_dim, 1),
        )

    def forward(self, sample: torch.Tensor, timestep: torch.Tensor, global_cond: torch.Tensor) -> torch.Tensor:
        # sample: (B, T, act_dim) -> (B, act_dim, T)
        x = sample.transpose(1, 2)
        cond = torch.cat([self.step_encoder(timestep), global_cond], dim=-1)
        skips = []
        for idx, (r1, r2, down) in enumerate(self.down_modules):
            x = r1(x, cond)
            x = r2(x, cond)
            if idx < len(self.down_modules) - 1:
                skips.append(x)
            x = down(x)
        for mid in self.mid_modules:
            x = mid(x, cond)
        for up, r1, r2 in self.up_modules:
            x = up(x)
            x = torch.cat([x, skips.pop()], dim=1)
            x = r1(x, cond)
            x = r2(x, cond)
        return self.final_conv(x).transpose(1, 2)


def make_cosine_betas(num_timesteps: int, max_beta: float = 0.999) -> torch.Tensor:
    """Exact `squaredcos_cap_v2` beta schedule matching `diffusers.DDPMScheduler`."""
    betas = []
    for i in range(num_timesteps):
        t1 = i / num_timesteps
        t2 = (i + 1) / num_timesteps
        ab1 = math.cos((t1 + 0.008) / 1.008 * math.pi / 2.0) ** 2
        ab2 = math.cos((t2 + 0.008) / 1.008 * math.pi / 2.0) ** 2
        betas.append(min(1.0 - ab2 / ab1, max_beta))
    return torch.tensor(betas, dtype=torch.float32)


class DiffusionPolicy(nn.Module):
    def __init__(self, cfg: DiffusionConfig, stats: dict):
        super().__init__()
        self.cfg = cfg
        weights = ResNet18_Weights.IMAGENET1K_V1 if cfg.pretrained_backbone else None
        res = resnet18(weights=weights)
        backbone = nn.Sequential(res.conv1, res.bn1, res.relu, res.maxpool, res.layer1, res.layer2, res.layer3, res.layer4)
        if cfg.use_group_norm:
            backbone = _replace_bn_with_gn(backbone)
        self.backbone = backbone
        self.pools = nn.ModuleDict({cam: SpatialSoftmax(512, cfg.spatial_softmax_num_keypoints) for cam in cfg.cameras})

        obs_feat_dim = cfg.state_dim + len(cfg.cameras) * (2 * cfg.spatial_softmax_num_keypoints)
        self.unet = ConditionalUnet1D(
            input_dim=cfg.action_dim,
            global_cond_dim=obs_feat_dim * cfg.n_obs_steps,
            down_dims=tuple(cfg.down_dims),
            kernel_size=cfg.kernel_size,
            n_groups=cfg.n_groups,
            step_dim=cfg.diffusion_step_embed_dim,
        )

        # MIN_MAX [-1, 1] normalization (constant dims mapped to 0)
        st_min = torch.as_tensor(stats["state"]["min"], dtype=torch.float32)
        st_max = torch.as_tensor(stats["state"]["max"], dtype=torch.float32)
        ac_min = torch.as_tensor(stats["action"]["min"], dtype=torch.float32)
        ac_max = torch.as_tensor(stats["action"]["max"], dtype=torch.float32)
        self.register_buffer("state_min", st_min)
        self.register_buffer("state_span", torch.where((st_max - st_min) < 1e-6, torch.ones_like(st_min), st_max - st_min))
        self.register_buffer("state_const", (st_max - st_min) < 1e-6)
        self.register_buffer("action_min", ac_min)
        self.register_buffer("action_span", torch.where((ac_max - ac_min) < 1e-6, torch.ones_like(ac_min), ac_max - ac_min))
        self.register_buffer("img_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))

        betas = make_cosine_betas(cfg.num_train_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

        self._obs_states: deque[torch.Tensor] = deque(maxlen=cfg.n_obs_steps)
        self._obs_images: dict[str, deque[torch.Tensor]] = {c: deque(maxlen=cfg.n_obs_steps) for c in cfg.cameras}
        self._action_queue: deque[torch.Tensor] = deque()

    def _norm_state(self, s: torch.Tensor) -> torch.Tensor:
        out = 2.0 * (s - self.state_min) / self.state_span - 1.0
        return torch.where(self.state_const, torch.zeros_like(out), out)

    def _norm_action(self, a: torch.Tensor) -> torch.Tensor:
        return 2.0 * (a - self.action_min) / self.action_span - 1.0

    def _unnorm_action(self, a: torch.Tensor) -> torch.Tensor:
        return 0.5 * (a + 1.0) * self.action_span + self.action_min

    def _crop(self, x: torch.Tensor) -> torch.Tensor:
        if self.cfg.crop_ratio >= 1.0:
            return x
        _, _, h, w = x.shape
        ch = max(8, int(round(h * self.cfg.crop_ratio)))
        cw = max(8, int(round(w * self.cfg.crop_ratio)))
        if self.training:
            top = int(torch.randint(0, h - ch + 1, (1,)).item())
            left = int(torch.randint(0, w - cw + 1, (1,)).item())
        else:
            top = (h - ch) // 2
            left = (w - cw) // 2
        return x[:, :, top : top + ch, left : left + cw]

    def _encode_global_cond(self, state: torch.Tensor, images: dict[str, torch.Tensor]) -> torch.Tensor:
        # state: (B, To, state_dim); images[cam]: (B, To, 3, H, W)
        bsz, to, _ = state.shape
        feats = [self._norm_state(state)]
        for cam in self.cfg.cameras:
            x = images[cam].reshape(bsz * to, *images[cam].shape[2:])
            th, tw = self.cfg.cam_shapes[cam]
            if x.shape[-2] != th or x.shape[-1] != tw:
                x = F.interpolate(x, size=(th, tw), mode="bilinear", align_corners=False)
            x = self._crop(x)
            x = (x - self.img_mean) / self.img_std
            kp = self.pools[cam](self.backbone(x)).reshape(bsz, to, -1)
            feats.append(kp)
        return torch.cat(feats, dim=-1).reshape(bsz, -1)  # (B, To * obs_feat_dim)

    def compute_loss(self, batch: dict) -> tuple[torch.Tensor, dict[str, float]]:
        state = batch["state"]  # (B, To, state_dim)
        images = {cam: batch[f"image.{cam}"] for cam in self.cfg.cameras}
        actions = self._norm_action(batch["action"])  # (B, H, act_dim)
        global_cond = self._encode_global_cond(state, images)

        bsz = actions.shape[0]
        noise = torch.randn_like(actions)
        t = torch.randint(0, self.cfg.num_train_timesteps, (bsz,), device=actions.device, dtype=torch.long)
        s_a = self.sqrt_alphas_cumprod[t].view(bsz, 1, 1)
        s_om = self.sqrt_one_minus_alphas_cumprod[t].view(bsz, 1, 1)
        noisy = s_a * actions + s_om * noise
        pred_noise = self.unet(noisy, t, global_cond)
        loss = F.mse_loss(pred_noise, noise)
        return loss, {"loss": float(loss.item())}

    @torch.inference_mode()
    def sample_actions(self, state: torch.Tensor, images: dict[str, torch.Tensor]) -> torch.Tensor:
        bsz = state.shape[0]
        device = state.device
        global_cond = self._encode_global_cond(state, images)
        x = torch.randn((bsz, self.cfg.horizon, self.cfg.action_dim), device=device, dtype=torch.float32)

        num_steps = self.cfg.num_inference_steps or self.cfg.num_train_timesteps
        step_ratio = self.cfg.num_train_timesteps // num_steps
        timesteps = list(reversed(range(0, self.cfg.num_train_timesteps, max(1, step_ratio))))

        for idx, t_int in enumerate(timesteps):
            t_b = torch.full((bsz,), t_int, device=device, dtype=torch.long)
            eps = self.unet(x, t_b, global_cond)
            ab_t = self.alphas_cumprod[t_int]
            x0 = (x - torch.sqrt(1.0 - ab_t) * eps) / torch.sqrt(ab_t)
            x0 = torch.clamp(x0, -self.cfg.clip_sample_range, self.cfg.clip_sample_range)

            if idx + 1 < len(timesteps):
                t_prev = timesteps[idx + 1]
                ab_prev = self.alphas_cumprod[t_prev]
                if step_ratio == 1:
                    # Standard DDPM posterior mean + variance
                    beta_t = self.betas[t_int]
                    alpha_t = self.alphas[t_int]
                    coef_x0 = (torch.sqrt(ab_prev) * beta_t) / (1.0 - ab_t)
                    coef_xt = (torch.sqrt(alpha_t) * (1.0 - ab_prev)) / (1.0 - ab_t)
                    mean = coef_x0 * x0 + coef_xt * x
                    var = ((1.0 - ab_prev) / (1.0 - ab_t)) * beta_t
                    x = mean + torch.sqrt(var.clamp_min(1e-20)) * torch.randn_like(x)
                else:
                    # Deterministic DDIM jump when num_inference_steps < num_train_timesteps
                    x = torch.sqrt(ab_prev) * x0 + torch.sqrt(1.0 - ab_prev) * eps
            else:
                x = x0
        return self._unnorm_action(x)

    def reset(self) -> None:
        self._obs_states.clear()
        for q in self._obs_images.values():
            q.clear()
        self._action_queue.clear()

    @torch.inference_mode()
    def select_action(self, state: torch.Tensor, images: dict[str, torch.Tensor], n_action_steps: int | None = None) -> torch.Tensor:
        # Maintain rolling n_obs_steps history (pad first frame on reset)
        if not self._obs_states:
            for _ in range(self.cfg.n_obs_steps):
                self._obs_states.append(state)
                for cam in self.cfg.cameras:
                    self._obs_images[cam].append(images[cam])
        else:
            self._obs_states.append(state)
            for cam in self.cfg.cameras:
                self._obs_images[cam].append(images[cam])

        if not self._action_queue:
            st_seq = torch.stack(list(self._obs_states), dim=1)  # (B, To, state_dim)
            img_seq = {cam: torch.stack(list(self._obs_images[cam]), dim=1) for cam in self.cfg.cameras}
            chunk = self.sample_actions(st_seq, img_seq)  # (B, H, act_dim), aligned with [t, t+1, ...]
            k = n_action_steps or self.cfg.n_action_steps
            assert 1 <= k <= chunk.shape[1], f"n_action_steps={k} exceeds horizon={chunk.shape[1]}"
            for i in range(k):
                self._action_queue.append(chunk[:, i, :])
        return self._action_queue.popleft()

    def export_checkpoint(self, extra: dict | None = None) -> dict:
        ckpt = {
            "policy_type": "diffusion",
            "config": asdict(self.cfg),
            "stats": {
                "state": {
                    "min": self.state_min.cpu().tolist(),
                    "max": (self.state_min + torch.where(self.state_const, torch.zeros_like(self.state_span), self.state_span)).cpu().tolist(),
                },
                "action": {
                    "min": self.action_min.cpu().tolist(),
                    "max": (self.action_min + self.action_span).cpu().tolist(),
                },
            },
            "state_dict": self.state_dict(),
        }
        if extra:
            ckpt.update(extra)
        return ckpt

    @classmethod
    def from_checkpoint(cls, path: str, device: str = "cuda") -> "DiffusionPolicy":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        assert ckpt["policy_type"] == "diffusion", f"Expected diffusion checkpoint, got {ckpt.get('policy_type')}"
        cfg_dict = dict(ckpt["config"])
        cfg_dict["cam_shapes"] = {k: tuple(v) for k, v in cfg_dict["cam_shapes"].items()}
        cfg_dict["down_dims"] = tuple(cfg_dict["down_dims"])
        cfg_dict["pretrained_backbone"] = False
        model = cls(DiffusionConfig(**cfg_dict), ckpt["stats"])
        model.load_state_dict(ckpt["state_dict"])
        return model.to(device).eval()
