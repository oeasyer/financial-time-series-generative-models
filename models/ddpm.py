"""
DDPM + 1D U-Net
References: Ho et al. (2020), Nichol & Dhariwal (2021)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import copy
from typing import Tuple


class SinusoidalPositionEmbedding(nn.Module):
    """Sinusoidal time step embedding"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class ResBlock1D(nn.Module):
    """1D Residual block with GroupNorm, SiLU, and time conditioning"""
    def __init__(self, in_channels, out_channels, time_emb_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv1d(in_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 3, padding=1)
        self.dropout = nn.Dropout(dropout)
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, out_channels))
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, t_emb):
        t_proj = self.time_mlp(t_emb).unsqueeze(-1)
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)
        h = h + t_proj
        h = self.norm2(h)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)
        return h + self.residual(x)


class SelfAttention1D(nn.Module):
    """1D self-attention layer"""
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.channels = channels
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv1d(channels, channels * 3, 1)
        self.proj = nn.Conv1d(channels, channels, 1)

    def forward(self, x):
        B, C, T = x.shape
        h = self.norm(x)
        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=1)
        head_dim = C // self.num_heads
        q = q.view(B, self.num_heads, head_dim, T)
        k = k.view(B, self.num_heads, head_dim, T)
        v = v.view(B, self.num_heads, head_dim, T)
        scale = head_dim ** -0.5
        attn = torch.matmul(q.transpose(-2, -1), k) * scale
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(v, attn.transpose(-2, -1))
        out = out.reshape(B, C, T)
        out = self.proj(out)
        return x + out


class DownBlock(nn.Module):
    """U-Net down-sampling block"""
    def __init__(self, in_channels, out_channels, time_emb_dim, has_attention=False, downsample=True):
        super().__init__()
        self.res_block = ResBlock1D(in_channels, out_channels, time_emb_dim)
        self.attention = SelfAttention1D(out_channels) if has_attention else nn.Identity()
        self.downsample = nn.Conv1d(out_channels, out_channels, 3, stride=2, padding=1) if downsample else nn.Identity()

    def forward(self, x, t_emb):
        h = self.res_block(x, t_emb)
        h = self.attention(h)
        skip = h
        h = self.downsample(h)
        return h, skip


class UpBlock(nn.Module):
    """U-Net up-sampling block with skip connection"""
    def __init__(self, in_channels, skip_channels, out_channels, time_emb_dim,
                 has_attention=False, upsample=True):
        super().__init__()
        self.res_block = ResBlock1D(in_channels + skip_channels, out_channels, time_emb_dim)
        self.attention = SelfAttention1D(out_channels) if has_attention else nn.Identity()
        self.do_upsample = upsample
        if upsample:
            self.upsample_conv = nn.Conv1d(out_channels, out_channels, 3, padding=1)
        else:
            self.upsample_conv = nn.Identity()

    def forward(self, x, skip, t_emb):
        # Match sizes before concatenation
        if x.shape[-1] != skip.shape[-1]:
            x = F.interpolate(x, size=skip.shape[-1], mode='nearest')
        x = torch.cat([x, skip], dim=1)
        h = self.res_block(x, t_emb)
        h = self.attention(h)
        if self.do_upsample:
            h = F.interpolate(h, scale_factor=2, mode='nearest')
            h = self.upsample_conv(h)
        return h


class MidBlock(nn.Module):
    """U-Net middle block: ResBlock + Attention + ResBlock"""
    def __init__(self, channels, time_emb_dim):
        super().__init__()
        self.res_block1 = ResBlock1D(channels, channels, time_emb_dim)
        self.attention = SelfAttention1D(channels)
        self.res_block2 = ResBlock1D(channels, channels, time_emb_dim)

    def forward(self, x, t_emb):
        x = self.res_block1(x, t_emb)
        x = self.attention(x)
        x = self.res_block2(x, t_emb)
        return x


class UNet1D(nn.Module):
    """1D U-Net for time series denoising"""
    def __init__(self, in_channels, base_channels=64, channel_multipliers=(1, 2, 4, 8),
                 time_emb_dim=256, attention_resolutions=(16,)):
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        self.init_conv = nn.Conv1d(in_channels, base_channels, 3, padding=1)

        # Down-sampling path
        self.down_blocks = nn.ModuleList()
        ch = base_channels
        resolution = 60
        for i, mult in enumerate(channel_multipliers):
            out_ch = base_channels * mult
            has_attn = resolution in attention_resolutions
            is_last = (i == len(channel_multipliers) - 1)
            self.down_blocks.append(DownBlock(ch, out_ch, time_emb_dim, has_attn, downsample=not is_last))
            ch = out_ch
            resolution //= 2

        self.mid_block = MidBlock(ch, time_emb_dim)

        # Up-sampling path
        # Record down block output channels for skip connections
        down_out_channels = [base_channels]
        for mult in channel_multipliers:
            down_out_channels.append(base_channels * mult)
        # down_out_channels: [64, 64, 128, 256, 512] — init_conv + each DB output

        self.up_blocks = nn.ModuleList()
        reversed_multipliers = list(reversed(channel_multipliers))
        rev_skip_channels = list(reversed(down_out_channels[1:]))  # [512, 256, 128, 64]
        for i, mult in enumerate(reversed_multipliers):
            out_ch = base_channels * mult
            skip_ch = rev_skip_channels[i]
            has_attn = resolution in attention_resolutions
            is_last = (i == len(reversed_multipliers) - 1)
            self.up_blocks.append(UpBlock(ch, skip_ch, out_ch, time_emb_dim,
                                          has_attn, upsample=not is_last))
            ch = out_ch
            resolution *= 2

        self.final_norm = nn.GroupNorm(8, base_channels)
        self.final_conv = nn.Conv1d(base_channels, in_channels, 1)

    def forward(self, x, t):
        t_emb = self.time_mlp(t)
        h = self.init_conv(x)
        skips = []
        for down_block in self.down_blocks:
            h, skip = down_block(h, t_emb)
            skips.append(skip)
        h = self.mid_block(h, t_emb)
        skips = list(reversed(skips))
        for up_block, skip in zip(self.up_blocks, skips):
            h = up_block(h, skip, t_emb)
        h = self.final_norm(h)
        h = F.silu(h)
        h = self.final_conv(h)
        return h


def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps)
    alpha_bar = torch.cos((t / timesteps + s) / (1 + s) * math.pi * 0.5) ** 2
    alpha_bar = alpha_bar / alpha_bar[0]
    betas = 1 - alpha_bar[1:] / alpha_bar[:-1]
    return torch.clamp(betas, max=0.999)


class DDPM(nn.Module):
    """Denoising Diffusion Probabilistic Model for financial time series"""
    def __init__(self, input_dim, seq_len=60, diffusion_steps=1000, base_channels=64,
                 channel_multipliers=(1, 2, 4, 8), noise_schedule="cosine",
                 cosine_s=0.008, ema_decay=0.995):
        super().__init__()
        self.diffusion_steps = diffusion_steps
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.ema_decay = ema_decay

        self.denoise_fn = UNet1D(
            in_channels=input_dim, base_channels=base_channels,
            channel_multipliers=channel_multipliers,
        )

        self.ema_model = None
        if ema_decay > 0:
            self.ema_model = copy.deepcopy(self.denoise_fn)
            for p in self.ema_model.parameters():
                p.requires_grad_(False)

        if noise_schedule == "cosine":
            betas = cosine_beta_schedule(diffusion_steps, cosine_s)
        else:
            betas = torch.linspace(1e-4, 0.02, diffusion_steps)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", 1.0 - betas)
        self.register_buffer("alpha_bars", torch.cumprod(1.0 - betas, dim=0))
        self.register_buffer("alpha_bars_prev", torch.cat([torch.tensor([1.0]), self.alpha_bars[:-1]]))
        self.register_buffer("posterior_variance",
                             betas * (1.0 - self.alpha_bars_prev) / (1.0 - self.alpha_bars))

    def update_ema(self):
        if self.ema_model is None:
            return
        with torch.no_grad():
            for ema_p, model_p in zip(self.ema_model.parameters(), self.denoise_fn.parameters()):
                ema_p.data = self.ema_decay * ema_p.data + (1 - self.ema_decay) * model_p.data

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        alpha_bar_t = self.alpha_bars[t].view(-1, 1, 1)
        return torch.sqrt(alpha_bar_t) * x0 + torch.sqrt(1.0 - alpha_bar_t) * noise

    def forward(self, x):
        B = x.shape[0]
        device = x.device
        x = x.transpose(1, 2)  # (B, T, N) -> (B, N, T)
        t = torch.randint(0, self.diffusion_steps, (B,), device=device)
        noise = torch.randn_like(x)
        x_t = self.q_sample(x, t, noise)
        noise_pred = self.denoise_fn(x_t, t)
        loss = F.mse_loss(noise_pred, noise)
        return {"loss": loss, "mse_loss": loss}

    @torch.no_grad()
    def p_sample_ddim(self, x_t, t, t_prev, use_ema=True):
        model = self.ema_model if (use_ema and self.ema_model is not None) else self.denoise_fn
        device = x_t.device
        B = x_t.shape[0]
        t_tensor = torch.full((B,), t, device=device, dtype=torch.long)
        noise_pred = model(x_t, t_tensor)
        alpha_bar_t = self.alpha_bars[t]
        alpha_bar_prev = self.alpha_bars[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=device)
        x0_pred = (x_t - torch.sqrt(1.0 - alpha_bar_t) * noise_pred) / torch.sqrt(alpha_bar_t)
        dir_xt = torch.sqrt(1.0 - alpha_bar_prev) * noise_pred
        x_prev = torch.sqrt(alpha_bar_prev) * x0_pred + dir_xt
        return x_prev

    @torch.no_grad()
    def sample(self, num_samples, device="cpu", use_ddim=True, ddim_steps=50):
        self.eval()
        x = torch.randn(num_samples, self.input_dim, self.seq_len, device=device)
        if use_ddim:
            step_size = self.diffusion_steps // ddim_steps
            timesteps = list(range(0, self.diffusion_steps, step_size))
            for i in range(len(timesteps) - 1, -1, -1):
                t = timesteps[i]
                t_prev = timesteps[i - 1] if i > 0 else -1
                x = self.p_sample_ddim(x, t, t_prev)
        else:
            for t in range(self.diffusion_steps - 1, -1, -1):
                x = self._p_sample_full(x, t)
        return x.transpose(1, 2)  # (B, N, T) -> (B, T, N)

    @torch.no_grad()
    def _p_sample_full(self, x_t, t, use_ema=True):
        model = self.ema_model if (use_ema and self.ema_model is not None) else self.denoise_fn
        device = x_t.device
        B = x_t.shape[0]
        t_tensor = torch.full((B,), t, device=device, dtype=torch.long)
        noise_pred = model(x_t, t_tensor)
        alpha = self.alphas[t]
        alpha_bar = self.alpha_bars[t]
        beta = self.betas[t]
        mean = (1.0 / torch.sqrt(alpha)) * (x_t - (beta / torch.sqrt(1.0 - alpha_bar)) * noise_pred)
        if t > 0:
            noise = torch.randn_like(x_t)
            sigma = torch.sqrt(self.posterior_variance[t])
            mean = mean + sigma * noise
        return mean
