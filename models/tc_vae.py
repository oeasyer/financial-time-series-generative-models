"""
时间因果变分自编码器 (TC-VAE) + RealNVP 流先验
参考文献: Acciaio et al. (2024), Dinh et al. (2017)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
import math


# ======================================================================
# RealNVP 归一化流
# ======================================================================

class AffineCouplingLayer(nn.Module):
    """RealNVP 仿射耦合层"""
    def __init__(self, dim: int, hidden_dim: int = 256, mask: torch.Tensor = None):
        super().__init__()
        self.dim = dim
        if mask is None:
            mask = torch.zeros(dim)
            mask[::2] = 1
        self.register_buffer("mask", mask)

        self.scale_net = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, dim), nn.Tanh(),
        )
        self.translate_net = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, z):
        mask = self.mask.to(z.device)
        masked_z = z * mask
        s = self.scale_net(masked_z) * (1 - mask)
        t = self.translate_net(masked_z) * (1 - mask)
        z_new = masked_z + (1 - mask) * (z * torch.exp(s) + t)
        log_det = s.sum(dim=-1)
        return z_new, log_det

    def inverse(self, z):
        mask = self.mask.to(z.device)
        masked_z = z * mask
        s = self.scale_net(masked_z) * (1 - mask)
        t = self.translate_net(masked_z) * (1 - mask)
        z_new = masked_z + (1 - mask) * ((z - t) * torch.exp(-s))
        log_det = -s.sum(dim=-1)
        return z_new, log_det


class RealNVP(nn.Module):
    """RealNVP 归一化流: K=6 层仿射耦合"""
    def __init__(self, dim, num_layers=6, hidden_dim=256):
        super().__init__()
        self.dim = dim
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            mask = torch.zeros(dim)
            if i % 2 == 0:
                mask[::2] = 1
            else:
                mask[1::2] = 1
            self.layers.append(AffineCouplingLayer(dim, hidden_dim, mask))

    def forward(self, z):
        log_det_total = torch.zeros(z.size(0), device=z.device)
        for layer in self.layers:
            z, log_det = layer(z)
            log_det_total = log_det_total + log_det
        return z, log_det_total

    def inverse(self, z):
        log_det_total = torch.zeros(z.size(0), device=z.device)
        for layer in reversed(self.layers):
            z, log_det = layer.inverse(z)
            log_det_total = log_det_total + log_det
        return z, log_det_total

    def log_prob(self, z):
        z0, log_det = self.inverse(z)
        log_p_base = -0.5 * (z0.size(1) * math.log(2 * math.pi) + (z0 ** 2).sum(dim=-1))
        return log_p_base + log_det


# ======================================================================
# 因果编码器
# ======================================================================

class CausalEncoder(nn.Module):
    """因果编码器: 1D causal conv + forward LSTM"""
    def __init__(self, input_dim, hidden_channels, latent_dim, lstm_hidden=128):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        conv_layers = []
        in_ch = input_dim
        for hc in hidden_channels:
            conv_layers.extend([
                nn.Conv1d(in_ch, hc, kernel_size=3, padding=2, padding_mode='zeros'),
                nn.ReLU(),
                nn.BatchNorm1d(hc),
            ])
            in_ch = hc
        self.conv_net = nn.Sequential(*conv_layers)

        self.lstm = nn.LSTM(
            input_size=hidden_channels[-1],
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=False,
        )

        self.fc_mu = nn.Linear(lstm_hidden, latent_dim)
        self.fc_logvar = nn.Linear(lstm_hidden, latent_dim)

    def forward(self, x):
        B, T, N = x.shape
        x_t = x.transpose(1, 2)  # (B, N, T)
        conv_out = self.conv_net(x_t)
        conv_out = conv_out[:, :, :T]
        conv_out = conv_out.transpose(1, 2)  # (B, T, hidden[-1])
        lstm_out, _ = self.lstm(conv_out)
        mu = self.fc_mu(lstm_out)
        logvar = self.fc_logvar(lstm_out)
        return mu, logvar


# ======================================================================
# 因果解码器
# ======================================================================

class CausalDecoder(nn.Module):
    """因果解码器: forward LSTM + causal transposed conv"""
    def __init__(self, latent_dim, hidden_channels, output_dim, lstm_hidden=128):
        super().__init__()
        self.output_dim = output_dim

        self.lstm = nn.LSTM(
            input_size=latent_dim,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=False,
        )

        reversed_channels = list(reversed(hidden_channels))
        upsample_layers = []
        in_ch = lstm_hidden
        for hc in reversed_channels:
            upsample_layers.extend([
                nn.ConvTranspose1d(in_ch, hc, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.BatchNorm1d(hc),
            ])
            in_ch = hc
        upsample_layers.append(nn.Conv1d(in_ch, output_dim, kernel_size=1))
        self.deconv_net = nn.Sequential(*upsample_layers)

    def forward(self, z):
        lstm_out, _ = self.lstm(z)
        lstm_t = lstm_out.transpose(1, 2)
        dec_out = self.deconv_net(lstm_t)
        dec_out = dec_out.transpose(1, 2)
        mu_x = dec_out
        return mu_x


# ======================================================================
# TC-VAE 完整模型
# ======================================================================

class TCVAE(nn.Module):
    """时间因果 VAE + RealNVP 流先验"""
    def __init__(self, input_dim, seq_len=60, latent_dim=32,
                 hidden_channels=None, lstm_hidden=128, num_realnvp_layers=6):
        super().__init__()
        if hidden_channels is None:
            hidden_channels = [128, 256, 512]

        self.latent_dim = latent_dim
        self.seq_len = seq_len

        self.encoder = CausalEncoder(
            input_dim=input_dim, hidden_channels=hidden_channels,
            latent_dim=latent_dim, lstm_hidden=lstm_hidden,
        )
        self.decoder = CausalDecoder(
            latent_dim=latent_dim, hidden_channels=hidden_channels,
            output_dim=input_dim, lstm_hidden=lstm_hidden,
        )
        self.flow_prior = RealNVP(
            dim=latent_dim * seq_len, num_layers=num_realnvp_layers,
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, beta=1.0):
        B, T, N = x.shape

        # Encode
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)

        # Decode
        recon_x = self.decoder(z)

        # Reconstruction loss (MSE)
        recon_loss = F.mse_loss(recon_x, x, reduction='sum') / B

        # KL divergence with flow prior
        z_flat = z.reshape(B, -1)
        mu_flat = mu.reshape(B, -1)
        logvar_flat = logvar.reshape(B, -1)

        log_q = -0.5 * (logvar_flat + (z_flat - mu_flat) ** 2 / torch.exp(logvar_flat)
                        + math.log(2 * math.pi))
        log_q = log_q.sum(dim=-1)

        log_p = self.flow_prior.log_prob(z_flat)
        kl_loss = (log_q - log_p).mean()

        loss = recon_loss + beta * kl_loss

        return {
            "loss": loss, "recon_loss": recon_loss, "kl_loss": kl_loss,
            "z": z, "recon_x": recon_x,
        }

    def sample(self, num_samples, device="cpu"):
        self.eval()
        with torch.no_grad():
            z0 = torch.randn(num_samples, self.latent_dim * self.seq_len, device=device)
            z_flat, _ = self.flow_prior(z0)
            z = z_flat.view(num_samples, self.seq_len, self.latent_dim)
            samples = self.decoder(z)
        return samples
