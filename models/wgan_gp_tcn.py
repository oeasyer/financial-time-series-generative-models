
"""
WGAN-GP + TCN 架构
带梯度惩罚的 Wasserstein GAN，使用时序卷积网络 (TCN) 作为骨干
参考文献: Gulrajani et al. (2017), Wiese et al. (2020)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


# ═══════════════════════════════════════════════════════════════════════
# TCN 组件
# ═══════════════════════════════════════════════════════════════════════

class CausalConv1d(nn.Module):
    """因果一维卷积 (仅使用过去信息, 左填充)"""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 dilation: int = 1):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=self.padding, dilation=dilation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        if self.padding > 0:
            out = out[:, :, :-self.padding]
        return out


class TCNResidualBlock(nn.Module):
    """带膨胀因果卷积的 TCN 残差块"""
    def __init__(self, in_channels: int, out_channels: int, dilation: int = 1,
                 dropout: float = 0.1):
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, 3, dilation)
        self.conv2 = CausalConv1d(out_channels, out_channels, 3, dilation)
        self.dropout = nn.Dropout(dropout)
        self.residual = nn.Conv1d(in_channels, out_channels, 1) \
            if in_channels != out_channels else nn.Identity()
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual(x)
        out = F.relu(self.conv1(x))
        out = self.dropout(out)
        out = self.conv2(out)
        out = F.relu(out + residual)
        return out


class TCNEncoder(nn.Module):
    """TCN 编码器: 多层膨胀因果卷积"""
    def __init__(self, input_channels: int, hidden_channels: List[int],
                 dilations: List[int], dropout: float = 0.1):
        super().__init__()
        layers = []
        in_ch = input_channels
        for hidden_ch in hidden_channels:
            for d in dilations:
                layers.append(TCNResidualBlock(in_ch, hidden_ch, d, dropout))
                in_ch = hidden_ch
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


# ═══════════════════════════════════════════════════════════════════════
# WGAN 生成器
# ═══════════════════════════════════════════════════════════════════════

class WGANGenerator(nn.Module):
    """
    WGAN-GP 生成器
    架构: FC -> expand -> Upsample+TCN -> Upsample+TCN -> 1x1 Conv
    """
    def __init__(self, latent_dim: int = 100, output_dim: int = 20,
                 seq_len: int = 60, hidden_channels: List[int] = None):
        super().__init__()
        if hidden_channels is None:
            hidden_channels = [64, 128, 256]

        self.seq_len = seq_len
        self.output_dim = output_dim
        self.init_seq_len = seq_len // 4  # T/4 = 15

        # (i) FC: z -> (hidden[0] * T/4)
        self.fc = nn.Linear(latent_dim, hidden_channels[0] * self.init_seq_len)

        # (ii) TCN blocks between upsampling
        self.tcn_block1 = TCNResidualBlock(hidden_channels[0], hidden_channels[0], dilation=2)
        self.tcn_block2 = TCNResidualBlock(hidden_channels[1], hidden_channels[1], dilation=4)
        self.tcn_block3 = TCNResidualBlock(hidden_channels[2], hidden_channels[2], dilation=4)

        # Transposed conv upsampling: 15 -> 30 -> 60
        self.upsample1 = nn.ConvTranspose1d(
            hidden_channels[0], hidden_channels[1],
            kernel_size=4, stride=2, padding=1
        )
        self.upsample2 = nn.ConvTranspose1d(
            hidden_channels[1], hidden_channels[2],
            kernel_size=4, stride=2, padding=1
        )

        # (iii) 1x1 conv -> N output channels
        self.output_conv = nn.Conv1d(hidden_channels[2], output_dim, kernel_size=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        batch_size = z.shape[0]
        x = self.fc(z)
        x = x.view(batch_size, -1, self.init_seq_len)  # (B, 64, 15)

        x = self.tcn_block1(x)
        x = self.upsample1(x)   # (B, 128, 30)
        x = self.tcn_block2(x)
        x = self.upsample2(x)   # (B, 256, 60)
        x = self.tcn_block3(x)

        x = self.output_conv(x)  # (B, output_dim, 60)
        x = x.transpose(1, 2)   # (B, 60, output_dim)
        return x


# ═══════════════════════════════════════════════════════════════════════
# WGAN 评判器 (Critic)
# ═══════════════════════════════════════════════════════════════════════

class WGANCritic(nn.Module):
    """
    WGAN 评判器
    TCN encoder -> Global Avg Pool -> FC layers
    """
    def __init__(self, input_dim: int = 20, seq_len: int = 60,
                 critic_channels: List[int] = None,
                 tcn_dilations: List[int] = None):
        super().__init__()
        if critic_channels is None:
            critic_channels = [64, 128, 256, 512]
        if tcn_dilations is None:
            tcn_dilations = [1, 2, 4, 8]

        self.encoder = TCNEncoder(
            input_channels=input_dim,
            hidden_channels=critic_channels,
            dilations=tcn_dilations,
        )
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(critic_channels[-1], 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)  # (B, T, N) -> (B, N, T)
        features = self.encoder(x)
        pooled = self.global_pool(features).squeeze(-1)
        score = self.fc(pooled)
        return score


# ═══════════════════════════════════════════════════════════════════════
# 梯度惩罚
# ═══════════════════════════════════════════════════════════════════════

def compute_gradient_penalty(critic, real_samples, fake_samples, lambda_gp=10.0):
    """WGAN-GP 梯度惩罚"""
    batch_size = real_samples.size(0)
    device = real_samples.device
    alpha = torch.rand(batch_size, 1, 1, device=device)
    interpolates = alpha * real_samples + (1 - alpha) * fake_samples
    interpolates.requires_grad_(True)

    d_interpolates = critic(interpolates)
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=torch.ones_like(d_interpolates),
        create_graph=True,
        retain_graph=True,
    )[0]

    gradients = gradients.reshape(batch_size, -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return lambda_gp * gradient_penalty


# ═══════════════════════════════════════════════════════════════════════
# WGAN-GP+TCN 完整模型
# ═══════════════════════════════════════════════════════════════════════

class WGANGPTCN(nn.Module):
    """WGAN-GP+TCN wrapper"""
    def __init__(self, generator, critic):
        super().__init__()
        self.generator = generator
        self.critic = critic

    def sample(self, num_samples: int, latent_dim: int, device: str = "cpu"):
        """生成合成样本"""
        self.generator.eval()
        with torch.no_grad():
            z = torch.randn(num_samples, latent_dim, device=device)
            samples = self.generator(z)
        return samples
