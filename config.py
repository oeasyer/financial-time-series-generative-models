"""
配置模块 —— 所有模型和实验的超参数集中管理
论文: 金融时间序列生成模型比较研究：GAN、VAE与扩散模型
"""

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class DataConfig:
    """数据配置"""
    stocks: Tuple[str, ...] = (
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
        "JPM", "BAC", "WFC", "GS", "MS",
        "XOM", "CVX", "COP", "SLB", "EOG",
        "JNJ", "PFE", "UNH", "ABBV", "MRK",
        "WMT", "HD", "MCD", "NKE", "SBUX",
        "SPY", "QQQ", "IWM", "DIA", "XLF",
    )
    start_date: str = "2015-01-01"
    end_date: str = "2024-12-31"
    window_length: int = 60
    stride: int = 1
    normalization_window: int = 60
    train_ratio: float = 0.6
    val_ratio: float = 0.2
    test_ratio: float = 0.2
    asset_subsets: Tuple[int, ...] = (10, 20, 30)


@dataclass
class WGANConfig:
    """WGAN-GP + TCN 超参数"""
    latent_dim: int = 100
    hidden_channels: list = None
    critic_iterations: int = 5
    gradient_penalty_lambda: float = 10.0
    lr_g: float = 1e-4
    lr_d: float = 1e-4
    batch_size: int = 64
    num_epochs: int = 500
    beta1: float = 0.5
    beta2: float = 0.9
    tcn_dilations: list = None
    critic_channels: list = None

    def __post_init__(self):
        if self.hidden_channels is None:
            self.hidden_channels = [64, 128, 256]
        if self.tcn_dilations is None:
            self.tcn_dilations = [1, 2, 4, 8]
        if self.critic_channels is None:
            self.critic_channels = [64, 128, 256, 512]


@dataclass
class TCVAEConfig:
    """TC-VAE 超参数"""
    latent_dim: int = 32
    hidden_channels: list = None
    num_realnvp_layers: int = 6
    beta: float = 1.0
    beta_warmup_epochs: int = 100
    lr: float = 1e-3
    batch_size: int = 64
    num_epochs: int = 500
    beta1: float = 0.9
    beta2: float = 0.999
    lstm_hidden: int = 128

    def __post_init__(self):
        if self.hidden_channels is None:
            self.hidden_channels = [128, 256, 512]


@dataclass
class DDPMConfig:
    """DDPM 超参数"""
    diffusion_steps: int = 1000
    base_channels: int = 64
    channel_multipliers: tuple = (1, 2, 4, 8)
    noise_schedule: str = "cosine"
    cosine_s: float = 0.008
    ema_decay: float = 0.995
    attention_resolution: int = 16
    lr: float = 2e-4
    batch_size: int = 64
    num_epochs: int = 500
    beta1: float = 0.9
    beta2: float = 0.999
    ddim_steps: int = 50


@dataclass
class ExperimentConfig:
    """实验配置"""
    seed: int = 42
    device: str = "cuda"
    num_assets: int = 20
    num_synthetic_samples: int = 2000
    early_stopping_patience: int = 50
    portfolio_roll_windows: int = 24
    portfolio_est_window: int = 60
    portfolio_test_window: int = 20


@dataclass
class Config:
    """总配置"""
    data: DataConfig = None
    wgan: WGANConfig = None
    tcvae: TCVAEConfig = None
    ddpm: DDPMConfig = None
    experiment: ExperimentConfig = None

    def __post_init__(self):
        if self.data is None:
            self.data = DataConfig()
        if self.wgan is None:
            self.wgan = WGANConfig()
        if self.tcvae is None:
            self.tcvae = TCVAEConfig()
        if self.ddpm is None:
            self.ddpm = DDPMConfig()
        if self.experiment is None:
            self.experiment = ExperimentConfig()
