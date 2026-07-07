# 金融时间序列生成模型比较研究：GAN、VAE与扩散模型

> A Comparative Study of Generative Models for Financial Time Series: GAN, VAE, and Diffusion Models

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/pytorch-2.x-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## 概述

本项目对三种主流深度生成架构在金融时间序列生成任务上进行了系统、受控的比较：

| 模型 | 骨干架构 | 关键创新 |
|------|---------|---------|
| **WGAN-GP+TCN** | Wasserstein GAN + 时序卷积网络 | 梯度惩罚(λ=10) + 膨胀因果卷积 |
| **TC-VAE** | 时间因果VAE + RealNVP流先验 | 因果编解码 + K=6仿射耦合层 |
| **DDPM** | 去噪扩散概率模型 + 1D U-Net | 余弦调度 + DDIM加速(50步) |

### 核心发现

- **WGAN-GP**：风格距离 **0.041**，边际分布匹配最优
- **TC-VAE**：Frobenius误差 **0.019**，相关性保持压倒性优势，Sharpe **0.72**（+24%）
- **DDPM**：最均衡的权衡，最大回撤 **−10.5%**（下行保护最佳）

## 项目结构

```
├── config.py                  # 超参数集中管理
├── data_loader.py             # yFinance + 滚动标准化 + 滑动窗口
├── train.py                   # 统一训练循环
├── run_experiments.py         # 主实验编排（实验一至五）
├── utils.py                   # 种子设置 / 可视化
├── requirements.txt           # 依赖环境
├── models/
│   ├── wgan_gp_tcn.py         # WGAN-GP + TCN
│   ├── tc_vae.py              # TC-VAE + RealNVP
│   └── ddpm.py                # DDPM + 1D U-Net
└── evaluate/
    ├── stylized_facts.py      # 风格化事实评估
    ├── correlation_metrics.py # 多资产相关性指标
    └── downstream_tasks.py    # 投资组合优化 + VaR回测
```

## 快速开始

### 安装

```bash
git clone https://github.com/oeasyer/financial-time-series-generative-models.git
cd financial-time-series-generative-models
pip install -r requirements.txt
```

### 运行完整实验

```bash
python run_experiments.py
```

### 单独训练模型

```python
from config import Config
from data_loader import prepare_data
from train import train_wgan_gp, train_tc_vae, train_ddpm

cfg = Config()
data = prepare_data(cfg.data, num_assets=20)

# 训练 WGAN-GP+TCN
wgan = train_wgan_gp(data["train"], data["val"], cfg.wgan)

# 训练 TC-VAE
tcvae = train_tc_vae(data["train"], data["val"], cfg.tcvae)

# 训练 DDPM
ddpm = train_ddpm(data["train"], data["val"], cfg.ddpm)
```

## 数据

30只标普500成分股 + 5只ETF，2015年1月至2024年12月，日度对数收益率，60天滚动标准化窗口。

| 行业 | 股票 |
|------|------|
| 科技 | AAPL, MSFT, GOOGL, AMZN, NVDA |
| 金融 | JPM, BAC, WFC, GS, MS |
| 能源 | XOM, CVX, COP, SLB, EOG |
| 医疗 | JNJ, PFE, UNH, ABBV, MRK |
| 消费 | WMT, HD, MCD, NKE, SBUX |
| ETF | SPY, QQQ, IWM, DIA, XLF |

## 评估框架

### 维度一：风格化事实
超额峰度 · 波动率聚集 · 杠杆效应 · 自相关 · KS检验

### 维度二：相关性保真度
Frobenius误差 · 谱距离 · 尾部相依误差 · 条件数比率

### 维度三：下游效用
滚动窗口均值-方差优化 · Sharpe比率 · VaR回测

## 引用

```bibtex
@article{financial-gen-models-comparison,
  title     = {金融时间序列生成模型的比较研究：GAN、VAE与扩散模型的实证分析},
  journal   = {Working Paper},
  year      = {2025},
  note      = {目标期刊: Journal of Financial and Quantitative Analysis (JFQA)}
}
```

## 参考文献

1. Acciaio, B., et al. *Time-Causal VAE*. arXiv:2411.02947, 2024.
2. Arjovsky, M., et al. *Wasserstein GAN*. ICML, 2017.
3. Cont, R. *Empirical properties of asset returns*. Quantitative Finance, 2001.
4. Gulrajani, I., et al. *Improved Training of Wasserstein GANs*. NeurIPS, 2017.
5. Ho, J., et al. *Denoising Diffusion Probabilistic Models*. NeurIPS, 2020.
6. Wiese, M., et al. *Quant GANs*. Quantitative Finance, 2020.

## License

MIT License
