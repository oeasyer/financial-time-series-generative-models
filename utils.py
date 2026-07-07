
"""
工具函数: 种子设置, 结果格式化, 可视化
"""

import random
import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Optional


def set_seed(seed: int = 42):
    """固定所有随机种子以确保可复现性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(prefer: str = "cuda") -> str:
    """获取可用设备"""
    if prefer == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def format_results_table(metrics: dict, model_names: list) -> pd.DataFrame:
    """
    将指标字典格式化为论文风格的表格

    Args:
        metrics: {metric_name: {model_name: value}}
        model_names: 模型名称列表

    Returns:
        DataFrame
    """
    df = pd.DataFrame(metrics, index=model_names)
    return df


def plot_training_curves(losses: Dict[str, list], save_path: str = "training_curves.png"):
    """
    绘制训练损失曲线

    Args:
        losses: {model_name: [loss_values]}
        save_path: 保存路径
    """
    plt.figure(figsize=(10, 6))
    for name, loss_list in losses.items():
        plt.plot(loss_list, label=name, alpha=0.8)

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Curves")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_correlation_heatmap(corr_matrix: np.ndarray, tickers: list,
                             title: str = "Correlation Matrix",
                             save_path: str = "corr_heatmap.png"):
    """
    绘制相关性矩阵热力图

    Args:
        corr_matrix: (N, N) 相关性矩阵
        tickers: 股票代码列表
        title: 图表标题
        save_path: 保存路径
    """
    plt.figure(figsize=(12, 10))
    im = plt.imshow(corr_matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    plt.colorbar(im, label="Correlation")
    plt.xticks(range(len(tickers)), tickers, rotation=90, fontsize=8)
    plt.yticks(range(len(tickers)), tickers, fontsize=8)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def print_results_summary(results: dict):
    """以论文风格打印结果摘要"""
    print("\n" + "=" * 70)
    print("实验结果摘要")
    print("=" * 70)

    for section, data in results.items():
        print(f"\n{'─' * 50}")
        print(f"  {section}")
        print(f"{'─' * 50}")
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, float):
                    print(f"    {k}: {v:.4f}")
                elif isinstance(v, tuple) and len(v) == 2:
                    print(f"    {k}: {v[0]:.4f} +/- {v[1]:.4f}")
                else:
                    print(f"    {k}: {v}")
        else:
            print(f"    {data}")

    print("\n" + "=" * 70)
