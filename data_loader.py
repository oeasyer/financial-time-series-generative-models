"""
数据加载与预处理模块
使用 yFinance 获取真实市场数据，执行滚动标准化和滑动窗口分割
"""

import numpy as np
import pandas as pd
import yfinance as yf
from typing import Tuple, Optional, List
from config import DataConfig
import warnings
warnings.filterwarnings("ignore")


def download_stock_data(
    tickers: Tuple[str, ...],
    start_date: str = "2015-01-01",
    end_date: str = "2024-12-31",
) -> pd.DataFrame:
    """
    从 Yahoo Finance 下载调整后收盘价数据

    Args:
        tickers: 股票代码元组
        start_date: 起始日期
        end_date: 结束日期

    Returns:
        DataFrame: 每列为一只股票的调整后收盘价
    """
    print(f"正在下载 {len(tickers)} 只资产数据 ({start_date} 至 {end_date})...")
    data = yf.download(
        list(tickers),
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
    )

    # yfinance 可能返回 MultiIndex 列
    if isinstance(data.columns, pd.MultiIndex):
        close_data = data.xs("Close", axis=1, level=0)
    else:
        close_data = data["Close"] if "Close" in data.columns else data

    # 删除全为 NaN 的行
    close_data = close_data.dropna(how="all")

    # 前向填充缺失值 (处理非交易日)
    close_data = close_data.ffill().dropna()

    print(f"  下载完成: {close_data.shape[0]} 个交易日, {close_data.shape[1]} 只资产")
    return close_data


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    计算对数收益率 r_t = log(P_t / P_{t-1})

    Args:
        prices: 价格 DataFrame (T × N)

    Returns:
        DataFrame: 对数收益率 (T-1 × N)
    """
    returns = np.log(prices / prices.shift(1)).dropna()
    return returns


def rolling_normalize(
    returns: pd.DataFrame,
    window: int = 60,
) -> pd.DataFrame:
    """
    60天滚动标准化: r_t^norm = (r_t - μ_{t-60:t-1}) / σ_{t-60:t-1}

    使用历史窗口的均值和标准差以消除前视偏差

    Args:
        returns: 对数收益率 DataFrame
        window: 滚动窗口大小

    Returns:
        DataFrame: 标准化后的收益率 (去除了前 window 行)
    """
    rolling_mean = returns.shift(1).rolling(window=window, min_periods=window).mean()
    rolling_std = returns.shift(1).rolling(window=window, min_periods=window).std()

    normalized = (returns - rolling_mean) / rolling_std
    normalized = normalized.dropna()

    return normalized


def create_sliding_windows(
    data: pd.DataFrame,
    window_length: int = 60,
    stride: int = 1,
) -> np.ndarray:
    """
    从时间序列数据中提取滑动窗口

    Args:
        data: (T × N) DataFrame
        window_length: 窗口长度 T=60
        stride: 滑动步幅

    Returns:
        np.ndarray: (num_windows × window_length × num_assets)
    """
    values = data.values
    n_samples = values.shape[0]
    num_assets = values.shape[1]

    windows = []
    for start in range(0, n_samples - window_length + 1, stride):
        window = values[start : start + window_length]
        windows.append(window)

    return np.stack(windows, axis=0)


def train_val_test_split(
    windows: np.ndarray,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    按时序顺序划分训练/验证/测试集 (无打乱，保持时间顺序)

    Args:
        windows: (N_windows × T × N) 数组
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例

    Returns:
        train, val, test 三个数组
    """
    n = len(windows)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_windows = windows[:train_end]
    val_windows = windows[train_end:val_end]
    test_windows = windows[val_end:]

    return train_windows, val_windows, test_windows


def select_asset_subset(
    windows: np.ndarray,
    num_assets: int,
    seed: int = 42,
) -> np.ndarray:
    """
    选择前 num_assets 只资产 (按原始股票列表顺序)
    论文使用 N ∈ {10, 20, 30}

    Args:
        windows: (N_windows × T × N_full) 数组
        num_assets: 要选择的资产数量
        seed: 未使用 (保持确定性选择)

    Returns:
        (N_windows × T × num_assets)
    """
    return windows[:, :, :num_assets]


def prepare_data(
    config: DataConfig,
    num_assets: Optional[int] = None,
    ticker_subset: Optional[List[str]] = None,
) -> dict:
    """
    完整的数据准备流水线

    Args:
        config: DataConfig 配置
        num_assets: 资产数量 (None 表示使用全部30只)
        ticker_subset: 自定义股票列表 (None 表示使用配置中的默认列表)

    Returns:
        dict: {
            "train": (N_train, T, N) 数组,
            "val": (N_val, T, N) 数组,
            "test": (N_test, T, N) 数组,
            "raw_returns": 原始的完整收益率 DataFrame,
            "normalized_returns": 标准化后的完整收益率 DataFrame,
        }
    """
    tickers = tuple(ticker_subset) if ticker_subset else config.stocks

    if num_assets is not None:
        tickers = tickers[:num_assets]

    # 1. 下载数据
    prices = download_stock_data(tickers, config.start_date, config.end_date)

    # 2. 计算对数收益率
    returns = compute_log_returns(prices)

    # 3. 滚动标准化
    norm_returns = rolling_normalize(returns, config.normalization_window)

    # 4. 创建滑动窗口
    windows = create_sliding_windows(norm_returns, config.window_length, config.stride)
    print(f"  滑动窗口数: {windows.shape[0]} (T={config.window_length}, N={windows.shape[2]})")

    # 5. 训练/验证/测试划分
    train, val, test = train_val_test_split(
        windows, config.train_ratio, config.val_ratio, config.test_ratio
    )
    print(f"  训练集: {train.shape[0]}, 验证集: {val.shape[0]}, 测试集: {test.shape[0]}")

    return {
        "train": train,
        "val": val,
        "test": test,
        "raw_returns": returns,
        "normalized_returns": norm_returns,
        "prices": prices,
    }
