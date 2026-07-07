
"""
风格化事实评估模块
参考文献: Cont (2001) "Empirical properties of asset returns"
"""

import numpy as np
from scipy import stats
from typing import Dict, Tuple


def excess_kurtosis(returns: np.ndarray) -> np.ndarray:
    """
    超额峰度: E[(r - mu)^4] / sigma^4 - 3

    Args:
        returns: (T, N) 或 (N_samples, T, N)

    Returns:
        每只资产的超额峰度
    """
    if returns.ndim == 3:
        # (N_samples, T, N) -> 先沿时间轴计算
        exc_kurt = np.zeros(returns.shape[2])
        for i in range(returns.shape[2]):
            asset_returns = returns[:, :, i].flatten()
            exc_kurt[i] = stats.kurtosis(asset_returns, fisher=True)  # fisher=True 即超额峰度
        return exc_kurt
    else:
        return np.array([stats.kurtosis(returns[:, i], fisher=True)
                         for i in range(returns.shape[1])])


def volatility_clustering(returns: np.ndarray, L: int = 20) -> np.ndarray:
    """
    波动率聚集: 绝对收益率自相关的平均值

    rho_{|r|} = (1/L) * sum_{l=1}^{L} |Corr(|r_t|, |r_{t-l}|)|

    Args:
        returns: (T, N)
        L: 最大滞后阶数

    Returns:
        每只资产的波动率聚集指标
    """
    T, N = returns.shape
    abs_returns = np.abs(returns)
    clustering = np.zeros(N)

    for i in range(N):
        autocorrs = []
        for lag in range(1, L + 1):
            if T > lag:
                corr = np.corrcoef(abs_returns[lag:, i], abs_returns[:-lag, i])[0, 1]
                if not np.isnan(corr):
                    autocorrs.append(np.abs(corr))
        clustering[i] = np.mean(autocorrs) if autocorrs else 0.0

    return clustering


def leverage_effect(returns: np.ndarray, roll_window: int = 20) -> np.ndarray:
    """
    杠杆效应: Corr(r_t, sigma_{t+1})

    sigma_{t+1} 为 20天滚动波动率估计

    Args:
        returns: (T, N)
        roll_window: 滚动窗口大小

    Returns:
        每只资产的杠杆效应相关系数
    """
    T, N = returns.shape
    leverage = np.zeros(N)

    for i in range(N):
        # 计算滚动波动率 (前向, 使用 t+1 到 t+20)
        rolling_vol = np.zeros(T - roll_window)
        for t in range(T - roll_window):
            rolling_vol[t] = np.std(returns[t+1:t+1+roll_window, i])

        if len(rolling_vol) > 1:
            corr = np.corrcoef(returns[:len(rolling_vol), i], rolling_vol)[0, 1]
            leverage[i] = corr if not np.isnan(corr) else 0.0

    return leverage


def autocorrelation(returns: np.ndarray, lags: Tuple[int, ...] = (1, 5, 20)) -> Dict[int, np.ndarray]:
    """
    收益率自相关: Corr(r_t, r_{t-l})

    Args:
        returns: (T, N)
        lags: 滞后阶数

    Returns:
        {lag: array of shape (N,)}
    """
    T, N = returns.shape
    result = {}

    for lag in lags:
        ac = np.zeros(N)
        for i in range(N):
            if T > lag:
                corr = np.corrcoef(returns[lag:, i], returns[:-lag, i])[0, 1]
                ac[i] = corr if not np.isnan(corr) else 0.0
        result[lag] = ac

    return result


def compute_stylized_facts(returns: np.ndarray) -> dict:
    """
    计算所有四项风格化事实

    Args:
        returns: (T, N) 收益率矩阵 (真实或合成)

    Returns:
        dict: {
            "excess_kurtosis": array (N,),
            "volatility_clustering": array (N,),
            "leverage_effect": array (N,),
            "autocorr_lag1": array (N,),
            "autocorr_lag5": array (N,),
            "autocorr_lag20": array (N,),
        }
    """
    T, N = returns.shape

    facts = {
        "excess_kurtosis": excess_kurtosis(returns),
        "volatility_clustering": volatility_clustering(returns, L=20),
        "leverage_effect": leverage_effect(returns),
    }

    ac = autocorrelation(returns, lags=(1, 5, 20))
    facts["autocorr_lag1"] = ac[1]
    facts["autocorr_lag5"] = ac[5]
    facts["autocorr_lag20"] = ac[20]

    return facts


def compute_style_distance(real_facts: dict, synth_facts: dict) -> float:
    """
    归一化风格距离

    D_style = (1/M) * sum_m |s_m^real - s_m^synth| / |s_m^real|

    Args:
        real_facts: 真实数据的风格化事实
        synth_facts: 合成数据的风格化事实

    Returns:
        归一化风格距离标量
    """
    keys = ["excess_kurtosis", "volatility_clustering", "leverage_effect",
            "autocorr_lag1", "autocorr_lag5", "autocorr_lag20"]

    distances = []
    for key in keys:
        real_mean = np.mean(real_facts[key])
        synth_mean = np.mean(synth_facts[key])

        if abs(real_mean) > 1e-8:
            d = abs(real_mean - synth_mean) / abs(real_mean)
        else:
            d = abs(real_mean - synth_mean)
        distances.append(d)

    return float(np.mean(distances))


def ks_test_marginals(real_returns: np.ndarray, synth_returns: np.ndarray,
                      alpha: float = 0.05) -> dict:
    """
    对每只资产执行 Kolmogorov-Smirnov 检验, 比较经验边际分布

    Args:
        real_returns: (T, N) 真实收益率
        synth_returns: (T_synth, N) 合成收益率
        alpha: 显著性水平

    Returns:
        dict: {
            "pass_rate": 通过比例,
            "p_values": array (N,),
            "statistics": array (N,),
        }
    """
    N = real_returns.shape[1]
    p_values = np.zeros(N)
    statistics = np.zeros(N)

    for i in range(N):
        stat, p_val = stats.ks_2samp(real_returns[:, i], synth_returns[:, i])
        statistics[i] = stat
        p_values[i] = p_val

    pass_count = np.sum(p_values >= alpha)

    return {
        "pass_rate": f"{pass_count}/{N}",
        "p_values": p_values,
        "statistics": statistics,
    }
