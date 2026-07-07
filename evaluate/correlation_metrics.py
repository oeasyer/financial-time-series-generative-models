
"""
多资产相关性保真度评估模块
"""

import numpy as np
from scipy import stats
from typing import Dict


def compute_correlation_matrix(returns: np.ndarray) -> np.ndarray:
    """
    计算资产收益率的相关性矩阵

    Args:
        returns: (T, N)

    Returns:
        (N, N) 相关性矩阵
    """
    return np.corrcoef(returns, rowvar=False)


def compute_covariance_matrix(returns: np.ndarray) -> np.ndarray:
    """
    计算资产收益率的协方差矩阵

    Args:
        returns: (T, N)

    Returns:
        (N, N) 协方差矩阵
    """
    return np.cov(returns, rowvar=False)


def frobenius_corr_error(real_returns: np.ndarray,
                         synth_returns: np.ndarray) -> float:
    """
    Frobenius 相关性误差

    epsilon_F = ||C_real - C_synth||_F / sqrt(N)

    Args:
        real_returns: (T, N)
        synth_returns: (T_synth, N)

    Returns:
        标量误差
    """
    C_real = compute_correlation_matrix(real_returns)
    C_synth = compute_correlation_matrix(synth_returns)

    N = C_real.shape[0]
    diff = C_real - C_synth
    frob_norm = np.sqrt(np.sum(diff ** 2))

    return float(frob_norm / np.sqrt(N))


def spectral_distance(real_returns: np.ndarray,
                      synth_returns: np.ndarray) -> float:
    """
    谱距离

    delta_lambda = ||lambda(C_real) - lambda(C_synth)||_2 / ||lambda(C_real)||_2

    Args:
        real_returns: (T, N)
        synth_returns: (T_synth, N)

    Returns:
        标量谱距离
    """
    C_real = compute_correlation_matrix(real_returns)
    C_synth = compute_correlation_matrix(synth_returns)

    eig_real = np.linalg.eigvalsh(C_real)
    eig_synth = np.linalg.eigvalsh(C_synth)

    diff_norm = np.linalg.norm(eig_real - eig_synth)
    real_norm = np.linalg.norm(eig_real)

    return float(diff_norm / real_norm) if real_norm > 1e-8 else 0.0


def tail_dependency_error(real_returns: np.ndarray,
                          synth_returns: np.ndarray,
                          lower_quantile: float = 0.05) -> float:
    """
    尾部相依误差

    epsilon_tail = ||T_real - T_synth||_F / sqrt(N)

    其中 T_{ij} = Corr(1{r_i < q_i(alpha)}, 1{r_j < q_j(alpha)})
    即资产 i 和 j 同时处于下尾 (5%) 的相关性

    Args:
        real_returns: (T, N)
        synth_returns: (T_synth, N)
        lower_quantile: 下尾分位数

    Returns:
        标量尾部相依误差
    """
    def compute_tail_dep(returns, q):
        T_n = returns.shape[0]
        N = returns.shape[1]

        # 计算每只资产的分位数阈值
        thresholds = np.percentile(returns, q * 100, axis=0)

        # 尾部指示变量
        tail_indicators = (returns < thresholds).astype(float)

        # 尾部相关性矩阵
        T_matrix = np.corrcoef(tail_indicators, rowvar=False)
        return T_matrix

    T_real = compute_tail_dep(real_returns, lower_quantile)
    T_synth = compute_tail_dep(synth_returns, lower_quantile)

    N = T_real.shape[0]
    diff = T_real - T_synth
    frob_norm = np.sqrt(np.sum(diff ** 2))

    return float(frob_norm / np.sqrt(N))


def condition_number_ratio(real_returns: np.ndarray,
                           synth_returns: np.ndarray) -> float:
    """
    条件数比率

    kappa_ratio = kappa(Sigma_synth) / kappa(Sigma_real)

    条件数 kappa = lambda_max / lambda_min

    Args:
        real_returns: (T, N)
        synth_returns: (T_synth, N)

    Returns:
        条件数比率
    """
    def condition_number(cov_matrix):
        eigvals = np.linalg.eigvalsh(cov_matrix)
        eigvals = np.maximum(eigvals, 1e-10)  # 避免除零
        return float(eigvals.max() / eigvals.min())

    Sigma_real = compute_covariance_matrix(real_returns)
    Sigma_synth = compute_covariance_matrix(synth_returns)

    kappa_real = condition_number(Sigma_real)
    kappa_synth = condition_number(Sigma_synth)

    return float(kappa_synth / kappa_real) if kappa_real > 1e-8 else float('inf')


def compute_all_correlation_metrics(real_returns: np.ndarray,
                                    synth_returns: np.ndarray) -> dict:
    """
    计算所有多资产相关性指标

    Args:
        real_returns: (T, N)
        synth_returns: (T_synth, N)

    Returns:
        dict: {
            "frobenius_error": float,
            "spectral_distance": float,
            "tail_dependency_error": float,
            "condition_number_ratio": float,
        }
    """
    return {
        "frobenius_error": frobenius_corr_error(real_returns, synth_returns),
        "spectral_distance": spectral_distance(real_returns, synth_returns),
        "tail_dependency_error": tail_dependency_error(real_returns, synth_returns),
        "condition_number_ratio": condition_number_ratio(real_returns, synth_returns),
    }
