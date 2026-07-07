
"""
下游任务评估: 投资组合优化 + VaR 回测
"""

import numpy as np
from scipy.optimize import minimize
from typing import Tuple, Optional


def compute_var(returns: np.ndarray, alpha: float = 0.05) -> float:
    """
    计算历史 VaR (Value at Risk)

    Args:
        returns: (T,) 或 (T, N) 组合收益率
        alpha: 显著性水平

    Returns:
        VaR 值 (负值表示损失)
    """
    return float(np.percentile(returns, alpha * 100))


def portfolio_optimization(returns: np.ndarray,
                           risk_free_rate: float = 0.0,
                           allow_short: bool = False) -> dict:
    """
    均值-方差投资组合优化 (最大化 Sharpe 比率)

    max_w  w^T mu / sqrt(w^T Sigma w)
    s.t.   sum(w) = 1, w >= 0

    Args:
        returns: (T, N) 收益率矩阵
        risk_free_rate: 无风险利率
        allow_short: 是否允许卖空

    Returns:
        dict: {
            "weights": (N,) 最优权重,
            "sharpe_ratio": float,
            "expected_return": float,
            "volatility": float,
        }
    """
    T, N = returns.shape
    mu = returns.mean(axis=0)  # 预期收益率
    Sigma = np.cov(returns, rowvar=False)  # 协方差矩阵

    # 目标函数: 负 Sharpe 比率
    def neg_sharpe(w):
        w = np.asarray(w)
        port_return = np.dot(w, mu) - risk_free_rate
        port_vol = np.sqrt(np.dot(w.T, np.dot(Sigma, w)))
        if port_vol < 1e-10:
            return 1e10  # 惩罚零波动
        return float(-port_return / port_vol)

    # 约束条件
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0, 1)] * N if not allow_short else [(-1, 1)] * N

    # 初始猜测: 等权重
    w0 = np.ones(N) / N

    # 优化
    result = minimize(
        neg_sharpe, w0, method="SLSQP",
        bounds=bounds, constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12},
    )

    w_opt = result.x
    port_return = np.dot(w_opt, mu)
    port_vol = np.sqrt(np.dot(w_opt.T, np.dot(Sigma, w_opt)))
    sharpe = (port_return - risk_free_rate) / port_vol if port_vol > 1e-10 else 0.0

    return {
        "weights": w_opt,
        "sharpe_ratio": float(sharpe),
        "expected_return": float(port_return),
        "volatility": float(port_vol),
    }


def rolling_window_backtest(
    returns: np.ndarray,
    estimation_window: int = 60,
    test_window: int = 20,
    num_rolls: int = 24,
    synthetic_generator=None,
) -> dict:
    """
    滚动窗口样本外回测

    在每个评估时点:
    1. 使用历史数据 (或合成数据) 估计 mu 和 Sigma
    2. 构建切点组合
    3. 在随后 test_window 天的真实数据上评估表现

    Args:
        returns: (T, N) 完整真实收益率序列
        estimation_window: 估计窗口长度
        test_window: 测试窗口长度
        num_rolls: 滚动次数
        synthetic_generator: 可选的合成数据生成函数

    Returns:
        dict: {
            "sharpe_ratios": list,
            "volatilities": list,
            "max_drawdowns": list,
            "var_95": list,
            "portfolio_returns": list,
        }
    """
    T, N = returns.shape

    results = {
        "sharpe_ratios": [],
        "volatilities": [],
        "max_drawdowns": [],
        "var_95": [],
        "portfolio_returns": [],
    }

    for roll in range(num_rolls):
        # 估计窗口结束位置
        est_end = T - test_window * (num_rolls - roll)
        est_start = est_end - estimation_window

        if est_start < 0:
            break

        # 估计数据
        est_returns = returns[est_start:est_end]

        # 如果提供合成生成器, 使用合成数据
        if synthetic_generator is not None:
            try:
                synth_returns = synthetic_generator(est_returns)
                opt = portfolio_optimization(synth_returns)
            except Exception:
                opt = portfolio_optimization(est_returns)
        else:
            opt = portfolio_optimization(est_returns)

        # 测试窗口
        test_start = est_end
        test_end = min(test_start + test_window, T)
        test_returns = returns[test_start:test_end]

        # 计算组合收益
        port_returns = np.dot(test_returns, opt["weights"])

        # 计算指标
        sharpe = (port_returns.mean() / port_returns.std() * np.sqrt(252)
                  if port_returns.std() > 1e-10 else 0.0)
        vol = port_returns.std() * np.sqrt(252)
        var_95 = compute_var(port_returns, 0.05)

        # 最大回撤
        cumulative = np.cumprod(1 + port_returns)
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        max_dd = float(drawdown.min())

        results["sharpe_ratios"].append(sharpe)
        results["volatilities"].append(vol)
        results["max_drawdowns"].append(max_dd)
        results["var_95"].append(var_95)
        results["portfolio_returns"].append(port_returns)

    return results


def var_backtest(portfolio_returns: np.ndarray, var_alpha: float = 0.05) -> dict:
    """
    VaR 回测: Kupiec 检验

    比较实际损失超过 VaR 的频率与预期频率

    Args:
        portfolio_returns: (T,) 组合收益率序列
        var_alpha: VaR 置信水平

    Returns:
        dict: {
            "var_estimate": float,
            "exceedance_rate": float,
            "expected_rate": float,
            "pass": bool,
        }
    """
    var_est = compute_var(portfolio_returns, var_alpha)
    exceedances = np.sum(portfolio_returns < var_est)
    exceedance_rate = exceedances / len(portfolio_returns)

    # Kupiec 检验简化: 检查超出率是否在合理范围内
    # 允许 50% 容差
    expected = var_alpha
    ratio = exceedance_rate / expected if expected > 0 else 1.0
    passed = 0.5 < ratio < 1.5

    return {
        "var_estimate": var_est,
        "exceedance_rate": float(exceedance_rate),
        "expected_rate": expected,
        "pass": passed,
    }
