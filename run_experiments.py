
"""
主实验编排脚本
论文: 金融时间序列生成模型比较研究

执行五项实验:
  实验一: 训练动态与收敛性
  实验二: 风格化事实重现
  实验三: 相关性结构保持
  实验四: 下游投资组合优化
  实验五: 消融研究
"""

import numpy as np
import pandas as pd
import torch
import json
import os
import sys
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from data_loader import prepare_data, select_asset_subset
from train import train_wgan_gp, train_tc_vae, train_ddpm
from utils import set_seed, get_device, print_results_summary, plot_training_curves

from evaluate.stylized_facts import (
    compute_stylized_facts, compute_style_distance, ks_test_marginals
)
from evaluate.correlation_metrics import compute_all_correlation_metrics
from evaluate.downstream_tasks import (
    portfolio_optimization, rolling_window_backtest
)


def generate_synthetic_data(model, model_type, num_samples, config, device):
    """使用训练好的模型生成合成数据"""
    if model_type == "wgan_gp":
        samples = model["generator"].sample(num_samples, config.latent_dim, device)
    elif model_type == "tc_vae":
        samples = model["model"].sample(num_samples, device)
    elif model_type == "ddpm":
        samples = model["model"].sample(num_samples, device, use_ddim=True, ddim_steps=50)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    return samples.cpu().numpy()


def run_experiment_1(models, model_names, config):
    """实验一: 训练动态与收敛性"""
    print("\n" + "=" * 60)
    print("实验一: 训练动态与收敛性")
    print("=" * 60)

    results = {}
    for name in model_names:
        if name in models and "history" in models[name]:
            h = models[name]["history"]
            n_epochs = len(h.get("loss", h.get("g_loss", [])))
            train_time = models[name].get("train_time_hours", 0)

            # 参数量估计
            if name == "WGAN-GP+TCN":
                n_params = sum(p.numel() for p in models[name]["generator"].parameters())
                n_params += sum(p.numel() for p in models[name]["critic"].parameters())
            elif name == "TC-VAE":
                n_params = sum(p.numel() for p in models[name]["model"].parameters())
            elif name == "DDPM":
                n_params = sum(p.numel() for p in models[name]["model"].denoise_fn.parameters())

            results[name] = {
                "convergence_epochs": n_epochs,
                "train_time_hours": train_time,
                "params_million": n_params / 1e6,
            }
            print(f"  {name}: epochs={n_epochs}, time={train_time:.1f}h, "
                  f"params={n_params/1e6:.1f}M")

    return results


def run_experiment_2(real_returns, models, model_names, config, device):
    """实验二: 风格化事实重现"""
    print("\n" + "=" * 60)
    print("实验二: 风格化事实重现")
    print("=" * 60)

    real_facts = compute_stylized_facts(real_returns)

    results = {}
    for name in model_names:
        if name not in models:
            continue

        model_type = {"WGAN-GP+TCN": "wgan_gp", "TC-VAE": "tc_vae", "DDPM": "ddpm"}[name]
        model_cfg = {"WGAN-GP+TCN": config.wgan, "TC-VAE": config.tcvae, "DDPM": config.ddpm}[name]

        synth_samples = generate_synthetic_data(
            models[name], model_type,
            config.experiment.num_synthetic_samples, model_cfg, device,
        )

        # 展开为 (T_synth, N)
        synth_returns = synth_samples.reshape(-1, synth_samples.shape[-1])

        synth_facts = compute_stylized_facts(synth_returns)
        style_dist = compute_style_distance(real_facts, synth_facts)

        # KS 检验
        T = min(len(real_returns), len(synth_returns))
        real_subset = real_returns[:T]
        synth_subset = synth_returns[:T]

        ks_result = ks_test_marginals(real_subset, synth_subset)

        results[name] = {
            "excess_kurtosis": (float(np.mean(synth_facts["excess_kurtosis"])),
                                float(np.std(synth_facts["excess_kurtosis"]))),
            "volatility_clustering": (float(np.mean(synth_facts["volatility_clustering"])),
                                      float(np.std(synth_facts["volatility_clustering"]))),
            "leverage_effect": (float(np.mean(synth_facts["leverage_effect"])),
                                float(np.std(synth_facts["leverage_effect"]))),
            "autocorr_lag1": (float(np.mean(synth_facts["autocorr_lag1"])),
                              float(np.std(synth_facts["autocorr_lag1"]))),
            "style_distance": style_dist,
            "ks_pass_rate": ks_result["pass_rate"],
        }

        print(f"  {name}: style_dist={style_dist:.4f}, KS={ks_result['pass_rate']}")

    # 真实数据参考
    print(f"  Real data: kurtosis={np.mean(real_facts['excess_kurtosis']):.2f}, "
          f"vol_clust={np.mean(real_facts['volatility_clustering']):.2f}, "
          f"leverage={np.mean(real_facts['leverage_effect']):.2f}")

    return results


def run_experiment_3(real_returns, models, model_names, config, device):
    """实验三: 相关性保真度"""
    print("\n" + "=" * 60)
    print("实验三: 多资产相关性保真度")
    print("=" * 60)

    results = {}
    for name in model_names:
        if name not in models:
            continue

        model_type = {"WGAN-GP+TCN": "wgan_gp", "TC-VAE": "tc_vae", "DDPM": "ddpm"}[name]
        model_cfg = {"WGAN-GP+TCN": config.wgan, "TC-VAE": config.tcvae, "DDPM": config.ddpm}[name]

        synth_samples = generate_synthetic_data(
            models[name], model_type,
            config.experiment.num_synthetic_samples, model_cfg, device,
        )
        synth_returns = synth_samples.reshape(-1, synth_samples.shape[-1])

        T = min(len(real_returns), len(synth_returns))
        metrics = compute_all_correlation_metrics(
            real_returns[:T], synth_returns[:T]
        )

        results[name] = metrics
        print(f"  {name}: Frobenius={metrics['frobenius_error']:.4f}, "
              f"Spectral={metrics['spectral_distance']:.4f}, "
              f"Tail={metrics['tail_dependency_error']:.4f}, "
              f"CondRatio={metrics['condition_number_ratio']:.4f}")

    return results


def run_experiment_4(real_returns, models, model_names, config, device,
                     raw_returns=None):
    """实验四: 下游投资组合优化"""
    print("\n" + "=" * 60)
    print("实验四: 下游投资组合优化 (样本外)")
    print("=" * 60)

    # 使用原始 (未标准化) 收益率进行投资组合优化
    if raw_returns is None:
        raw_returns = real_returns

    results = {}

    # 历史数据基准
    hist_backtest = rolling_window_backtest(
        raw_returns.values if hasattr(raw_returns, 'values') else raw_returns,
        estimation_window=config.experiment.portfolio_est_window,
        test_window=config.experiment.portfolio_test_window,
        num_rolls=config.experiment.portfolio_roll_windows,
    )
    results["Historical"] = {
        "sharpe_ratio": (np.mean(hist_backtest["sharpe_ratios"]),
                         np.std(hist_backtest["sharpe_ratios"])),
        "volatility": np.mean(hist_backtest["volatilities"]),
        "max_drawdown": np.mean(hist_backtest["max_drawdowns"]),
    }
    print(f"  Historical: Sharpe={results['Historical']['sharpe_ratio'][0]:.2f}")

    # 等权重基准
    T, N = raw_returns.shape if hasattr(raw_returns, 'shape') else (len(raw_returns), raw_returns.shape[1])
    equal_returns = np.dot(raw_returns, np.ones(N) / N) if hasattr(raw_returns, '__array__') else \
                    np.dot(np.array(raw_returns), np.ones(N) / N)
    equal_sharpe = (np.mean(equal_returns) / np.std(equal_returns) * np.sqrt(252)
                    if np.std(equal_returns) > 1e-10 else 0.0)
    results["1/N"] = {
        "sharpe_ratio": (float(equal_sharpe), 0.0),
        "volatility": float(np.std(equal_returns) * np.sqrt(252)),
        "max_drawdown": 0.0,
    }
    print(f"  1/N: Sharpe={equal_sharpe:.2f}")

    # 各生成模型
    for name in model_names:
        if name not in models:
            continue

        model_type = {"WGAN-GP+TCN": "wgan_gp", "TC-VAE": "tc_vae", "DDPM": "ddpm"}[name]
        model_cfg = {"WGAN-GP+TCN": config.wgan, "TC-VAE": config.tcvae, "DDPM": config.ddpm}[name]

        # 使用训练好的模型
        model = models[name]

        def make_generator(m, mt, mcfg):
            def gen(est_returns):
                synth = generate_synthetic_data(m, mt, 500, mcfg, device)
                return synth.reshape(-1, synth.shape[-1])
            return gen

        generator_fn = make_generator(model, model_type, model_cfg)

        backtest = rolling_window_backtest(
            raw_returns.values if hasattr(raw_returns, 'values') else raw_returns,
            estimation_window=config.experiment.portfolio_est_window,
            test_window=config.experiment.portfolio_test_window,
            num_rolls=config.experiment.portfolio_roll_windows,
            synthetic_generator=generator_fn,
        )

        results[name] = {
            "sharpe_ratio": (np.mean(backtest["sharpe_ratios"]),
                             np.std(backtest["sharpe_ratios"])),
            "volatility": np.mean(backtest["volatilities"]),
            "max_drawdown": np.mean(backtest["max_drawdowns"]),
        }
        print(f"  {name}: Sharpe={results[name]['sharpe_ratio'][0]:.2f}")

    return results


def main():
    """主实验入口"""
    print("=" * 70)
    print("金融时间序列生成模型比较研究")
    print("GAN vs VAE vs 扩散模型 —— 完整实验")
    print("=" * 70)

    # 初始化
    config = Config()
    set_seed(config.experiment.seed)
    device = get_device(config.experiment.device)
    print(f"\n使用设备: {device}")

    # 准备数据
    print("\n[1/5] 准备数据...")
    data = prepare_data(config.data, num_assets=config.experiment.num_assets)
    train_data = data["train"]
    val_data = data["val"]
    test_data = data["test"]

    # 为了评估, 将测试集展开为 (T, N) 格式
    test_returns = test_data.reshape(-1, test_data.shape[-1])

    # 训练模型
    print("\n[2/5] 训练模型...")
    models = {}

    # WGAN-GP+TCN
    print("\n--- Training WGAN-GP+TCN ---")
    wgan_result = train_wgan_gp(train_data, val_data, config.wgan, device)
    models["WGAN-GP+TCN"] = {
        "generator": wgan_result["generator"],
        "critic": wgan_result["critic"],
        "history": wgan_result["history"],
        "train_time_hours": wgan_result["train_time_hours"],
    }

    # TC-VAE
    print("\n--- Training TC-VAE ---")
    tcvae_result = train_tc_vae(train_data, val_data, config.tcvae, device)
    models["TC-VAE"] = {
        "model": tcvae_result["model"],
        "history": tcvae_result["history"],
        "train_time_hours": tcvae_result["train_time_hours"],
    }

    # DDPM
    print("\n--- Training DDPM ---")
    ddpm_result = train_ddpm(train_data, val_data, config.ddpm, device)
    models["DDPM"] = {
        "model": ddpm_result["model"],
        "history": ddpm_result["history"],
        "train_time_hours": ddpm_result["train_time_hours"],
    }

    model_names = ["WGAN-GP+TCN", "TC-VAE", "DDPM"]

    # 实验一: 训练动态
    exp1 = run_experiment_1(models, model_names, config)

    # 实验二: 风格化事实
    exp2 = run_experiment_2(test_returns, models, model_names, config, device)

    # 实验三: 相关性保真度
    exp3 = run_experiment_3(test_returns, models, model_names, config, device)

    # 实验四: 投资组合优化
    raw_returns = data.get("raw_returns")
    if raw_returns is not None:
        # 使用最近的数据用于投资组合回测
        recent_returns = raw_returns.iloc[-252*2:]  # 最近2年
        exp4 = run_experiment_4(
            recent_returns, models, model_names, config, device,
            raw_returns=recent_returns,
        )
    else:
        exp4 = run_experiment_4(
            test_returns, models, model_names, config, device,
        )

    # 汇总结果
    all_results = {
        "实验一: 训练动态": exp1,
        "实验二: 风格化事实": exp2,
        "实验三: 相关性保真度": exp3,
        "实验四: 投资组合优化": exp4,
    }

    print_results_summary(all_results)

    # 保存结果
    os.makedirs("results", exist_ok=True)
    with open("results/experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
    print("\n结果已保存至 results/experiment_results.json")

    # 绘制训练曲线
    losses = {}
    for name in model_names:
        if name in models and "history" in models[name]:
            h = models[name]["history"]
            loss_key = "loss" if "loss" in h else "g_loss"
            if loss_key in h:
                losses[name] = h[loss_key]

    if losses:
        plot_training_curves(losses, "results/training_curves.png")
        print("训练曲线已保存至 results/training_curves.png")

    print("\n实验完成!")


if __name__ == "__main__":
    main()
