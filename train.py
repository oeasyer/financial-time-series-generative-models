
"""
统一训练循环
支持 WGAN-GP+TCN, TC-VAE, DDPM 三种模型的训练
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm
import time
from typing import Dict, Optional, Callable
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.wgan_gp_tcn import (
    WGANGenerator, WGANCritic, WGANGPTCN, compute_gradient_penalty
)
from models.tc_vae import TCVAE
from models.ddpm import DDPM


def train_wgan_gp(
    train_data: np.ndarray,
    val_data: np.ndarray,
    config,
    device: str = "cuda",
    verbose: bool = True,
) -> dict:
    """
    训练 WGAN-GP+TCN

    Args:
        train_data: (N_train, T, N)
        val_data: (N_val, T, N)
        config: WGANConfig
        device: 设备
        verbose: 是否显示进度

    Returns:
        dict: {generator, critic, history}
    """
    T, N = train_data.shape[1], train_data.shape[2]

    generator = WGANGenerator(
        latent_dim=config.latent_dim,
        output_dim=N,
        seq_len=T,
        hidden_channels=config.hidden_channels,
    ).to(device)

    critic = WGANCritic(
        input_dim=N,
        seq_len=T,
        critic_channels=config.critic_channels,
        tcn_dilations=config.tcn_dilations,
    ).to(device)

    opt_g = optim.Adam(generator.parameters(), lr=config.lr_g,
                       betas=(config.beta1, config.beta2))
    opt_d = optim.Adam(critic.parameters(), lr=config.lr_d,
                       betas=(config.beta1, config.beta2))

    train_dataset = TensorDataset(torch.FloatTensor(train_data))
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size,
                              shuffle=True, drop_last=True)

    history = {"g_loss": [], "d_loss": [], "gp": [], "val_loss": []}
    best_val = float("inf")
    patience_counter = 0
    best_state = None

    start_time = time.time()

    for epoch in range(config.num_epochs):
        g_losses, d_losses, gps = [], [], []

        for (batch,) in train_loader:
            batch = batch.to(device)
            B = batch.size(0)

            # ---- 训练 Critic ----
            for _ in range(config.critic_iterations):
                z = torch.randn(B, config.latent_dim, device=device)
                fake = generator(z)

                d_real = critic(batch)
                d_fake = critic(fake.detach())

                gp = compute_gradient_penalty(critic, batch, fake.detach(),
                                              config.gradient_penalty_lambda)
                d_loss = d_fake.mean() - d_real.mean() + gp

                opt_d.zero_grad()
                d_loss.backward()
                opt_d.step()

                d_losses.append(d_loss.item())
                gps.append(gp.item())

            # ---- 训练 Generator ----
            z = torch.randn(B, config.latent_dim, device=device)
            fake = generator(z)
            g_loss = -critic(fake).mean()

            opt_g.zero_grad()
            g_loss.backward()
            opt_g.step()

            g_losses.append(g_loss.item())

        # 验证
        generator.eval()
        with torch.no_grad():
            n_val = min(100, len(val_data))
            val_batch = torch.FloatTensor(val_data[:n_val]).to(device)
            z_val = torch.randn(n_val, config.latent_dim, device=device)
            fake_val = generator(z_val)
            val_loss = F_val(val_batch, fake_val)

        val_item = val_loss.item() if hasattr(val_loss, 'item') else float(val_loss)
        history["g_loss"].append(np.mean(g_losses))
        history["d_loss"].append(np.mean(d_losses))
        history["gp"].append(np.mean(gps))
        history["val_loss"].append(val_item)

        if val_item < best_val:
            best_val = val_item
            patience_counter = 0
            best_state = {
                "generator": {k: v.cpu().clone() for k, v in generator.state_dict().items()},
                "critic": {k: v.cpu().clone() for k, v in critic.state_dict().items()},
            }
        else:
            patience_counter += 1

        if patience_counter >= 50:
            if verbose:
                print(f"  Early stopping at epoch {epoch+1}")
            break

        if verbose and (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1}: G={history['g_loss'][-1]:.4f}, "
                  f"D={history['d_loss'][-1]:.4f}, GP={history['gp'][-1]:.4f}")

    # 恢复最佳模型
    if best_state is not None:
        generator.load_state_dict(best_state["generator"])
        critic.load_state_dict(best_state["critic"])

    train_time = (time.time() - start_time) / 3600
    if verbose:
        print(f"  Training completed in {train_time:.1f}h")

    return {
        "generator": generator,
        "critic": critic,
        "history": history,
        "train_time_hours": train_time,
    }


def F_val(real, fake):
    """简单验证损失: MSE between correlation matrices"""
    def corr(x):
        x = x - x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True) + 1e-8
        x = x / std
        return torch.matmul(x.transpose(1, 2), x) / x.shape[1]
    return ((corr(real) - corr(fake)) ** 2).mean()


def train_tc_vae(
    train_data: np.ndarray,
    val_data: np.ndarray,
    config,
    device: str = "cuda",
    verbose: bool = True,
) -> dict:
    """训练 TC-VAE"""
    T, N = train_data.shape[1], train_data.shape[2]

    model = TCVAE(
        input_dim=N, seq_len=T, latent_dim=config.latent_dim,
        hidden_channels=config.hidden_channels,
        lstm_hidden=config.lstm_hidden,
        num_realnvp_layers=config.num_realnvp_layers,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=config.lr,
                           betas=(config.beta1, config.beta2))

    train_dataset = TensorDataset(torch.FloatTensor(train_data))
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size,
                              shuffle=True, drop_last=True)

    history = {"loss": [], "recon_loss": [], "kl_loss": [], "val_loss": []}
    best_val = float("inf")
    patience_counter = 0
    best_state = None

    start_time = time.time()

    for epoch in range(config.num_epochs):
        # beta 预热调度
        if epoch < config.beta_warmup_epochs:
            beta = config.beta * (epoch + 1) / config.beta_warmup_epochs
        else:
            beta = config.beta

        model.train()
        epoch_losses, epoch_recon, epoch_kl = [], [], []

        for (batch,) in train_loader:
            batch = batch.to(device)

            result = model(batch, beta=beta)

            optimizer.zero_grad()
            result["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_losses.append(result["loss"].item())
            epoch_recon.append(result["recon_loss"].item())
            epoch_kl.append(result["kl_loss"].item())

        # Validation
        model.eval()
        with torch.no_grad():
            val_batch = torch.FloatTensor(val_data[:min(100, len(val_data))]).to(device)
            val_result = model(val_batch, beta=beta)
            val_loss = val_result["loss"].item()

        history["loss"].append(np.mean(epoch_losses))
        history["recon_loss"].append(np.mean(epoch_recon))
        history["kl_loss"].append(np.mean(epoch_kl))
        history["val_loss"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if patience_counter >= 50:
            if verbose:
                print(f"  Early stopping at epoch {epoch+1}")
            break

        if verbose and (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1}: Loss={history['loss'][-1]:.4f}, "
                  f"Recon={history['recon_loss'][-1]:.4f}, "
                  f"KL={history['kl_loss'][-1]:.4f}, beta={beta:.3f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    train_time = (time.time() - start_time) / 3600
    if verbose:
        print(f"  Training completed in {train_time:.1f}h")

    return {"model": model, "history": history, "train_time_hours": train_time}


def train_ddpm(
    train_data: np.ndarray,
    val_data: np.ndarray,
    config,
    device: str = "cuda",
    verbose: bool = True,
) -> dict:
    """训练 DDPM"""
    T, N = train_data.shape[1], train_data.shape[2]

    model = DDPM(
        input_dim=N, seq_len=T,
        diffusion_steps=config.diffusion_steps,
        base_channels=config.base_channels,
        channel_multipliers=config.channel_multipliers,
        noise_schedule=config.noise_schedule,
        cosine_s=config.cosine_s,
        ema_decay=config.ema_decay,
    ).to(device)

    optimizer = optim.Adam(model.denoise_fn.parameters(), lr=config.lr,
                           betas=(config.beta1, config.beta2))

    train_dataset = TensorDataset(torch.FloatTensor(train_data))
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size,
                              shuffle=True, drop_last=True)

    history = {"loss": [], "val_loss": []}
    best_val = float("inf")
    patience_counter = 0
    best_state = None

    start_time = time.time()

    for epoch in range(config.num_epochs):
        model.train()
        epoch_losses = []

        for (batch,) in train_loader:
            batch = batch.to(device)

            result = model(batch)

            optimizer.zero_grad()
            result["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.denoise_fn.parameters(), 1.0)
            optimizer.step()

            model.update_ema()
            epoch_losses.append(result["loss"].item())

        # Validation
        model.eval()
        with torch.no_grad():
            val_batch = torch.FloatTensor(val_data[:min(100, len(val_data))]).to(device)
            val_result = model(val_batch)
            val_loss = val_result["loss"].item()

        history["loss"].append(np.mean(epoch_losses))
        history["val_loss"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.denoise_fn.state_dict().items()}
        else:
            patience_counter += 1

        if patience_counter >= 50:
            if verbose:
                print(f"  Early stopping at epoch {epoch+1}")
            break

        if verbose and (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1}: Loss={history['loss'][-1]:.6f}")

    if best_state is not None:
        model.denoise_fn.load_state_dict(best_state)
        # Rebuild EMA from best weights
        if model.ema_model is not None:
            import copy
            model.ema_model = copy.deepcopy(model.denoise_fn)
            for p in model.ema_model.parameters():
                p.requires_grad_(False)
        model.update_ema()

    train_time = (time.time() - start_time) / 3600
    if verbose:
        print(f"  Training completed in {train_time:.1f}h")

    return {"model": model, "history": history, "train_time_hours": train_time}
