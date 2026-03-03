# -*- coding: utf-8 -*-
"""
Iterative Multi-target Detector with Successive Interference Cancellation (SIC).
Aligned with CFARNet (SJTU PTA-ISAC Context).
"""

from __future__ import annotations
import argparse
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

# 假设 data_generation.py 在同级目录下
from data_generation import CONFIG as SIM_CONFIG
from data_generation import compute_echo_batch, initial_rainbow_beam_ULA_YOLO

# ---------------------------------------------------------
# 1. 物理映射与转换 (Eq. 13 对齐)
# ---------------------------------------------------------

def calculate_angle_from_m_torch(m_idx: torch.Tensor, cfg: Dict) -> torch.Tensor:
    """对齐论文 Eq. (13): 频率-角度映射的向量化实现 """
    f0 = cfg["f0"]
    W = cfg["BW"]
    delta_f = cfg["f_scs"]
    phi_s = math.radians(cfg["phi_start_deg"])
    phi_e = math.radians(cfg["phi_end_deg"])
    
    f_tilde = m_idx * delta_f
    f_actual = f0 + f_tilde
    
    term1 = ((W - f_tilde) * f0 / (W * f_actual)) * math.sin(phi_s)
    term2 = ((W + f0) * f_tilde / (W * f_actual)) * math.sin(phi_e)
    
    sin_phi = torch.clamp(term1 + term2, -1.0, 1.0)
    return torch.rad2deg(torch.asin(sin_phi))

def calculate_angle_from_m_scalar(m_idx: int, cfg: Dict) -> float:
    """Eq. (13) 的标量版本，用于推理校验"""
    m_tensor = torch.tensor([float(m_idx)])
    return float(calculate_angle_from_m_torch(m_tensor, cfg))


def run_music(y_sample: np.ndarray, m_peak: int, M: int, f_scs: float, f0: float) -> Tuple[float, float]:
    """MUSIC 估计距离与速度 (CPU/Numpy)."""
    win = 10
    m_start = max(0, int(m_peak) - win)
    m_end = min(M - 1, int(m_peak) + win)
    y_sub = y_sample[:, m_start:m_end + 1]
    Ns, K_sub = y_sub.shape
    if K_sub < 2:
        return float("nan"), float("nan")

    # Velocity estimation
    R_t = y_sub @ y_sub.conj().T / K_sub
    try:
        _, V_t = np.linalg.eigh(R_t)
        Un_t = V_t[:, :-1]
        v_grid = np.linspace(-10.5, 10.5, 1001)
        t_vec = np.arange(Ns) * (1.0 / f_scs)
        scale_v = 4 * np.pi * f0 / 3e8
        phase_mat = np.outer(t_vec, scale_v * v_grid)
        steer_mat = np.exp(1j * phase_mat)
        proj = Un_t.conj().T @ steer_mat
        denom = np.sum(np.abs(proj) ** 2, axis=0)
        v_est = float(v_grid[np.argmin(denom)])
    except Exception:
        v_est = float("nan")

    # Range estimation
    R_f = y_sub.T @ y_sub.conj() / Ns
    try:
        _, V_f = np.linalg.eigh(R_f)
        Un_f = V_f[:, :-1]
        r_grid = np.arange(34.5, 100.5, 0.01)
        f_vec = np.arange(K_sub) * f_scs
        scale_r = -4 * np.pi / 3e8
        phase_mat = np.outer(f_vec, scale_r * r_grid)
        steer_mat = np.exp(1j * phase_mat)
        proj = Un_f.conj().T @ steer_mat
        denom = np.sum(np.abs(proj) ** 2, axis=0)
        r_est = float(r_grid[np.argmin(denom)])
    except Exception:
        r_est = float("nan")

    return r_est, v_est


def compute_echo_batch_torch(
    cf: torch.Tensor,
    av: torch.Tensor,
    ps: torch.Tensor,
    ttd: torch.Tensor,
    fm: torch.Tensor,
) -> torch.Tensor:
    """Torch version of compute_echo_batch for autograd support."""
    # cf: (B, Ns, M, K), av: (B, M, K, Nt), ps/ttd: (B, Nt), fm: (M,)
    B, Ns, M, K = cf.shape
    Nt = av.shape[-1]
    f0 = fm[0]
    fd = (fm - f0).view(1, M, 1)

    phase = -ps.unsqueeze(1) - 2 * math.pi * (fd * ttd.unsqueeze(1)) / 1e9
    bf = torch.exp(1j * phase) / math.sqrt(Nt)

    tx = torch.sum(av.unsqueeze(1).conj() * bf.unsqueeze(1).unsqueeze(3), dim=-1)
    tx_rx = tx * tx.conj()
    echo = torch.sum(cf * tx_rx, dim=-1)
    return echo


def match_preds_to_gt(preds: List[Dict], gt_angles: List[float], gt_ranges: List[float], gt_vr: List[float]) -> Dict[str, float]:
    if not preds or not gt_angles:
        return {"angle_mae": float("nan"), "range_mae": float("nan"), "vr_mae": float("nan"), "matched": 0}

    pred_angles = [float(p["theta"][0].cpu()) for p in preds]
    pred_ranges = [float(p["range"][0].cpu()) for p in preds]
    pred_vr = [float(p["vr"][0].cpu()) for p in preds]

    used = set()
    ang_errs, rng_errs, vr_errs = [], [], []
    for i, ang_p in enumerate(pred_angles):
        diffs = [(j, abs(ang_p - gt_angles[j])) for j in range(len(gt_angles)) if j not in used]
        if not diffs:
            continue
        j, _ = min(diffs, key=lambda x: x[1])
        used.add(j)
        ang_errs.append(abs(ang_p - gt_angles[j]))
        rng_errs.append(abs(pred_ranges[i] - gt_ranges[j]))
        vr_errs.append(abs(pred_vr[i] - gt_vr[j]))

    if not ang_errs:
        return {"angle_mae": float("nan"), "range_mae": float("nan"), "vr_mae": float("nan"), "matched": 0}

    return {
        "angle_mae": float(np.mean(ang_errs)),
        "range_mae": float(np.mean(rng_errs)),
        "vr_mae": float(np.mean(vr_errs)),
        "matched": len(ang_errs),
    }

# ---------------------------------------------------------
# 2. 网络模型结构 (Backbone 对齐 [cite: 139-142])
# ---------------------------------------------------------

class ResidualBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: Tuple[int, int] = (1, 1)):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.short = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
            nn.BatchNorm2d(out_ch)
        ) if in_ch != out_ch or stride != (1, 1) else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.short(x)
        x = self.act(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.act(x + res)

class TargetEstimator(nn.Module):
    """CFARNet 风格的特征提取与参数预测头 [cite: 139]"""
    def __init__(self, Ns: int, M: int):
        super().__init__()
        self.backbone = nn.Sequential(
            ResidualBlock2D(2, 64, stride=(2, 2)),
            ResidualBlock2D(64, 128, stride=(2, 1)),
            ResidualBlock2D(128, 256, stride=(2, 1)),
            ResidualBlock2D(256, 256),
        )
        self.freq_head = nn.Sequential(
            nn.Conv2d(256, 256, (Ns // 8, 1), bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),
            nn.Conv2d(256, 1, 1), # 输出 M 个 Logits
        )
        self.param_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 4), # [amp, range, vr, presence]
        )

    def forward(self, echo: torch.Tensor) -> Dict[str, torch.Tensor]:
        # 输入预处理: Log-Magnitude 与 Phase (Eq. 9 对齐 [cite: 123])
        mag = torch.log1p(torch.abs(echo)).unsqueeze(1)
        phase = torch.atan2(echo.imag, echo.real).unsqueeze(1)
        x = torch.cat([mag, phase], dim=1)
        
        x = self.backbone(x)
        freq_logits = self.freq_head(x).squeeze(2).squeeze(1) 
        params = self.param_head(x)
        
        return {
            "freq_logits": freq_logits,
            "amp_log": params[:, 0],
            "range": torch.sigmoid(params[:, 1]) * (SIM_CONFIG["r_max"] - SIM_CONFIG["r_min"]) + SIM_CONFIG["r_min"],
            "vr": torch.tanh(params[:, 2]) * (SIM_CONFIG["max_speed"] / 3.6),
            "presence_logit": params[:, 3],
        }

# ---------------------------------------------------------
# 3. 信号合成逻辑 (物理重构引擎)
# ---------------------------------------------------------

class EchoSynthesizer:
    """基于 data_generation 物理模型的回波合成，用于训练/推理一致性。"""
    def __init__(self, config: Dict):
        self.cfg = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        init_ttd, init_ps = initial_rainbow_beam_ULA_YOLO(config)
        self.ps = torch.from_numpy(init_ps).to(self.device).float()
        self.ttd = torch.from_numpy(init_ttd).to(self.device).float()

        if "fm_list" in config:
            self.fm_list = np.asarray(config["fm_list"], dtype=np.float32)
        else:
            m_bins = config["M"] + 1
            self.fm_list = (config["f0"] + np.arange(m_bins, dtype=np.float32) * config["f_scs"])

        self.fm_tensor = torch.tensor(self.fm_list, device=self.device, dtype=torch.float32)
        self.idx_ant = torch.arange(config["Nt"], device=self.device, dtype=torch.float32)

    def synthesize(self, rng: torch.Tensor, theta_deg: torch.Tensor, vr: torch.Tensor, amplitude: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        B = rng.shape[0]
        Ns = cfg["Ns"]
        M_bins = cfg["M"] + 1
        Nt = cfg["Nt"]

        sin_th = torch.sin(torch.deg2rad(theta_deg)).view(B, 1, 1)
        fm = self.fm_tensor.view(1, M_bins, 1)
        idx_ant = self.idx_ant.view(1, 1, Nt)

        array_vec = torch.exp((1j * 2 * math.pi * cfg["d"] / cfg["c"]) * fm * sin_th * idx_ant)
        array_vec = array_vec.to(torch.complex64).unsqueeze(2)  # (B, M, 1, Nt)

        t_grid = torch.linspace(0, cfg["total_time"], cfg["L"], device=self.device)[:Ns].view(1, Ns, 1)
        dop_phase = (1j * 2 * math.pi * cfg["f0"] * 2 / cfg["c"]) * vr.view(B, 1, 1) * t_grid
        dop_fac = torch.exp(dop_phase).to(torch.complex64)

        dist_phase = (-1j * 2 * math.pi * 2 / cfg["c"]) * rng.view(B, 1, 1) * fm
        dist_fac = torch.exp(dist_phase).view(B, 1, M_bins, 1).to(torch.complex64)

        if "lambda_c" in cfg:
            scale_const = math.sqrt((cfg["lambda_c"] ** 2) * 0.1 / (4 * math.pi) ** 3)
        else:
            fc = cfg.get("fc", cfg["f0"] + cfg["BW"] / 2)
            lambda_c = cfg["c"] / fc
            scale_const = math.sqrt((lambda_c ** 2) * 0.1 / (4 * math.pi) ** 3)
        alpha = amplitude.view(B, 1, 1, 1) * scale_const
        cf = alpha * dop_fac.view(B, Ns, 1, 1) * dist_fac

        ps = self.ps.expand(B, Nt)
        ttd = self.ttd.expand(B, Nt)
        echo = compute_echo_batch_torch(cf, array_vec, ps, ttd, self.fm_tensor)
        return echo.to(torch.complex64)

# ---------------------------------------------------------
# 4. 损失函数与检测器 (CUDA Error 修复)
# ---------------------------------------------------------

def teacher_force_loss(preds: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> torch.Tensor:
    mask = targets["mask"].float()
    freq_logits = preds["freq_logits"]
    
    # 修复核心：使用 ignore_index=-1 处理 Padding 目标，避免越界报错
    freq_gt = targets["freq"].clone()
    num_classes = freq_logits.size(1)
    valid = (freq_gt >= 0) & (freq_gt < num_classes)
    freq_gt[~valid] = -1
    mask = mask * valid.float()
    freq_loss = F.cross_entropy(freq_logits, freq_gt, ignore_index=-1, reduction="none")
    freq_loss = (freq_loss * mask).sum() / (mask.sum() + 1e-6)
    
    presence_loss = F.binary_cross_entropy_with_logits(preds["presence_logit"], mask)
    
    # 回归损失 (可选)
    range_loss = (F.mse_loss(preds["range"], targets["range"], reduction="none") * mask).sum() / (mask.sum() + 1e-6)
    
    return freq_loss + 2.0 * presence_loss + 0.1 * range_loss

class IterativeDetector(nn.Module):
    def __init__(self, estimator: TargetEstimator, synthesizer: EchoSynthesizer, conf_thresh=0.5, energy_ratio=0.02, use_music: bool = True):
        super().__init__()
        self.estimator = estimator
        self.synth = synthesizer
        self.conf_thresh = conf_thresh
        self.energy_ratio = energy_ratio
        self.use_music = use_music

    @torch.no_grad()
    def infer(self, echo: torch.Tensor, max_iter: int) -> List[Dict]:
        residual = echo.clone()
        full_energy = residual.norm(p=2, dim=(1, 2)).clamp(min=1e-6)
        outputs = []
        active = torch.ones(echo.size(0), device=echo.device, dtype=torch.bool)
        
        for _ in range(max_iter):
            if not torch.any(active): break
            preds = self.estimator(residual)
            presence = torch.sigmoid(preds["presence_logit"])
            freq_idx = torch.argmax(preds["freq_logits"], dim=1)

            theta = calculate_angle_from_m_torch(freq_idx.float(), SIM_CONFIG)
            if self.use_music:
                residual_np = residual.detach().cpu().numpy()
                range_list, vr_list = [], []
                for b in range(residual_np.shape[0]):
                    r_est, v_est = run_music(
                        residual_np[b],
                        int(freq_idx[b].item()),
                        SIM_CONFIG["M"],
                        SIM_CONFIG["f_scs"],
                        SIM_CONFIG["f0"],
                    )
                    if np.isnan(r_est):
                        r_est = SIM_CONFIG["r_min"]
                    if np.isnan(v_est):
                        v_est = 0.0
                    range_list.append(r_est)
                    vr_list.append(v_est)
                range_pred = torch.tensor(range_list, device=echo.device, dtype=torch.float32)
                vr_pred = torch.tensor(vr_list, device=echo.device, dtype=torch.float32)
                amp = 1.0 / torch.clamp(range_pred ** 2, min=1.0)
            else:
                range_pred = preds["range"]
                vr_pred = preds["vr"]
                amp = torch.exp(preds["amp_log"])

            recon = self.synth.synthesize(range_pred, theta, vr_pred, amp)
            
            residual = residual - recon
            resid_energy = residual.norm(p=2, dim=(1, 2))
            
            valid = (presence >= self.conf_thresh) & (resid_energy / full_energy >= self.energy_ratio)
            active = active & valid
            if not torch.any(active): break
            
            outputs.append({
                "presence": presence,
                "freq_idx": freq_idx,
                "theta": theta,
                "range": range_pred,
                "vr": vr_pred,
                "amp": amp,
            })
            
        return outputs

# ---------------------------------------------------------
# 5. 数据集与训练主循环
# ---------------------------------------------------------

class H5IterDataset(Dataset):
    def __init__(self, h5_path: str):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        candidates = [
            h5_path,
            os.path.join(script_dir, h5_path),
            os.path.join(script_dir, "data", h5_path),
            os.path.join(script_dir, "data", os.path.basename(h5_path)),
        ]
        opened = False
        last_err = None
        for p in candidates:
            try:
                if not os.path.exists(p):
                    continue
                self.file = h5py.File(p, "r")
                opened = True
                break
            except Exception as e:
                last_err = e
        if not opened:
            tried = ", ".join(candidates)
            raise FileNotFoundError(f"HDF5 file not found. Tried: {tried}. Last error: {last_err}")
        self.echo = self.file["echo"]
        self.m_idx = self.file["traj/m_peak"]
        self.vr = self.file["traj/vr"]
        self.x = self.file["traj/x"]
        self.y = self.file["traj/y"]
        self.k = self.file["traj/num_targets"]

    def __len__(self): return self.echo.shape[0]

    def __getitem__(self, idx: int):
        k = int(self.k[idx])
        echo = torch.from_numpy(self.echo[idx]).to(torch.complex64)
        freq = torch.from_numpy(self.m_idx[idx][:k]).long()
        vr = torch.from_numpy(self.vr[idx][0, :k]).float()
        rng = torch.sqrt(
            torch.from_numpy(self.x[idx][0, :k]) ** 2 +
            torch.from_numpy(self.y[idx][0, :k]) ** 2
        ).float()
        if k > 1:
            strength = 1.0 / torch.clamp(rng ** 2, min=1e-6)
            order = torch.argsort(strength, descending=True)
            freq = freq[order]
            vr = vr[order]
            rng = rng[order]
        return {
            "echo": echo,
            "freq": freq,
            "vr": vr,
            "range": rng,
        }

def iterative_collate(batch: List[Dict]) -> Dict:
    echoes = torch.stack([item["echo"] for item in batch])
    max_k = max(len(item["freq"]) for item in batch)
    # 使用 -1 作为填充，配合 ignore_index 解决 CUDA 报错
    freq_pad = torch.full((len(batch), max_k), -1, dtype=torch.long)
    vr_pad = torch.zeros((len(batch), max_k))
    rng_pad = torch.zeros((len(batch), max_k))
    for i, item in enumerate(batch):
        k = len(item["freq"])
        freq_pad[i, :k] = item["freq"]
        vr_pad[i, :k] = item["vr"]
        rng_pad[i, :k] = item["range"]
    return {
        "echo": echoes,
        "freq": freq_pad,
        "vr": vr_pad,
        "range": rng_pad,
        "num_targets": torch.tensor([len(item["freq"]) for item in batch], dtype=torch.long),
    }


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--data_file", type=str, default="data/moving_target_K1-5_d10_20260202_161957.h5")
    p.add_argument("--save_dir", type=str, default="outputs_iter")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--max_iter", type=int, default=SIM_CONFIG.get("max_targets", 5))
    p.add_argument("--tf_max_iter", type=int, default=3)
    p.add_argument("--conf_thresh", type=float, default=0.5)
    p.add_argument("--energy_ratio", type=float, default=0.02)
    p.add_argument("--sample_limit", type=int, default=1024)
    p.add_argument("--eval_samples", type=int, default=5)
    p.add_argument("--use_music", action="store_true", default=True, help="Use MUSIC for range/velocity in inference")
    p.add_argument("--no_music", action="store_false", dest="use_music")
    p.add_argument("--use_music_train", action="store_true", default=False, help="Use MUSIC for residual subtraction in training")
    p.add_argument("--no_music_train", action="store_false", dest="use_music_train")
    p.add_argument("--ss_start", type=int, default=3, help="Scheduled sampling start epoch (0-indexed)")
    p.add_argument("--ss_end", type=int, default=10, help="Scheduled sampling end epoch (inclusive)")
    p.add_argument("--ss_prob", type=float, default=0.3, help="Max scheduled sampling probability")
    p.add_argument("--M", type=int, default=None)
    p.add_argument("--Ns", type=int, default=None)
    return p

def main():
    args = build_argparser().parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = H5IterDataset(args.data_file)
    if args.sample_limit > 0:
        dataset = Subset(dataset, list(range(min(len(dataset), args.sample_limit))))
    # Align config with data
    m_bins = dataset.dataset.echo.shape[2] if isinstance(dataset, Subset) else dataset.echo.shape[2]
    if args.M is None:
        SIM_CONFIG["M"] = m_bins - 1
    else:
        SIM_CONFIG["M"] = args.M
    if args.Ns is None:
        SIM_CONFIG["Ns"] = dataset.dataset.echo.shape[1] if isinstance(dataset, Subset) else dataset.echo.shape[1]
    else:
        SIM_CONFIG["Ns"] = args.Ns
    SIM_CONFIG["f_scs"] = SIM_CONFIG["BW"] / max(SIM_CONFIG["M"], 1)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=iterative_collate, num_workers=0, pin_memory=True)

    model = TargetEstimator(SIM_CONFIG["Ns"], SIM_CONFIG["M"]).to(device)
    synth = EchoSynthesizer(SIM_CONFIG)
    detector = IterativeDetector(model, synth, args.conf_thresh, args.energy_ratio, use_music=args.use_music)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print("[Info] Synthesizer uses numpy-based compute_echo_batch; gradients do not flow through subtraction.")

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        if epoch < args.ss_start:
            ss_prob = 0.0
        elif epoch >= args.ss_end:
            ss_prob = args.ss_prob
        else:
            denom = max(args.ss_end - args.ss_start, 1)
            ss_prob = args.ss_prob * float(epoch - args.ss_start) / float(denom)
        print(f"[Epoch {epoch+1:02d}] scheduled_sampling_prob={ss_prob:.3f}, use_music_train={args.use_music_train}")
        for batch in loader:
            echo = batch["echo"].to(device)
            freq_pad = batch["freq"].to(device)
            rng_pad = batch["range"].to(device)
            vr_pad = batch["vr"].to(device)
            num_targets = batch["num_targets"].to(device)

            residual = echo
            total_loss = 0.0
            max_steps = min(args.tf_max_iter, freq_pad.size(1)) if freq_pad.size(1) > 0 else 1
            for step in range(max_steps):
                mask = (num_targets > step).float()
                freq_t = freq_pad[:, step]
                targets = {
                    "freq": freq_t,
                    "range": rng_pad[:, step],
                    "mask": mask,
                }

                preds = model(residual)
                loss = teacher_force_loss(preds, targets)
                total_loss = total_loss + loss

                if torch.any(mask > 0):
                    use_pred = (torch.rand(1).item() < ss_prob)
                    if use_pred and args.use_music_train:
                        residual_np = residual.detach().cpu().numpy()
                        range_list, vr_list = [], []
                        for b in range(residual_np.shape[0]):
                            r_est, v_est = run_music(
                                residual_np[b],
                                int(torch.argmax(preds["freq_logits"][b]).item()),
                                SIM_CONFIG["M"],
                                SIM_CONFIG["f_scs"],
                                SIM_CONFIG["f0"],
                            )
                            if np.isnan(r_est):
                                r_est = SIM_CONFIG["r_min"]
                            if np.isnan(v_est):
                                v_est = 0.0
                            range_list.append(r_est)
                            vr_list.append(v_est)
                        range_pred = torch.tensor(range_list, device=device, dtype=torch.float32)
                        vr_pred = torch.tensor(vr_list, device=device, dtype=torch.float32)
                        theta = calculate_angle_from_m_torch(torch.argmax(preds["freq_logits"], dim=1).float(), SIM_CONFIG)
                        amp = 1.0 / torch.clamp(range_pred ** 2, min=1.0)
                        recon = synth.synthesize(range_pred, theta, vr_pred, amp)
                    else:
                        theta = calculate_angle_from_m_torch(freq_t.float(), SIM_CONFIG)
                        amp = 1.0 / torch.clamp(targets["range"] ** 2, min=1.0)
                        recon = synth.synthesize(targets["range"], theta, vr_pad[:, step], amp)

                    residual = residual - recon * mask.view(-1, 1, 1)

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            epoch_loss += total_loss.item()

        print(f"Epoch {epoch + 1:02d} Loss: {epoch_loss / max(len(loader), 1):.4f}")

    os.makedirs(args.save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.save_dir, "iterative_estimator.pt"))

    if args.eval_samples > 0:
        model.eval()
        detector.eval()
        eval_count = min(args.eval_samples, len(dataset))
        print(f"[Eval] Running iterative detector on {eval_count} samples")
        for idx in range(eval_count):
            sample = dataset[idx]
            echo = sample["echo"].unsqueeze(0).to(device)
            outputs = detector.infer(echo, max_iter=args.max_iter)
            gt_freqs = sample["freq"].cpu().numpy().tolist()
            gt_ranges = sample["range"].cpu().numpy().tolist()
            gt_vr = sample["vr"].cpu().numpy().tolist()
            gt_angles = [calculate_angle_from_m_scalar(int(m), SIM_CONFIG) for m in gt_freqs]
            print(f"Sample {idx}: GT targets (angle, range, vr)={list(zip(gt_angles, gt_ranges, gt_vr))}")
            for step, out in enumerate(outputs, start=1):
                ang = float(out["theta"][0].cpu())
                rng = float(out["range"][0].cpu())
                vr = float(out["vr"][0].cpu())
                fidx = float(out["freq_idx"][0].cpu())
                print(f"  Pred {step}: f_idx={fidx:.1f}, angle={ang:.2f}°, range={rng:.2f}, vr={vr:.2f}")
            errs = match_preds_to_gt(outputs, gt_angles, gt_ranges, gt_vr)
            print(
                f"  Errors: matched={errs['matched']}, "
                f"angle_mae={errs['angle_mae']:.2f}, range_mae={errs['range_mae']:.2f}, vr_mae={errs['vr_mae']:.2f}"
            )

if __name__ == "__main__":
    main()