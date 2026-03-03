# -*- coding: utf-8 -*-
import os
import numpy as np
import torch
import torch.nn as nn
import argparse
import h5py
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import math
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import autocast, GradScaler
from data_generation import CONFIG as SIM_CONFIG
from data_generation import compute_echo_batch, initial_rainbow_beam_ULA_YOLO

# --- Constants ---
K_BOLTZMANN = 1.38e-23
T_NOISE_KELVIN = 290 

class H5EchoDataset(Dataset):
    """
    Load data directly from the single HDF5 file.
    Supports variable number of targets via Multi-Hot encoding preparation.
    """
    def __init__(self, h5_path, start_idx, end_idx):
        super().__init__()
        self.h5_path = h5_path
        self.start_idx = start_idx
        self.end_idx = end_idx
        self.num_samples = end_idx - start_idx
        
        # Read system params once
        with h5py.File(h5_path, 'r') as f:
            self.M = int(f.attrs['M'])
            self.Ns = int(f.attrs['Ns'])
            self.BW = float(f.attrs['BW'])
            self.M_plus_1 = self.M + 1
            # Check total length
            total_in_file = f['echo'].shape[0]
            if self.end_idx > total_in_file:
                self.end_idx = total_in_file
                self.num_samples = self.end_idx - self.start_idx

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        # Open file in every worker process (Best practice for HDF5 + PyTorch DataLoader)
        # Note: 'swmr=True' enables concurrent reading if supported, otherwise standard read is fine
        abs_idx = self.start_idx + index
        
        with h5py.File(self.h5_path, 'r', swmr=True) as f:
            # 1. Load Echo [Ns, M+1]
            # Convert to complex64 explicitly
            echo = torch.from_numpy(f['echo'][abs_idx]).to(torch.complex64)
            
            # 2. Load Targets
            # m_peak_indices: [K_max] (padded with -1)
            # num_targets: Scalar (actual K)
            m_indices = f['traj/m_peak'][abs_idx] 
            k_actual = f['traj/num_targets'][abs_idx]
            
            # Extract valid indices only
            valid_peaks = m_indices[:k_actual]
            
            # Return valid indices as a variable length tensor (or padded)
            # For collate_fn or heatmap generation inside training loop, 
            # we return the raw indices.
            return {
                'echo': echo,
                'valid_peaks': torch.from_numpy(valid_peaks).long()
            }

def custom_collate_fn(batch):
    """
    Custom collator to handle variable length 'valid_peaks'.
    We will padding 'valid_peaks' with -1 for batching.
    """
    echoes = torch.stack([item['echo'] for item in batch])
    
    # Find max targets in this batch for padding
    max_k = max([item['valid_peaks'].shape[0] for item in batch])
    
    padded_peaks = []
    num_targets = []
    
    for item in batch:
        p = item['valid_peaks']
        k = p.shape[0]
        # Pad with -1
        padded = F.pad(p, (0, max_k - k), value=-1)
        padded_peaks.append(padded)
        num_targets.append(k)
        
    return {
        'echo': echoes,
        'valid_peaks': torch.stack(padded_peaks), # [B, Max_K_in_Batch]
        'num_targets': torch.tensor(num_targets)  # [B]
    }

class ResidualConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=(1,1), dropout=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.LeakyReLU(0.1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.dropout = nn.Dropout2d(dropout) if dropout>0 else nn.Identity()
        if in_ch != out_ch or stride != (1,1):
            self.down = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch))
        else:
            self.down = nn.Identity()
        self.se = SEBlock(out_ch)

    def forward(self, x):
        r = self.down(x)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.dropout(x)
        x = self.se(x)
        return self.act(x + r)


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w


class IndexPredictionCNN(nn.Module):
    """Residual backbone with squeeze-excite, dilated head, and count regression."""
    def __init__(self, M_plus_1, Ns, hidden_dim=768, dropout=0.2):
        super().__init__()
        # Input: [B, 1, Ns, M]
        self.layer1 = nn.Sequential(nn.Conv2d(1, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.LeakyReLU(0.1))
        self.res1 = ResidualConvBlock(64, 128, stride=(2,1), dropout=0.1)
        self.res2 = ResidualConvBlock(128, 256, stride=(2,1), dropout=0.1)
        self.res3 = ResidualConvBlock(256, 512, stride=(2,1), dropout=0.1)

        # After these, Ns is reduced by 8 (for Ns=32 -> 4), M remains intact (stride on freq axis is 1)
        self.reduce_feat = nn.Conv2d(512, 512, 1, 1, 0, bias=False)

        # Prediction head: operate along frequency dimension
        self.pred = nn.Sequential(
            nn.Conv1d(512, hidden_dim, 3, stride=1, padding=1, dilation=1, bias=False),
            nn.BatchNorm1d(hidden_dim), nn.LeakyReLU(0.1), nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, 3, stride=1, padding=2, dilation=2, bias=False),
            nn.BatchNorm1d(hidden_dim), nn.LeakyReLU(0.1), nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim//2, 3, stride=1, padding=4, dilation=4, bias=False),
            nn.BatchNorm1d(hidden_dim//2), nn.LeakyReLU(0.1), nn.Dropout(dropout),
            nn.Conv1d(hidden_dim//2, 1, 1)
        )

        # Auxiliary head: predict number of targets (regression)
        self.count_head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(512, hidden_dim//2),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim//2, 1)
        )

    def forward(self, x):
        # x: [B, Ns, M] complex
        x_fft = torch.fft.fftshift(torch.fft.fft(x, dim=1), dim=1)
        x_log = torch.log1p(torch.abs(x_fft)).unsqueeze(1)  # [B,1,Ns,M]

        x = self.layer1(x_log)
        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)
        x = self.reduce_feat(x)

        # Pool across Doppler (Ns reduced)
        x_pool = torch.max(x, dim=2)[0]  # [B, C, M]
        logits = self.pred(x_pool).squeeze(1)  # [B, M]
        count_pred = self.count_head(x_pool).squeeze(1)  # [B]
        return logits, count_pred

def generate_heatmap_labels(valid_peaks_batch, M_plus_1, sigma=2.0, device='cpu'):
    """
    Generates Multi-Hot Gaussian Heatmap labels.
    valid_peaks_batch: [B, K_padded] (contains -1 for padding)
    Returns: [B, M_plus_1] Float Tensor (0.0 ~ 1.0)
    """
    B = valid_peaks_batch.shape[0]
    labels = torch.zeros((B, M_plus_1), device=device)
    grid = torch.arange(M_plus_1, device=device).unsqueeze(0) # [1, M]
    
    for i in range(B):
        peaks = valid_peaks_batch[i]
        peaks = peaks[peaks >= 0] # Filter padding
        if peaks.numel() == 0: continue
        
        # Vectorized Gaussian splatting
        # peaks: [K], grid: [1, M] -> dist: [K, M]
        dist = (grid - peaks.unsqueeze(1)) ** 2
        heatmap = torch.exp(-0.5 * dist / (sigma**2))
        
        # Combine multiple targets (Max or Sum)
        # Using Max ensures peaks don't add up > 1.0 too much
        labels[i], _ = torch.max(heatmap, dim=0)
        
    return labels


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.25, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits, targets):
        # logits: [B, M], targets: [B, M]
        prob = torch.sigmoid(logits)
        pt = prob * targets + (1 - prob) * (1 - targets)
        w = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        loss = -w * (1 - pt) ** self.gamma * torch.log(pt.clamp(min=1e-8))
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


def spec_aug_complex(x, num_masks=2, max_width=64):
    """Apply simple frequency masking on complex spectrogram-like tensor."""
    if num_masks <= 0 or max_width <= 0:
        return x
    x_aug = x.clone()
    B, Ns, M = x_aug.shape
    device = x_aug.device
    for b in range(B):
        for _ in range(num_masks):
            width = torch.randint(1, max_width + 1, (1,), device=device).item()
            width = min(width, M)
            if width >= M:
                start = 0
            else:
                start = torch.randint(0, M - width + 1, (1,), device=device).item()
            x_aug[b, :, start:start+width] = 0
    return x_aug

def evaluate_detection(logits, valid_peaks, threshold=0.5, tolerance=5):
    """
    Evaluates detection performance for Unknown K.
    Metrics: Recall (Detection Rate), Precision, F1-Score
    """
    probs = torch.sigmoid(logits)
    
    batch_size = logits.shape[0]
    total_tp = 0
    total_fp = 0
    total_fn = 0
    
    for i in range(batch_size):
        # 1. Get Ground Truth
        gt_indices = valid_peaks[i]
        gt_indices = gt_indices[gt_indices >= 0] # [K_gt]
        
        # 2. Get Predictions based on Threshold
        # Find indices where prob > threshold
        pred_indices = torch.nonzero(probs[i] > threshold).squeeze(1) # [K_pred]
        
        # 3. Matching
        if gt_indices.numel() == 0:
            total_fp += pred_indices.numel()
            continue
            
        if pred_indices.numel() == 0:
            total_fn += gt_indices.numel()
            continue
            
        # Distance Matrix: [K_gt, K_pred]
        dist_mat = torch.abs(gt_indices.unsqueeze(1) - pred_indices.unsqueeze(0))
        
        # Simple greedy matching
        # Any GT that has a Pred within 'tolerance' is a TP
        has_match_gt = (dist_mat <= tolerance).any(dim=1) # [K_gt]
        tp = has_match_gt.sum().item()
        
        fn = gt_indices.numel() - tp
        
        # Any Pred that matches a GT is a TP (approx), rest FP
        # To be precise: Preds that didn't match any GT
        has_match_pred = (dist_mat <= tolerance).any(dim=0) # [K_pred]
        fp = (~has_match_pred).sum().item()
        
        total_tp += tp
        total_fp += fp
        total_fn += fn
        
    return total_tp, total_fp, total_fn


def calculate_angle_from_m(m_idx, cfg):
    f0 = cfg["f0"]
    W = cfg["BW"]
    delta_f = cfg["f_scs"]
    phi_s = math.radians(cfg["phi_start_deg"])
    phi_e = math.radians(cfg["phi_end_deg"])
    f_tilde = m_idx * delta_f
    f_actual = f0 + f_tilde
    denom = W * f_actual
    if abs(denom) < 1e-9:
        return 0.0
    term1 = ((W - f_tilde) * f0 / denom) * math.sin(phi_s)
    term2 = ((W + f0) * f_tilde / denom) * math.sin(phi_e)
    return float(np.rad2deg(np.arcsin(np.clip(term1 + term2, -1.0, 1.0))))


def run_music(y_sample, m_peak, M, f_scs, f0):
    win = 10
    m_start = max(0, int(m_peak) - win)
    m_end = min(M, int(m_peak) + win)
    y_sub = y_sample[:, m_start:m_end+1]
    Ns, K_sub = y_sub.shape
    if K_sub < 2:
        return np.nan, np.nan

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
        v_est = np.nan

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
        r_est = np.nan

    return r_est, v_est


def nms_peaks_1d(probs, threshold=0.5, radius=4, top_k=None):
    idxs = torch.nonzero(probs > threshold).squeeze(1)
    if idxs.numel() == 0:
        return []
    vals = probs[idxs]
    order = torch.argsort(vals, descending=True)
    selected = []
    for i in order:
        m = int(idxs[i].item())
        if all(abs(m - s) > radius for s in selected):
            selected.append(m)
        if top_k is not None and len(selected) >= top_k:
            break
    return selected


def synthesize_echo_batch(rng, theta_deg, vr, amp, cfg, device):
    B = rng.shape[0]
    Ns = int(cfg["Ns"])
    M = int(cfg["M"])
    Nt = int(cfg["Nt"])
    fm_list = cfg.get("fm_list")
    if fm_list is None:
        fm_list = (cfg["f0"] + np.arange(M + 1, dtype=np.float32) * cfg["f_scs"]).astype(np.float32)
    fm_tensor = torch.tensor(fm_list, device=device, dtype=torch.float32).view(1, M + 1, 1)
    idx_ant = torch.arange(Nt, device=device, dtype=torch.float32).view(1, 1, Nt)

    sin_th = torch.sin(torch.deg2rad(theta_deg)).view(B, 1, 1)
    array_vec = torch.exp((1j * 2 * math.pi * cfg["d"] / cfg["c"]) * fm_tensor * sin_th * idx_ant)
    array_vec = array_vec.to(torch.complex64)

    t_grid = torch.linspace(0, cfg["total_time"], cfg["L"], device=device)[:Ns].view(1, Ns, 1)
    dop_phase = (1j * 2 * math.pi * cfg["f0"] * 2 / cfg["c"]) * vr.view(B, 1, 1) * t_grid
    dop_fac = torch.exp(dop_phase).to(torch.complex64)

    dist_phase = (-1j * 2 * math.pi * 2 / cfg["c"]) * rng.view(B, 1, 1) * fm_tensor
    dist_fac = torch.exp(dist_phase).view(B, 1, M + 1, 1).to(torch.complex64)

    alpha = amp.view(B, 1, 1, 1)
    cf = alpha * dop_fac.view(B, Ns, 1, 1) * dist_fac

    init_ttd, init_ps = initial_rainbow_beam_ULA_YOLO(cfg)
    ps = torch.from_numpy(init_ps).to(device).float().expand(B, Nt)
    ttd = torch.from_numpy(init_ttd).to(device).float().expand(B, Nt)
    echo = compute_echo_batch(
        cf.cpu().numpy(),
        array_vec.cpu().numpy(),
        ps.cpu().numpy(),
        ttd.cpu().numpy(),
        fm_list,
    ).astype("complex64")
    return torch.from_numpy(echo).to(device)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_file', type=str, required=True, help="Path to .h5 file")
    parser.add_argument('--save_dir', type=str, required=True, help="Output directory")
    parser.add_argument('--pt_dbm', type=float, default=20.0)
    
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--threshold', type=float, default=0.5, help="Detection threshold")
    parser.add_argument('--scheme1_eval_samples', type=int, default=5, help="Run scheme1 iterative inference on N samples")
    parser.add_argument('--scheme1_max_iter', type=int, default=5)
    parser.add_argument('--scheme1_nms_radius', type=int, default=4)
    parser.add_argument('--train_ratio', type=float, default=0.8, help="Train split fraction")
    parser.add_argument('--val_ratio', type=float, default=0.1, help="Validation split fraction")
    
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 1. Load Config from H5
    with h5py.File(args.data_file, 'r') as f:
        M = int(f.attrs['M'])
        Ns = int(f.attrs['Ns'])
        BW = float(f.attrs['BW'])
        if 'f0' in f.attrs:
            SIM_CONFIG['f0'] = float(f.attrs['f0'])
        TotalSamples = f['echo'].shape[0]
        
    M_plus_1 = M + 1
    
    # 2. Dataset Split 80/10/10 (configurable)
    train_end = int(TotalSamples * args.train_ratio)
    val_span = int(TotalSamples * args.val_ratio)
    train_end = max(1, min(train_end, TotalSamples - 2))
    val_end = max(train_end + 1, min(train_end + val_span, TotalSamples - 1))
    
    train_ds = H5EchoDataset(args.data_file, 0, train_end)
    val_ds = H5EchoDataset(args.data_file, train_end, val_end)
    test_ds = H5EchoDataset(args.data_file, val_end, TotalSamples)
    
    print(f"[Info] Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    SIM_CONFIG['M'] = M
    SIM_CONFIG['Ns'] = Ns
    SIM_CONFIG['BW'] = BW
    SIM_CONFIG['f_scs'] = BW / max(M, 1)
    print(f"[Info] Params: M={M}, Ns={Ns}, BW={BW/1e9}G")
    
    # 3. Dataloader
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, 
                              collate_fn=custom_collate_fn, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, 
                            collate_fn=custom_collate_fn, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             collate_fn=custom_collate_fn, num_workers=4, pin_memory=True)
    
    # 4. Model Setup
    model = IndexPredictionCNN(M_plus_1, Ns).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Losses
    bce_base = nn.BCEWithLogitsLoss
    focal_loss = FocalLoss(gamma=2.0, alpha=0.25)
    count_loss_fn = nn.SmoothL1Loss(beta=0.5)

    scaler = GradScaler()
    
    # Noise Config
    noise_pow = K_BOLTZMANN * T_NOISE_KELVIN * BW * 1000
    noise_std = math.sqrt(noise_pow / 2)
    scale_factor = math.sqrt(10**(args.pt_dbm/10))
    
    best_f1 = 0.0
    
    print("--- Start Training ---")
    for epoch in range(args.epochs):
        # === Train ===
        model.train()
        loss_sum = 0
        train_count_mae = 0.0
        train_samples = 0
        
        for batch in train_loader:
            echo = batch['echo'].to(device)
            peaks = batch['valid_peaks'].to(device) # [B, K_pad]
            if 'num_targets' in batch:
                num_targets_batch = batch['num_targets'].to(device).float()
            else:
                num_targets_batch = (peaks >= 0).sum(dim=1).float()

            # Add Noise (complex)
            noise = (torch.randn_like(echo.real) + 1j*torch.randn_like(echo.imag)) * noise_std
            inp = echo * scale_factor + noise

            # SpecAugment-style frequency masking (probabilistic)
            if torch.rand(1).item() < 0.6:
                inp = spec_aug_complex(inp, num_masks=2, max_width=96)

            # Generate Heatmap Labels
            targets = generate_heatmap_labels(peaks, M_plus_1, sigma=1.8, device=device)

            # Dynamic pos_weight (per-batch estimate)
            B = echo.shape[0]
            total_pos = int(num_targets_batch.sum().item())
            total_elements = B * M_plus_1
            if total_pos <= 0:
                pos_w = 1.0
            else:
                total_neg = total_elements - total_pos
                pos_w = float(total_neg) / float(total_pos + 1e-6)
                pos_w = max(1.0, min(pos_w, 100.0))

            pos_weight = torch.full((M_plus_1,), pos_w, device=device)
            bce_fn = bce_base(pos_weight=pos_weight)

            # Mixed precision forward + loss
            with autocast():
                logits, count_pred = model(inp)
                bce_loss = bce_fn(logits, targets)
                foc_loss = focal_loss(logits, targets)
                count_loss = count_loss_fn(count_pred, num_targets_batch)
                loss = bce_loss + 0.5 * foc_loss + 0.2 * count_loss

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item()
            train_count_mae += torch.abs(count_pred.detach() - num_targets_batch).sum().item()
            train_samples += echo.size(0)
            
        avg_trn_loss = loss_sum / len(train_loader)
        avg_trn_cnt_mae = train_count_mae / max(train_samples, 1)
        
        # === Val ===
        model.eval()
        val_loss_sum = 0
        tp_all, fp_all, fn_all = 0, 0, 0
        val_count_mae = 0.0
        val_samples = 0
        
        with torch.no_grad():
            for batch in val_loader:
                echo = batch['echo'].to(device)
                peaks = batch['valid_peaks'].to(device)
                if 'num_targets' in batch:
                    num_targets_batch = batch['num_targets'].to(device).float()
                else:
                    num_targets_batch = (peaks >= 0).sum(dim=1).float()

                noise = (torch.randn_like(echo.real) + 1j*torch.randn_like(echo.imag)) * noise_std
                inp = echo * scale_factor + noise
                
                logits, count_pred = model(inp)
                targets = generate_heatmap_labels(peaks, M_plus_1, sigma=2.0, device=device)

                # Recompute pos_weight for validation batch
                total_pos = int(num_targets_batch.sum().item())
                total_elements = echo.shape[0] * M_plus_1
                if total_pos <= 0:
                    pos_w = 1.0
                else:
                    total_neg = total_elements - total_pos
                    pos_w = float(total_neg) / float(total_pos + 1e-6)
                    pos_w = max(1.0, min(pos_w, 100.0))
                pos_weight = torch.full((M_plus_1,), pos_w, device=device)
                bce_val = bce_base(pos_weight=pos_weight)

                bce_loss = bce_val(logits, targets)
                foc_loss = focal_loss(logits, targets)
                count_loss = count_loss_fn(count_pred, num_targets_batch)
                batch_loss = bce_loss + 0.5 * foc_loss + 0.2 * count_loss
                val_loss_sum += batch_loss.item()
                val_count_mae += torch.abs(count_pred - num_targets_batch).sum().item()
                val_samples += echo.size(0)
                
                # Eval Metrics (Unknown K)
                tp, fp, fn = evaluate_detection(logits, peaks, threshold=args.threshold)
                tp_all += tp; fp_all += fp; fn_all += fn
        
        avg_val_loss = val_loss_sum / len(val_loader)
        avg_val_cnt_mae = val_count_mae / max(val_samples, 1)
        
        # Calculate F1
        precision = tp_all / (tp_all + fp_all + 1e-8)
        recall = tp_all / (tp_all + fn_all + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        
        scheduler.step()
        
        print(f"Ep {epoch+1:02d} | TrLoss: {avg_trn_loss:.4f} | ValLoss: {avg_val_loss:.4f} | "
              f"TrCntMAE: {avg_trn_cnt_mae:.2f} | ValCntMAE: {avg_val_cnt_mae:.2f} | "
              f"P: {precision:.3f} R: {recall:.3f} F1: {f1:.3f}")
        
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), os.path.join(args.save_dir, "best_model.pt"))

    # --- Test Evaluation ---
    best_path = os.path.join(args.save_dir, "best_model.pt")
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device))
        print(f"[Info] Loaded best checkpoint from {best_path}")

    model.eval()
    test_loss_sum = 0.0
    test_count_mae = 0.0
    tp_all = fp_all = fn_all = 0
    test_samples = 0

    with torch.no_grad():
        for batch in test_loader:
            echo = batch['echo'].to(device)
            peaks = batch['valid_peaks'].to(device)
            if 'num_targets' in batch:
                num_targets_batch = batch['num_targets'].to(device).float()
            else:
                num_targets_batch = (peaks >= 0).sum(dim=1).float()

            noise = (torch.randn_like(echo.real) + 1j*torch.randn_like(echo.imag)) * noise_std
            inp = echo * scale_factor + noise

            logits, count_pred = model(inp)
            targets = generate_heatmap_labels(peaks, M_plus_1, sigma=2.0, device=device)

            total_pos = int(num_targets_batch.sum().item())
            total_elements = echo.shape[0] * M_plus_1
            if total_pos <= 0:
                pos_w = 1.0
            else:
                total_neg = total_elements - total_pos
                pos_w = float(total_neg) / float(total_pos + 1e-6)
                pos_w = max(1.0, min(pos_w, 100.0))
            pos_weight = torch.full((M_plus_1,), pos_w, device=device)
            bce_eval = bce_base(pos_weight=pos_weight)

            bce_loss = bce_eval(logits, targets)
            foc_loss = focal_loss(logits, targets)
            count_loss = count_loss_fn(count_pred, num_targets_batch)
            batch_loss = bce_loss + 0.5 * foc_loss + 0.2 * count_loss
            test_loss_sum += batch_loss.item()
            test_count_mae += torch.abs(count_pred - num_targets_batch).sum().item()
            test_samples += echo.size(0)

            tp, fp, fn = evaluate_detection(logits, peaks, threshold=args.threshold)
            tp_all += tp; fp_all += fp; fn_all += fn

    avg_test_loss = test_loss_sum / max(len(test_loader), 1)
    avg_test_cnt_mae = test_count_mae / max(test_samples, 1)
    precision = tp_all / (tp_all + fp_all + 1e-8)
    recall = tp_all / (tp_all + fn_all + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    print(f"[Test] Loss: {avg_test_loss:.4f} | CntMAE: {avg_test_cnt_mae:.2f} | "
          f"P: {precision:.3f} R: {recall:.3f} F1: {f1:.3f}")

    # --- Scheme1: peak heatmap + NMS + MUSIC (no subtraction) ---
    if args.scheme1_eval_samples > 0:
        print(f"[Scheme1] Running iterative inference on {args.scheme1_eval_samples} samples")
        model.eval()
        with torch.no_grad():
            for i in range(min(args.scheme1_eval_samples, len(test_ds))):
                sample = test_ds[i]
                echo = sample['echo'].to(device).unsqueeze(0)
                peaks_gt = sample['valid_peaks'].cpu().numpy().tolist()
                gt_angles = [calculate_angle_from_m(int(m), SIM_CONFIG) for m in peaks_gt]

                preds = []
                logits, _ = model(echo)
                probs = torch.sigmoid(logits[0])
                peak_list = nms_peaks_1d(
                    probs,
                    threshold=args.threshold,
                    radius=args.scheme1_nms_radius,
                    top_k=args.scheme1_max_iter,
                )
                for m_idx in peak_list:
                    theta = calculate_angle_from_m(m_idx, SIM_CONFIG)
                    r_est, v_est = run_music(echo[0].cpu().numpy(), m_idx, M, SIM_CONFIG['f_scs'], SIM_CONFIG['f0'])
                    if np.isnan(r_est):
                        r_est = SIM_CONFIG['r_min']
                    if np.isnan(v_est):
                        v_est = 0.0
                    preds.append((m_idx, theta, float(r_est), float(v_est)))

                print(f"Sample {i}: GT angles={gt_angles}, GT peaks={peaks_gt}")
                for j, (m_idx, th, r, v) in enumerate(preds, start=1):
                    print(f"  Pred {j}: f_idx={m_idx}, angle={th:.2f}°, range={r:.2f}, vr={v:.2f}")

if __name__ == "__main__":
    main()