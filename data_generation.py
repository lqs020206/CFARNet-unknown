# -*- coding: utf-8 -*-
import numpy as np
import math
import os
import datetime
import argparse
import torch
import h5py
from tqdm import tqdm
import traceback
import gc

# ==========================================
# 1. 全局配置 (GLOBAL CONFIGURATION)
# ==========================================
CONFIG = {
    # --- 实验设置 ---
    "experiment_name": "moving_target",
    "sample_num": 50000,      # 总样本数
    "chunk_size": 800,        # 每次送入显卡计算的样本数
    "max_targets": 5,         # 随机目标数 (1 ~ 5)
    
    # --- 系统参数 ---
    "f0": 77e9,               # 起始频率
    "BW": 1e9,                # 带宽
    "Nt": 128,                # 发射天线数
    "Nr": 128,                # 接收天线数
    "M": 2047,                # 子载波数量
    
    # --- 帧结构 ---
    "L": 40,                  # 轨迹生成总长度
    "Ns": 32,                 # 截取的OFDM符号数
    
    # --- 空间限制 ---
    "r_min": 35.0, "r_max": 100.0,
    "theta_min_deg": -60.0, "theta_max_deg": 60.0,
    "min_speed": 3.6, "max_speed": 36.0,
    "min_angle_diff": 10.0,   # 目标间最小角度间隔
    
    "c": 3e8,
}

# ==========================================
# 2. 参数自动计算 (DERIVED PARAMETERS)
# ==========================================
CONFIG["f_scs"] = CONFIG["BW"] / CONFIG["M"]
CONFIG["fc"] = CONFIG["f0"] + CONFIG["BW"] / 2
CONFIG["lambda_c"] = CONFIG["c"] / CONFIG["fc"]
CONFIG["d"] = CONFIG["lambda_c"] / 2
CONFIG["D"] = (CONFIG["Nt"] - 1) * CONFIG["d"]
CONFIG["Delta_T"] = 1 / CONFIG["f_scs"]
CONFIG["total_time"] = CONFIG["Delta_T"] * CONFIG["L"]
CONFIG["fm_list"] = CONFIG["f0"] + CONFIG["f_scs"] * np.arange(CONFIG["M"] + 1)
CONFIG["phi_start_deg"] = CONFIG["theta_min_deg"]
CONFIG["phi_end_deg"] = CONFIG["theta_max_deg"]

# ==========================================
# 3. 核心功能函数 (CORE FUNCTIONS)
# ==========================================

def generate_trajectory(config):
    """生成单个样本的轨迹"""
    dt = config["Delta_T"]
    N = int(np.floor(config["total_time"] / dt))
    
    x = np.zeros(N); y = np.zeros(N)
    vx_vec = np.zeros(N); vy_vec = np.zeros(N)
    vr = np.zeros(N); vt = np.zeros(N)
    
    theta_min = config["theta_min_deg"]; theta_max = config["theta_max_deg"]
    r_min = config["r_min"]; r_max = config["r_max"]

    if not hasattr(generate_trajectory, 'chosen_angles'):
        generate_trajectory.chosen_angles = []

    # 1. 位置生成
    valid = False; attempt = 0; th0 = 0; r0 = 0
    while not valid and attempt < 100:
        th0 = theta_min + (theta_max - theta_min) * np.random.rand()
        r0 = np.sqrt(r_min**2 + (r_max**2 - r_min**2) * np.random.rand())
        if all(abs(th0 - a) >= config["min_angle_diff"] for a in generate_trajectory.chosen_angles):
            valid = True; generate_trajectory.chosen_angles.append(th0); break
        attempt += 1
    
    if not valid: # Fallback
        th0 = theta_min + (theta_max - theta_min) * np.random.rand()
        r0 = np.sqrt(r_min**2 + (r_max**2 - r_min**2) * np.random.rand())
        generate_trajectory.chosen_angles.append(th0)

    x_pos = r0 * np.cos(np.deg2rad(th0))
    y_pos = r0 * np.sin(np.deg2rad(th0))

    # 2. 速度生成
    sp = config["min_speed"] + (config["max_speed"] - config["min_speed"]) * np.random.rand()
    rsp = (sp / 3.6) * (2 * (np.random.rand() > 0.5) - 1) 
    
    x[0] = x_pos; y[0] = y_pos
    vr[0] = rsp; vt[0] = 0
    vx_vec[0] = rsp * np.cos(np.deg2rad(th0))
    vy_vec[0] = rsp * np.sin(np.deg2rad(th0))

    # 3. 运动更新
    for i in range(1, N):
        x[i] = x[i-1] + vx_vec[i-1] * dt
        y[i] = y[i-1] + vy_vec[i-1] * dt
        cur_th = np.rad2deg(np.arctan2(y[i], x[i]))
        vx_vec[i] = rsp * np.cos(np.deg2rad(cur_th))
        vy_vec[i] = rsp * np.sin(np.deg2rad(cur_th))
        vr[i] = rsp; vt[i] = 0

    r_vals = np.sqrt(x**2 + y**2) + 1e-12
    th_vals = np.rad2deg(np.arctan2(y, x))
    return x, y, vx_vec, vy_vec, vr, vt, r_vals, th_vals

def initial_rainbow_beam_ULA_YOLO(c):
    Nt=c["Nt"]; d=c["d"]; BW=c["BW"]; f_scs=c["f_scs"]; C=c["c"]
    idx=(np.arange(Nt)-(Nt-1)/2)
    PS=-c["fm_list"][0]*idx*d*np.sin(np.deg2rad(c["phi_start_deg"]))/C
    TTD=-PS/BW-((c["fm_list"][0]+BW)*idx*d*np.sin(np.deg2rad(c["phi_end_deg"])))/(BW*C)
    return np.mod(1e9*TTD, 1e9/f_scs), np.mod(2.0*np.pi*PS, 2*np.pi)

def calculate_angle_for_m(m, c):
    fm=m*c["f_scs"]; num1=(c["BW"]-fm)*c["f0"]; num2=(c["BW"]+c["f0"])*fm; den=c["BW"]*(fm+c["f0"])
    if abs(den)<1e-9: return np.nan
    v = (num1*np.sin(np.deg2rad(c["phi_start_deg"])) + num2*np.sin(np.deg2rad(c["phi_end_deg"])))/den
    return np.rad2deg(np.arcsin(np.clip(v, -1.0, 1.0)))

def find_closest_m_idx(tgt, all_m):
    idx = np.where(~np.isnan(all_m))[0]; val = all_m[idx]
    return int(idx[np.argmin(np.abs(val - tgt))])

def compute_echo_batch(cf, av, ps, ttd, fm):
    """GPU 回波计算核心"""
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # cf: (B, Ns, M, K) complex64
    # av: expected (B, M, K, Nt) complex64 (NOT repeated along Ns)
    # ps, ttd: (B, Nt)
    cf = torch.as_tensor(cf, device=dev, dtype=torch.complex64)
    av = torch.as_tensor(av, device=dev, dtype=torch.complex64)
    fm = torch.as_tensor(fm, device=dev, dtype=torch.float32)
    ps = torch.as_tensor(ps, device=dev, dtype=torch.float32)
    ttd = torch.as_tensor(ttd, device=dev, dtype=torch.float32)

    B, Ns, M, K = cf.shape
    # av shape should be (B, M, K, Nt)
    Nt = av.shape[-1]
    f0 = fm[0]; fd = (fm - f0).view(1, M, 1)

    # Beamforming Phase -> (B, M, Nt)
    phase = -ps.unsqueeze(1) - 2 * np.pi * (fd * ttd.unsqueeze(1)) / 1e9
    bf = torch.exp(1j * phase) / math.sqrt(Nt)

    # TX/RX Gain (match compute_echo_from_factors_optimized)
    # av.unsqueeze(1) -> (B, 1, M, K, Nt)
    # bf.unsqueeze(1).unsqueeze(3) -> (B, 1, M, 1, Nt)
    # sum over antenna dim -> (B, 1, M, K)
    tx = torch.sum(av.unsqueeze(1).conj() * bf.unsqueeze(1).unsqueeze(3), dim=-1)
    # PS/TTD are identical for TX/RX in this generator, so rx == conj(tx)
    tx_rx = tx * tx.conj()

    # Broadcast tx_rx along Ns when multiplying with cf (cf has Ns dimension)
    echo = torch.sum(cf * tx_rx, dim=-1)
    return echo.cpu().numpy()

# ==========================================
# 4. 主程序 (MAIN LOOP)
# ==========================================

def main():
    # Setup Paths
    d_str = str(int(CONFIG["min_angle_diff"]))
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{CONFIG['experiment_name']}_K1-{CONFIG['max_targets']}_d{d_str}_{ts}.h5"
    h5_path = os.path.join(os.getcwd(), "data", filename)
    os.makedirs(os.path.dirname(h5_path), exist_ok=True)
    
    print(f"--- Simulation Start ---")
    print(f"Config: K=1~{CONFIG['max_targets']}, Samples={CONFIG['sample_num']}")
    print(f"Target File: {h5_path}")

    # Pre-calculations
    angles_map = np.array([calculate_angle_for_m(m, CONFIG) for m in range(CONFIG["M"] + 1)])
    init_TTD, init_PS = initial_rainbow_beam_ULA_YOLO(CONFIG)
    
    Ns = CONFIG["Ns"]; M_all = CONFIG["M"] + 1; K_max = CONFIG["max_targets"]; Nt = CONFIG["Nt"]
    Samp = CONFIG["sample_num"]
    
    idx_ant = np.arange(Nt)
    c_arr = (1j * 2 * np.pi * CONFIG["d"] / CONFIG["c"])
    c_dop = (1j * 2 * np.pi * CONFIG["f0"] * 2 / CONFIG["c"])
    c_dist = (-1j * 2 * np.pi * 2 / CONFIG["c"])

    t_ofdm = np.linspace(0, CONFIG["total_time"], CONFIG["L"])[:Ns].reshape(1, Ns, 1)
    fm_reshaped = CONFIG["fm_list"].reshape(1, M_all, 1)
    invalid_m_mask = (CONFIG["fm_list"] <= 1e-9)

    # Precompute torch constants for GPU path
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    fm_list_t = torch.from_numpy(CONFIG["fm_list"].astype(np.float32)).to(dev)
    fm_reshaped_t = torch.from_numpy(fm_reshaped.astype(np.float32)).to(dev)
    t_ofdm_t = torch.from_numpy(t_ofdm.astype(np.float32)).to(dev)
    idx_ant_t = torch.from_numpy(idx_ant.astype(np.float32)).to(dev)
    invalid_m_mask_t = torch.from_numpy(invalid_m_mask)
    c_arr_t = torch.tensor(c_arr, device=dev)
    c_dop_t = torch.tensor(c_dop, device=dev)
    c_dist_t = torch.tensor(c_dist, device=dev)
    init_PS_t = torch.from_numpy(init_PS.astype(np.float32)).to(dev)
    init_TTD_t = torch.from_numpy(init_TTD.astype(np.float32)).to(dev)

    # --- HDF5 Initialization ---
    with h5py.File(h5_path, 'w') as f:
        # Save Attributes
        for k, v in CONFIG.items(): 
            if isinstance(v, (int, float, str)): f.attrs[k] = v

        # Create Datasets (No compression for faster write)
        d_echo = f.create_dataset('echo', (Samp, Ns, M_all), dtype=np.complex64, chunks=(1, Ns, M_all))
        d_x = f.create_dataset('traj/x', (Samp, Ns, K_max), dtype=np.float32)
        d_y = f.create_dataset('traj/y', (Samp, Ns, K_max), dtype=np.float32)
        d_vr = f.create_dataset('traj/vr', (Samp, Ns, K_max), dtype=np.float32)
        d_m = f.create_dataset('traj/m_peak', (Samp, K_max), dtype=np.int64)
        d_k = f.create_dataset('traj/num_targets', (Samp,), dtype=np.int64)

        # -----------------------------------------------
        # Phase 1: Trajectory Generation (CPU, Fast)
        # -----------------------------------------------
        print("Generating Trajectories...")
        # 分配内存暂存轨迹，因为轨迹数据量很小 (50k * 32 * 5 * 4 bytes ~ 30MB)
        x_all = np.zeros((Samp, Ns, K_max), dtype=np.float32)
        y_all = np.zeros((Samp, Ns, K_max), dtype=np.float32)
        vr_all = np.zeros((Samp, Ns, K_max), dtype=np.float32)
        r_all = np.zeros((Samp, Ns, K_max), dtype=np.float32)
        theta_all = np.zeros((Samp, Ns, K_max), dtype=np.float32)
        
        num_targets_list = np.random.randint(1, K_max + 1, size=Samp)
        d_k[:] = num_targets_list # Save K

        # 这里的 tqdm 是 Trajectory 专用的进度条
        for i in tqdm(range(Samp), desc="Traj Gen"):
            curr_K = num_targets_list[i]
            if hasattr(generate_trajectory, 'chosen_angles'): delattr(generate_trajectory, 'chosen_angles')
            
            # Temp holders
            x_s = np.zeros((Ns, K_max)); y_s = np.zeros((Ns, K_max))
            vr_s = np.zeros((Ns, K_max)); r_s = np.zeros((Ns, K_max)); theta_s = np.zeros((Ns, K_max))
            m_s = np.full((K_max,), -1, dtype=np.int64)

            for k in range(curr_K):
                x, y, vx, vy, vr, vt, r, theta = generate_trajectory(CONFIG)
                x_s[:, k] = x[:Ns]; y_s[:, k] = y[:Ns]
                vr_s[:, k] = vr[:Ns]; r_s[:, k] = r[:Ns]; theta_s[:, k] = theta[:Ns]
                m_s[k] = find_closest_m_idx(theta[0], angles_map)
            
            # RAM Cache
            x_all[i] = x_s; y_all[i] = y_s
            vr_all[i] = vr_s; r_all[i] = r_s; theta_all[i] = theta_s
            
            # Direct Write (Optional, can also write in bulk later)
            d_x[i] = x_s; d_y[i] = y_s; d_vr[i] = vr_s; d_m[i] = m_s

        f.flush()

        # -----------------------------------------------
        # Phase 2: Echo Calculation (GPU, Slow, Chunked)
        # -----------------------------------------------
        print("\nCalculating Echoes & Saving to H5...")
        total_chunks = math.ceil(Samp / CONFIG["chunk_size"])
        
        # 这里的 tqdm 是 Echo 计算专用的进度条
        for chk in tqdm(range(total_chunks), desc="Processing Chunks"):
            start = chk * CONFIG["chunk_size"]
            end = min(start + CONFIG["chunk_size"], Samp)
            bs = end - start
            
            # Read from RAM Cache
            b_r = r_all[start:end, 0, :]    # (bs, K) - use initial r for path loss
            b_r_full = r_all[start:end, 0, :] # for distance phase
            b_th = theta_all[start:end, 0, :]
            b_vr = vr_all[start:end, :, :]  # (bs, Ns, K)
            
            # Mask
            chunk_K = num_targets_list[start:end]
            k_idx = np.arange(K_max)
            valid_mask = k_idx[None, :] < chunk_K[:, None] # (bs, K)

            # --- Physics (torch on GPU, same formulas) ---
            b_r_t = torch.from_numpy(b_r).to(dev)
            b_r_full_t = torch.from_numpy(b_r_full).to(dev)
            b_th_t = torch.from_numpy(b_th).to(dev)
            b_vr_t = torch.from_numpy(b_vr).to(dev)
            valid_mask_t = torch.from_numpy(valid_mask).to(dev)

            # 1. Path Loss
            alpha = torch.sqrt(torch.tensor((CONFIG["lambda_c"]**2 * 0.1 / (4*np.pi)**3), device=dev)) / (b_r_t**2 + 1e-12)
            alpha = alpha * valid_mask_t

            # 2. Array Vector
            sin_th = torch.sin(torch.deg2rad(b_th_t))
            av_term = c_arr_t * fm_list_t[None, :, None, None] * sin_th[:, None, :, None] * idx_ant_t[None, None, None, :]
            array_vec = torch.exp(av_term).to(torch.complex64)
            array_vec = array_vec * valid_mask_t[:, None, :, None]
            array_vec[:, invalid_m_mask_t, :, :] = 0

            # 3. Doppler
            dop_phase = c_dop_t * b_vr_t * t_ofdm_t
            dop_fac = torch.exp(dop_phase).to(torch.complex64)[:, :, None, :]

            # 4. Distance Phase
            dist_phase = c_dist_t * b_r_full_t[:, :, None] * fm_reshaped_t.permute(0, 2, 1)
            dist_fac = torch.exp(dist_phase).permute(0, 2, 1).to(torch.complex64)[:, None, :, :]

            # 5. Combine
            cf = alpha[:, None, None, :] * dop_fac * dist_fac

            # --- GPU Compute ---
            av_no_ns = array_vec
            ps_tile = init_PS_t.expand(bs, -1)
            ttd_tile = init_TTD_t.expand(bs, -1)

            echo_chunk = compute_echo_batch(cf, av_no_ns, ps_tile, ttd_tile, fm_list_t)
            d_echo[start:end] = echo_chunk
            
            if chk % 10 == 0:
                gc.collect(); torch.cuda.empty_cache()

    print(f"\nDone! Saved: {h5_path}")
    print(f"Size: {os.path.getsize(h5_path)/1024/1024:.2f} MB")

if __name__ == "__main__":
    main()