# -*- coding: utf-8 -*-
"""
第 2225 号：公设2正交等权方向夹角攻坚（Plan-K 组）

对象类型前置：
  对象是三族摆程方向 {d_i} 与权重 c_i 在低能长波极限下的二阶有效刚度（扩散）张量
  S = sum_i c_i d_i d_i^T，以及三维碰撞骨架的纯图内禀维数与碰撞边位移二阶矩。
  方向数 n=3 与外部切空间 d=3 为已知前提（D-总条件性定理，判据第 2220、2221 号）。
  本判据不测相位锁相序参量，不重开碰撞自组织选维（G-Neutral，第 2223 号已裁）。

建模层声明（严格程度与边界）：
  二阶矩均质化是格点长波有效算符的标准二阶展开（扩散/弹性/标量色散 lambda(k)=k^T S k + O(|k|^4)），
  属建模层设定，不是体系公理的直接推论；本线结论只在该建模层内为条件性命题。

判据与理论期望（先于正式运行写死）：
  K1（矩张量充要性扫描）：n=d=3、等权，扫 (theta,phi) 方向网格与随机三方向配置。
     期望：仅 (theta,phi)=(90°,0°) 处 Delta2 < 1e-9；其 8 邻域之外全部 Delta2 > 4e-3；
     2000 组随机配置无各向同性命中且最小 Delta2 > 0.05。
     解析依据：S = D^T D = I 当且仅当 3x3 方向矩阵 D 为正交矩阵（行向量两两正交）。
  K2（正交、共面 120°、四面体三配置的矩与球面色散）：
     正交等权 Delta2 < 1e-12，球面色散各向异性按 k^2 衰减（解析系数 0.01455*k^2，k=0.1 时 1.455e-4）；
     共面 120° 等权 Delta2 = 1.5（法向主值为零），球面各向异性趋于非零常数 sqrt(0.2)=0.4472；
     四面体四方向等权 Delta2 < 1e-12 但非正交（|dot|=1/3）。
  K3（等权破缺线性响应）：正交三向 c=(1,1,1-epsilon)，五档 epsilon 扫 0.001~0.05。
     期望 Delta2 与解析式 eps/(1-eps/3) 逐点一致（相对偏差 < 1e-9），与 epsilon 线性相关 r > 0.9999、斜率约 1；eps=0.02 时 > 0.01。
     与第 1243 号对照读数 3.31e-3（z 轴刚度调软 2% 的最低阶方向差）同量级、同方向。
  K4（碰撞骨架对照）：在 M2 同款碰撞摆程模拟器内（K0=1.0, kappa_ratio=1.0, seed=11, 60 拍），
     正交立方骨架（Lg=6，648 个元相子）与共面 120° 三角骨架（L=15，675 个元相子），规模与 M2 B4 同款。期望正交骨架纯图谱维数约 2.9（[2.5,3.3]）、
     碰撞边位移二阶矩 Delta2 < 0.2；共面骨架谱维数约 2.0（[1.5,2.5]）、边位移 Delta2 > 1.0、
     法向方差占比 < 0.02；谱维数差 > 0.5。

恒真检验（EP5）：
  H1（方向数前提必需）：四面体四方向等权满足 Delta2=0 且非两两正交，故「各向同性推出正交」在 n=4 时
     必须翻转（判据失效）；检验判据确实依赖 n=d=3 这一前提，非重言。
  H2（环境维数前提必需）：二维 120° 三向等权 S=(3/2)I_2 各向同性（Delta2=0），同一三向嵌入三维后
     S=diag(3/2,3/2,0) 出现零主值，Delta2=1.5；故判据对外部切空间维数 3 敏感（与 D-总 衔接）。

输出：同目录 p2225_results.json 与 images/p2225_orthogonal_coplanar_isotropy.png。
"""

import os
import json
import math
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IMG_DIR = os.path.join(ROOT, "images")


# ---------------------------------------------------------------- 矩张量与色散

def second_moment(dirs, weights=None):
    dirs = np.asarray(dirs, dtype=float)
    n = len(dirs)
    if weights is None:
        weights = np.ones(n)
    dim = dirs.shape[1]
    S = np.zeros((dim, dim))
    for i in range(n):
        S += weights[i] * np.outer(dirs[i], dirs[i])
    return S


def aniso_degree(S):
    eig = np.linalg.eigvalsh(S)
    mean = float(np.trace(S) / S.shape[0])
    if mean <= 1e-15:
        return float("inf"), eig
    return float((eig[-1] - eig[0]) / mean), eig


def ortho_dirs():
    return np.eye(3)


def coplanar_dirs():
    ang = np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0])
    return np.array([[math.cos(a), math.sin(a), 0.0] for a in ang])


def tetra_dirs():
    raw = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0],
                    [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]])
    return raw / np.linalg.norm(raw, axis=1, keepdims=True)


def fib_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(phi)], axis=1)


def dispersion_aniso(dirs, weights, k, khat=None, n_dir=512):
    if khat is None:
        khat = fib_sphere(n_dir)
    kvec = khat * k
    lam = np.zeros(len(kvec))
    for d, c in zip(dirs, weights):
        lam += 2.0 * c * (1.0 - np.cos(kvec @ d))
    mean = float(lam.mean())
    rel = (lam - mean) / mean
    return {"k": float(k), "rel_rms": float(np.sqrt(np.mean(rel ** 2))),
            "rel_std": float(lam.std() / mean)}


# ---------------------------------------------------------------- K1 网格扫描

def grid_scan():
    th = np.deg2rad(np.arange(0.5, 180.0, 0.5))
    ph = np.deg2rad(np.arange(0.0, 90.0 + 1e-9, 0.5))
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    shp = TH.shape
    c, s = np.cos(TH), np.sin(TH)
    cp, sp = np.cos(PH), np.sin(PH)
    d1 = np.zeros(shp + (3,))
    d1[..., 0] = 1.0
    d2 = np.stack([c, s, np.zeros(shp)], axis=-1)
    d3 = np.stack([-s * sp, c * sp, cp], axis=-1)
    S = (d1[..., :, None] * d1[..., None, :] + d2[..., :, None] * d2[..., None, :]
         + d3[..., :, None] * d3[..., None, :])
    eig = np.linalg.eigvalsh(S)
    delta2 = (eig[..., 2] - eig[..., 0]) / (eig.sum(axis=-1) / 3.0)
    return th, ph, delta2


# ---------------------------------------------------------------- 碰撞模拟装置（M2 同款）

def seg_candidates(C, dirs, half_len, r_contact):
    n = len(C)
    rad = half_len + r_contact + 0.05
    rr, cc, ds = [], [], []
    for s in range(0, n, 120):
        e = min(n, s + 120)
        d2 = ((C[s:e, None, :] - C[None, :, :]) ** 2).sum(-1)
        ci, cj = np.where(d2 < (2.0 * rad) ** 2)
        ci += s
        m = ci < cj
        ci, cj = ci[m], cj[m]
        if len(ci) == 0:
            continue
        u, v, w = dirs[ci], dirs[cj], C[ci] - C[cj]
        a, b, c = (u * u).sum(1), (u * v).sum(1), (v * v).sum(1)
        d, e2 = (u * w).sum(1), (v * w).sum(1)
        den = a * c - b * b
        s0 = np.where(den > 1e-10, np.clip((b * e2 - c * d) / np.maximum(den, 1e-10), -half_len, half_len), 0.0)
        pairs = [
            (s0, np.clip((b * s0 + e2) / c, -half_len, half_len)),
            (np.full_like(s0, half_len), np.clip((b * half_len + e2) / c, -half_len, half_len)),
            (np.full_like(s0, -half_len), np.clip((-b * half_len + e2) / c, -half_len, half_len)),
            (np.clip((b * half_len - d) / a, -half_len, half_len), np.full_like(s0, half_len)),
            (np.clip((-b * half_len - d) / a, -half_len, half_len), np.full_like(s0, -half_len)),
        ]
        dmin2 = np.full_like(den, np.inf)
        for ss, tt in pairs:
            dd2 = ((w + ss[:, None] * u - tt[:, None] * v) ** 2).sum(1)
            dmin2 = np.minimum(dmin2, dd2)
        dd = np.sqrt(dmin2)
        h = dd < r_contact
        rr.extend(ci[h].tolist())
        cc.extend(cj[h].tolist())
        ds.extend(dd[h].tolist())
    return np.array(rr, dtype=int), np.array(cc, dtype=int), np.array(ds, dtype=float)


def measure_graph_dimension(adj):
    N = adj.shape[0]
    deg = np.asarray(adj.sum(axis=1)).ravel()
    avg_deg = float(deg.mean())
    if avg_deg < 1.5 or adj.sum() == 0:
        return {"avg_deg": round(avg_deg, 3), "mcf": 0.0, "d_spec": None,
                "ds_local_spread": None, "spec_r2": None, "valid_fit": False}
    n_comp, labels = connected_components(adj, directed=False)
    mcf = float(np.bincount(labels).max() / N) if n_comp > 0 else 0.0
    d_inv = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)
    M = (sp.diags(d_inv) @ adj).tocsr()
    taus = np.array([2.0, 3.5, 6.0, 10.0, 15.0])
    dt_e = 0.05
    nsteps = int(round(taus[-1] / dt_e))
    lookup = {int(round(t / dt_e)): k for k, t in enumerate(taus)}
    U = np.zeros((N, 24))
    idx0 = np.linspace(0, N - 1, 24, dtype=int)
    U[idx0, np.arange(24)] = 1.0
    out_ret = np.zeros(len(taus))
    for s in range(1, nsteps + 1):
        U = U - dt_e * (U - M @ U)
        if s in lookup:
            out_ret[lookup[s]] = float(np.mean(U[idx0, np.arange(24)]))
    lx = np.log(taus)
    ly = np.log(np.maximum(out_ret, 1e-30))
    slope, intercept = np.polyfit(lx, ly, 1)
    d_spec = float(-2.0 * slope)
    ds_loc = -2.0 * np.diff(ly) / np.diff(lx)
    ss_res = float(np.sum((ly - (slope * lx + intercept)) ** 2))
    ss_tot = float(np.sum((ly - ly.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
    valid_fit = bool(mcf >= 0.5 and avg_deg >= 3.0)
    return {"avg_deg": round(avg_deg, 3), "mcf": round(mcf, 4),
            "d_spec": round(d_spec, 4),
            "ds_local_spread": round(float(np.max(ds_loc) - np.min(ds_loc)), 4),
            "spec_r2": round(r2, 5), "valid_fit": valid_fit}


def run_collision_simulation(C0, dirs0, K0=1.0, kappa_ratio=1.0, seed=11, n_steps=60):
    rng = np.random.default_rng(seed)
    C, dirs = C0.copy(), dirs0.copy()
    N = len(C)
    s = rng.uniform(-0.45, 0.45, size=N)
    vel = rng.choice([-1.0, 1.0], size=N) * 0.06
    theta = rng.uniform(0.0, 2.0 * np.pi, size=N)
    half_len, r_contact, d_hard = 0.5, 0.5, 0.12
    for _ in range(n_steps):
        s += vel
        over, under = s > 0.5, s < -0.5
        vel[over] = -np.abs(vel[over])
        vel[under] = np.abs(vel[under])
        s = np.clip(s, -0.5, 0.5)
        ci, cj, _ = seg_candidates(C, dirs, half_len, r_contact)
        if len(ci) == 0:
            theta += 0.25
            continue
        Pi = C[ci] + s[ci, None] * dirs[ci]
        Pj = C[cj] + s[cj, None] * dirs[cj]
        dp = np.sqrt(((Pi - Pj) ** 2).sum(1)) + 1e-12
        cl = dp < d_hard
        vel[ci[cl]] = -vel[ci[cl]]
        vel[cj[cl]] = -vel[cj[cl]]
        dc = C[ci] - C[cj]
        dcl = np.sqrt((dc * dc).sum(1)) + 1e-12
        rep = np.maximum(0.0, 0.35 - dcl)[:, None] * dc / dcl[:, None]
        fC = np.zeros_like(C)
        np.add.at(fC, ci, rep)
        np.add.at(fC, cj, -rep)
        C += 0.2 * np.tanh(fC)
        dth = theta[cj] - theta[ci]
        tf = np.zeros(N)
        np.add.at(tf, ci, K0 * kappa_ratio * np.sin(dth))
        np.add.at(tf, cj, -K0 * kappa_ratio * np.sin(dth))
        degc = np.maximum(1, np.bincount(np.r_[ci, cj], minlength=N).astype(float))
        theta += 0.25 + 0.2 * tf / degc
    ci, cj, _ = seg_candidates(C, dirs, half_len, 0.45)
    rr, cc = np.r_[ci, cj], np.r_[cj, ci]
    A = sp.csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(N, N))
    if A.nnz > 0:
        A.data = np.ones(A.nnz)
    r_sync = float(abs(np.mean(np.exp(1j * theta))))
    return {"A": A, "C": C, "r_sync": r_sync, "n_edges": int(len(ci))}


def make_cubic_skeleton(Lg=4):
    rng = np.random.default_rng(1)
    C, dirs = [], []
    for nx in range(Lg):
        for ny in range(Lg):
            for nz in range(Lg):
                b = np.array([nx, ny, nz], dtype=float)
                for a in range(3):
                    e = np.zeros(3)
                    e[a] = 1.0
                    C.append(b + 0.5 * e)
                    dirs.append(e)
    C = np.array(C) + rng.normal(size=(len(C), 3)) * 1e-3
    return C, np.array(dirs)


def make_triangular_skeleton(L=8):
    rng = np.random.default_rng(2)
    a1 = np.array([1.0, 0.0, 0.0])
    a2 = np.array([0.5, math.sqrt(3.0) / 2.0, 0.0])
    d = coplanar_dirs()
    pts = []
    for n1 in range(L):
        for n2 in range(L):
            pts.append(n1 * a1 + n2 * a2)
    pts = np.array(pts)
    pts -= pts.mean(axis=0)
    C, dirs = [], []
    for b in pts:
        for a in range(3):
            C.append(b + 0.5 * d[a])
            dirs.append(d[a])
    C = np.array(C) + rng.normal(size=(len(C), 3)) * 1e-3
    return C, np.array(dirs)


def edge_displacement_stats(A, C):
    T = sp.triu(A, k=1).tocoo()
    ii, jj = T.row, T.col
    if len(ii) == 0:
        return {"delta2": None, "eig": None, "zfrac": None, "n_edges": 0}
    D = C[jj] - C[ii]
    M = (D[:, :, None] * D[:, None, :]).mean(axis=0)
    tr = float(np.trace(M))
    zfrac = float(M[2, 2] / tr) if tr > 0 else 0.0
    d2, eig = aniso_degree(M)
    return {"delta2": round(d2, 5), "eig": [round(float(v), 5) for v in eig],
            "zfrac": round(zfrac, 5), "n_edges": int(len(ii))}


def run():
    t0 = time.time()
    out = {"title": "p2225 orthogonal vs coplanar low-k isotropy", "criteria": {}}
    res = {}

    # ---------------- K1
    th, ph, d2 = grid_scan()
    idx = np.unravel_index(int(np.argmin(d2)), d2.shape)
    i0, j0 = int(idx[0]), int(idx[1])
    mask = np.ones(d2.shape, dtype=bool)
    mask[max(0, i0 - 1):i0 + 2, max(0, j0 - 1):j0 + 2] = False
    off_min = float(np.min(d2[mask]))
    rng = np.random.default_rng(7)
    R = rng.normal(size=(2000, 3, 3))
    R /= np.linalg.norm(R, axis=-1, keepdims=True)
    S_rand = np.einsum("nij,nik->njk", R, R)
    eig_rand = np.linalg.eigvalsh(S_rand)
    d2_rand = (eig_rand[:, 2] - eig_rand[:, 0]) / (eig_rand.sum(axis=1) / 3.0)
    k1 = {
        "min_delta2": float(d2[i0, j0]),
        "argmin_theta_deg": float(np.rad2deg(th[i0])),
        "argmin_phi_deg": float(np.rad2deg(ph[j0])),
        "nonzero_min_delta2": off_min,
        "random_min_delta2": float(d2_rand.min()),
        "random_isotropic_hits": int(np.sum(d2_rand < 1e-9)),
    }
    k1["PASS"] = bool(k1["min_delta2"] < 1e-9
                      and abs(k1["argmin_theta_deg"] - 90.0) < 1e-6
                      and abs(k1["argmin_phi_deg"]) < 1e-6
                      and off_min > 4e-3
                      and k1["random_min_delta2"] > 0.05
                      and k1["random_isotropic_hits"] == 0)
    res["K1"] = k1

    # ---------------- K2
    khat = fib_sphere(512)
    ks = [1e-3, 1e-2, 0.1, 0.3]
    o_d, c_d, t_d = ortho_dirs(), coplanar_dirs(), tetra_dirs()
    k2 = {}
    d2_o, _ = aniso_degree(second_moment(o_d))
    d2_c, eig_c = aniso_degree(second_moment(c_d))
    d2_t, _ = aniso_degree(second_moment(t_d))
    dots_t = t_d @ t_d.T
    off_dot = float(np.max(np.abs(dots_t - np.eye(4))))
    an_o = [dispersion_aniso(o_d, np.ones(3), k, khat) for k in ks]
    an_c = [dispersion_aniso(c_d, np.ones(3), k, khat) for k in ks]
    k2["ortho"] = {"delta2": d2_o, "disp": an_o}
    k2["coplanar"] = {"delta2": d2_c, "eig": [round(float(v), 6) for v in eig_c], "disp": an_c}
    k2["tetra"] = {"delta2": d2_t, "max_off_dot": off_dot, "n_dirs": 4}
    r_o = {a["k"]: a["rel_rms"] for a in an_o}
    r_c = {a["k"]: a["rel_rms"] for a in an_c}
    k2["PASS"] = bool(
        d2_o < 1e-12
        and 1.0e-4 < r_o[0.1] < 2.0e-4
        and r_o[0.01] < 2e-6
        and 0.005 < r_o[0.01] / r_o[0.1] < 0.02
        and r_o[0.3] < 2e-3
        and abs(d2_c - 1.5) < 1e-4
        and 0.42 < r_c[0.1] < 0.47
        and 0.42 < r_c[0.01] < 0.47
        and abs(r_c[0.01] - r_c[0.1]) < 0.02
        and d2_t < 1e-12
        and abs(off_dot - 1.0 / 3.0) < 1e-6
    )
    res["K2"] = k2

    # ---------------- K3
    eps_list = [0.001, 0.005, 0.01, 0.02, 0.05]
    d2_eps = []
    for eps in eps_list:
        S = second_moment(o_d, [1.0, 1.0, 1.0 - eps])
        d2_eps.append(aniso_degree(S)[0])
    slope, intercept = np.polyfit(eps_list, d2_eps, 1)
    r_corr = float(np.corrcoef(eps_list, d2_eps)[0, 1])
    an_e = dispersion_aniso(o_d, [1.0, 1.0, 0.98], 0.1, khat)
    k3 = {"eps": eps_list, "delta2": [round(float(v), 6) for v in d2_eps],
          "slope": round(float(slope), 5), "intercept": round(float(intercept), 8),
          "pearson_r": round(r_corr, 6),
          "disp_rel_rms_k0_1_eps0_02": round(an_e["rel_rms"], 6)}
    analytic = [e / (1.0 - e / 3.0) for e in eps_list]
    ana_err = max(abs(a - b) for a, b in zip(d2_eps, analytic))
    k3["analytic_max_abs_err"] = float(ana_err)
    k3["PASS"] = bool(r_corr > 0.9999 and 0.98 < slope < 1.06
                      and ana_err < 1e-9 and d2_eps[3] > 0.01)
    res["K3"] = k3

    # ---------------- K4
    C_o, D_o = make_cubic_skeleton(6)
    C_c, D_c = make_triangular_skeleton(15)
    sim_o = run_collision_simulation(C_o, D_o)
    sim_c = run_collision_simulation(C_c, D_c)
    dim_o = measure_graph_dimension(sim_o["A"])
    dim_c = measure_graph_dimension(sim_c["A"])
    ed_o = edge_displacement_stats(sim_o["A"], sim_o["C"])
    ed_c = edge_displacement_stats(sim_c["A"], sim_c["C"])
    k4 = {"ortho_skeleton": {"N": int(len(C_o)), "n_edges": sim_o["n_edges"],
                             "r_sync": round(sim_o["r_sync"], 5), "dim": dim_o,
                             "edge_disp": ed_o},
          "coplanar_skeleton": {"N": int(len(C_c)), "n_edges": sim_c["n_edges"],
                                "r_sync": round(sim_c["r_sync"], 5), "dim": dim_c,
                                "edge_disp": ed_c}}
    ds_o = dim_o["d_spec"]
    ds_c = dim_c["d_spec"]
    k4["d_spec_diff"] = None if (ds_o is None or ds_c is None) else round(ds_o - ds_c, 4)
    k4["PASS"] = bool(
        ds_o is not None and ds_c is not None
        and 2.5 <= ds_o <= 3.3
        and 1.5 <= ds_c <= 2.5
        and (ds_o - ds_c) > 0.5
        and ed_o["delta2"] is not None and ed_o["delta2"] < 0.2
        and ed_c["delta2"] is not None and ed_c["delta2"] > 1.0
        and ed_c["zfrac"] is not None and ed_c["zfrac"] < 0.02
    )
    res["K4"] = k4

    # ---------------- H1 （方向数前提）
    h1 = {"tetra_delta2": d2_t, "tetra_max_off_dot": round(off_dot, 6),
          "equal_weights_n4_isotropic": bool(d2_t < 1e-9),
          "orthogonal": bool(off_dot < 1e-6)}
    h1["PASS"] = bool(h1["equal_weights_n4_isotropic"] and not h1["orthogonal"])
    res["H1"] = h1

    # ---------------- H2 （环境维数前提）
    c2 = coplanar_dirs()[:, :2]
    S2 = second_moment(c2)
    d2_2d, eig_2d = aniso_degree(S2)
    h2 = {"embedded_2d_delta2": round(d2_2d, 8),
          "embedded_2d_eig": [round(float(v), 6) for v in eig_2d],
          "embedded_3d_delta2": round(d2_c, 6),
          "embedded_3d_eig": [round(float(v), 6) for v in eig_c]}
    h2["PASS"] = bool(d2_2d < 1e-12 and abs(d2_c - 1.5) < 1e-4)
    res["H2"] = h2

    out["criteria"] = res
    k_ids = ["K1", "K2", "K3", "K4"]
    h_ids = ["H1", "H2"]
    out["summary"] = {
        "k_pass": int(sum(res[k]["PASS"] for k in k_ids)),
        "k_total": len(k_ids),
        "h_pass": int(sum(res[k]["PASS"] for k in h_ids)),
        "h_total": len(h_ids),
        "verdict": "Plan-K all pass" if all(res[k]["PASS"] for k in k_ids + h_ids) else "Plan-K has FAIL",
    }
    out["elapsed_s"] = round(time.time() - t0, 1)

    with open(os.path.join(HERE, "p2225_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # ---------------- 图
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5))

    ax = axes[0, 0]
    im = ax.imshow(np.log10(np.maximum(d2, 1e-4)).T, origin="lower", aspect="auto",
                   extent=[np.rad2deg(th[0]), np.rad2deg(th[-1]),
                           np.rad2deg(ph[0]), np.rad2deg(ph[-1])],
                   cmap="viridis")
    ax.plot(90.0, 0.0, "r*", markersize=12, label="正交 (90°, 0°)")
    ax.set_xlabel("θ（d2 与 d1 夹角，度）")
    ax.set_ylabel("φ（d3 仰角，度）")
    ax.set_title("(a) 三方向等权二阶各向异性度 Δ2（log10），仅正交点为零")
    ax.legend(loc="upper right", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.85)

    ax = axes[0, 1]
    ax.loglog(ks, [a["rel_rms"] for a in an_o], "o-", label="正交等权（∝k²）")
    ax.loglog(ks, [a["rel_rms"] for a in an_c], "s-", label="共面 120° 等权（常数 0.447）")
    an_e2 = [dispersion_aniso(o_d, [1.0, 1.0, 0.98], k, khat) for k in ks]
    ax.loglog(ks, [a["rel_rms"] for a in an_e2], "^-", label="正交不等权（ε=0.02，常数 6e-3）")
    ax.set_xlabel("波矢模 k（格距=1）")
    ax.set_ylabel("球面相对 RMS 各向异性")
    ax.set_title("(b) 长波色散各向异性：正交∝k²，共面/不等权不消失")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)

    ax = axes[1, 0]
    ax.plot(eps_list, d2_eps, "o-", label="数值 Δ2")
    ax.plot(eps_list, slope * np.array(eps_list) + intercept, "--", label="线性拟合")
    ax.set_xlabel("z 族权重调软量 ε")
    ax.set_ylabel("Δ2")
    ax.set_title("(c) 等权破缺线性响应：Δ2≈ε/(1−ε/3)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    ax = axes[1, 1]
    labels = ["正交立方骨架", "共面 120° 三角骨架"]
    x = np.arange(2)
    w = 0.35
    vals_d = [ds_o if ds_o is not None else 0.0, ds_c if ds_c is not None else 0.0]
    vals_e = [ed_o["delta2"] if ed_o["delta2"] is not None else 0.0,
              ed_c["delta2"] if ed_c["delta2"] is not None else 0.0]
    ax.bar(x - w / 2, vals_d, w, label="纯图谱维数 d_spec")
    ax.bar(x + w / 2, vals_e, w, label="碰撞边位移 Δ2")
    ax.axhline(3.0, color="gray", lw=0.8, ls=":")
    ax.axhline(2.0, color="gray", lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_title("(d) 碰撞骨架对照：三维传播与各向同性只正交同时满足")
    ax.legend(fontsize=9)

    fig.tight_layout()
    os.makedirs(IMG_DIR, exist_ok=True)
    fig.savefig(os.path.join(IMG_DIR, "p2225_orthogonal_coplanar_isotropy.png"), dpi=150)
    plt.close(fig)

    return out


if __name__ == "__main__":
    out = run()
    print(json.dumps(out["summary"], ensure_ascii=False))
    for key, val in out["criteria"].items():
        print(key, val.get("PASS"), json.dumps(val, ensure_ascii=False)[:300])
    print("elapsed_s", out["elapsed_s"])
