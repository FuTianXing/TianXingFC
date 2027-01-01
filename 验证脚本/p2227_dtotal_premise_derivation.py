# -*- coding: utf-8 -*-
"""
第 2227 号：D-总 三前提来源核验（Plan-M 组）

对象类型前置：
  M 组属「格点规范场动量空间线性化代数与连续极限核验」（横截投影秩、偏振数、三元正交与色散）；
  N 组属「无限格点格林函数幂律与离散高斯通量守恒核验」（调和律、球面积系数、各向同性）；
  O 组属「径向薛定谔基态对短程形状与截断尺度的敏感度判据」（三种短程核、两档截断尺度）。

理论期望（先于实现写死，容差预算见各组注释）：
  M 组（P1）：
    M1：d=1..5，P_T = I - khat khat^T 的秩为 d-1；动量空间 Maxwell 动力学矩阵
        M(k) = omega^2(k) P_T 的零特征值恰 1 个（纵向纯规范），非零特征值 d-1 个且筒并；
        omega^2(k) = sum_mu 4 sin^2(k_mu/2)（格点单位 a=1, c=1）。
    M2：d=3，从横截向量势 A 出发得 E = omega A 与 F_ij = i(k_i A_j - k_j A_i)，
        对 200 个随机方向检验 |E.k|、|B.k|、|E.B| 归一化残差 <1e-12，|E|/|B| 在 k=0.05 时与 1 偏差 <1e-3。
    M3：轴向 k=0.01..0.2，omega/k - 1 与解析展开 -k^2/24 相对误差 <1%（k<=0.1）；
        k=0.05 随机方向的相对展宽 <1e-3。
    M4：d=2 横截空间秩 1，任意两横截矢量必平行（max|cos|=1），容不下两个正交横截矢量；
        d=3 秩 2，可取正交横截对。
  N 组（P2）：
    N1：无限格点格林函数 G(r)=int_0^inf prod_mu ive(|r_mu|, 2t) dt；对角方向 t=2..24，
        d=3 拟合斜率 -1±0.02，d=4 为 -2±0.02，窗口换至 2..12 漂移 <0.01；
        d=2 对角 t=1..20，G 对 ln r 斜率与 -1/(2*pi) 相对差 <2%。
    N2：立方体 [-3,3]^3 的离散边界通量等于 1（残差 <1e-8）；
        远场系数 G(r)(d-2)S_{d-1}r^{d-2}（S_{d-1}=2*pi^(d/2)/Gamma(d/2)）在 t=24 与 1 差 <2%。
    N3：24^3 环面周期 Poisson，各向同性时三轴势差相对极差 <1e-12；
        各向异性 (1,1.5,2) 时相对极差 >0.1（同时作 H3）。
  O 组（P3）：
    O1：d=3 库仑 V=-1/r 的基态能与精确值 -0.5 相对误差 <1%。
    O2：d=3 三短程形状在 rc=0.01、0.005 的基态能展宽 <1%，且 spread(0.005)<spread(0.01)，
        所有能量在 -0.5 的 1% 内。
    O3：d=4 超临界 -0.75/r^2 的三形状展宽在 rc=0.04、0.02 均 >0.5，且 spread(0.02)/spread(0.04) 在 1±0.05。
    O4：d=4 各形状 E(rc/2)/E(rc) 在 4±0.2；d=3 在 1±0.01。
  恒真检验（EP5）：
    H1：撤高斯约束把 P_T 换成 I，d=2 传播模数由 1 变 2 且出现 E | k 的纵模（|cos|=1），判据对约束敏感。
    H2：d=1 时 P_T=0，横向偏振数为 0，无传播模。
    H3：各向异性耦合 (1,1.5,2) 使三轴势差极差 >0.1（N3 对照臂）。
    H4：d=3 取超临界 1/r^2 吸引 g=0.3>gc=1/8，三形状展宽 >0.5，证明形状敏感度判据在三维可点亮。

实现要点：
  径向方程经 v(r)=r^{(d-1)/2}u(r) 化为 [-1/2 d^2/dr^2 + (d-2)^2/(8r^2) + V]v=Ev；
  再令 x=ln r、v=e^{x/2}w 得广义对称本征问题
    [-1/2 d^2/dx^2 + (d-2)^2/8 + e^{2x}V(e^x)]w = E e^{2x} w，
  在 log 均匀网格上作有限差分离散，用稠密广义对称 eigh 取最低本征值（gvx 驱动，子集 [0,0]）。
  网格 N=1200，rc=0.01 时 r_min=rc/100=1e-4、r_max=80（d=3）/8（d=4）。

输出：同目录 p2227_results.json 与 images/p2227_dtotal_premises_derivation.png。
"""

import os
import json
import numpy as np
from scipy.special import ive, gamma as Gamma
from scipy.integrate import quad
from scipy.linalg import eigh

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IMG_DIR = os.path.join(ROOT, "images")

SEED = 20270102


# ================= M 组：P1 方向场横波结构 =================

def omega2_lattice(k):
    return float(np.sum(4.0 * np.sin(k / 2.0) ** 2))


def transverse_projector(k):
    khat = k / np.linalg.norm(k)
    d = len(k)
    return np.eye(d) - np.outer(khat, khat), khat


def run_m():
    rng = np.random.default_rng(SEED)
    det = {}
    ok = {}

    # ---- M1：横截秩与物理偏振计数 ----
    rank_ok = True
    nzero_ok = True
    nnz_ok = True
    deg_ok = True
    zero_vec_ok = True
    ranks = {}
    for d in range(1, 6):
        ranks[d] = []
        for _ in range(5):
            kv = rng.normal(size=d)
            kv = 0.1 * kv / np.linalg.norm(kv)
            P, khat = transverse_projector(kv)
            s = np.linalg.svd(P, compute_uv=False)
            rank = int(np.sum(s > 1e-12))
            ranks[d].append(rank)
            if rank != d - 1:
                rank_ok = False
            w2 = omega2_lattice(kv)
            M = w2 * P
            ev, evec = np.linalg.eigh(M)
            nzero = int(np.sum(np.abs(ev) < 1e-14 * max(1.0, w2)))
            nnz = d - nzero
            if nzero != 1:
                nzero_ok = False
            if nnz != d - 1:
                nnz_ok = False
            nz = ev[np.abs(ev) >= 1e-14 * max(1.0, w2)]
            if len(nz) > 0 and (nz.max() - nz.min()) > 1e-12 * max(1.0, w2):
                deg_ok = False
            # 零特征矢量应沿 khat（纯规范纵向）
            vx = np.abs(np.abs(evec[:, 0] @ khat) - 1.0)
            if vx > 1e-12:
                zero_vec_ok = False
    ok["M1_transverse_rank_and_polarization_count"] = bool(
        rank_ok and nzero_ok and nnz_ok and deg_ok and zero_vec_ok
    )
    det["M1"] = {"ranks_by_d": {str(k): v for k, v in ranks.items()}}

    # ---- M2：d=3 三元正交与等幅 ----
    d = 3
    max_dot_ek = 0.0
    max_dot_bk = 0.0
    max_dot_eb = 0.0
    ratio_max_dev = 0.0
    k0 = 0.05
    eps = np.zeros((3, 3, 3))
    eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1.0
    eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1.0
    for _ in range(200):
        kv = rng.normal(size=d)
        kv = k0 * kv / np.linalg.norm(kv)
        P, khat = transverse_projector(kv)
        b = rng.normal(size=d)
        A = P @ b
        A = A / np.linalg.norm(A)
        w = np.sqrt(omega2_lattice(kv))
        E = w * A  # 横截规范中 E=-i*omega*A，取实振幅
        # B_m = (1/2) eps_{mij} F_{ij}，F_ij = i(k_i A_j - k_j A_i)
        F = 1j * (np.outer(kv, A) - np.outer(A, kv))
        B = np.zeros(3, dtype=complex)
        for m in range(3):
            B[m] = 0.5 * np.sum(eps[m] * F)
        B = np.real(-1j * B)  # 去掉公共 i 相位后的实振幅
        max_dot_ek = max(max_dot_ek, abs(np.dot(E, kv)) / (np.linalg.norm(E) * np.linalg.norm(kv)))
        max_dot_bk = max(max_dot_bk, abs(np.dot(B, kv)) / (np.linalg.norm(B) * np.linalg.norm(kv)))
        max_dot_eb = max(max_dot_eb, abs(np.dot(E, B)) / (np.linalg.norm(E) * np.linalg.norm(B)))
        ratio_max_dev = max(ratio_max_dev, abs(np.linalg.norm(E) / np.linalg.norm(B) - 1.0))
    ok["M2_triple_orthogonality_and_equal_amplitude"] = bool(
        max_dot_ek < 1e-12 and max_dot_bk < 1e-12 and max_dot_eb < 1e-12 and ratio_max_dev < 1e-3
    )
    det["M2"] = {
        "max_abs_cos_Ek": float(max_dot_ek),
        "max_abs_cos_Bk": float(max_dot_bk),
        "max_abs_cos_EB": float(max_dot_eb),
        "amp_ratio_max_dev_at_k0": float(ratio_max_dev),
    }

    # ---- M3：格点色散线性与 O(k^2) 偏差 ----
    ks = [0.01, 0.02, 0.05, 0.1, 0.2]
    disp_rows = []
    rel_ok = True
    for kk in ks:
        kv = np.array([kk, 0.0, 0.0])
        w = np.sqrt(omega2_lattice(kv))
        dev = w / kk - 1.0
        ana = -kk ** 2 / 24.0
        rel = abs(dev - ana) / abs(ana)
        disp_rows.append({"k": kk, "omega_over_k_minus_1": float(dev), "analytic": float(ana), "rel_err": float(rel)})
        if kk <= 0.1 and rel > 0.01:
            rel_ok = False
    # 随机方向各向异性展宽（k=0.05）
    k0 = 0.05
    vals = []
    for _ in range(100):
        kv = rng.normal(size=3)
        kv = k0 * kv / np.linalg.norm(kv)
        vals.append(np.sqrt(omega2_lattice(kv)))
    vals = np.array(vals)
    spread_disp = float((vals.max() - vals.min()) / vals.mean())
    ok["M3_lattice_dispersion_linear_O2"] = bool(rel_ok and spread_disp < 1e-3)
    det["M3"] = {"rows": disp_rows, "random_direction_spread_k0": spread_disp}

    # ---- M4：下界，d=2 不能容纳两个正交横截矢量 ----
    kv2 = rng.normal(size=2)
    kv2 = kv2 / np.linalg.norm(kv2)
    P2, khat2 = transverse_projector(kv2)
    s2 = np.linalg.svd(P2, compute_uv=False)
    rank2 = int(np.sum(s2 > 1e-12))
    # 两个随机横截矢量的夹角余弦绝对值：一维横截空间必平行
    max_cos = 0.0
    for _ in range(50):
        b1 = rng.normal(size=2)
        b2 = rng.normal(size=2)
        u = P2 @ b1
        v = P2 @ b2
        u = u / np.linalg.norm(u)
        v = v / np.linalg.norm(v)
        max_cos = max(max_cos, abs(np.dot(u, v)))
    kv3 = rng.normal(size=3)
    P3, _ = transverse_projector(kv3)
    rank3 = int(np.sum(np.linalg.svd(P3, compute_uv=False) > 1e-12))
    ok["M4_d2_cannot_host_two_orthogonal_transverse"] = bool(rank2 == 1 and max_cos > 1 - 1e-12 and rank3 == 2)
    det["M4"] = {"rank_d2": rank2, "max_abs_cos_d2_transverse": float(max_cos), "rank_d3": rank3}

    # ---- H1：撤高斯约束（P_T -> I），d=2 传播模数 1 -> 2 且纵模 E||k ----
    w2 = omega2_lattice(0.05 * kv2)
    ev_T = np.linalg.eigvalsh(w2 * P2)
    nz_T = int(np.sum(np.abs(ev_T) > 1e-12 * w2))
    ev_I = np.linalg.eigvalsh(w2 * np.eye(2))
    nz_I = int(np.sum(np.abs(ev_I) > 1e-12 * w2))
    E_long = kv2 / np.linalg.norm(kv2)  # 纵模 E 平行 k
    cos_long = abs(np.dot(E_long, kv2)) / (np.linalg.norm(E_long) * np.linalg.norm(kv2))
    ok["H1_drop_gauss_longitudinal_mode"] = bool(nz_T == 1 and nz_I == 2 and cos_long > 1 - 1e-12)
    det["H1"] = {"prop_modes_T_d2": nz_T, "prop_modes_full_d2": nz_I, "long_cos_abs": float(cos_long)}

    # ---- H2：d=1 无传播模 ----
    kv1 = np.array([0.1])
    P1, _ = transverse_projector(kv1)
    rank1 = int(np.sum(np.linalg.svd(P1, compute_uv=False) > 1e-12))
    ev1 = np.linalg.eigvalsh(omega2_lattice(kv1) * P1)
    nz1 = int(np.sum(np.abs(ev1) > 1e-12))
    ok["H2_d1_no_propagating_mode"] = bool(rank1 == 0 and nz1 == 0)
    det["H2"] = {"d1_rank": rank1, "d1_prop_modes": nz1}

    return ok, det, {"ranks": ranks, "disp_rows": disp_rows, "vals_disp": vals}


# ================= N 组：P2 离散通量调和律 =================

_GREEN_CACHE = {}


def lattice_green(coords):
    key = tuple(sorted((abs(int(c)) for c in coords), reverse=True))
    if key in _GREEN_CACHE:
        return _GREEN_CACHE[key]

    def f(t):
        prod = 1.0
        for k in key:
            prod *= ive(k, 2.0 * t)
        return float(prod)

    a, _ = quad(f, 0.0, 50.0, limit=400, epsabs=1e-13, epsrel=1e-12)
    b, _ = quad(lambda u: 2.0 * u * f(u * u), np.sqrt(50.0), 4000.0, limit=400, epsabs=1e-13, epsrel=1e-12)
    val = a + b
    _GREEN_CACHE[key] = val
    return val


def sphere_area_s(d):
    return 2.0 * np.pi ** (d / 2.0) / Gamma(d / 2.0)


def run_n():
    det = {}
    ok = {}

    # ---- N1：幂律拟合 ----
    slopes = {}
    windows = {}
    fits_ok = True
    for d in (3, 4):
        pred = -(d - 2)
        th = list(range(2, 25))
        rs = np.array([np.sqrt(d) * t for t in th])
        vs = np.array([lattice_green([t] * d) for t in th])
        sl, ic = np.polyfit(np.log(rs), np.log(vs), 1)
        slopes[str(d)] = float(sl)
        thw = list(range(2, 13))
        rw = np.array([np.sqrt(d) * t for t in thw])
        vw = np.array([lattice_green([t] * d) for t in thw])
        slw, _ = np.polyfit(np.log(rw), np.log(vw), 1)
        windows[str(d)] = {"slope_2_24": float(sl), "slope_2_12": float(slw), "drift": float(abs(sl - slw))}
        if abs(sl - pred) > 0.02 or abs(sl - slw) > 0.01:
            fits_ok = False
    # d=2 对数律
    th2 = list(range(1, 21))
    rr2 = np.array([np.sqrt(2) * t for t in th2])
    vv2 = np.array([lattice_green([t, t]) for t in th2])
    beta, alpha = np.polyfit(np.log(rr2), vv2, 1)
    beta_pred = -1.0 / (2.0 * np.pi)
    rel_beta = abs(beta - beta_pred) / abs(beta_pred)
    fits_ok = fits_ok and (rel_beta < 0.02)
    ok["N1_lattice_green_power_law"] = bool(fits_ok)
    det["N1"] = {
        "slope_d3": slopes["3"],
        "slope_d4": slopes["4"],
        "windows": windows,
        "d2_log_slope": float(beta),
        "d2_expected": float(beta_pred),
        "d2_rel_err": float(rel_beta),
    }

    # ---- N2：离散高斯通量守恒与球面积系数 ----
    m = 3
    flux = 0.0
    for axis in range(3):
        for sign in (1, -1):
            for i in range(-m, m + 1):
                for j in range(-m, m + 1):
                    x = [0, 0, 0]
                    x[axis] = sign * m
                    x[(axis + 1) % 3] = i
                    x[(axis + 2) % 3] = j
                    xo = list(x)
                    xo[axis] = sign * (m + 1)
                    flux += lattice_green(x) - lattice_green(xo)
    coeff = {}
    coeff_ok = True
    for d in (3, 4):
        r24 = np.sqrt(d) * 24.0
        v24 = lattice_green([24] * d)
        S = sphere_area_s(d)
        c = v24 * (d - 2) * S * r24 ** (d - 2)
        coeff[str(d)] = {"value": float(c), "S_d_minus_1": float(S), "vs_2d": float(2 * d)}
        if abs(c - 1.0) > 0.02:
            coeff_ok = False
    ok["N2_flux_conservation_and_sphere_area_coefficient"] = bool(abs(flux - 1.0) < 1e-8 and coeff_ok)
    det["N2"] = {"cube_flux_m3": float(flux), "flux_residual": float(abs(flux - 1.0)), "coeff": coeff}

    # ---- N3：各向同性轴间对称（反证见 H3） ----
    def torus_poisson_dv(kappas, N=24):
        ks = 2.0 * np.pi * np.arange(N) / N
        L = np.zeros((N, N, N))
        for mu in range(3):
            sh = [1, 1, 1]
            sh[mu] = N
            L = L + kappas[mu] * (-2.0 * (1.0 - np.cos(ks))).reshape(sh)
        rho = np.zeros((N, N, N))
        rho[0, 0, 0] = 1.0
        hat = np.fft.fftn(rho) / np.where(np.abs(L) < 1e-14, 1.0, L)
        hat[0, 0, 0] = 0.0
        V = np.fft.ifftn(hat).real
        dvs = []
        for mu in range(3):
            i2 = [0, 0, 0]
            i2[mu] = 2
            i5 = [0, 0, 0]
            i5[mu] = 5
            dvs.append(float(V[tuple(i5)] - V[tuple(i2)]))
        dvs = np.array(dvs)
        spread = float((dvs.max() - dvs.min()) / abs(dvs.mean()))
        return dvs, spread

    dv_iso, spread_iso = torus_poisson_dv([1.0, 1.0, 1.0])
    dv_ani, spread_ani = torus_poisson_dv([1.0, 1.5, 2.0])
    ok["N3_isotropy_axis_symmetry"] = bool(spread_iso < 1e-12)
    ok["H3_anisotropic_coupling_breaks_isotropy"] = bool(spread_ani > 0.1)
    det["N3"] = {"iso_dv": dv_iso.tolist(), "iso_spread": spread_iso,
                 "aniso_dv": dv_ani.tolist(), "aniso_spread": spread_ani}

    return ok, det


# ================= O 组：P3 短程无关性条款 =================

def radial_ground_energy(d, vfun, rc, r_max, N=1200):
    r_min = rc / 100.0
    x = np.linspace(np.log(r_min), np.log(r_max), N)
    r = np.exp(x)
    h = x[1] - x[0]
    c0 = (d - 2.0) ** 2 / 8.0
    diag = 1.0 / h ** 2 + c0 + (r ** 2) * vfun(r)
    off = -0.5 / h ** 2 * np.ones(N - 1)
    A = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    B = np.diag(r * r)
    w = eigh(A, B, subset_by_index=[0, 0], eigvals_only=True, driver="gvx")
    return float(w[0])


def harmonic_shapes(d, g, rc):
    p = d - 2

    def hard(r):
        return -g / np.maximum(r, rc) ** p

    def soft(r):
        return -g / (r ** 2 + rc ** 2) ** (p / 2.0)

    def expc(r):
        return -g / r ** p * (1.0 - np.exp(-(r / rc) ** p))

    return {"hard": hard, "soft": soft, "exp": expc}


def run_o():
    det = {}
    ok = {}

    # ---- O1：冒烟 ----
    e_smoke = radial_ground_energy(3, lambda r: -1.0 / r, 0.01, 80.0, 1200)
    rel_smoke = abs(e_smoke + 0.5) / 0.5
    ok["O1_smoke_coulomb_ground_state"] = bool(rel_smoke < 0.01)
    det["O1"] = {"E0": e_smoke, "expected": -0.5, "rel_err": float(rel_smoke)}

    # ---- O2：d=3 形状不敏感 ----
    d3 = {}
    all_close = True
    spreads = {}
    for rc in (0.01, 0.005):
        Es = {k: radial_ground_energy(3, f, rc, 80.0, 1200) for k, f in harmonic_shapes(3, 1.0, rc).items()}
        v = np.array(list(Es.values()))
        sp = float((v.max() - v.min()) / abs(v.mean()))
        spreads[rc] = sp
        d3[str(rc)] = {k: float(x) for k, x in Es.items()}
        if sp >= 0.01 or np.max(np.abs(v + 0.5)) / 0.5 >= 0.01:
            all_close = False
    ok["O2_d3_shape_insensitivity"] = bool(all_close and spreads[0.005] < spreads[0.01])
    det["O2"] = {"shapes": d3, "spreads": {str(k): v for k, v in spreads.items()}}

    # ---- O3 / O4：d=4 超临界形状敏感与尺度标度 ----
    d4 = {}
    spreads4 = {}
    ratios4 = {}
    ratio4_ok = True
    for rc in (0.04, 0.02):
        Es = {k: radial_ground_energy(4, f, rc, 8.0, 1200) for k, f in harmonic_shapes(4, 0.75, rc).items()}
        v = np.array(list(Es.values()))
        sp = float((v.max() - v.min()) / abs(v.mean()))
        spreads4[rc] = sp
        d4[str(rc)] = {k: float(x) for k, x in Es.items()}
    for name in ("hard", "soft", "exp"):
        rat = d4["0.02"][name] / d4["0.04"][name]
        ratios4[name] = float(rat)
        if abs(rat - 4.0) > 0.2:
            ratio4_ok = False
    ok["O3_d4_shape_sensitivity"] = bool(
        spreads4[0.04] > 0.5 and spreads4[0.02] > 0.5 and abs(spreads4[0.02] / spreads4[0.04] - 1.0) < 0.05
    )
    # d=3 尺度比
    ratios3 = {}
    ratio3_ok = True
    for name in ("hard", "soft", "exp"):
        rat = d3["0.005"][name] / d3["0.01"][name]
        ratios3[name] = float(rat)
        if abs(rat - 1.0) > 0.01:
            ratio3_ok = False
    ok["O4_cutoff_scale_sets_energy"] = bool(ratio4_ok and ratio3_ok)
    det["O3_O4"] = {"d4_shapes": d4, "d4_spreads": {str(k): v for k, v in spreads4.items()},
                    "d4_ratios": ratios4, "d3_ratios": ratios3}

    # ---- H4：d=3 超临界 1/r^2 ----
    rc = 0.02
    g = 0.3

    def hhard(r):
        return -g / np.maximum(r, rc) ** 2

    def hsoft(r):
        return -g / (r * r + rc * rc)

    def hexp(r):
        return -g / r ** 2 * (1.0 - np.exp(-(r / rc) ** 2))

    Eh = {"hard": radial_ground_energy(3, hhard, rc, 8.0, 1200),
          "soft": radial_ground_energy(3, hsoft, rc, 8.0, 1200),
          "exp": radial_ground_energy(3, hexp, rc, 8.0, 1200)}
    vh = np.array(list(Eh.values()))
    spread_h4 = float((vh.max() - vh.min()) / abs(vh.mean()))
    ok["H4_d3_supercritical_1overr2_shape_sensitive"] = bool(spread_h4 > 0.5)
    det["H4"] = {"E": Eh, "spread": spread_h4}

    return ok, det, {"d3": d3, "d4": d4, "spreads": spreads, "spreads4": spreads4,
                     "ratios3": ratios3, "ratios4": ratios4, "h4": Eh, "h4_spread": spread_h4}


# ================= 主程序 =================

def run():
    ok_m, det_m, plot_m = run_m()
    ok_n, det_n = run_n()
    ok_o, det_o, plot_o = run_o()

    ok = {}
    ok.update(ok_m)
    ok.update(ok_n)
    ok.update(ok_o)

    m_keys = [k for k in ok if k.startswith("M")]
    n_keys = [k for k in ok if k.startswith("N")]
    o_keys = [k for k in ok if k.startswith("O")]
    h_keys = [k for k in ok if k.startswith("H")]

    summary = {
        "m_pass": int(sum(ok[k] for k in m_keys)), "m_total": len(m_keys),
        "n_pass": int(sum(ok[k] for k in n_keys)), "n_total": len(n_keys),
        "o_pass": int(sum(ok[k] for k in o_keys)), "o_total": len(o_keys),
        "h_pass": int(sum(ok[k] for k in h_keys)), "h_total": len(h_keys),
        "k_pass": int(sum(ok[k] for k in m_keys + n_keys + o_keys)),
        "k_total": len(m_keys + n_keys + o_keys),
        "verdict": ("Plan-M all pass" if all(ok.values()) else "Plan-M has failures"),
    }

    results = {"criteria": ok, "summary": summary, "details": {"M": det_m, "N": det_n, "O": det_o}}

    out_json = os.path.join(HERE, "p2227_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    make_figure(plot_m, det_n, plot_o)
    return results


def make_figure(plot_m, det_n, plot_o):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel A: 偏振数 d-1 vs d
    ax = axes[0]
    ds = np.array([1, 2, 3, 4, 5])
    ax.bar(ds, ds - 1, color="#4C78A8", width=0.6)
    ax.axhline(2, color="crimson", ls="--", lw=1.5)
    ax.text(1.05, 2.15, "need >= 2 independent\ntransverse vectors", color="crimson", fontsize=9)
    ax.set_xlabel("spatial dimension d")
    ax.set_ylabel("transverse polarizations d-1")
    ax.set_title("P1: polarization count vs dimension")
    ax.set_xticks(ds)

    # Panel B: 格点格林函数 log-log
    ax = axes[1]
    th = np.array(list(range(2, 25)))
    r3 = np.sqrt(3) * th
    g3 = np.array([lattice_green([int(t)] * 3) for t in th])
    r4 = 2.0 * th
    g4 = np.array([lattice_green([int(t)] * 4) for t in th])
    ax.loglog(r3, g3, "o-", ms=3, color="#4C78A8", label="d=3 (slope %.3f)" % det_n["N1"]["slope_d3"])
    ax.loglog(r4, g4, "s-", ms=3, color="#F58518", label="d=4 (slope %.3f)" % det_n["N1"]["slope_d4"])
    rline = np.array([r3.min(), r3.max()])
    ax.loglog(rline, 0.06 * rline ** (-1.0), "k--", lw=1, alpha=0.6, label="r^-1")
    ax.loglog(rline, 0.005 * (rline / 2.0) ** (-2.0), "k:", lw=1, alpha=0.6, label="r^-2 (shifted)")
    ax.set_xlabel("r (lattice units)")
    ax.set_ylabel("G(r)")
    ax.set_title("P2: lattice Green power law")
    ax.legend(fontsize=8)

    # Panel C: P3 形状展宽
    ax = axes[2]
    labels = ["d=3 rc=0.01", "d=3 rc=0.005", "d=4 rc=0.04", "d=4 rc=0.02", "H4 d=3 1/r^2"]
    vals = [plot_o["spreads"][0.01], plot_o["spreads"][0.005],
            plot_o["spreads4"][0.04], plot_o["spreads4"][0.02], plot_o["h4_spread"]]
    ax.bar(range(len(vals)), vals, color=["#4C78A8", "#72B7B2", "#E45756", "#F58518", "#B279A2"])
    ax.set_yscale("log")
    ax.axhline(0.01, color="gray", ls=":", lw=1)
    ax.axhline(0.5, color="crimson", ls="--", lw=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8, rotation=15)
    ax.set_ylabel("relative spread across 3 shapes")
    ax.set_title("P3: short-range shape sensitivity")

    plt.tight_layout()
    os.makedirs(IMG_DIR, exist_ok=True)
    out_png = os.path.join(IMG_DIR, "p2227_dtotal_premises_derivation.png")
    plt.savefig(out_png, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    import time
    t0 = time.time()
    res = run()
    print(json.dumps(res["summary"], ensure_ascii=False))
    for k, v in res["criteria"].items():
        print(("PASS " if v else "FAIL ") + k)
    print("elapsed %.2fs" % (time.time() - t0))
