# -*- coding: utf-8 -*-
"""p2159_mode_entanglement_scale.py -- 第 2159 号：模式纠缠随尺度定量（对数负性与回路权重能标映射）。

判据先于实现落盘：
内部草稿/判据设计-模式纠缠随尺度定量：三体张量空间对数负性与回路权重能标映射（第2159号）.md

方法纪律：
1. 纠缠定义在物理三圆 Hilbert 空间张量积 H_X ⊗ H_Y ⊗ H_Z 上，不在 CP² 单粒子振幅空间上谈纠缠。
2. 哈密顿量 H = eps0 Σ n_a² - κ_φ Σ_{a<b} cos(θ_a - θ_b)（κ_φ 属构造层），严格按总角动量 M 分块对角化；
   内部激发尺度 Δ_int 取 M=0 扇区最低非简并激发能（剔除 M=±1 整体公转低能模）。
3. 纠缠泛函用部分转置对数负性 E_N = log2(2N+1)（二分最小值 min_a E_{N,a} 表征三圆共同纠缠），
   不用约化冯诺依曼熵作纠缠度量（P4 专门证明二者在高温方向相反）。
4. 能标映射：回路指数权重 w_n(μ) = exp(-(E_n-E_0)/μ)，μ=1/s 属模型内约定，横轴无量纲化 x = μ/Δ_int。
5. 三圆哈密顿量具有 S_3 置换对称，主扫描只计算 X|(YZ) 部分转置以省时间，并在代表点上显式重算三种二分交叉核对。

确定性：无随机数（经典对角关联权重由确定性公式给定），浮点确定性。
"""

import json
import math
import numpy as np
from scipy.linalg import eigh
from scipy.integrate import quad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = "images/p2159_mode_entanglement_scale.png"


# ---------------------------------------------------------------- 哈密顿量与分块对角化
def build_blocks(Nw, kap, pair_list=None, dE=1.0):
    ns = np.arange(-Nw, Nw + 1)
    m = len(ns)
    I = np.eye(m)
    N = np.diag(ns)
    S = np.zeros((m, m))
    for i in range(m - 1):
        S[i + 1, i] = 1.0
    Sd = S.T
    H = np.zeros((m ** 3, m ** 3))
    for a in range(3):
        ops = [I, I, I]
        ops[a] = N @ N
        H += dE * np.kron(np.kron(ops[0], ops[1]), ops[2])
    pairs = [(0, 1), (1, 2), (2, 0)] if pair_list is None else list(pair_list)
    for (a, b) in pairs:
        o1 = [I, I, I]
        o2 = [I, I, I]
        o1[a] = S
        o1[b] = Sd
        o2[a] = Sd
        o2[b] = S
        H -= 0.5 * kap * (np.kron(np.kron(o1[0], o1[1]), o1[2]) + np.kron(np.kron(o2[0], o2[1]), o2[2]))
    assert np.max(np.abs(H - H.T)) < 1e-12, "哈密顿量非实对称"
    ngrid = np.array(np.meshgrid(ns, ns, ns, indexing="ij")).reshape(3, -1).sum(axis=0)
    blocks = {}
    E0 = 1e18
    for Mtot in range(-3 * Nw, 3 * Nw + 1):
        idx = np.where(ngrid == Mtot)[0]
        if len(idx) == 0:
            continue
        w, V = eigh(H[np.ix_(idx, idx)])
        blocks[Mtot] = (idx, w, V)
        E0 = min(E0, float(w[0]))
    # 内部激发能隙 Δ_int：M=0 扇区高于 E0 的非简并第一激发能级
    w0 = blocks[0][1]
    vals = []
    for x in w0:
        if abs(x - E0) > 1e-5 and all(abs(x - v) > 1e-5 for v in vals):
            vals.append(float(x))
    Dint = vals[0] - E0
    return blocks, m, E0, Dint


def rho_weighted(blocks, m, wfn, thresh=1e-15):
    rho = np.zeros((m ** 3, m ** 3))
    for idx, w, V in blocks.values():
        wt = wfn(w).astype(float)
        wt = np.where(wt < thresh, 0.0, wt)
        if float(wt.max()) <= 0.0:
            continue
        rho[np.ix_(idx, idx)] += (V * wt[None, :]) @ V.T
    tr = float(np.trace(rho))
    if tr <= 0.0:
        return None
    return rho / tr


def neg_logneg_for_part(rho, m, part):
    perm = {0: (0, 1, 2), 1: (1, 0, 2), 2: (2, 0, 1)}[part]
    r6 = rho.reshape(m, m, m, m, m, m)
    axes = tuple(perm) + tuple(p + 3 for p in perm)
    rp = np.transpose(r6, axes).reshape(m, m * m, m, m * m)
    pt = rp.transpose(2, 1, 0, 3).reshape(m ** 3, m ** 3)
    ev = np.linalg.eigvalsh(0.5 * (pt + pt.conj().T))
    tr_abs = float(np.sum(np.abs(ev)))
    N = max(0.0, 0.5 * (tr_abs - 1.0))
    return N, float(np.log2(2.0 * N + 1.0))


def entropy_SA(rho, m):
    rA = np.trace(rho.reshape(m, m * m, m, m * m), axis1=1, axis2=3)
    ev = np.linalg.eigvalsh(0.5 * (rA + rA.T))
    ev = ev[ev > 1e-14]
    return float(-np.sum(ev * np.log(ev)))


def en_metrics(rho, m, full_parts=False):
    N0, LN0 = neg_logneg_for_part(rho, m, 0)
    if full_parts:
        LNs = [LN0] + [neg_logneg_for_part(rho, m, p)[1] for p in (1, 2)]
        Ns = [N0] + [neg_logneg_for_part(rho, m, p)[0] for p in (1, 2)]
        return min(Ns), min(LNs), Ns, LNs
    return N0, LN0, [N0], [LN0]


def curve_for_kap(blocks, m, E0, Dint, xs, kind="gibbs"):
    LNs, Ns, Ss = [], [], []
    for x in xs:
        mu = x * Dint
        if kind == "gibbs":
            rho = rho_weighted(blocks, m, lambda w, mu=mu: np.exp(-(w - E0) / mu))
        elif kind == "gauss":
            rho = rho_weighted(blocks, m, lambda w, mu=mu: np.exp(-0.5 * ((w - E0) / mu) ** 2))
        elif kind == "ground":
            rho = rho_weighted(blocks, m, lambda w: np.where(np.abs(w - E0) < 1e-10, 1.0, 0.0))
        if rho is None:
            LNs.append(0.0)
            Ns.append(0.0)
            Ss.append(float(np.log(m)))
            continue
        n0, l0 = neg_logneg_for_part(rho, m, 0)
        Ns.append(n0)
        LNs.append(l0)
        Ss.append(entropy_SA(rho, m))
    return Ns, LNs, Ss


# ---------------------------------------------------------------- P1
def crit_P1():
    print("P1 对象类型前置与纯态 Schmidt 解析恒等式")
    max_part_rel = 0.0
    max_schmidt_err = 0.0
    min_base_LN = 1e9
    for kap in (2.0, 5.0, 10.0):
        blocks, m, E0, _ = build_blocks(6, kap)
        rho = rho_weighted(blocks, m, lambda w: np.where(np.abs(w - E0) < 1e-10, 1.0, 0.0))
        Nmin, LNmin, Ns, LNs = en_metrics(rho, m, full_parts=True)
        min_base_LN = min(min_base_LN, LNmin)
        max_part_rel = max(max_part_rel, max(abs(a - LNs[0]) for a in LNs) / LNs[0])
        # Schmidt 解析值：从纯态波函数直接奇异值分解
        # 基态属于唯一扇区块（M=0），提取本征矢：
        _, w0, V0 = blocks[0][0], blocks[0][1], blocks[0][2]
        k0 = int(np.argmin(np.abs(w0 - E0)))
        psi = np.zeros(m ** 3)
        psi[blocks[0][0]] = V0[:, k0]
        sv = np.linalg.svd(psi.reshape(m, m * m), compute_uv=False)
        lams = sv ** 2
        lams = lams[lams > 1e-13]
        LN_schmidt = float(np.log2((np.sum(np.sqrt(lams))) ** 2))
        max_schmidt_err = max(max_schmidt_err, abs(LN_schmidt - LNmin))

    # 相干乘积态 |α>⊗|β>⊗|γ>：取整数角动量本征态组合 |1>⊗|2>⊗|3>（Fock 基直积，属局域乘积态）及一般复系数相干叠加
    m_test = 5
    v1 = np.zeros(m_test); v1[2] = 1.0  # n1 = 0（因 ns 从 -2 起）
    v2 = np.zeros(m_test); v2[0] = 0.6; v2[3] = 0.8
    v3 = np.zeros(m_test, dtype=complex); v3[1] = 1j * 0.8; v3[4] = 0.6
    psi_prod = np.kron(v1, np.kron(v2, v3))
    rho_prod = np.outer(psi_prod, psi_prod.conj())
    # 我们的 neg_logneg 用实对称 0.5*(pt+pt.T)，对复纯态外积转置后仍为 Hermitian 但含虚部 -> 单独用 Hermitian eigvalsh 检查乘积态：
    N_prod = neg_logneg_for_part(rho_prod, m_test, 0)[0]

    # CP² 纯态空间对象类型声明核验：CP² 点 c∈C³ 对应的三圆乘积相干态 (c_X |modeX>)⊗... 若各圆处于独立乘积态则对数负性严格为零；
    # 用 c = (1, e^{iπ/3}, e^{-iπ/4})/√3 构造各圆相干相位态 |c_a> = Σ_n c_n e^{in θ_a}|n>，验证其跨圆对数负性为机器零。
    c_vec = np.array([1.0, np.exp(1j * np.pi / 3), np.exp(-1j * np.pi / 4)]) / np.sqrt(3)
    m_c = 7
    ket_c = []
    for a in range(3):
        ns = np.arange(-(m_c // 2), m_c // 2 + 1)
        amps = np.exp(1j * ns * (0.7 * (a + 1)))
        amps /= np.linalg.norm(amps)
        ket_c.append(amps)
    psi_cp2_like = np.kron(ket_c[0], np.kron(ket_c[1], ket_c[2]))
    rho_cp = np.outer(psi_cp2_like, psi_cp2_like.conj())
    N_cp = neg_logneg_for_part(rho_cp, m_c, 0)[0]

    print("   κ_φ=2,5,10 基态最小对数负性最小值 = %.6f bit（>1.0），三切割最大相对差 = %.3e"
          % (min_base_LN, max_part_rel))
    print("   Schmidt 解析闭式 log2(Σ√λ)² 与部分转置数值最大差 = %.3e；乘积相干态负性 %.2e，CP² 类独立相干乘积态负性 %.2e"
          % (max_schmidt_err, N_prod, N_cp))
    ok = (min_base_LN > 1.0 and max_part_rel < 1e-8 and max_schmidt_err < 1e-12
          and N_prod < 1e-13 and N_cp < 1e-13)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return bool(ok), {"min_base_LN": min_base_LN, "part_rel": max_part_rel, "schmidt_err": max_schmidt_err}


# ---------------------------------------------------------------- P2
def crit_P2():
    print("P2 随尺度单调退纠缠、高能归零与截断收敛")
    xs = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 4.0]
    summary = {}
    all_mono = True
    min_low = 1e9
    max_high_N = 0.0
    for kap in (3.0, 6.0, 12.0):
        blocks, m, E0, Dint = build_blocks(6, kap)
        Ns, LNs, Ss = curve_for_kap(blocks, m, E0, Dint, xs)
        diffs = np.diff(LNs)
        neg_steps = int(np.sum(diffs < -1e-9))
        up_steps = int(np.sum(diffs > 1e-9))
        all_mono = all_mono and (up_steps == 0)
        min_low = min(min_low, LNs[0])
        high_N = max(Ns[i] for i, x in enumerate(xs) if x >= 2.0)
        max_high_N = max(max_high_N, high_N)
        summary[str(kap)] = {"xs": xs, "LN": LNs, "N": Ns, "S": Ss}
        print("   κ_φ=%.0f：x=0.02 处 LN=%.5f，x=0.5 处 LN=%.5f，x≥2 最大负性 %.2e，上升步数 %d" % (kap, LNs[0], LNs[5], high_N, up_steps))

    # 截断收敛：Nw=5 与 Nw=6 在 x≤0.2 四点的绝对差
    trunc_max = 0.0
    conv_ratio_max = 0.0
    xs_sub = [0.02, 0.05, 0.1, 0.2]
    for kap in (3.0, 6.0):
        res_nw = {}
        for Nw in (4, 5, 6):
            b, mm, E0, D = build_blocks(Nw, kap)
            _, res_nw[Nw], _ = curve_for_kap(b, mm, E0, D, xs_sub)
        d45 = max(abs(a - b) for a, b in zip(res_nw[4], res_nw[5]))
        d56 = max(abs(a - b) for a, b in zip(res_nw[5], res_nw[6]))
        trunc_max = max(trunc_max, d56)
        conv_ratio_max = max(conv_ratio_max, d56 / d45)
    print("   截断收敛：Nw=5-6 最大绝对差 %.3e（<5e-4），相邻截断压缩比 (5-6)/(4-5) 最大 %.4f（<0.2）" % (trunc_max, conv_ratio_max))

    ok = (all_mono and min_low > 0.8 and max_high_N < 1e-12 and trunc_max < 5e-4 and conv_ratio_max < 0.2)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return bool(ok), {"curves": summary, "trunc_diff": trunc_max, "min_low": min_low}


# ---------------------------------------------------------------- P3
def crit_P3():
    print("P3 尺度协变严格性与深锁定普适标度")
    xs_scale = [0.05, 0.1, 0.2, 0.4]
    # 能量整体缩放 λ：由 H(λ κ) = λ H(κ) 解析等价性，直接在同一 λ 下重搭哈密顿量验证 D_int 同比缩放、E_N(x) 不变
    blocks1, m1, E01, D1 = build_blocks(5, 6.0, dE=1.0)
    _, LN_base, _ = curve_for_kap(blocks1, m1, E01, D1, xs_scale)
    cov_err = 0.0
    for lam in (0.5, 2.0):
        blocksL, mL, E0L, DL = build_blocks(5, 6.0 * lam, dE=1.0 * lam)
        _, LNL, _ = curve_for_kap(blocksL, mL, E0L, DL, xs_scale)
        cov_err = max(cov_err, max(abs(a - b) for a, b in zip(LN_base, LNL)))
        # 同时核对能级比值结构缩放：Δ_int(λκ)/Δ_int(κ) 在深锁定下近 λ，此处只要求曲线按 x=μ/Δ_int 严格不变

    xs_col = [0.05, 0.1, 0.15, 0.2]
    curves = {}
    for kap in (6.0, 12.0, 24.0):
        blocks, m, E0, Dint = build_blocks(6, kap)
        _, LNs, _ = curve_for_kap(blocks, m, E0, Dint, xs_col)
        curves[kap] = LNs
    pair_max = 0.0
    ks = sorted(curves.keys())
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            pair_max = max(pair_max, max(abs(a - b) for a, b in zip(curves[ks[i]], curves[ks[j]])))

    print("   整体能量缩放 λ=0.5,2.0 下 E_N(μ/Δ_int) 最大变化 = %.3e（容差 <1e-10）" % cov_err)
    print("   κ_φ/ε_0=6,12,24 深锁定普适曲线 x=%s：最大两两差 = %.5f（容差 <0.03）" % (xs_col, pair_max))
    ok = cov_err < 1e-10 and pair_max < 0.03
    print("  判定 %s" % ("通过" if ok else "判否"))
    return bool(ok), {"cov_err": cov_err, "collapse_max_diff": pair_max, "curves": {str(k): v for k, v in curves.items()}, "xs": xs_col}


# ---------------------------------------------------------------- P4
def crit_P4():
    print("P4 纠缠与热混杂熵方向分离（纠错判据）")
    xs = [0.2, 0.3, 0.5, 0.8, 1.2, 2.0]
    reverse_ok = True
    info_kap = {}
    for kap in (3.0, 6.0, 12.0):
        blocks, m, E0, Dint = build_blocks(6, kap)
        _, LNs, Ss = curve_for_kap(blocks, m, E0, Dint, xs)
        for i in range(len(xs) - 1):
            if not (LNs[i + 1] <= LNs[i] + 1e-12 and Ss[i + 1] > Ss[i]):
                reverse_ok = False
        # 非零纠缠前段 x=0.2,0.3,0.5 严格递减：
        if not (LNs[1] < LNs[0] and LNs[2] < LNs[1]):
            reverse_ok = False
        # 极高温极限：x=200 处 N=0 而 S_A 远高于低能
        _, LN200, S200 = curve_for_kap(blocks, m, E0, Dint, [0.05, 200.0])
        # 再算 x=0.05 的 S：
        _, _, S_low = curve_for_kap(blocks, m, E0, Dint, [0.05])
        info_kap[str(kap)] = {"xs": xs, "LN": LNs, "S": Ss, "S_high200": S200[1], "S_low": S_low[0], "LN_high200": LN200[1]}
        if not (LN200[1] < 1e-12 and S200[1] - S_low[0] > 0.5):
            reverse_ok = False
        # 误以 S_A 当纠缠度的判语翻转验证：若按 S_A 判纠缠，高能（S 大）会被误判为「纠缠增强」，与 LN 归零矛盾
        info_kap[str(kap)]["entropy_misread_increases"] = bool(S200[1] > S_low[0] and LN200[1] < 1e-12)

    for k, d in info_kap.items():
        print("   κ_φ=%s：x 从 0.2 到 2.0，LN %s（降）而 S_A %s（升）；x=200 处 LN=%.1e、S_A=%.4f（低能 %.4f）"
              % (k, [round(v, 4) for v in d["LN"]], [round(v, 4) for v in d["S"]], d["LN_high200"], d["S_high200"], d["S_low"]))
    print("  判定 %s" % ("通过" if reverse_ok else "判否"))
    return bool(reverse_ok), info_kap


# ---------------------------------------------------------------- P5
def gauss_ground_ln(Nw, kap, dE=1.0, ng=256):
    th = np.linspace(-np.pi, np.pi, ng, endpoint=False)
    T1, T2, T3 = np.meshgrid(th, th, th, indexing="ij")
    pts = np.stack([T1.ravel(), T2.ravel(), T3.ravel()], axis=1)
    L_ring = np.array([[2.0, -1.0, -1.0], [-1.0, 2.0, -1.0], [-1.0, -1.0, 2.0]])
    evL, VL = np.linalg.eigh(L_ring)
    L_sqrt = (VL * np.sqrt(np.maximum(evL, 0.0))[None, :]) @ VL.T
    A_mat = np.sqrt(kap / (2.0 * dE)) * L_sqrt
    Q = np.einsum("ni,ij,nj->n", pts, A_mat, pts)
    psi_pos = np.exp(-0.5 * Q)
    psi_pos /= np.sqrt(np.sum(np.abs(psi_pos) ** 2))
    psi_n = np.fft.fftn(psi_pos.reshape(ng, ng, ng))
    idx = [int(n) % ng for n in range(-Nw, Nw + 1)]
    psi_sub = psi_n[np.ix_(idx, idx, idx)].ravel()
    psi_sub /= np.linalg.norm(psi_sub)
    m = len(idx)
    rho = np.outer(psi_sub, psi_sub.conj())
    return neg_logneg_for_part(rho, m, 0)[1]


def crit_P5():
    print("P5 多权重协议一致、谐振高斯波函数独立核对与 Frullani 历史复现")
    xs = [0.02, 0.2, 20.0]
    prot_ok = True
    protocol_curves = {}
    for kap in (3.0, 6.0):
        blocks, m, E0, Dint = build_blocks(6, kap)
        _, lg, _ = curve_for_kap(blocks, m, E0, Dint, xs, kind="gibbs")
        _, lh, _ = curve_for_kap(blocks, m, E0, Dint, xs, kind="gauss")
        _, l0, _ = curve_for_kap(blocks, m, E0, Dint, xs, kind="ground")
        protocol_curves[str(kap)] = {"xs": xs, "gibbs": lg, "gauss": lh, "ground": l0}
        if not (lg[0] > 0.5 and lh[0] > 0.5 and l0[0] > 0.5):
            prot_ok = False
        # 随 μ 加权的 Gibbs 与高斯窗在高能 x=20 归零；纯基态锚点保持基态纠缠不变（不随 x 变）：
        if max(lg[2], lh[2]) > 1e-12 or abs(l0[2] - l0[0]) > 1e-10:
            prot_ok = False
        print("   κ_φ=%.0f：x=0.02 三协议 LN = %s；x=20 三协议 LN = %s"
              % (kap, [round(v, 4) for v in (lg[0], lh[0], l0[0])], [round(v, 2) for v in (lg[2], lh[2], l0[2])]))

    gauss_diffs = {}
    gauss_ok = True
    for kap in (12.0, 30.0):
        blocks, m, E0, _ = build_blocks(6, kap)
        lnum = curve_for_kap(blocks, m, E0, 1.0, [1.0], kind="ground")[1][0]
        lgau = gauss_ground_ln(6, kap)
        diff = abs(lnum - lgau)
        gauss_diffs[str(kap)] = {"numeric": lnum, "gauss_fft": lgau, "diff": diff}
        gauss_ok = gauss_ok and (diff < 0.08)
        print("   谐振高斯核对 κ_φ=%.0f：数值基态 LN=%.6f，高斯 FFT 独立 LN=%.6f，差 %.5f（门 <0.08）" % (kap, lnum, lgau, diff))

    # Frullani 历史读数复现（第 2150 号 N3 同口径）
    frull_err = 0.0
    pairs = [(1.0, 4.0), (2.5, 0.7), (0.3, 5.0), (10.0, 10.0 * math.e ** 2), (3.0, 1.0), (0.05, 0.2)]
    for Delta, Lam in pairs:
        Lmax_s = 80.0 / min(Delta, Lam)
        val, _ = quad(lambda s: (math.exp(-s * Delta) - math.exp(-s * Lam)) / s, 0.0, Lmax_s, epsabs=1e-12, epsrel=1e-12, limit=200)
        ref = math.log(Lam / Delta)
        rel = abs(val - ref) / max(abs(ref), 1.0)
        frull_err = max(frull_err, rel)
    print("   Frullani 6 组参数复算最大相对误差 = %.3e（历史读数 4.48e-14 量级，门 <1e-10）" % frull_err)

    ok = prot_ok and gauss_ok and frull_err < 1e-10
    print("  判定 %s" % ("通过" if ok else "判否"))
    return bool(ok), {"protocol_curves": protocol_curves, "gauss": gauss_diffs, "frull_err": frull_err}


# ---------------------------------------------------------------- P6
def crit_P6():
    print("P6 最小跨切纠缠与经典对角关联/去相干区分")
    Nw = 5
    kap = 3.0
    blocks, m, E0, Dint = build_blocks(Nw, kap)
    # 经典对角态：对 |n,n,n> 基矢取非平庸正权重 p_n ∝ exp(-n²/2)（n ∈ [-Nw..Nw] 非零宽分布）
    ns = np.arange(-Nw, Nw + 1)
    rho_cl = np.zeros((m ** 3, m ** 3))
    for n in ns:
        i = (n + Nw) * m * m + (n + Nw) * m + (n + Nw)
        rho_cl[i, i] = math.exp(-0.5 * n * n / 2.0)
    rho_cl /= np.trace(rho_cl)
    N_cl_parts = [neg_logneg_for_part(rho_cl, m, p)[0] for p in range(3)]

    # 对 X 圆去相位的态：ρ_deph[i,j] = δ_{nX_i, nX_j} ρ(μ)[i,j]，取低能相干态 ρ(μ=0.1 Δ_int)
    rho_coh = rho_weighted(blocks, m, lambda w, mu=0.1 * Dint: np.exp(-(w - E0) / mu))
    m_idx = np.arange(m ** 3) % m  # X 圆角动量索引（kron 顺序 m^3，X 是最外层：reshape(m,m^2) 的第一维是 X！）
    X_idx = (np.arange(m ** 3) // (m * m))
    rho_deph = rho_coh.copy()
    mask = (X_idx[:, None] != X_idx[None, :])
    rho_deph[mask] = 0.0

    N_deph_parts = [neg_logneg_for_part(rho_deph, m, p)[0] for p in range(3)]
    # 物理事实：对 X 去相干后包含 X 的跨切严格可分，但残余 Y,Z 之间仍保留纠缠，故检查最小跨切（三圆共同纠缠）
    _, LN_coh_min, _, _ = en_metrics(rho_coh, m, full_parts=True)

    # 三种二分各自随 μ 的单调趋零（利用 S_3 对称显式验证所有三种二分在 8 个网格点各自单调）
    xs = [0.05, 0.1, 0.2, 0.35, 0.6, 1.0, 2.0, 5.0]
    part_curves = [[], [], []]
    for x in xs:
        rho = rho_weighted(blocks, m, lambda w, mu=x * Dint: np.exp(-(w - E0) / mu))
        for p in range(3):
            part_curves[p].append(neg_logneg_for_part(rho, m, p)[1])
    parts_mono = all(int(np.sum(np.diff(part_curves[p]) > 1e-9)) == 0 and part_curves[p][-1] < 1e-12 for p in range(3))

    # 代表点上三切割彼此相等的额外核验（S_3 对称）
    max_tri_diff = 0.0
    for x in (0.05, 0.2, 0.8):
        rho = rho_weighted(blocks, m, lambda w, mu=x * Dint: np.exp(-(w - E0) / mu))
        _, _, _, LNs = en_metrics(rho, m, full_parts=True)
        max_tri_diff = max(max_tri_diff, max(LNs) - min(LNs))

    print("   经典对角态最小跨切负性 = %.2e；对 X 去相干后最小跨切（三圆共同纠缠）负性 = %.2e（均 <1e-12）"
          % (min(N_cl_parts), min(N_deph_parts)))
    print("   [物理旁证] 对 X 去相干只切断含 X 的跨切，残余 Y-Z 切割负性保留为 %.4f bit（X 切负性 %.2e）"
          % (max(N_deph_parts), N_deph_parts[0]))
    print("   同一权重下去相干前 x=0.1 的最小切割对数负性 = %.5f bit（>0.2）；三种二分各自单调趋零 = %s，三切割一致性 %.2e"
          % (LN_coh_min, parts_mono, max_tri_diff))
    ok = (min(N_cl_parts) < 1e-12 and min(N_deph_parts) < 1e-12 and N_deph_parts[0] < 1e-12 and LN_coh_min > 0.2
          and parts_mono and max_tri_diff < 1e-10)
    print("  判定 %s" % ("通过" if ok else "判否"))
    return bool(ok), {"N_cl_max": max(N_cl_parts), "N_deph_min": min(N_deph_parts), "N_deph_parts": N_deph_parts, "LN_coh_x01": LN_coh_min,
                      "part_curves": part_curves, "xs": xs, "max_tri_diff": max_tri_diff}


# ---------------------------------------------------------------- P7
def crit_P7():
    print("P7 恒真对照与严格程度布尔裁决门")
    # 1. κ_φ=0 基态严格乘积 |0,0,0>：
    blocks0, m0, E00, _ = build_blocks(4, 0.0)
    rho0 = rho_weighted(blocks0, m0, lambda w: np.where(np.abs(w - E00) < 1e-10, 1.0, 0.0))
    N0 = neg_logneg_for_part(rho0, m0, 0)[0]

    # 2. 伪纠缠「直接对本征值求负性」恒等于零：
    # 避免重复 build，直接用 rho0 与对称态本征值：
    ev_rho = np.linalg.eigvalsh(0.5 * (rho0 + rho0.T))
    N_fake_from_eigs = max(0.0, 0.5 * (float(np.sum(np.abs(ev_rho))) - 1.0))

    # 3. 非对称只锁 X-Y 一对：Z 完全无耦合 -> 最小跨切严格归零
    blocks_sym, ms, E0s, Ds = build_blocks(6, 6.0)
    blocks_asym, ma, E0a, _ = build_blocks(6, 6.0, pair_list=[(0, 1)])
    rho_s = rho_weighted(blocks_sym, ms, lambda w, mu=0.1 * Ds: np.exp(-(w - E0s) / mu))
    # 非对称态 Δ_int 定义改用其自身 M=0 第一激发能级间距（不对称时仍有内部激发尺度）：
    w0a = blocks_asym[0][1]
    vals_a = []
    for x in w0a:
        if abs(x - E0a) > 1e-5 and all(abs(x - v) > 1e-5 for v in vals_a):
            vals_a.append(float(x))
    Da = vals_a[0] - E0a
    rho_a = rho_weighted(blocks_asym, ma, lambda w, mu=0.1 * Da: np.exp(-(w - E0a) / mu))
    _, LN_sym_min, _, _ = en_metrics(rho_s, ms, full_parts=True)
    _, LN_asym_min, _, LNs_a = en_metrics(rho_a, ma, full_parts=True)
    ratio = LN_asym_min / LN_sym_min

    print("   κ_φ=0 基态负性 = %.2e；直接对 ρ 本征值算负性的伪纠缠 = %.2e" % (N0, N_fake_from_eigs))
    print("   x=0.1 处对称三锁最小 LN = %.5f，只锁 X-Y 最小 LN = %.3e（三切读数 %s），比值 %.3e（门 <0.1）"
          % (LN_sym_min, LN_asym_min, [round(v, 5) for v in LNs_a], ratio))

    # 4. 严格程度布尔裁决门：前置结构（P1）与物理主判据由脚本外层汇总，此处提供模型内门布尔量
    gate_all = (N0 < 1e-12 and N_fake_from_eigs < 1e-12 and ratio < 0.1 and LN_asym_min < 1e-12)
    print("  判定 %s" % ("通过" if gate_all else "判否"))
    return bool(gate_all), {"N_kap0": N0, "N_fake": N_fake_from_eigs, "ratio_asym": ratio, "LNs_asym": LNs_a}


# ---------------------------------------------------------------- 绘图
def make_figure(p2_info, p4_info, p3_info, p7_info):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # 左幅：三档 κ_φ 的对数负性随 x=μ/Δ_int 曲线
    ax = axes[0]
    for k, col in [("3.0", "#2b6cb0"), ("6.0", "#2f855a"), ("12.0", "#c53030")]:
        c = p2_info["curves"][k]
        ax.plot(c["xs"], c["LN"], "o-", ms=3.5, color=col, label=r"$\kappa_\phi/\epsilon_0=%s$" % int(float(k)))
    ax.set_xscale("log")
    ax.set_xlabel(r"无量纲探测能标 $x=\mu/\Delta_{\rm int}$")
    ax.set_ylabel(r"三切最小对数负性 $E_N^{\min}$（bit）")
    ax.set_title("模式纠缠随探测能标单调瓦解（P2）", fontsize=11)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25, which="both")

    # 中幅：纠缠与约化熵双轴反向（κ_φ=6）
    ax = axes[1]
    d = p4_info["6.0"]
    ax2 = ax.twinx()
    l1, = ax.plot(d["xs"], d["LN"], "o-", color="#c53030", lw=2, label=r"纠缠对数负性 $E_N^{\min}$（左轴）")
    l2, = ax2.plot(d["xs"], d["S"], "s--", color="#2b6cb0", lw=2, label=r"约化熵 $S_A$（右轴）")
    ax.set_xlabel(r"无量纲探测能标 $x=\mu/\Delta_{\rm int}$")
    ax.set_ylabel(r"$E_N^{\min}$（bit，降）", color="#c53030")
    ax2.set_ylabel(r"约化冯诺依曼熵 $S_A$（nat，升）", color="#2b6cb0")
    ax.set_title(r"纠缠熔化而混合熵上升：$S_A$ 不能当纠缠度（P4，$\kappa_\phi=6$）", fontsize=10)
    ax.legend(handles=[l1, l2], fontsize=8, loc="center left")
    ax.grid(alpha=0.2)

    # 右幅：深锁定标度塌缩（κ/ε=6,12,24）
    ax = axes[2]
    for k, col in [("6.0", "#2b6cb0"), ("12.0", "#2f855a"), ("24.0", "#c53030")]:
        ax.plot(p3_info["xs"], p3_info["curves"][k], "o-", ms=4, color=col, label=r"$\kappa_\phi/\epsilon_0=%d$" % int(float(k)))
    ax.set_xlabel(r"$x=\mu/\Delta_{\rm int}$")
    ax.set_ylabel(r"$E_N^{\min}$（bit）")
    ax.set_ylim(0.4, 1.7)
    ax.set_title(r"深锁定极限标度塌缩：横轴由 $\Delta_{\rm int}$ 归一（P3，最大差 %.4f）" % p3_info["collapse_max_diff"], fontsize=10)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(IMG, dpi=150)
    print("图已保存：%s" % IMG)


def main():
    results = {}
    info = {}
    results["P1"], info["P1"] = crit_P1()
    results["P2"], info["P2"] = crit_P2()
    results["P3"], info["P3"] = crit_P3()
    results["P4"], info["P4"] = crit_P4()
    results["P5"], info["P5"] = crit_P5()
    results["P6"], info["P6"] = crit_P6()
    results["P7"], info["P7"] = crit_P7()
    make_figure(info["P2"], info["P4"], info["P3"], info["P7"])
    npass = sum(1 for v in results.values() if v)
    # 代行裁决门（严格程度升级裁决，布尔值单列）：
    # P3-23「模式纠缠随尺度定量」由纲领层升级为「构造层 H_异类 模型内判据级定量函数」的裁决条件：
    # P1（对象类型与纠缠度量）至 P7 全部通过 -> 升级成立；非微扰渐近自由仍不随之关闭。
    d2159_upgrade = bool(npass == 7)
    print("=" * 72)
    print("第 2159 号汇总：判据 %d/7 通过 -> %s" % (npass, {k: ("通过" if v else "判否") for k, v in results.items()}))
    print("代行裁决门 D-2159（模式纠缠尺度定量在构造模型内升为判据级）：%s" % ("通过" if d2159_upgrade else "不执行升级"))
    with open("_p2159_results.json", "w", encoding="utf-8") as f:
        json.dump({"results": results, "info": info, "D2159_upgrade": d2159_upgrade}, f, ensure_ascii=False, indent=2, default=str)


if __name__ == "__main__":
    main()
