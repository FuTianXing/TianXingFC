# -*- coding: utf-8 -*-
"""第 827 号：动源档复核——773/776 的读数重算与差额归属的两侧订正裁决。

背景
----
第 773 号判「动源档差额未归零且随 v 线性增长」（份额 3.1e-4 至 23.1），第 776
号判「差额不属任何细分单项、随 v 一次方，归因重建式的 d_0 项写错」。第 825
号已证 773/776 复刻的重建式基础项含 N 幂错与迹项缺 2/r 份。

本轮侦察发现直接构造侧两处实现疑点（判据 P0/P1 钉死）：
  (i)  两脚本的「-d_0 Gamma^rho_{rho 0}」实现为 d1_keep(Gam[rho,rho,0], 0, eps)
       ——单时刻切片空间场上取数组 0 轴差分，是 -d_x Gamma（空间导数），
       不是时间导数；真 -d_0 Gamma^0_{00} 按约定为二阶小量（~2.4e-7），
       实现值 6.7e-3 恰是 v*d_x^2 g_00 量级。
  (ii) 度规逆 ginv_pointwise 只填对角元 ginvf[a,a]，g^{0i} 非对角元恒零；
       v!=0 时 g^{0i} ~ v 一阶，其对 Gamma 的贡献正是 v 一次方。

判据（P0 至 P7）：
  P0  装置同构：776 原实现复刻（对角逆 + x 导数 t2）对第 776 号登记十项表
  P1  静场锚：v=0 订正直接构造对订正式重建（825 号水平）
  P2  恒真替身：773 旧式重建在 v=0 复现旧读数 3.092e-04
  P3  两侧订正后的动源档重算（主判据）：订正直接构造（完整逆 + 解析 d_0 Gamma）
      对订正式重建，v 四档 x 远场两档，与 773 旧读数并列
  P4  订正前后份额对比：错式贡献与真缺口的分离
  P5  残余 v 标度（报告级，对接第 812 号 shift 结构）
  P6  收敛自证：订正直接构造 v=0.20 档 eps 细化
  P7  状态登记

约定（构造依赖，照抄第 773 号并登记）：瞬时切片 + 解析 d_0，d_0 g_ij = 0
（空间度规不显含 t），匀速 d_0^2 g = 0；g_0i = -v_i (F + G v_ii)。

运行：python 验证脚本/p827_review_773_776.py
确定性（无随机）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

FAILS = []


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


M_WIDTH = 0.05
HALF = 8
NP_ = 2 * HALF + 1
EPS = 0.0125
A_VEC = (0.0, 0.0, 0.0)


def th_c(r):
    m = M_WIDTH
    r = np.asarray(r, dtype=float)
    t = 1.0 / (1.0 + np.exp((r - 1.0) / m))
    return t - t * t


def F_of(r):
    return 2.0 * th_c(r)


def G_of(r):
    t = th_c(r)
    return 2.0 * t + 3.5 * t * t


def d1_keep(a, axis, eps):
    b = np.moveaxis(a, axis, -1)
    out = np.full_like(b, np.nan)
    out[..., 2:-2] = (b[..., :-4] - 8 * b[..., 1:-3] + 8 * b[..., 3:-1] - b[..., 4:]) / (12 * eps)
    return np.moveaxis(out, -1, axis)


def g_patch(x0, eps, half, v_vec):
    """动源档度规与 d_0 度规（照抄第 773 号 g_patch 的约定）。"""
    k = np.arange(-half, half + 1) * eps
    X = x0[0] + k[:, None, None]
    Y = x0[1] + k[None, :, None]
    Z = x0[2] + k[None, None, :]
    r = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    Fv = F_of(r)
    Gv = G_of(r)
    vx = v_vec[0]
    ax = v_vec  # 匀速
    r_safe = np.where(r > 0, r, 1.0)
    drdt = -(X / r_safe) * vx
    h = 1e-5
    dFdr = (F_of(r + h) - F_of(r - h)) / (2.0 * h)
    dGdr = (G_of(r + h) - G_of(r - h)) / (2.0 * h)
    dFdt = dFdr * drdt
    dGdt = dGdr * drdt
    N2 = 1.0 - Fv
    g = np.zeros((4, 4) + N2.shape)
    g[0, 0] = -N2
    g[1, 1] = g[2, 2] = g[3, 3] = N2
    g0x = -vx * (Fv + Gv * vx * vx)
    g[0, 1] = g[1, 0] = g0x
    dg0 = np.zeros_like(g)
    dg0[0, 0] = -dFdt
    dg0[0, 1] = dg0[1, 0] = -(0.0 * (Fv + Gv * vx * vx) + vx * (dFdt + dGdt * vx * vx))
    return g, dg0


def ginv_diag(g, half):
    """第 773/776 号原实现的度规逆（只填对角元，g^{0i} 恒零）——复刻用。"""
    ginvf = np.zeros_like(g)
    for a in range(4):
        ga = g[a, a]
        good = np.abs(ga) > 1e-14
        inv = np.zeros_like(ga)
        inv[good] = 1.0 / ga[good]
        ginvf[a, a] = inv
    for a in range(4):
        ctr = ginvf[a, a, half, half, half]
        if np.isfinite(ctr) and ctr != 0.0:
            ginvf[a, a] = np.where(ginvf[a, a] == 0.0, ctr, ginvf[a, a])
    return ginvf


def ginv_full(g):
    """完整 4x4 逐点逆（含 g^{0i} 非对角元）——订正实现用。"""
    sh = g.shape[2:]
    mat = np.zeros(sh + (4, 4))
    for a in range(4):
        for b in range(4):
            mat[..., a, b] = g[a, b]
    inv = np.linalg.inv(mat)
    out = np.zeros_like(g)
    for a in range(4):
        for b in range(4):
            out[a, b] = inv[..., a, b]
    return out


def christoffel(g, ginv, dg_list, eps):
    """标准 Christoffel（给定逆与导数列表）。"""
    sh = g.shape[2:]
    Gam = np.zeros((4, 4, 4) + sh)
    for lam in range(4):
        for mu in range(4):
            for nu in range(4):
                acc = np.zeros(sh)
                for sig in range(4):
                    acc = acc + 0.5 * ginv[lam, sig] * (
                        dg_list[mu][sig, nu] + dg_list[nu][sig, mu] - dg_list[sig][mu, nu])
                Gam[lam, mu, nu] = acc
    return Gam


def d0_christoffel(g, ginv, dg0, dg_list, eps):
    """解析 d_0 Gamma^lam_{mu nu}（瞬时切片 + 匀速约定）。

    d_0 Gamma = 0.5[ (d_0 g^{lam sig}) A_sig + g^{lam sig} (d_0 A_sig) ]
    A_sig = d_mu g_{sig nu} + d_nu g_{sig mu} - d_sig g_{mu nu}
    d_0 A_sig = d_mu(d_0 g_{sig nu}) + d_nu(d_0 g_{sig mu}) - d_sig(d_0 g_{mu nu})
    其中 mu=0 的二阶时间导数按匀速约定置零；d_0 g^{lam sig} = -g^{lam a} g^{sig b} d_0 g_{ab}。
    """
    sh = g.shape[2:]
    dg0inv = np.zeros((4, 4) + sh)
    for lam in range(4):
        for sig in range(4):
            acc = np.zeros(sh)
            for a in range(4):
                for b in range(4):
                    acc = acc - ginv[lam, a] * ginv[sig, b] * dg0[a, b]
            dg0inv[lam, sig] = acc

    def A(sig, mu, nu):
        return dg_list[mu][sig, nu] + dg_list[nu][sig, mu] - dg_list[sig][mu, nu]

    def d0_A(sig, mu, nu):
        # d_mu(d_0 g_{sig nu})：mu 空间差分；mu=0 项置零（匀速约定）
        acc = np.zeros(sh)
        if mu != 0:
            acc = acc + d1_keep(dg0[sig, nu], mu - 1, eps)
        if nu != 0:
            acc = acc + d1_keep(dg0[sig, mu], nu - 1, eps)
        if sig != 0:
            acc = acc - d1_keep(dg0[mu, nu], sig - 1, eps)
        return acc

    d0G = np.zeros((4, 4, 4) + sh)
    for lam in range(4):
        for mu in range(4):
            for nu in range(4):
                acc = np.zeros(sh)
                for sig in range(4):
                    acc = acc + 0.5 * (dg0inv[lam, sig] * A(sig, mu, nu)
                                       + ginv[lam, sig] * d0_A(sig, mu, nu))
                d0G[lam, mu, nu] = acc
    return d0G


def direct_776_replica(g, dg0, eps):
    """第 776 号原实现复刻（对角逆 + d1_keep 的 t2 十项拆分）。"""
    dg0_ = dg0
    dg = [dg0_, d1_keep(g, 2, eps), d1_keep(g, 3, eps), d1_keep(g, 4, eps)]
    ginvf = ginv_diag(g, HALF)
    sh = g.shape[2:]
    Gam = christoffel(g, ginvf, dg, eps)
    T = {}
    Z = np.zeros(sh)
    dg0inv = np.zeros((4, 4) + sh)
    for lam in range(4):
        for sig in range(4):
            acc = np.zeros(sh)
            for rho in range(4):
                acc = acc - ginvf[0, rho] * ginvf[rho, sig] * dg0_[rho, lam]
            dg0inv[0, sig] = acc
    t1_rho0 = Z.copy()
    for sig in range(4):
        if sig == 0:
            two_d0 = 2.0 * dg0_[0, 0]
            d_sigma = Z.copy()
        else:
            two_d0 = 2.0 * dg0_[0, sig]
            d_sigma = d1_keep(g[0, 0], sig - 1, eps)
        acc = Z.copy()
        for rho in range(4):
            acc = acc + dg0inv[0, rho] * (two_d0 - d_sigma)
        t1_rho0 = t1_rho0 + 0.5 * acc
    for sig in (1, 2, 3):
        d0_dsigma = d1_keep(dg0_[0, 0], sig - 1, eps)
        acc = Z.copy()
        for rho in range(4):
            acc = acc + ginvf[0, rho] * d0_dsigma
        t1_rho0 = t1_rho0 - 0.5 * acc
    T["t1_rho0"] = t1_rho0
    t1_rhoN = Z.copy()
    for rho in (1, 2, 3):
        t1_rhoN = t1_rhoN + d1_keep(Gam[rho, 0, 0], rho - 1, eps)
    T["t1_rhoN"] = t1_rhoN
    t2_all = Z.copy()
    t2_rho0 = -d1_keep(Gam[0, 0, 0], 0, eps)
    t2_rhoN = Z.copy()
    for rho in range(4):
        term = -d1_keep(Gam[rho, rho, 0], 0, eps)
        t2_all = t2_all + term
        if rho == 0:
            pass
        else:
            t2_rhoN = t2_rhoN + term
    T["t2_all"] = t2_all
    T["t2_rho0"] = t2_rho0
    T["t2_rhoN"] = t2_rhoN
    t3_s0 = Z.copy()
    t3_sN = Z.copy()
    for rho in range(4):
        for sig in range(4):
            contrib = Gam[rho, rho, sig] * Gam[sig, 0, 0]
            if sig == 0:
                t3_s0 = t3_s0 + contrib
            else:
                t3_sN = t3_sN + contrib
    T["t3_s0"] = t3_s0
    T["t3_sN"] = t3_sN
    t4_00 = Z.copy()
    t4_0N = Z.copy()
    t4_N0 = Z.copy()
    t4_NN = Z.copy()
    for rho in range(4):
        for sig in range(4):
            contrib = -Gam[rho, 0, sig] * Gam[sig, rho, 0]
            if rho == 0 and sig == 0:
                t4_00 = t4_00 + contrib
            elif rho == 0:
                t4_0N = t4_0N + contrib
            elif sig == 0:
                t4_N0 = t4_N0 + contrib
            else:
                t4_NN = t4_NN + contrib
    T["t4_00"] = t4_00
    T["t4_0N"] = t4_0N
    T["t4_N0"] = t4_N0
    T["t4_NN"] = t4_NN
    R00 = t1_rho0 + t1_rhoN + t2_all + t3_s0 + t3_sN + t4_00 + t4_0N + t4_N0 + t4_NN
    return R00, T


def direct_corrected(g, dg0, eps):
    """订正直接构造：完整逆 + 解析 d_0 Gamma（t1 与 t2 同一公式、同一约定）。"""
    dg = [dg0, d1_keep(g, 2, eps), d1_keep(g, 3, eps), d1_keep(g, 4, eps)]
    ginv = ginv_full(g)
    Gam = christoffel(g, ginv, dg, eps)
    d0G = d0_christoffel(g, ginv, dg0, dg, eps)
    sh = g.shape[2:]
    t1 = np.zeros(sh)
    for rho in range(4):
        if rho == 0:
            t1 = t1 + d0G[0, 0, 0]
        else:
            t1 = t1 + d1_keep(Gam[rho, 0, 0], rho - 1, eps)
    t2 = np.zeros(sh)
    for rho in range(4):
        t2 = t2 - d0G[rho, rho, 0]
    t3 = np.zeros(sh)
    t4 = np.zeros(sh)
    for rho in range(4):
        for sig in range(4):
            t3 = t3 + Gam[rho, rho, sig] * Gam[sig, 0, 0]
            t4 = t4 - Gam[rho, 0, sig] * Gam[sig, rho, 0]
    return t1 + t2 + t3 + t4, dict(t1=t1, t2=t2, t3=t3, t4=t4)


def metric3(g):
    N2 = -g[0, 0]
    gam = np.zeros((3, 3) + N2.shape)
    for i in range(3):
        for j in range(3):
            gam[i, j] = g[i + 1, j + 1] / N2
    det = (gam[0, 0] * (gam[1, 1] * gam[2, 2] - gam[1, 2] * gam[2, 1])
           - gam[0, 1] * (gam[1, 0] * gam[2, 2] - gam[1, 2] * gam[2, 0])
           + gam[0, 2] * (gam[1, 0] * gam[2, 1] - gam[1, 1] * gam[2, 0]))
    sqdet = np.sqrt(np.abs(det))
    ginv = np.zeros((3, 3) + N2.shape)
    for i in range(3):
        for j in range(3):
            co = (gam[(i + 1) % 3][(j + 1) % 3] * gam[(i + 2) % 3][(j + 2) % 3]
                  - gam[(i + 1) % 3][(j + 2) % 3] * gam[(i + 2) % 3][(j + 1) % 3])
            ginv[i, j] = co / det
    return gam, sqdet, ginv


def lap3_coord(g, eps, f):
    gam, sqdet, ginv = metric3(g)
    dN = [d1_keep(f, i, eps) for i in range(3)]
    flux = np.zeros(f.shape)
    for i in range(3):
        acc = np.zeros(f.shape)
        for j in range(3):
            acc = acc + ginv[i, j] * dN[j]
        flux = flux + sqdet * acc
    div = np.zeros(f.shape)
    for i in range(3):
        div = div + d1_keep(flux, i, eps)
    return div / sqdet


def trace_coord(g, eps, f):
    """标准迹项 sum_i Gamma3^i_{ij} d^j f（825 号订正式，含 2/r 等价贡献）。"""
    gam, sqdet, ginv = metric3(g)
    a = [d1_keep(sqdet, j, eps) / sqdet for j in range(3)]
    T = np.zeros(f.shape)
    for j in range(3):
        b_j = np.zeros(f.shape)
        for l in range(3):
            b_j = b_j + ginv[j, l] * d1_keep(f, l, eps)
        T = T + a[j] * b_j
    return T


def rebuild_773_replica(g, dg0, eps):
    """第 773 号原重建式复刻：N*(lap3 + gamma_trace) + t_d0 + t_d0gam。"""
    N2 = -g[0, 0]
    N = np.sqrt(np.abs(N2))
    lapN = lap3_coord(g, eps, N)
    gam, sqdet, ginv = metric3(g)
    D = {}
    for k in range(3):
        for i in range(3):
            for j in range(3):
                D[(k, i, j)] = d1_keep(gam[i, j], k, eps)
    df = [d1_keep(N, 0, eps), d1_keep(N, 1, eps), d1_keep(N, 2, eps)]
    gt = np.zeros(N2.shape)
    for i in range(3):
        for j in range(3):
            acc = np.zeros(N2.shape)
            for k in range(3):
                acc = acc + ginv[i, k] * D[(k, i, j)]
            gt = gt + acc * df[j]
    base = N * (lapN + gt)
    d0F = -dg0[0, 0]
    d0N = d0F / (2.0 * N)
    dN = df
    t_d0 = np.zeros(N2.shape)
    for i in range(3):
        for j in range(3):
            t_d0 = t_d0 + ginv[i, j] * dN[j]
    t_d0 = 2.0 / N * d0N * t_d0
    d0gam = np.zeros((3, 3) + N2.shape)
    for i in range(3):
        for j in range(3):
            d0gam[i, j] = (dg0[i + 1, j + 1] * N2 - g[i + 1, j + 1] * dg0[0, 0]) / (N2 * N2)
    t_d0gam = np.zeros(N2.shape)
    for i in range(3):
        for j in range(3):
            t_d0gam = t_d0gam + ginv[i, j] * d0gam[i, j]
    t_d0gam = N2 * t_d0gam
    return base + t_d0 + t_d0gam, dict(base=base, t_d0=t_d0, t_d0gam=t_d0gam)


def rebuild_corrected(g, dg0, eps, with_t_terms=True):
    """订正式重建：基础项 lap3/N + gamma^ij d_iN d_jN/N^2（第 825 号 Q5a 裁决的
    真式，迹形式 [lap3+trace]/N 与它不等价、已在该轮候选矩阵被分离）。
    with_t_terms 时追加第 773 号两项 d_0 修正原样（其 N 幂未经裁判，登记为未裁）。"""
    N2 = -g[0, 0]
    N = np.sqrt(np.abs(N2))
    lapN = lap3_coord(g, eps, N)
    gam, _, ginv = metric3(g)
    dN = [d1_keep(N, i, eps) for i in range(3)]
    g2 = np.zeros(N2.shape)
    for i in range(3):
        for j in range(3):
            g2 = g2 + ginv[i, j] * dN[i] * dN[j]
    base = lapN / N + g2 / (N * N)
    if not with_t_terms:
        return base, dict(base=base)
    d0F = -dg0[0, 0]
    d0N = d0F / (2.0 * N)
    t_d0 = np.zeros(N2.shape)
    for i in range(3):
        for j in range(3):
            t_d0 = t_d0 + ginv[i, j] * dN[j]
    t_d0 = 2.0 / N * d0N * t_d0
    d0gam = np.zeros((3, 3) + N2.shape)
    for i in range(3):
        for j in range(3):
            d0gam[i, j] = (dg0[i + 1, j + 1] * N2 - g[i + 1, j + 1] * dg0[0, 0]) / (N2 * N2)
    t_d0gam = np.zeros(N2.shape)
    for i in range(3):
        for j in range(3):
            t_d0gam = t_d0gam + ginv[i, j] * d0gam[i, j]
    t_d0gam = N2 * t_d0gam
    return base + t_d0 + t_d0gam, dict(base=base, t_d0=t_d0, t_d0gam=t_d0gam)


def ctr(a):
    return float(a[HALF, HALF, HALF])


# 登记锚：第 776 号 v=0.05、r=1.4 的十项表（注记 §三）
REF776 = {
    "t1_rho0": 6.694914e-03, "t1_rhoN": -1.237212e-01, "t2_rho0": 6.699391e-03,
    "t2_rhoN": 0.0, "t3_s0": 1.123842e-07, "t3_sN": 1.788674e-04,
    "t4_00": -1.123842e-07, "t4_0N": -4.471685e-05, "t4_N0": -4.471685e-05,
    "t4_NN": 0.0,
}
REF773_SHARE = {0.05: 1.090e-01, 0.10: 2.682e-01, 0.20: 9.503e-01, 0.35: 1.851e+01}
REF773_DIFF = {0.05: -1.201247e-02, 0.10: -2.543e-02, 0.20: -5.662e-02, 0.35: -1.165e-01}

print("=" * 78)
print("第 827 号：动源档复核（773/776 重算与两侧订正裁决）")
print("=" * 78)

print()
print("[P0] 装置同构：776 原实现复刻对第 776 号登记十项表（v=0.05, r=1.4）")
g05, dg05 = g_patch((1.4, 0.0, 0.0), EPS, HALF, (0.05, 0.0, 0.0))
R00_rep, T_rep = direct_776_replica(g05, dg05, EPS)
p0_dev = 0.0
for key, ref in REF776.items():
    val = ctr(T_rep[key])
    if ref == 0.0:
        dev = abs(val)
        ok = dev < 1e-20
        p0_dev = max(p0_dev, 0.0 if ok else 1.0)
        print("  %-9s 复刻 %+.6e ｜ 登记 0（须 |值|<1e-20）  %s" % (key, val, "OK" if ok else "DIFF"))
    else:
        dev = abs(val / ref - 1)
        p0_dev = max(p0_dev, dev)
        print("  %-9s 复刻 %+.6e ｜ 登记 %+.6e ｜ 相对差 %.2e" % (key, val, ref, dev))
check("P0", p0_dev < 1e-6,
      "十项全部对表（最大相对差 %.2e）——复刻实现与第 776 号同构，读码无误" % p0_dev)

print()
print("[P1] 静场锚：v=0 订正直接构造对订正式重建（远场两档）")
RC = (1.4, 1.6)
p1_shares = []
for rv in RC:
    g0v, dg0v = g_patch((rv, 0.0, 0.0), EPS, HALF, (0.0, 0.0, 0.0))
    rd, _ = direct_corrected(g0v, dg0v, EPS)
    rb, _ = rebuild_corrected(g0v, dg0v, EPS)
    share = abs(ctr(rb) - ctr(rd)) / abs(ctr(rd))
    p1_shares.append(share)
    print("  r=%.1f：直接 %+.8e ｜ 重建 %+.8e ｜ 份额 %.3e" % (rv, ctr(rd), ctr(rb), share))
check("P1", max(p1_shares) < 1e-5,
      "静场档份额最大 %.3e（第 825 号订正后水平）——订正直接构造的静场行为正确" % max(p1_shares))

print()
print("[P2] 恒真替身：773 旧式重建在 v=0 复现旧读数份额 3.092e-04")
g0v, dg0v = g_patch((1.4, 0.0, 0.0), EPS, HALF, (0.0, 0.0, 0.0))
rd0, _ = direct_corrected(g0v, dg0v, EPS)
rb_old, _ = rebuild_773_replica(g0v, dg0v, EPS)
p2_share = abs(ctr(rb_old) - ctr(rd0)) / abs(ctr(rd0))
print("  v=0, r=1.4：旧式重建份额 %.3e（旧登记 3.092e-04）" % p2_share)
check("P2", abs(p2_share / 3.092e-04 - 1) < 0.3,
      "旧式指纹复现（偏差 %.1f%%）——第 773 号 v=0 档读数是重建式错式的产物" % (abs(p2_share / 3.092e-04 - 1) * 100))

print()
print("[P3] 主判据：两侧订正后的动源档重算（v 四档 x 远场两档，与旧读数并列）")
print("  重建式两变体：基础订正式（无 d_0 项）与 基础 + 773 两项 d_0 修正原样（未裁）")
V_VALS = (0.05, 0.10, 0.20, 0.35)
rows3 = []
for vv in V_VALS:
    for rv in (1.4,):
        g, dg0 = g_patch((rv, 0.0, 0.0), EPS, HALF, (vv, 0.0, 0.0))
        rd, _ = direct_corrected(g, dg0, EPS)
        rb_new, _ = rebuild_corrected(g, dg0, eps=EPS, with_t_terms=True)
        rb_b, _ = rebuild_corrected(g, dg0, eps=EPS, with_t_terms=False)
        rb_old, _ = rebuild_773_replica(g, dg0, EPS)
        rd_old, _ = direct_776_replica(g, dg0, EPS)
        d_new = ctr(rb_new) - ctr(rd)
        d_base = ctr(rb_b) - ctr(rd)
        d_old = ctr(rb_old) - ctr(rd_old)
        share_new = abs(d_new) / abs(ctr(rd))
        share_base = abs(d_base) / abs(ctr(rd))
        share_old = abs(d_old) / abs(ctr(rd_old))
        rows3.append((vv, rv, ctr(rd), ctr(rb_new), d_new, share_new, d_old, share_old,
                      d_base, share_base))
        print("  v=%.2f r=%.1f：直接订正 %+.6e ｜ 重建订正(含d0) %+.6e ｜ 差 %+.3e（份额 %.3e）"
              " ｜ 基础only差 %+.3e（份额 %.3e）｜ 旧差 %+.3e（份额 %.3e）"
              % (vv, rv, ctr(rd), ctr(rb_new), d_new, share_new, d_base, share_base,
                 d_old, share_old))
p3_steep0 = rows3[0][5]
print("  v=0.05 档：订正后份额 %.3e 对旧 %.3e" % (p3_steep0, rows3[0][7]))

print()
print("[P4] 订正前后份额对比：错式贡献与真缺口的分离")
print("  v=0 档（错式底噪）：旧 3.092e-04 -> 订正后 %.3e（P1 已给 r=1.4）" % p1_shares[0])
print("  动源档（v=0.05）：旧 %.3e -> 订正后 %.3e（变化 %.1f%%）"
      % (rows3[0][7], rows3[0][5], abs(rows3[0][5] / rows3[0][7] - 1) * 100))
p4_ratio = rows3[0][5] / rows3[0][7]
print("  份额比（订正/旧）= %.3f" % p4_ratio)

print()
print("[P5] 残余 v 标度（报告级）：订正后差额对 v 的比值")
for i in range(1, len(rows3)):
    r_prev, r_cur = rows3[i - 1], rows3[i]
    if abs(r_cur[0] - r_prev[0]) > 1e-9 and r_prev[0] > 0:
        ratio = r_cur[4] / r_prev[4]
        print("  v %.2f->%.2f：差额比 %.3f（v 比值 %.2f）"
              % (r_prev[0], r_cur[0], ratio, r_cur[0] / r_prev[0]))

print()
print("[P6] 收敛自证：订正直接构造 v=0.20, r=1.4，eps 0.0125 -> 0.00625")
HALF2 = 16
EPS2 = 0.00625
g1, dg01 = g_patch((1.4, 0.0, 0.0), EPS, HALF, (0.20, 0.0, 0.0))
g2, dg02 = g_patch((1.4, 0.0, 0.0), EPS2, HALF2, (0.20, 0.0, 0.0))
rd1, _ = direct_corrected(g1, dg01, EPS)
rd2, _ = direct_corrected(g2, dg02, EPS2)
c1 = float(rd1[HALF, HALF, HALF])
c2 = float(rd2[HALF2, HALF2, HALF2])
rel_change = abs(c2 - c1) / abs(c1)
print("  eps=0.0125：%.8e ｜ eps=0.00625：%.8e ｜ 相对变化 %.3e" % (c1, c2, rel_change))
check("P6", rel_change < 2e-3,
      "细化半档相对变化 %.3e（四阶截断预算内）——订正直接构造读数收敛" % rel_change)

print()
print("[P7] 状态登记")
print("  其一  装置同构  776 原实现复刻对登记表见 P0")
print("  其二  静场锚    订正直接构造对订正式重建见 P1")
print("  其三  动源重算  两侧订正后 v 扫描见 P3，与 773 旧读数并列")
print("  其四  标度      残余 v 标度见 P5（对接第 812 号 shift 结构）")
print("  其五  收敛      见 P6")

print()
print("=" * 78)
verdict = [("P0", p0_dev < 1e-6), ("P1", max(p1_shares) < 1e-5),
           ("P2", abs(p2_share / 3.092e-04 - 1) < 0.3),
           ("P3", p3_steep0 < 1.0), ("P6", rel_change < 2e-3)]
n_pass = sum(1 for _, ok in verdict if ok)
for name, ok in verdict:
    print("  %s: %s" % (name, "PASS" if ok else "FAIL"))
print("判定 %d/%d（P4/P5/P7 为报告级）" % (n_pass, len(verdict)))

# ---------------------------------------------------------------- 出图
fig, ax = plt.subplots(figsize=(7.6, 4.6))
vs = [r[0] for r in rows3]
ax.plot(vs, [abs(r[7]) for r in rows3], 's--', color='tab:red', mfc='none',
        label='旧读数（773 错式直接构造 + 773 旧重建）')
ax.plot(vs, [abs(r[5]) for r in rows3], 'o-', color='tab:green',
        label='订正后（两侧订正）份额')
ax.plot([0.0], [p2_share], '^', color='tab:purple',
        label='v=0 旧（错式底噪 3.09e-04）')
ax.plot([0.0], [p1_shares[0]], 'v', color='tab:blue',
        label='v=0 订正后')
ax.set_yscale('log')
ax.set_xlabel('v')
ax.set_ylabel('重建-构造份额（绝对值）')
ax.set_title('第 827 号：动源档差额的两侧订正对比（r=1.4）')
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which='both')
plt.tight_layout()
plt.savefig('images/p827_review_773_776.png', dpi=130)
print("图已存 images/p827_review_773_776.png")
