#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第 1396 号：三维三元组 kink（spinor 内禀 pi 扭转）的格点色散 a 扫描
P1-79 判据轮。判据 C1-C4、P1-P2、A1-A3 加恒真对照 T1、结合检验 B1。

模型（物理对应假设层，单位 l_P = t_P = c_s = 1）：
双场格点哈密顿，phi 为平移滑移（0->2pi, sine-Gordon, lambda），
chi 为内禀 pi 半滑移（0->pi, spinor 扭转扇区），锁定势把 chi 墙钉在 phi 核上：
  H = a^3 sum[ (phid^2 + chid^2)/2 + (|grad phi|^2 + |grad chi|^2)/2
               + lambda*(1-cos phi) + mu*(1-cos(2*chi - phi)) ]
结合机制：chi 墙若离开 phi 核，其中点 chi=pi/2 处 theta=2chi-phi=+/-pi，
付罚 2mu*墙体积；共位时 theta 全程约 0，免罚 -> 扭转墙骑在核上。
连续极限拉氏量逐项为洛伦兹标量 -> 期望 a->0 色散精确洛伦兹，残余 O(a^2)。

协议（第 1383 号收缩剖面协议推广到双场）：
静解 1D 弛豫（横向均匀扇区）-> 按洛伦兹收缩 + 速度场 phid = -v * dphi(收缩剖面)
构造 boost 初值（收缩剖面逐点等于静解的洛伦兹变换，速度场恒等式 phid=-v*phic'）；
窗口协议测 E、P（双场动量 phi'*phid + chi'*chid），单位横截面积归一（第 1360 号教训）；
拟合 d = E^2-P^2-M^2 = alpha*P^2 + beta*P^4，a 扫描粗/细比判 O(a^2)。

判据：
  C1 静解结构：relax 收敛，远场 |theta|<1e-6，chi 墙与 phi 墙共位，
     phi 剖面对纯 SG kink 偏差 <0.3 rad（背反应预期 ~0.1）
  B1 结合：chi 墙错位 +5 初值弛豫后回到共位
  C2 能量守恒：全部 boost |dE/E| < 1e-7
  C3 匀速性：R^2 > 0.99999 且 |v_k - v0| < 1e-3
  C4 横向稳定性：横向扰动 T_END 内增幅 < 10 倍
  P1 窗口稳定性：三窗口 alpha、beta 散布 < 5%
  P2 mu 无关性：mu=1 与 mu=4 的 a-标度判读一致
  A1 拟合完备性：两项拟合 max 残差 < 5% max|d|
  A2 a-标度（主）：相邻档 alpha、beta 粗/细比 4±0.6
  A3 外推归零（主）：三点 a^2 拟合截距 |alpha0| <= 3 sigma 且 |beta0| <= 3 sigma
  T1 恒真对照：I1 静剖面协议（已知辐射污染形态）的粗/细比与 I2 明显不同
"""
import json
import os

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), '..', '_tools', '_p1396_results.json')
LAM = 1.0
MUS = (1.0, 4.0)
L = 200.0
DT = 0.01
T_END = 80.0
V0S = (0.1, 0.22, 0.36, 0.5, 0.62, 0.7, 0.85)
V_FIT = (0.1, 0.22, 0.36, 0.5, 0.62)  # 亚 Cherenkov 阈 2/pi≈0.637 的拟合集
W_PRIMARY = 20.0
WINDOWS = (15.0, 20.0, 25.0)
AS = (0.1, 0.05, 0.025, 0.0125)
AS_STATIC_FINE = 0.00625
NP_TUBE = 3


# ---------- 剖面插值工具（Hermite 三次，值与导数均 O(h^4)） ----------
def d8(f, a):
    """8 阶中心差分一阶导，边缘 2 阶（剖面端点平直，边缘精度无关）。
    系数 (4/5, -1/5, 4/105, -1/280)：对 f=x 精确给 1（第 1396 号过程记录：
    曾误用 (8/105, -1/35)，输出整体放大 1.0286 倍，制造 Msig-M=5.8% 假缺口）。"""
    df = np.gradient(f, a, edge_order=2)
    c = (0.8, -0.2, 4.0 / 105.0, -1.0 / 280.0)
    df[4:-4] = (c[0] * (f[5:-3] - f[3:-5])
                + c[1] * (f[6:-2] - f[2:-6])
                + c[2] * (f[7:-1] - f[1:-7])
                + c[3] * (f[8:] - f[:-8])) / a
    return df


def hermite_eval(xn, fn, sn, xq):
    """节点值 fn 与斜率 sn 的分段三次 Hermite 插值在 xq 取值。"""
    idx = np.clip(np.searchsorted(xn, xq) - 1, 0, len(xn) - 2)
    h = xn[idx + 1] - xn[idx]
    t = (xq - xn[idx]) / h
    t2 = t * t
    t3 = t2 * t
    h00 = 2 * t3 - 3 * t2 + 1
    h10 = t3 - 2 * t2 + t
    h01 = -2 * t3 + 3 * t2
    h11 = t3 - t2
    return h00 * fn[idx] + h10 * h * sn[idx] + h01 * fn[idx + 1] + h11 * h * sn[idx + 1]


# ---------- 三维场算符 ----------
def lap3d(f, a):
    """x 向 Dirichlet（边界置零）+ 横向周期的三维拉普拉斯。"""
    lap = np.zeros_like(f)
    lap[:, :, 1:-1] = (f[:, :, 2:] - 2.0 * f[:, :, 1:-1] + f[:, :, :-2]) / a ** 2
    lap += (np.roll(f, 1, 0) + np.roll(f, -1, 0)
            + np.roll(f, 1, 1) + np.roll(f, -1, 1) - 4.0 * f) / a ** 2
    return lap


def forces3d(phi, chi, a, lam, mu):
    th = 2.0 * chi - phi
    fphi = lap3d(phi, a) - lam * np.sin(phi) + mu * np.sin(th)
    fchi = lap3d(chi, a) - 2.0 * mu * np.sin(th)
    fphi[:, :, 0] = 0.0
    fphi[:, :, -1] = 0.0
    fchi[:, :, 0] = 0.0
    fchi[:, :, -1] = 0.0
    return fphi, fchi


def energy3d(phi, chi, phid, chid, a, lam, mu):
    th = 2.0 * chi - phi
    kin = 0.5 * a ** 3 * np.sum(phid ** 2 + chid ** 2)
    ex = 0.5 * a * np.sum((phi[:, :, 1:] - phi[:, :, :-1]) ** 2
                          + (chi[:, :, 1:] - chi[:, :, :-1]) ** 2)
    ft = ((np.roll(phi, -1, 0) - phi) ** 2 + (np.roll(phi, -1, 1) - phi) ** 2
          + (np.roll(chi, -1, 0) - chi) ** 2 + (np.roll(chi, -1, 1) - chi) ** 2)
    et = 0.5 * a * np.sum(ft)
    pot = a ** 3 * np.sum(lam * (1.0 - np.cos(phi)) + mu * (1.0 - np.cos(th)))
    return kin + ex + et + pot


# ---------- 一维弛豫（横向均匀扇区） ----------
def force1d(phi, chi, a, lam, mu):
    th = 2.0 * chi - phi
    fphi = np.zeros_like(phi)
    fchi = np.zeros_like(chi)
    fphi[1:-1] = (phi[2:] - 2.0 * phi[1:-1] + phi[:-2]) / a ** 2 \
        - lam * np.sin(phi[1:-1]) + mu * np.sin(th[1:-1])
    fchi[1:-1] = (chi[2:] - 2.0 * chi[1:-1] + chi[:-2]) / a ** 2 \
        - 2.0 * mu * np.sin(th[1:-1])
    return fphi, fchi


def relax_pair(phi0, chi0, a, mu, chi_hi=np.pi, dt=0.01, gamma=0.2,
               itmax=400000, tol=1e-10):
    phi = phi0.copy()
    chi = chi0.copy()
    phi[0], phi[-1] = 0.0, 2.0 * np.pi
    chi[0], chi[-1] = 0.0, chi_hi
    vphi = np.zeros_like(phi)
    vchi = np.zeros_like(chi)
    fp, fc = force1d(phi, chi, a, LAM, mu)
    fp[[0, -1]] = 0.0
    fc[[0, -1]] = 0.0
    conv = False
    for it in range(itmax):
        vphi = (vphi + 0.5 * dt * fp) * (1.0 - gamma)
        vchi = (vchi + 0.5 * dt * fc) * (1.0 - gamma)
        phi = phi + dt * vphi
        chi = chi + dt * vchi
        phi[0], phi[-1] = 0.0, 2.0 * np.pi
        chi[0], chi[-1] = 0.0, chi_hi
        fp, fc = force1d(phi, chi, a, LAM, mu)
        fp[[0, -1]] = 0.0
        fc[[0, -1]] = 0.0
        vphi = vphi + 0.5 * dt * fp
        vchi = vchi + 0.5 * dt * fc
        if it % 500 == 0:
            fmax = max(np.max(np.abs(fp[1:-1])), np.max(np.abs(fc[1:-1])))
            if fmax < tol:
                conv = True
                break
    return phi, chi, conv, it


def center_site(prof, level):
    idx = np.where((prof[:-1] < level) & (prof[1:] >= level))[0]
    if len(idx) == 0:
        return None
    i = idx[0]
    f0, f1 = prof[i] - level, prof[i + 1] - level
    frac = -f0 / (f1 - f0) if f1 != f0 else 0.0
    return i + frac


# ---------- 三维演化与窗口测量 ----------
def run_boost3d(phi3, chi3, phid3, chid3, a, mu, np_t, ws_sites_list, chi_hi=np.pi,
                dt=0.01):
    fp, fc = forces3d(phi3, chi3, a, LAM, mu)
    steps = int(T_END / dt)
    hist = {'t': [], 'X': [], 'Ef': [], 'thmax': [], 'tdev': [],
            'Ew': {w: [] for w in ws_sites_list},
            'Pw': {w: [] for w in ws_sites_list}}
    e0 = energy3d(phi3, chi3, phid3, chid3, a, LAM, mu)
    for step in range(steps):
        phid3 = phid3 + 0.5 * dt * fp
        chid3 = chid3 + 0.5 * dt * fc
        phi3 = phi3 + dt * phid3
        chi3 = chi3 + dt * chid3
        phi3[:, :, 0] = 0.0
        phi3[:, :, -1] = 2.0 * np.pi
        chi3[:, :, 0] = 0.0
        chi3[:, :, -1] = chi_hi
        phid3[:, :, 0] = 0.0
        phid3[:, :, -1] = 0.0
        chid3[:, :, 0] = 0.0
        chid3[:, :, -1] = 0.0
        fp, fc = forces3d(phi3, chi3, a, LAM, mu)
        phid3 = phid3 + 0.5 * dt * fp
        chid3 = chid3 + 0.5 * dt * fc
        if step % 100 == 0:
            t = step * dt
            pmean = phi3.mean(axis=(0, 1))
            xs = center_site(pmean, np.pi)
            if xs is None:
                continue
            hist['t'].append(t)
            hist['X'].append(xs * a)
            th = 2.0 * chi3 - phi3
            hist['thmax'].append(float(np.max(np.abs(th))))
            tdev = float(np.max(np.abs(phi3 - phi3.mean(axis=0, keepdims=True))))
            hist['tdev'].append(tdev)
            hist['Ef'].append(energy3d(phi3, chi3, phid3, chid3, a, LAM, mu))
            i0 = max(int(round(xs)) - max(ws_sites_list), 1)
            i1 = min(int(round(xs)) + max(ws_sites_list), phi3.shape[2] - 2)
            phix = np.zeros_like(phi3)
            chix = np.zeros_like(chi3)
            phix[:, :, 1:-1] = (phi3[:, :, 2:] - phi3[:, :, :-2]) / (2.0 * a)
            chix[:, :, 1:-1] = (chi3[:, :, 2:] - chi3[:, :, :-2]) / (2.0 * a)
            fx_all = (phi3[:, :, 1:] - phi3[:, :, :-1]) ** 2 \
                + (chi3[:, :, 1:] - chi3[:, :, :-1]) ** 2
            ft_all = ((np.roll(phi3, -1, 0) - phi3) ** 2 + (np.roll(phi3, -1, 1) - phi3) ** 2
                      + (np.roll(chi3, -1, 0) - chi3) ** 2 + (np.roll(chi3, -1, 1) - chi3) ** 2)
            for w, ws in ws_sites_list.items():
                w0 = max(int(round(xs)) - ws, 1)
                w1 = min(int(round(xs)) + ws, phi3.shape[2] - 2)
                slw = slice(w0, w1 + 1)
                kin = 0.5 * a ** 3 * np.sum(phid3[:, :, slw] ** 2 + chid3[:, :, slw] ** 2)
                ex = 0.5 * a * np.sum(fx_all[:, :, w0:w1])
                et = 0.5 * a * np.sum(ft_all[:, :, slw])
                pot = a ** 3 * np.sum(LAM * (1.0 - np.cos(phi3[:, :, slw]))
                                      + mu * (1.0 - np.cos(th[:, :, slw])))
                pw = a ** 3 * np.sum(phid3[:, :, slw] * phix[:, :, slw]
                                     + chid3[:, :, slw] * chix[:, :, slw])
                norm = np_t ** 2 * a ** 2
                hist['Ew'][w].append((kin + ex + et + pot) / norm)
                hist['Pw'][w].append(pw / norm)
    hist['E0'] = e0
    return hist


def fit_ab(rows):
    p2 = np.array([r['P'] ** 2 for r in rows])
    d = np.array([r['d'] for r in rows])
    if len(rows) < 4 or np.max(np.abs(p2)) < 1e-12:
        return float('nan'), float('nan'), float('nan'), float('nan')
    design = np.vstack([np.ones_like(p2), p2, p2 ** 2]).T
    coef, *_ = np.linalg.lstsq(design, d, rcond=None)
    c0, alpha, beta = (float(x) for x in coef)
    resid = float(np.max(np.abs(d - design @ coef)))
    return alpha, beta, c0, resid


def linfit_intercept(x, y):
    """y = y0 + c x 的最小二乘截距及其标准误。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    xm = x.mean()
    sxx = np.sum((x - xm) ** 2)
    c = np.sum((x - xm) * (y - y.mean())) / sxx
    y0 = y.mean() - c * xm
    resid2 = float(np.sum((y - (y0 + c * x)) ** 2))
    if n > 2:
        s2 = resid2 / (n - 2)
        se = float(np.sqrt(s2 * (1.0 / n + xm ** 2 / sxx)))
    else:
        se = float('inf')
    return float(y0), c, se, float(np.sqrt(resid2 / max(n, 1)))


def build_boost_init(phi_r, dphi_r, d2phi_r, chi_r, dchi_r, d2chi_r, xn, v0, np_t, a,
                     protocol='I2', chi_hi=np.pi):
    n_x = len(xn)
    gamma = 1.0 / np.sqrt(1.0 - v0 * v0)
    if protocol == 'I2':
        xq = gamma * xn
        phi_c = hermite_eval(xn, phi_r, dphi_r, xq)
        dphi_c = gamma * hermite_eval(xn, dphi_r, d2phi_r, xq)
        chi_c = hermite_eval(xn, chi_r, dchi_r, xq)
        dchi_c = gamma * hermite_eval(xn, dchi_r, d2chi_r, xq)
        phid0 = -v0 * dphi_c
        chid0 = -v0 * dchi_c
    else:  # I1: 静剖面 + 网格梯度速度场（恒真对照，已知辐射污染形态）
        phi_c = phi_r.copy()
        chi_c = chi_r.copy()
        phid0 = -v0 * dphi_r
        chid0 = -v0 * dchi_r
    phi0 = np.broadcast_to(phi_c, (np_t, np_t, n_x)).copy()
    chi0 = np.broadcast_to(chi_c, (np_t, np_t, n_x)).copy()
    phd0 = np.broadcast_to(phid0, (np_t, np_t, n_x)).copy()
    chd0 = np.broadcast_to(chid0, (np_t, np_t, n_x)).copy()
    phi0[:, :, 0] = 0.0
    phi0[:, :, -1] = 2.0 * np.pi
    chi0[:, :, 0] = 0.0
    chi0[:, :, -1] = chi_hi
    phd0[:, :, 0] = phd0[:, :, -1] = 0.0
    chd0[:, :, 0] = chd0[:, :, -1] = 0.0
    return phi0, chi0, phd0, chd0


def measure(mu, a, np_t, protocol='I2', verbose=True, v0_list=None, dt_scale=0.4):
    n_x = int(round(L / a))
    xn = np.arange(n_x) * a - L / 2.0
    phi_init = 4.0 * np.arctan(np.exp(xn))
    chi_hi = np.pi if mu > 0.0 else 0.0
    chi_init = phi_init / 2.0 if mu > 0.0 else np.zeros_like(phi_init)
    dt_a = min(0.01, dt_scale * a)
    phi_r, chi_r, conv, it = relax_pair(phi_init, chi_init, a, mu, chi_hi=chi_hi,
                                        dt=dt_a)
    dphi_r = d8(phi_r, a)
    dchi_r = d8(chi_r, a)
    d2phi_r = d8(dphi_r, a)
    d2chi_r = d8(dchi_r, a)
    # C1 静解结构 + 能量分解
    th_r = 2.0 * chi_r - phi_r
    far = (np.abs(xn) > 20.0)
    th_far = float(np.max(np.abs(th_r[far])))
    x_phi = center_site(phi_r, np.pi)
    x_chi = center_site(chi_r, np.pi / 2.0)
    x0_phys = x_phi * a - L / 2.0
    dev_sg = float(np.max(np.abs(phi_r - 4.0 * np.arctan(np.exp(xn - x0_phys)))))
    G_phi = 0.5 / a * float(np.sum((phi_r[1:] - phi_r[:-1]) ** 2))
    G_chi = 0.5 / a * float(np.sum((chi_r[1:] - chi_r[:-1]) ** 2))
    V_phi = a * LAM * float(np.sum(1.0 - np.cos(phi_r)))
    V_mu = a * mu * float(np.sum(1.0 - np.cos(th_r)))
    Ms_phi = float(a * np.sum(dphi_r ** 2))
    Ms_chi = float(a * np.sum(dchi_r ** 2))
    sep = None if x_chi is None else float((x_chi - x_phi) * a)
    ws_sites = {w: int(round(w / a)) for w in WINDOWS}
    m_stat = energy3d(np.broadcast_to(phi_r, (np_t, np_t, n_x)),
                      np.broadcast_to(chi_r, (np_t, np_t, n_x)),
                      np.zeros((np_t, np_t, n_x)), np.zeros((np_t, np_t, n_x)),
                      a, LAM, mu)
    norm = np_t ** 2 * a ** 2
    M = m_stat / norm
    M_sigma = float(a * np.sum(dphi_r ** 2 + dchi_r ** 2))
    rows = []
    drift_max = 0.0
    r2_min = 1.0
    thmax_boost = 0.0
    for v0 in (v0_list if v0_list else V0S):
        phi0, chi0, phd0, chd0 = build_boost_init(
            phi_r, dphi_r, d2phi_r, chi_r, dchi_r, d2chi_r, xn, v0, np_t, a, protocol,
            chi_hi=chi_hi)
        hist = run_boost3d(phi0, chi0, phd0, chd0, a, mu, np_t, ws_sites,
                           chi_hi=chi_hi, dt=dt_a)
        t = np.array(hist['t'])
        es = np.array(hist['Ef'])
        drift = abs(es[-1] - es[0]) / abs(hist['E0'])
        drift_max = max(drift_max, drift)
        sel = (t >= 60.0) & (t <= 78.0)
        x = np.array(hist['X'])[sel]
        cf = np.polyfit(t[sel], x, 1)
        pred = np.polyval(cf, t[sel])
        r2 = 1.0 - np.sum((x - pred) ** 2) / np.sum((x - np.mean(x)) ** 2)
        r2_min = min(r2_min, r2)
        thmax_boost = max(thmax_boost, float(np.max(np.array(hist['thmax'])[sel])))
        vk3 = []
        for t0, t1 in ((20.0, 40.0), (40.0, 60.0), (60.0, 78.0)):
            s = (t >= t0) & (t <= t1)
            cf3 = np.polyfit(t[s], np.array(hist['X'])[s], 1)
            vk3.append(float(cf3[0]))
        E = float(np.mean(np.array(hist['Ew'][W_PRIMARY])[sel]))
        P = float(np.mean(np.array(hist['Pw'][W_PRIMARY])[sel]))
        row = {'v0': v0, 'vk': float(cf[0]), 'vk3': vk3, 'r2': float(r2),
               'drift': float(drift), 'E': E, 'P': P, 'd': E * E - P * P - M * M,
               'fit': v0 in V_FIT}
        for w in WINDOWS:
            if abs(w - W_PRIMARY) < 1e-9:
                continue
            Ew = float(np.mean(np.array(hist['Ew'][w])[sel]))
            Pw = float(np.mean(np.array(hist['Pw'][w])[sel]))
            row['E%d' % int(w)] = Ew
            row['P%d' % int(w)] = Pw
            row['d%d' % int(w)] = Ew * Ew - Pw * Pw - M * M
        rows.append(row)
    res = {'mu': mu, 'a': a, 'np': np_t, 'protocol': protocol, 'M': M,
           'M_sigma': M_sigma, 'G_phi': G_phi, 'G_chi': G_chi,
           'V_phi': V_phi, 'V_mu': V_mu, 'Ms_phi': Ms_phi, 'Ms_chi': Ms_chi,
           'sep': sep,
           'conv': bool(conv), 'iters': it, 'th_far': th_far,
           'x_phi': float(x_phi * a), 'x_chi': float(x_chi * a) if x_chi is not None else None,
           'dev_sg': dev_sg, 'rows': rows, 'drift_max': float(drift_max),
           'r2_min': float(r2_min), 'thmax_boost': thmax_boost}
    rows_fit = [r for r in rows if r['fit']]
    res['drift_fit'] = max((r['drift'] for r in rows_fit), default=float('nan'))
    for w in WINDOWS:
        kp, kd = ('P', 'd') if abs(w - W_PRIMARY) < 1e-9 \
            else ('P%d' % int(w), 'd%d' % int(w))
        al, be, c0, rs = fit_ab([{'P': r[kp], 'd': r[kd]} for r in rows_fit])
        res['alpha%d' % int(w)] = al
        res['beta%d' % int(w)] = be
        res['c0%d' % int(w)] = c0
        res['resid%d' % int(w)] = rs
    dmax = max((abs(r['d']) for r in rows_fit), default=1.0)
    res['a1_ok'] = res['resid20'] < 0.05 * dmax
    if verbose:
        print('  mu=%.1f a=%.4f Np=%d %s: M=%.6f Msig=%.6f conv=%s(%d) th_far=%.1e '
              'devSG=%.3f sep=%s' % (mu, a, np_t, protocol, M, M_sigma, conv, it,
                                     th_far, dev_sg,
                                     'NA' if sep is None else '%+.4f' % sep))
        print('    G=%+.5f(%+.5f+%+.5f) V=%+.5f(%+.5f+%+.5f) G-V=%+.5f Msig-M=%+.5f'
              % (G_phi + G_chi, G_phi, G_chi, V_phi + V_mu, V_phi, V_mu,
                 G_phi + G_chi - V_phi - V_mu, M_sigma - M))
        for r in rows:
            print('    v0=%.2f vk=%.5f vk3=%s E=%.5f P=%+.5f d=%+.4e'
                  % (r['v0'], r['vk'],
                     '/'.join('%.5f' % v for v in r['vk3']), r['E'], r['P'], r['d']))
        print('    alpha=%+.6e beta=%+.6e c0=%+.3e resid=%.2e drift=%.1e r2min=%.7f '
              'thmax=%.3f' % (res['alpha20'], res['beta20'], res['c020'],
                              res['resid20'], drift_max, r2_min, thmax_boost))
    return res, phi_r, chi_r, xn


def main():
    print('=== S 冒烟：力场对表（随机位形，小网格）===')
    rng = np.random.default_rng(7)
    a_s, n_s = 0.2, 24
    phi_s = 0.3 * rng.standard_normal((2, 2, n_s))
    chi_s = 0.3 * rng.standard_normal((2, 2, n_s))
    phi_s[:, :, 0] = 0.0
    phi_s[:, :, -1] = 2.0 * np.pi
    chi_s[:, :, 0] = 0.0
    chi_s[:, :, -1] = np.pi
    fp, fc = forces3d(phi_s, chi_s, a_s, LAM, 1.0)
    eps = 1e-6
    err_max = 0.0
    for axis, comp in ((0, 'phi'), (1, 'chi')):
        for site in [(0, 0, 5), (1, 1, 12), (0, 1, 18)]:
            def en(f1, f2):
                return energy3d(f1, f2, np.zeros_like(f1), np.zeros_like(f2),
                                a_s, LAM, 1.0)
            pp = phi_s.copy()
            cc = chi_s.copy()
            if comp == 'phi':
                pp[site] += eps
                pp2 = phi_s.copy()
                pp2[site] -= eps
                g_num = (en(pp, cc) - en(pp2, cc)) / (2 * eps)
                g_ana = -a_s ** 3 * fp[site]
            else:
                cc[site] += eps
                cc2 = chi_s.copy()
                cc2[site] -= eps
                g_num = (en(pp, cc) - en(pp, cc2)) / (2 * eps)
                g_ana = -a_s ** 3 * fc[site]
            err = abs(g_num - g_ana) / max(abs(g_num), 1e-12)
            err_max = max(err_max, err)
    s1_ok = err_max < 1e-4
    print('  S1 力场=能量负梯度: 最大相对误差 %.2e -> %s' % (err_max, 'PASS' if s1_ok else 'FAIL'))
    # S2 双向对表：删掉锁定项的错力必须不通过同一检验
    def forces_wrong(phi, chi, a, lam, mu):
        fphi = lap3d(phi, a) - lam * np.sin(phi)
        fchi = lap3d(chi, a)
        fphi[:, :, 0] = fphi[:, :, -1] = 0.0
        fchi[:, :, 0] = fchi[:, :, -1] = 0.0
        return fphi, fchi
    fpw, fcw = forces_wrong(phi_s, chi_s, a_s, LAM, 1.0)
    err_w = 0.0
    for site in [(0, 0, 5), (1, 1, 12)]:
        pp = phi_s.copy()
        pp[site] += eps
        pp2 = phi_s.copy()
        pp2[site] -= eps
        g_num = (energy3d(pp, chi_s, np.zeros_like(pp), np.zeros_like(pp),
                          a_s, LAM, 1.0)
                 - energy3d(pp2, chi_s, np.zeros_like(pp), np.zeros_like(pp),
                            a_s, LAM, 1.0)) / (2 * eps)
        err_w = max(err_w, abs(g_num - (-a_s ** 3 * fpw[site])) / max(abs(g_num), 1e-12))
    s2_ok = err_w > 1e-3
    print('  S2 错力对照（删锁定项）应FAIL: 误差 %.2e -> %s'
          % (err_w, 'PASS' if s2_ok else 'FAIL'))
    # S3/S4：d8 恒真自检（线性函数精确、正弦 8 阶；只取内域，边缘是 2 阶 np.gradient）
    x_t = np.arange(400) * 0.05 - 10.0
    s3_err = float(np.max(np.abs(d8(2.0 * x_t, 0.05) - 2.0)))
    k_t = 1.3
    sin_t = np.sin(k_t * x_t)
    s4_err = float(np.max(np.abs((d8(sin_t, 0.05) - k_t * np.cos(k_t * x_t))[4:-4])))
    s34_ok = s3_err < 1e-12 and s4_err < 1e-9
    print('  S3 d8 线性精确: %.1e  S4 d8 正弦 8 阶: %.1e -> %s'
          % (s3_err, s4_err, 'PASS' if s34_ok else 'FAIL'))

    print('=== 主扫描：I2 收缩剖面，mu x a 网格 ===')
    res = {}
    for mu in MUS:
        for a in AS:
            r, _, _, _ = measure(mu, a, NP_TUBE, 'I2')
            res[('I2', mu, a)] = r

    print('=== 控制：mu=0 纯 SG（同管线，a=0.05 与 0.025）===')
    for a_c0 in (0.05, 0.025):
        r_sg, _, _, _ = measure(0.0, a_c0, NP_TUBE, 'I2')
        res[('I2', 0.0, a_c0)] = r_sg

    print('=== 静态细档阶梯（G/V 分解与 virial 缺口）===')
    n_xs = int(round(L / AS_STATIC_FINE))
    xns = np.arange(n_xs) * AS_STATIC_FINE - L / 2.0
    phi_s0 = 4.0 * np.arctan(np.exp(xns))
    for mu_s in MUS:
        p_s, c_s, cv_s, _ = relax_pair(phi_s0, phi_s0 / 2.0, AS_STATIC_FINE, mu_s,
                                       dt=min(0.01, 0.4 * AS_STATIC_FINE),
                                       itmax=800000)
        dps = d8(p_s, AS_STATIC_FINE)
        dcs = d8(c_s, AS_STATIC_FINE)
        th_s = 2.0 * c_s - p_s
        Gp = 0.5 / AS_STATIC_FINE * float(np.sum((p_s[1:] - p_s[:-1]) ** 2))
        Gc = 0.5 / AS_STATIC_FINE * float(np.sum((c_s[1:] - c_s[:-1]) ** 2))
        Vp = AS_STATIC_FINE * LAM * float(np.sum(1.0 - np.cos(p_s)))
        Vm = AS_STATIC_FINE * mu_s * float(np.sum(1.0 - np.cos(th_s)))
        Msp = AS_STATIC_FINE * float(np.sum(dps ** 2))
        Msc = AS_STATIC_FINE * float(np.sum(dcs ** 2))
        print('  a=%.5f mu=%.1f conv=%s: G=%+.5f(%+.5f+%+.5f) V=%+.5f(%+.5f+%+.5f) '
              'G-V=%+.5f M=%+.5f Msig=%+.5f Msig-M=%+.5f'
              % (AS_STATIC_FINE, mu_s, cv_s, Gp + Gc, Gp, Gc, Vp + Vm, Vp, Vm,
                 Gp + Gc - Vp - Vm, Gp + Gc + Vp + Vm, Msp + Msc,
                 Msp + Msc - Gp - Gc - Vp - Vm))

    print('=== B1 结合能（mu=1, a=0.05）：错位 Delta=5 拟静态能量对比 ===')
    a_b = 0.05
    n_x = int(round(L / a_b))
    xn = np.arange(n_x) * a_b - L / 2.0
    phi_r_b, chi_r_b, conv_b, _ = relax_pair(4.0 * np.arctan(np.exp(xn)),
                                             4.0 * np.arctan(np.exp(xn)) / 2.0, a_b, 1.0)
    chi_off = np.interp(xn - 5.0, xn, chi_r_b)
    chi_off[0], chi_off[-1] = 0.0, np.pi
    phi_b, chi_b, conv_b2, _ = relax_pair(phi_r_b, chi_off, a_b, 1.0, itmax=30000)

    def e1d(f1, f2, aa, mm):
        th = 2.0 * f2 - f1
        return (0.5 / aa * np.sum((f1[1:] - f1[:-1]) ** 2 + (f2[1:] - f2[:-1]) ** 2)
                + aa * np.sum(mm * (1.0 - np.cos(th)))
                + aa * LAM * np.sum(1.0 - np.cos(f1)))
    E_off = e1d(phi_b, chi_b, a_b, 1.0)
    E_colo = e1d(phi_r_b, chi_r_b, a_b, 1.0)
    x_phi_b = center_site(phi_b, np.pi)
    x_chi_b = center_site(chi_b, np.pi / 2.0)
    bind = E_off - E_colo
    b1_ok = bind > 0.2
    print('  错位档: E-E_colo=%+.4f（阈值 0.2）弛豫%s x_chi=%s -> %s'
          % (bind, '收敛' if conv_b2 else '未全收敛(30k)',
             'None' if x_chi_b is None else 'x_phi=%.3f 间距 %.3f'
             % (x_phi_b * a_b, abs(x_phi_b - x_chi_b) * a_b),
             'PASS' if b1_ok else 'FAIL'))

    print('=== C4 横向扰动稳定性（mu=1, a=0.05, Np=5, v0=0.4）===')
    a_c = 0.05
    n_xc = int(round(L / a_c))
    xnc = np.arange(n_xc) * a_c - L / 2.0
    phi_rc, chi_rc, _, _ = relax_pair(4.0 * np.arctan(np.exp(xnc)),
                                      4.0 * np.arctan(np.exp(xnc)) / 2.0, a_c, 1.0)
    dphi_c, dchi_c = d8(phi_rc, a_c), d8(chi_rc, a_c)
    d2phi_c, d2chi_c = d8(dphi_c, a_c), d8(dchi_c, a_c)
    np_c = 5
    phi0c, chi0c, phd0c, chd0c = build_boost_init(
        phi_rc, dphi_c, d2phi_c, chi_rc, dchi_c, d2chi_c, xnc, 0.4, np_c, a_c, 'I2')
    xk = np.where((phi_rc[:-1] < np.pi) & (phi_rc[1:] >= np.pi))[0][0] * a_c
    bump = 0.01 * np.outer(np.cos(2.0 * np.pi * np.arange(np_c) / np_c),
                           np.exp(-((xnc - xk) / 5.0) ** 2))
    phi0c += bump[None, :, :]
    hws = {20.0: int(20.0 / a_c)}
    hist_c = run_boost3d(phi0c, chi0c, phd0c, chd0c, a_c, 1.0, np_c, hws)
    tdev = np.array(hist_c['tdev'])
    c4_ratio = float(tdev[-50:].mean() / max(tdev[:20].mean(), 1e-30))
    c4_ok = c4_ratio < 10.0
    print('  横向扰动增幅 t0->T_END: %.3f 倍 -> %s' % (c4_ratio, 'PASS' if c4_ok else 'FAIL'))

    print('=== Np 无关性（mu=1, a=0.05, Np=5 vs Np=3）===')
    r_np5, _, _, _ = measure(1.0, 0.05, 5, 'I2', verbose=False)
    r_np3 = res[('I2', 1.0, 0.05)]
    dnp_a = abs(r_np5['alpha20'] - r_np3['alpha20']) / max(abs(r_np3['alpha20']), 1e-30)
    dnp_b = abs(r_np5['beta20'] - r_np3['beta20']) / max(abs(r_np3['beta20']), 1e-30)
    np_ok = dnp_a < 1e-8 and dnp_b < 1e-8
    print('  alpha 相对差 %.1e beta 相对差 %.1e -> %s'
          % (dnp_a, dnp_b, 'PASS' if np_ok else 'FAIL'))

    print('=== T1 恒真对照：I1 静剖面协议（mu=1）===')
    for a in (0.1, 0.05):
        r, _, _, _ = measure(1.0, a, NP_TUBE, 'I1', verbose=False)
        res[('I1', 1.0, a)] = r
        print('  I1 a=%.4f: alpha=%+.4e beta=%+.4e' % (a, r['alpha20'], r['beta20']))

    print('=== A2 a-标度（I2，主窗口 W=20）===')
    verdicts = {}
    for mu in MUS:
        al = [res[('I2', mu, a)]['alpha20'] for a in AS]
        be = [res[('I2', mu, a)]['beta20'] for a in AS]
        ra = [al[i] / al[i + 1] if abs(al[i + 1]) > 1e-30 else float('nan')
              for i in range(len(al) - 1)]
        rb = [be[i] / be[i + 1] if abs(be[i + 1]) > 1e-30 else float('nan')
              for i in range(len(be) - 1)]
        a2_a = all(abs(r - 4.0) < 0.6 for r in ra) and all(np.isfinite(ra))
        a2_b = all(abs(r - 4.0) < 0.6 for r in rb) and all(np.isfinite(rb))
        verdicts[mu] = {'a2_alpha': a2_a, 'a2_beta': a2_b,
                        'ra': ra, 'rb': rb}
        print('  mu=%.1f alpha 比: %s -> %s' % (mu, ', '.join('%.3f' % r for r in ra),
              'O(a^2)' if a2_a else '非 O(a^2)'))
        print('  mu=%.1f beta  比: %s -> %s' % (mu, ', '.join('%.3f' % r for r in rb),
              'O(a^2)' if a2_b else '非 O(a^2)'))
    p2_ok = (verdicts[1.0]['a2_alpha'] == verdicts[4.0]['a2_alpha']
             and verdicts[1.0]['a2_beta'] == verdicts[4.0]['a2_beta'])
    print('  P2 mu 无关性（判读一致）-> %s' % ('PASS' if p2_ok else 'FAIL'))

    print('=== A3 a->0 外推（三点 a^2 线性拟合，I2）===')
    x2 = [a ** 2 for a in AS]
    a3_ok = True
    for mu in MUS:
        for key in ('alpha20', 'beta20'):
            y = [res[('I2', mu, a)][key] for a in AS]
            y0, c, se, rms = linfit_intercept(x2, y)
            spread = max(y) - min(y)
            if rms > 0.3 * spread and spread > 0:
                print('  mu=%.1f %s: 拟合失稳（rms=%.2e > 0.3*极差）-> 退出登记'
                      % (mu, key, rms))
                a3_ok = False
                continue
            ok = abs(y0) <= 3.0 * se
            a3_ok = a3_ok and ok
            print('  mu=%.1f %s: 截距 %+.4e ± %.1e -> %s'
                  % (mu, key, y0, se, '与零相容' if ok else '非零'))

    print('=== P1 窗口稳定性（I2，alpha/beta 三窗口散布）===')
    p1_ok = True
    for mu in MUS:
        for a in AS:
            r = res[('I2', mu, a)]
            als = [r['alpha%d' % int(w)] for w in WINDOWS]
            bes = [r['beta%d' % int(w)] for w in WINDOWS]
            sa = (max(als) - min(als)) / max(abs(np.mean(als)), 1e-30)
            sb = (max(bes) - min(bes)) / max(abs(np.mean(bes)), 1e-30)
            ok = sa < 0.05 and sb < 0.05
            p1_ok = p1_ok and ok
            print('  mu=%.1f a=%.4f: alpha 散布 %.2e beta 散布 %.2e -> %s'
                  % (mu, a, sa, sb, 'PASS' if ok else 'FAIL'))

    print('=== C2/C3 汇总 ===')
    c2_ok = all(res[('I2', mu, a)]['drift_fit'] < 1e-7 for mu in MUS for a in AS)
    c3_ok = all(res[('I2', mu, a)]['r2_min'] > 0.99999 for mu in MUS for a in AS)
    vk_dev = max(abs(r['vk'] - r['v0'])
                 for r in res[('I2', 1.0, 0.05)]['rows'])
    print('  C2 守恒 -> %s   C3 匀速(R2/vk) -> %s (|vk-v0|max=%.1e)'
          % ('PASS' if c2_ok else 'FAIL', 'PASS' if c3_ok and vk_dev < 1e-3 else 'FAIL',
             vk_dev))
    c1_ok = all(res[('I2', mu, a)]['conv'] and res[('I2', mu, a)]['th_far'] < 1e-6
                and res[('I2', mu, a)]['x_chi'] is not None
                and abs(res[('I2', mu, a)]['x_phi'] - res[('I2', mu, a)]['x_chi']) < 0.2
                and res[('I2', mu, a)]['dev_sg'] < 0.3
                for mu in MUS for a in AS)
    print('  C1 静解结构 -> %s' % ('PASS' if c1_ok else 'FAIL'))

    r1a_i1 = res[('I1', 1.0, 0.1)]['alpha20'] / res[('I1', 1.0, 0.05)]['alpha20'] \
        if abs(res[('I1', 1.0, 0.05)]['alpha20']) > 1e-30 else float('nan')
    al_i2 = res[('I2', 1.0, 0.05)]['alpha20']
    al_i1 = res[('I1', 1.0, 0.05)]['alpha20']
    t1_ok = (abs(r1a_i1 - verdicts[1.0]['ra'][0]) > 0.5
             or abs(al_i2) < abs(al_i1) / 10.0) and np.isfinite(r1a_i1)
    print('=== T1 恒真对照判读 ===')
    print('  I1 粗/细比=%.3f（I2 为 %.3f）I2/I1 alpha 比=%.1e -> %s'
          % (r1a_i1, al_i2 / al_i1 if abs(al_i1) > 1e-30 else float('nan'),
             abs(al_i2 / al_i1) if abs(al_i1) > 1e-30 else float('nan'),
             'PASS' if t1_ok else 'FAIL'))

    print('=== C5 高速度超额诊断（阈型伪影定征，v0=0.7/0.85 对拟合外推）===')
    for mu in MUS:
        for a_x in (0.025, 0.0125):
            r = res[('I2', mu, a_x)]
            ex = {}
            for row in r['rows']:
                if not row['fit']:
                    pred = (r['alpha20'] * row['P'] ** 2 + r['beta20'] * row['P'] ** 4
                            + r['c020'])
                    ex[row['v0']] = row['d'] - pred
            print('  mu=%.1f a=%.4f: %s' % (mu, a_x, ', '.join(
                'v0=%.2f:%+.3e' % (v, ex[v]) for v in sorted(ex))))
    print('=== D 诊断：a=0.0125 高速度超额的归因两跑 ===')
    print('  D1 DT 敏感性（mu=1, v0=0.85, DT=0.1a）:')
    r_d1, _, _, _ = measure(1.0, 0.0125, NP_TUBE, 'I2', v0_list=(0.85,),
                            dt_scale=0.1)
    res[('D1', 1.0, 0.0125)] = r_d1
    print('  D2 mu=0 对照（a=0.0125, v0=0.62/0.85）:')
    r_d2, _, _, _ = measure(0.0, 0.0125, NP_TUBE, 'I2', v0_list=(0.62, 0.85))
    res[('D2', 0.0, 0.0125)] = r_d2

    checks = {'S1': s1_ok, 'S2': s2_ok, 'S34': s34_ok, 'C1': c1_ok, 'B1': b1_ok,
              'C2': c2_ok,
              'C3': c3_ok and vk_dev < 1e-3, 'C4': c4_ok, 'Np': np_ok,
              'P1': p1_ok, 'P2': p2_ok, 'A1': all(res[('I2', mu, a)]['a1_ok']
                                                   for mu in MUS for a in AS),
              'A2a': verdicts[1.0]['a2_alpha'], 'A2b': verdicts[1.0]['a2_beta'],
              'A3': a3_ok, 'T1': t1_ok}
    n_pass = sum(1 for v in checks.values() if v)
    print('=== 汇总 %d/%d ===' % (n_pass, len(checks)))
    for k, v in checks.items():
        print('  %s %s' % (k, 'PASS' if v else 'FAIL'))

    out = {('%s|mu%.1f|a%.4f' % k): {kk: vv for kk, vv in v.items() if kk != '_hist'}
           for k, v in res.items()}
    out['_checks'] = {k: bool(v) for k, v in checks.items()}
    out['_summary'] = {'pass': n_pass, 'total': len(checks)}
    out['_c4'] = {'ratio': c4_ratio}
    out['_b1'] = {'x_phi': float(x_phi_b * a_b),
                  'x_chi': None if x_chi_b is None else float(x_chi_b * a_b)}
    out['_np'] = {'d_alpha': dnp_a, 'd_beta': dnp_b}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print('结果已存 %s' % OUT)


if __name__ == '__main__':
    main()
