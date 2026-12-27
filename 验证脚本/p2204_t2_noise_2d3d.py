# -*- coding: utf-8 -*-
r"""
p2204_t2_noise_2d3d.py

T2 噪声射程的 2D/3D 复证（第 2204 号）。
判据 H0 至 H8 见 内部草稿/判据设计/判据设计-T2噪声射程的2D3D复证：标量相位通道与模耦合周期抖动的维度分层（第2204号）.md。

承接第 1532、1604、1630、1635、1640、1672 号，并复用第 2202 号的显式速度谱装置：
  d 维周期环面 Z^d（Z=64），色散 omega(m) = v . m，
  初始动量高斯权重的谱心等于速度 v、各轴宽 sigma=4。
  T2 的整圈构型回归在两类噪声下检查：
  A 类（标量全局相位抖动）：每圈全局相位累计 Phi_k，态重叠 = e^{i Phi_k}，
     系综可见度只依赖 Phi_k 分布，与空间维数严格解耦；
  B 类（满周时刻/周期抖动）：每圈时长 T(1+eta_j)，模相位因子
     exp(-i 2 pi omega(m) sum_{j<=k} eta_j)，可见度 = E_omega exp(-i 2 pi omega S_eta)，
     与 omega(m) 的权重分布耦合，随速度向量与维数变化。

确定性种子 20261228 起按测试与维数分档。图存 images/p2204_t2_noise_2d3d.png。
"""
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p2204_t2_noise_2d3d.png"
Z = 64
SIG = 4.0
SEED = 20261228
rows = []


def report(tag, ok, expect, actual):
    rows.append((tag, ok, expect, actual))
    print("[%s] %s" % ("通过" if ok else "未过", tag))
    print("      期望 " + expect)
    print("      实测 " + actual)


def kstar(V):
    V = np.asarray(V, dtype=float)
    for k in range(1, len(V)):
        if V[k] <= 0.5:
            if V[k - 1] > 0.5:
                frac = (V[k - 1] - 0.5) / (V[k - 1] - V[k])
                return k - 1 + frac
            return float(k)
    return float("nan")


def kstar_closed_from_curve(V):
    kk = np.arange(len(V), dtype=float)
    if V[-1] > 0.5:
        return float("nan")
    return float(np.interp(0.5, V[::-1], kk[::-1]))


class Spectrum(object):
    """第 2202 号速度谱装置的动量权重与 omega(m)=v.m 分布。"""

    def __init__(self, v, Z=Z, sigma=SIG):
        self.d = len(v)
        self.v = np.array(v, dtype=float)
        self.Z = Z
        self.sigma = float(sigma)
        self.shape = (Z,) * self.d
        self.N = Z ** self.d
        k = np.arange(Z)
        ns = np.where(k < Z / 2.0, k, k - Z).astype(float)
        grids = np.meshgrid(*([ns] * self.d), indexing="ij")
        env = np.zeros(self.shape, dtype=float)
        self.omega = np.zeros(self.shape, dtype=float)
        for i in range(self.d):
            env += (grids[i] - self.v[i]) ** 2
            self.omega += self.v[i] * grids[i]
        c = np.exp(-env / (2.0 * self.sigma ** 2)).astype(complex)
        c /= np.linalg.norm(c)
        self.c = c
        self.W = np.abs(c) ** 2
        self.W /= self.W.sum()
        om = np.rint(self.omega).astype(int)
        lo = int(om.min())
        p = np.bincount((om - lo).ravel(), weights=self.W.ravel())
        self.om_vals = np.arange(lo, lo + len(p), dtype=float)
        self.p_om = p / p.sum()
        self.mean_om = float(np.sum(self.p_om * self.om_vals))
        self.mean_om2 = float(np.sum(self.p_om * self.om_vals ** 2))
        self.v2 = float(np.dot(self.v, self.v))

    def state_overlap_global_phase(self, phi):
        """直接态内积 <psi0|e^{i phi} psi0>。"""
        return np.vdot(self.c, self.c * np.exp(1j * phi))

    def state_overlap_period(self, S_eta):
        """直接态内积 <psi0|e^{-i 2 pi S_eta omega} psi0>。"""
        return np.vdot(self.c, self.c * np.exp(-1j * 2.0 * np.pi * S_eta * self.omega))


def sourceB_visibility(spec, A, K, M, seed):
    """A 为每圈周期噪声增量标准差；返回 a 型周期抖动的系综可见度 V_k。"""
    rng = np.random.default_rng(seed)
    eta = rng.normal(0.0, A, size=(M, K))
    cum = np.cumsum(eta, axis=1)
    V = np.ones(K + 1)
    p = spec.p_om
    om = spec.om_vals
    for k in range(1, K + 1):
        phase = np.exp(-1j * 2.0 * np.pi * np.outer(cum[:, k - 1], om))
        vals = phase @ p
        V[k] = abs(np.mean(vals))
    return V


def sourceB_closed(spec, A, K):
    kk = np.arange(K + 1, dtype=float)
    # sum_omega p_omega exp(-2 pi^2 omega^2 A^2 k)
    coeff = 2.0 * np.pi ** 2 * spec.om_vals ** 2 * A ** 2
    V = np.empty(K + 1)
    for k in range(K + 1):
        V[k] = float(np.sum(spec.p_om * np.exp(-coeff * k)))
    return V


def sourceB_colored_closed(spec, sigma_eta, S_of_k):
    K = len(S_of_k) - 1
    V = np.empty(K + 1)
    coef = 2.0 * np.pi ** 2 * spec.om_vals ** 2 * sigma_eta ** 2
    for k in range(K + 1):
        V[k] = float(np.sum(spec.p_om * np.exp(-coef * S_of_k[k])))
    return V


def sourceB_colored_num(spec, sigma_eta, xi, K, M, seed):
    Phi = ar1_paths(xi, sigma_eta, K, M, seed)
    V = np.ones(K + 1)
    p = spec.p_om
    om = spec.om_vals
    for k in range(1, K + 1):
        phase = np.exp(-1j * 2.0 * np.pi * np.outer(Phi[:, k], om))
        vals = phase @ p
        V[k] = abs(np.mean(vals))
    return V


def sourceA_paths_A(sigma, K, M, seed):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.normal(0.0, sigma, size=(M, K)), axis=1)


def V_scalar_from_cum(cum):
    """cum shape (M,K)：Phi_k = cum[:,k-1]，返回 V[0..K]。"""
    M, K = cum.shape
    V = np.ones(K + 1)
    V[1:] = np.abs(np.mean(np.exp(1j * cum), axis=0))
    return V


def ar1_paths(xi, sigma, K, M, seed):
    rng = np.random.default_rng(seed)
    rho = float(np.exp(-1.0 / xi))
    d = np.empty((M, K))
    prev = rng.normal(0.0, sigma, size=M)
    for i in range(K):
        prev = rho * prev + rng.normal(0.0, sigma * np.sqrt(1.0 - rho ** 2), size=M)
        d[:, i] = prev
    Phi = np.zeros((M, K + 1))
    Phi[:, 1:] = np.cumsum(d, axis=1)
    return Phi


def S_of(k, xi):
    if k <= 0:
        return 0.0
    s = float(k)
    for m in range(1, k):
        s += 2.0 * (k - m) * np.exp(-m / xi)
    return s


def ar1_closed(sigma, xi, K):
    return np.array([np.exp(-0.5 * sigma ** 2 * S_of(k, xi)) for k in range(K + 1)])


def powerlaw_ensemble(nmax, M, seed, beta, factor=8):
    """向量化 FFT 合成单幂律噪声（每条路径归一到 unit std）。"""
    rng = np.random.default_rng(seed)
    m = factor * nmax
    w = rng.normal(size=(M, m))
    W = np.fft.rfft(w, axis=1)
    f = np.fft.rfftfreq(m)
    P = np.zeros_like(f)
    P[1:] = f[1:] ** (-beta)
    d = np.fft.irfft(W * np.sqrt(P), n=m, axis=1)[:, :nmax]
    sd = np.std(d, axis=1, keepdims=True)
    return d / np.maximum(sd, 1e-300)


def mixed_ensemble(nmax, M, seed, terms, factor=8):
    rng = np.random.default_rng(seed)
    m = factor * nmax
    w = rng.normal(size=(M, m))
    W = np.fft.rfft(w, axis=1)
    f = np.fft.rfftfreq(m)
    P = np.zeros_like(f)
    for beta, c in terms:
        P[1:] += c * f[1:] ** (-beta)
    d = np.fft.irfft(W * np.sqrt(P), n=m, axis=1)[:, :nmax]
    sd = np.std(d, axis=1, keepdims=True)
    return d / np.maximum(sd, 1e-300)


def broken_ensemble(nmax, M, seed, b1, b2, fc, factor=8):
    rng = np.random.default_rng(seed)
    m = factor * nmax
    w = rng.normal(size=(M, m))
    W = np.fft.rfft(w, axis=1)
    f = np.fft.rfftfreq(m)
    P = np.zeros_like(f)
    lo = (f > 0) & (f < fc)
    hi = f >= fc
    P[lo] = f[lo] ** (-b1)
    P[hi] = fc ** (b2 - b1) * f[hi] ** (-b2)
    d = np.fft.irfft(W * np.sqrt(P), n=m, axis=1)[:, :nmax]
    sd = np.std(d, axis=1, keepdims=True)
    return d / np.maximum(sd, 1e-300)


def S_numeric_from_d(d):
    Phi = np.cumsum(d, axis=1)
    return np.var(Phi, axis=0)


def spec_slope(d, fmin_rel=4.0, fmax=0.4, flo=None, fhi=None):
    n = len(d)
    D = np.fft.rfft(d - np.mean(d))
    f = np.fft.rfftfreq(n)
    P = np.abs(D) ** 2
    lo = f >= (fmin_rel / n if flo is None else flo)
    hi = f <= (fmax if fhi is None else fhi)
    mask = lo & hi & (P > 0)
    if mask.sum() < 10:
        return float("nan")
    return float(np.polyfit(np.log(f[mask]), np.log(P[mask]), 1)[0])


def fit_r2_curve(x, y, lo=0.02, hi=0.98):
    mask = (y > lo) & (y < hi)
    if mask.sum() < 4:
        return float("nan"), float("nan")
    c = np.polyfit(x[mask], np.log(y[mask]), 1)
    yv = np.log(y[mask])
    pred = np.polyval(c, x[mask])
    ssr = float(np.sum((yv - pred) ** 2))
    sst = float(np.sum((yv - np.mean(yv)) ** 2))
    return float(c[0]), (1.0 - ssr / sst if sst > 0 else float("nan"))


def main():
    t0 = time.time()
    print("=" * 78)
    print("第2204号 T2 噪声射程的 2D/3D 复证")
    print("=" * 78)

    specs = {
        "d1_v5": Spectrum((5,)),
        "d2_v53": Spectrum((5, 3)),
        "d3_v532": Spectrum((5, 3, 2)),
        "d2_v50": Spectrum((5, 0)),
        "d3_v500": Spectrum((5, 0, 0)),
    }
    main_keys = ["d1_v5", "d2_v53", "d3_v532"]

    # ---------- H0 冒烟：零噪声、态内积恒等、谱矩 ----------
    errs_state = []
    for key in ("d2_v53", "d3_v532"):
        sp = specs[key]
        # 全局相位内积恒等（3 个随机相位）
        rng = np.random.default_rng(SEED + 17 + sp.d)
        for phi in rng.normal(0.0, 0.7, size=3):
            ov = sp.state_overlap_global_phase(phi)
            errs_state.append(abs(ov - np.exp(1j * phi)))
        # 周期抖动内积恒等（3 个随机累计相位）
        for s_eta in rng.normal(0.0, 1e-3, size=3):
            ov = sp.state_overlap_period(s_eta)
            om_ov = 0.0j
            for p, om in zip(sp.p_om, sp.om_vals):
                om_ov += p * np.exp(-1j * 2.0 * np.pi * s_eta * om)
            errs_state.append(abs(ov - om_ov))
    max_state_err = max(errs_state)
    # 零噪声恒真
    VzeroA = V_scalar_from_cum(np.zeros((10, 5)))
    sp2 = specs["d2_v53"]
    VzeroB = sourceB_closed(sp2, 0.0, 10)
    zero_err = max(float(np.max(np.abs(VzeroA - 1.0))),
                   float(np.max(np.abs(VzeroB - 1.0))))
    # 谱矩解析
    mom_rows = []
    for key in main_keys + ["d2_v50", "d3_v500"]:
        sp = specs[key]
        v2 = sp.v2
        e1 = v2
        # 波函数幅度包络宽 sigma 对应动量概率宽 sigma/sqrt(2)，方差 sigma^2/2
        e2 = v2 * (v2 + 0.5 * sp.sigma ** 2)
        d1 = abs(sp.mean_om - e1) / max(abs(e1), 1e-30)
        d2 = abs(sp.mean_om2 - e2) / max(abs(e2), 1e-30)
        mom_rows.append((key, sp.mean_om, sp.mean_om2, e1, e2, max(d1, d2)))
    max_mom = max(r[-1] for r in mom_rows)
    ok0 = bool(max_state_err <= 1e-12 and zero_err <= 1e-12 and max_mom <= 1e-6)
    report("H0 冒烟：零噪声、态内积恒等与谱矩", ok0,
           "2D/3D 直接态内积与相位公式差 <=1e-12；零噪声 V=1；<omega> 与 <omega^2> 对 |v|^2 与 |v|^2(|v|^2+sigma^2/2) 相对差 <=1e-6",
           "内积最大差 %.1e；零噪声 %.1e；谱矩最大相对差 %.1e；%s"
           % (max_state_err, zero_err, max_mom,
              "；".join("%s <w2>=%.1f" % (k, m2) for k, _, m2, _, _, _ in mom_rows)))

    # ---------- H1 来源 A 白噪声：2D/3D 标量斜率 ----------
    h1 = []
    for key in ("d2_v53", "d3_v532"):
        d = specs[key].d
        for sg in (0.1, 0.2, 0.4):
            cum = sourceA_paths_A(sg, 30, 4000, SEED + 100 * d + int(sg * 10))
            V = V_scalar_from_cum(cum)
            ks = np.arange(1, 31)
            mask = (V[1:] > 0.05) & (V[1:] < 0.98)
            slope = float(np.polyfit(ks[mask], np.log(V[1:][mask]), 1)[0])
            theo = -sg ** 2 / 2.0
            rel = abs(slope - theo) / abs(theo)
            h1.append((key, sg, slope, theo, rel))
    ok1 = all(r <= 0.05 for *_, r in h1)
    report("H1 来源 A 白噪声 2D/3D 斜率 = -sigma^2/2", ok1,
           "2D/3D 三档 sigma={0.1,0.2,0.4} 的 ln V 对 k 斜率与 -sigma^2/2 相对偏差 <=5%",
           "；".join("%s s=%.1f 斜率%.4f 理论%.4f 差%.1f%%"
                     % (k, s, sl, th, r * 100) for k, s, sl, th, r in h1))

    # ---------- H2 来源 B 白噪声：闭式与初始率 ----------
    A_B = 0.0012
    K_B = 30
    M_B = 3000
    A_RATE = 0.0004     # 初始率用更小幅度，使 k=1..4 割线贴近 k=0 切线
    K_RATE = 6
    h2 = []
    Vb_store = {}
    for i, key in enumerate(main_keys):
        sp = specs[key]
        Vnum = sourceB_visibility(sp, A_B, K_B, M_B, SEED + 200 + i)
        Vcl = sourceB_closed(sp, A_B, K_B)
        Vb_store[key] = (Vnum, Vcl)
        se = np.sqrt(np.maximum(1.0 - Vcl ** 2, 0.0) / M_B)
        zmax = float(np.max(np.abs(Vnum - Vcl) / np.maximum(se, 1e-12)))
        # 初始率：小幅度档 k=1..4
        Vr_num = sourceB_visibility(sp, A_RATE, K_RATE, M_B, SEED + 250 + i)
        Vr_cl = sourceB_closed(sp, A_RATE, K_RATE)
        kk = np.arange(1, 5)
        slope_num = float(np.polyfit(kk, np.log(Vr_num[1:5]), 1)[0])
        slope_cl = float(np.polyfit(kk, np.log(Vr_cl[1:5]), 1)[0])
        theo = -2.0 * np.pi ** 2 * A_RATE ** 2 * sp.mean_om2
        rel = abs(slope_cl - theo) / abs(theo)
        rel_num = abs(slope_num - theo) / abs(theo)
        h2.append((key, zmax, slope_num, slope_cl, theo, rel, rel_num))
    ok2 = all(z <= 3.0 and rc <= 0.10 and rn <= 0.10
              for _, z, _, _, _, rc, rn in h2)
    report("H2 来源 B 白噪声：闭式与初始率（1D/2D/3D）", ok2,
           "闭式 V_k=<exp(-2pi^2 omega^2 k A^2)> 对数值逐 k max z<=3；小幅度 A=0.0004 初始率（k=1..4）数值与闭式对 -2pi^2 A^2 <omega^2> 偏差<=10%",
           "；".join("%s maxz=%.2f 率闭式%.5f 理论%.5f 差%.1f%% 数值率%.5f 差%.1f%%"
                     % (k, z, sc, th, rc * 100, sn, rn * 100)
                     for k, z, sn, sc, th, rc, rn in h2))

    # ---------- H3 来源 B 失效阈值：跨维与零横向退化 ----------
    h3 = []
    # 一维 k* 约 41.4，需更长窗口；零横向谱与一维完全相同，先做谱分布恒等核对
    sp1 = specs["d1_v5"]
    V1_long = sourceB_visibility(sp1, A_B, 50, M_B, SEED + 300)
    spec_equal = []
    for key in ("d2_v50", "d3_v500"):
        sp = specs[key]
        spec_equal.append(float(np.max(np.abs(sp.p_om - sp1.p_om))) if len(sp.p_om) == len(sp1.p_om)
                          else 1.0)
    eq_ok = max(spec_equal) <= 1e-12
    for i, key in enumerate(main_keys + ["d2_v50", "d3_v500"]):
        sp = specs[key]
        if key == "d1_v5":
            Vnum, Vcl = V1_long, sourceB_closed(sp, A_B, 50)
        elif key in Vb_store:
            Vnum, Vcl = Vb_store[key]
        else:
            # 零横向谱与一维逐点相同，不重复耗时的 2D/3D 大阵
            Vnum, Vcl = V1_long, sourceB_closed(sp, A_B, 50)
        kn = kstar(Vnum)
        kc = kstar_closed_from_curve(Vcl)
        h3.append((key, sp.v2, sp.mean_om2, kn, kc, abs(kn - kc) / kc))
    d = {k: (kn, kc, m2) for k, v2, m2, kn, kc, rel in h3}
    kstar_ok = all(r <= 0.10 for *_, r in h3)
    reduction_ok = eq_ok and (abs(d["d2_v50"][0] - d["d1_v5"][0]) / d["d1_v5"][0] <= 0.02
                              and abs(d["d3_v500"][0] - d["d1_v5"][0]) / d["d1_v5"][0] <= 0.02)
    order_ok = (d["d1_v5"][0] > d["d2_v53"][0] > d["d3_v532"][0])
    ok3 = bool(kstar_ok and reduction_ok and order_ok)
    report("H3 来源 B 失效阈值：闭式、跨维下降与零横向退化", ok3,
           "五档 k* 数值与闭式偏差<=10%；零横向谱与一维谱分布差<=1e-12 且 k* 差<=2%；k*(5)>k*(5,3)>k*(5,3,2)",
           "谱分布最大差 %.1e；%s"
           % (max(spec_equal), "；".join("%s |v|^2=%.0f <w2>=%.0f k*=%.2f 闭式%.2f 差%.1f%%"
                                         % (k, v2, m2, kn, kc, r * 100) for k, v2, m2, kn, kc, r in h3)))

    # ---------- H4 AR(1) 标量噪声 2D/3D ----------
    SIG_AR = 0.2
    XIS = (0.1, 3.0, 100.0)
    K_AR = 60
    M_AR = 4000
    h4 = []
    for d in (2, 3):
        for xi in XIS:
            Phi = ar1_paths(xi, SIG_AR, K_AR, M_AR, SEED + 400 + 10 * d + int(xi))
            V = np.abs(np.mean(np.exp(1j * Phi), axis=0))
            Vcl = ar1_closed(SIG_AR, xi, K_AR)
            se = np.sqrt(np.maximum(1.0 - Vcl ** 2, 1e-12) / M_AR)
            z = float(np.max(np.abs(V - Vcl) / se))
            h4.append((d, xi, z, kstar(V), kstar(Vcl)))
    ok4 = all(z <= 3.2 and abs(kn - kc) / kc <= 0.10 for _, _, z, kn, kc in h4)
    # 压缩与单调
    ok4 = ok4 and all(h4[i + d][3] > h4[i + 1 + d][3] for d in (0, 3) for i in (0, 1))
    report("H4 AR(1) 标量噪声（2D/3D）：闭式与 k* 压缩", ok4,
           "2D/3D 的 xi={0.1,3,100} 逐 k max z<=3.2；k* 与闭式偏差<=10% 且随 xi 严格下降",
           "；".join("d=%d xi=%.1f maxz=%.2f k*=%.2f(闭式%.2f)"
                     % (dd, xi, z, kn, kc) for dd, xi, z, kn, kc in h4))

    # ---------- H5 有记忆周期抖动（来源 B + AR(1)）2D/3D ----------
    SIG_ETA = 0.0014
    XIS_B = (0.1, 1.0, 3.0)
    K_B5 = 25
    M_B5 = 1500
    h5 = []
    for j, key in enumerate(("d2_v53", "d3_v532")):
        sp = specs[key]
        for i, xi in enumerate(XIS_B):
            Vnum = sourceB_colored_num(sp, SIG_ETA, xi, K_B5, M_B5,
                                       SEED + 500 + 20 * j + i)
            S_k = np.array([S_of(k, xi) for k in range(K_B5 + 1)])
            Vcl = sourceB_colored_closed(sp, SIG_ETA, S_k)
            se = np.sqrt(np.maximum(1.0 - Vcl ** 2, 0.0) / M_B5)
            z = float(np.max(np.abs(Vnum - Vcl) / np.maximum(se, 1e-12)))
            h5.append((key, xi, z, kstar(Vnum), kstar(Vcl)))
    ok5 = all(z <= 3.5 and abs(kn - kc) / kc <= 0.12 for _, _, z, kn, kc in h5)
    report("H5 有记忆周期抖动（来源 B + AR(1)，2D/3D）", ok5,
           "2D/3D 的 xi={0.1,1,3} 逐 k max z<=3.5；k* 与闭式偏差<=12%",
           "；".join("%s xi=%.1f maxz=%.2f k*=%.2f(闭式%.2f)"
                     % (k, xi, z, kn, kc) for k, xi, z, kn, kc in h5))

    # ---------- H6 1/f 标量：对数修正、包络与标度指数 ----------
    NMAX = 700
    D1 = powerlaw_ensemble(NMAX, 6000, SEED + 600, 1.0, factor=4)
    S_pink = S_numeric_from_d(D1)
    nn = np.arange(1, NMAX + 1)
    idx = nn >= 20
    xlog = np.log(nn[idx])
    y = S_pink[idx] / nn[idx] ** 2
    sl_s, ic_s = np.polyfit(xlog, y, 1)
    pred = sl_s * xlog + ic_s
    res_shape = float(np.max(np.abs(y - pred)) / max(np.max(np.abs(y)), 1e-30))
    # 白噪声对照
    y_w = nn[idx] / nn[idx] ** 2
    sl_w, ic_w = np.polyfit(xlog, y_w, 1)
    res_white = float(np.max(np.abs(y_w - (sl_w * xlog + ic_w))) / np.max(np.abs(y_w)))
    # 谱斜率
    dspec = powerlaw_ensemble(2 ** 14, 1, SEED + 602, 1.0, factor=8).ravel()
    s_spec = spec_slope(dspec)
    # 包络：2D 与 3D 两个状态标签共用标量噪声（H0 证态重叠恒等）
    SIG3 = (0.006, 0.010, 0.014)
    K6 = 200
    M6 = 2500
    env_rows = []
    for sg in SIG3:
        D = powerlaw_ensemble(NMAX, M6, SEED + 610 + int(sg * 1e4), 1.0, factor=4)
        Phi = np.cumsum(D * sg, axis=1)
        Vfull = np.ones(NMAX + 1)
        Vfull[1:] = np.abs(np.mean(np.exp(1j * Phi), axis=0))
        V = Vfull[1:]
        Vcl = np.exp(-0.5 * sg ** 2 * S_pink)
        se = np.sqrt(np.maximum(1.0 - Vcl ** 2, 0.0) / (2.0 * M6))
        tol = 3.0 * se + 0.03 * Vcl
        resid = np.abs(V[:K6] - Vcl[:K6])
        okk = bool(np.all(resid <= tol[:K6]))
        rel = float(np.max(resid / Vcl[:K6]))
        env_rows.append((sg, rel, okk))
    # k* 标度：1/f 与白噪声
    SIG4 = (0.01, 0.015, 0.025, 0.04)
    SIGW = (0.05, 0.07, 0.10, 0.14)
    kpinks, kwhite = [], []
    for sg in SIG4:
        D = powerlaw_ensemble(NMAX, 1500, SEED + 620 + int(sg * 1e4), 1.0, factor=4)
        Phi = np.cumsum(D * sg, axis=1)
        Vfull = np.ones(NMAX + 1)
        Vfull[1:] = np.abs(np.mean(np.exp(1j * Phi), axis=0))
        kp = kstar(Vfull)
        St = S_pink * sg ** 2 / 2.0
        kc = float(np.interp(np.log(2.0), St, np.arange(1, NMAX + 1)))
        kpinks.append((sg, kp, kc))
    for sg in SIGW:
        rng = np.random.default_rng(SEED + 630 + int(sg * 1e4))
        Phi = np.cumsum(rng.normal(0.0, sg, size=(1500, NMAX)), axis=1)
        Vfull = np.ones(NMAX + 1)
        Vfull[1:] = np.abs(np.mean(np.exp(1j * Phi), axis=0))
        kwhite.append((sg, kstar(Vfull)))
    lnk = np.log([s for s, _, _ in kpinks])
    lny = np.log([k for _, k, _ in kpinks])
    slope_p = float(np.polyfit(lnk, lny, 1)[0])
    lnkw = np.log([s for s, _ in kwhite])
    lnyw = np.log([k for _, k in kwhite])
    slope_w = float(np.polyfit(lnkw, lnyw, 1)[0])
    cl_dev = max(abs(k - c) / c for _, k, c in kpinks)
    ok6 = bool(res_shape < 5e-2 and res_white > 0.3
               and abs(s_spec + 1.0) < 0.12
               and all(ok for _, _, ok in env_rows)
               and -1.35 < slope_p < -0.75 and -2.25 < slope_w < -1.75
               and abs(slope_w - slope_p) > 0.6 and cl_dev < 0.12)
    report("H6 1/f 标量通道（2D/3D 共用）：包络、对数修正与标度指数", ok6,
           "谱斜率约 -1；S/k^2 对 ln k 残差<5e-2（白噪声>0.3）；三档 sigma 包络逐 k 在 3se+3%Vcl 内；1/f 斜率在(-1.35,-0.75)、白噪声(-2.25,-1.75)、差>0.6；闭式 k* 偏差<12%",
           "谱斜率%.3f；形状残差%.1e/白%.2f；包络%s；斜率1/f %.3f 白 %.3f 差%.3f；闭式最大差%.1f%%"
           % (s_spec, res_shape, res_white,
              "、".join("sigma=%.3f:%.1f%%%s" % (sg, r * 100, "" if ok else " FAIL")
                        for sg, r, ok in env_rows),
              slope_p, slope_w, abs(slope_w - slope_p), cl_dev * 100))

    # ---------- H7 装置谱换算（单幂律与混合谱，2D/3D 标量通道） ----------
    h7 = []
    for beta in (0.5, 1.0, 2.0):
        D = powerlaw_ensemble(NMAX, 5000, SEED + 700 + int(beta * 10), beta, factor=4)
        S = S_numeric_from_d(D)
        sg = float(np.sqrt(2.0 * np.log(2.0) / S[199]))
        D2 = powerlaw_ensemble(NMAX, 1500, SEED + 720 + int(beta * 10), beta, factor=4)
        Phi = np.cumsum(D2 * sg, axis=1)
        V = np.ones(NMAX + 1)
        V[1:] = np.abs(np.mean(np.exp(1j * Phi), axis=0))
        kp = kstar(V)
        St = S * sg ** 2 / 2.0
        kc = float(np.interp(np.log(2.0), St, np.arange(1, NMAX + 1)))
        h7.append(("beta=%.1f" % beta, sg, kp, kc, abs(kp - kc) / kc))
    for name, terms in (
        ("mixed_white", ((0.0, 1.0), (1.0, 0.3))),
        ("mixed_1f", ((1.0, 1.0), (0.0, 0.1))),
    ):
        D = mixed_ensemble(NMAX, 5000, SEED + 730 + len(name), terms, factor=4)
        S = S_numeric_from_d(D)
        sg = float(np.sqrt(2.0 * np.log(2.0) / S[199]))
        D2 = mixed_ensemble(NMAX, 1500, SEED + 740 + len(name), terms, factor=4)
        Phi = np.cumsum(D2 * sg, axis=1)
        V = np.ones(NMAX + 1)
        V[1:] = np.abs(np.mean(np.exp(1j * Phi), axis=0))
        kp = kstar(V)
        St = S * sg ** 2 / 2.0
        kc = float(np.interp(np.log(2.0), St, np.arange(1, NMAX + 1)))
        h7.append((name, sg, kp, kc, abs(kp - kc) / kc))
    ok7 = all(r <= 0.15 for *_, r in h7)
    report("H7 装置谱换算（单幂律与混合谱，2D/3D 标量通道）", ok7,
           "beta={0.5,1,2} 与两台混合谱的 k* 实测对闭式偏差 <=15%",
           "；".join("%s sigma=%.4f k*=%.1f 闭式%.1f 差%.1f%%"
                     % (n, sg, kp, kc, r * 100) for n, sg, kp, kc, r in h7))

    # ---------- H8 折线谱 S 路径与单 beta 退化（2D/3D 标量通道） ----------
    FCS = (0.005, 0.03, 0.1)
    CASES = ((0.5, 1.5), (1.5, 0.5))
    h8 = []
    for b1, b2 in CASES:
        for fc in FCS:
            D = broken_ensemble(NMAX, 4000, SEED + 800 + int(fc * 1e4) + int(b1 * 10),
                                b1, b2, fc, factor=4)
            S = S_numeric_from_d(D)
            sg = float(np.sqrt(2.0 * np.log(2.0) / S[199]))
            D2 = broken_ensemble(NMAX, 1200, SEED + 810 + int(fc * 1e4) + int(b1 * 10),
                                 b1, b2, fc, factor=4)
            Phi = np.cumsum(D2 * sg, axis=1)
            V = np.ones(NMAX + 1)
            V[1:] = np.abs(np.mean(np.exp(1j * Phi), axis=0))
            kp = kstar(V)
            St = S * sg ** 2 / 2.0
            kc = float(np.interp(np.log(2.0), St, np.arange(1, NMAX + 1)))
            # 三频段 beta 极差
            dspec = broken_ensemble(2 ** 14, 1, 900 + int(fc * 1e4) + int(b1 * 10),
                                    b1, b2, fc, factor=8).ravel()
            sa = spec_slope(dspec)
            sl = spec_slope(dspec, flo=4.0 / len(dspec), fhi=max(fc / 3.0, 2e-3))
            sh = spec_slope(dspec, flo=min(fc * 3.0, 0.3), fhi=0.4)
            spread = max(abs(sa - sl), abs(sa - sh), abs(sl - sh))
            h8.append((b1, b2, fc, kp, kc, abs(kp - kc) / kc, spread))
    max_dev8 = max(r[5] for r in h8)
    max_spread = max(r[6] for r in h8)
    ok8 = bool(max_dev8 <= 0.15 and max_spread > 0.3)
    report("H8 折线谱 S 路径与判行不稳（2D/3D 标量通道）", ok8,
           "六构型的 k*(数值 S 反解) 对逼近模拟偏差<=15%；三频段 beta 极差>0.3",
           "S 路径最大差 %.1f%%；判行极差 %.2f 至 %.2f；%s"
           % (max_dev8 * 100, min(r[6] for r in h8), max_spread,
              "；".join("(%.1f/%.1f,fc=%.3f) k*=%.1f 闭式%.1f 差%.1f%%"
                        % (b1, b2, fc, kp, kc, r * 100)
                        for b1, b2, fc, kp, kc, r, _ in h8)))

    # ---------- 出图 ----------
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    ax = axes[0]
    for key in main_keys:
        Vnum, Vcl = Vb_store[key]
        ax.semilogy(np.arange(K_B + 1), Vnum, "o-", ms=2.5, label="%s 数值" % key)
        ax.semilogy(np.arange(K_B + 1), Vcl, "k--", lw=0.7)
    ax.set_xlabel("升格次数 k")
    ax.set_ylabel("V_k")
    ax.set_title("H2 来源 B 闭式与 1D/2D/3D 数值")
    ax.legend(fontsize=7)

    ax = axes[1]
    for dd in (2, 3):
        sub = [r for r in h4 if r[0] == dd]
        ax.semilogy([r[1] for r in sub], [r[3] for r in sub], "o-", label="d=%d 实测 k*" % dd)
    ax.set_xscale("log")
    ax.set_xlabel("AR(1) 关联长度 xi")
    ax.set_ylabel("k*")
    ax.set_title("H4 标量 AR(1) 的 k* 压缩")
    ax.legend(fontsize=7)

    ax = axes[2]
    for j, key in enumerate(("d2_v53", "d3_v532")):
        sp = specs[key]
        for i, xi in enumerate(XIS_B):
            S_k = np.array([S_of(k, xi) for k in range(K_B5 + 1)])
            Vcl = sourceB_colored_closed(sp, SIG_ETA, S_k)
            ax.semilogy(np.arange(K_B5 + 1), Vcl, lw=1.0,
                        label="%s xi=%.1f" % (key, xi))
    ax.set_xlabel("升格次数 k")
    ax.set_ylabel("V_k")
    ax.set_title("H5 有记忆周期抖动（来源 B+AR1）")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(IMG, dpi=150)
    print("图已存 " + IMG)

    npass = sum(1 for _, ok, _, _ in rows if ok)
    print("判据合计 %d/%d，用时 %.1f 秒" % (npass, len(rows), time.time() - t0))


if __name__ == "__main__":
    main()
