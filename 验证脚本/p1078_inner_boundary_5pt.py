#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1078 号：内边界五点修复与三模分离重跑。

第 1031 号判否的根源定位是内边界阶依赖：j=0 行的三点格式 (v1-3v0)/h^2
对 l=2（v=r^3）精确，对 l=4（v=r^5）把边界值抬高 243/83=2.93 倍，且这是
近场整段的病（三点截断 h^2 v''''/12 对 r^5 相对 O(1)，不随 h->0 收缩）。
第 1072 号按第 1031 号推荐试了换变量（方案丙），波不传播，读数作废。
本轮走方案乙：u=r*Phi 变量不动，径向算子全场换五点，镜像点按阶幂律延拓。

延拓系数（l 偶，对 l=0,2,4 的 r^{l+1} 逐阶精确，手算核过）：
  j=0: v_-1=-v0, v_-2=-3^{l+1} v0 -> 分子 -v2+16v1+(3^{l+1}-46)v0
  j=1: v_-1=-v0                  -> 分子 -v3+16v2-30v1+17v0
  j>=2: 标准五点（对 r^5 全场精确，截断项 h^4 v^(6)/90 对五次多项式为零）
2.5D 无显式 l，只有 j=0 依赖 l：每步把 u0(theta) 做离散球谐投影（偶 L<=4，
即物理目标三档），按阶延拓后回投 g(theta)=sum c_L (3^{L+1}-16) Ybar_L0。
L_max 不上探到 14：D_L=3^{L+1} 的大系数会放大启动瞬态的高角向分量
（首跑 overflow 实测），L<=4 的 D_max=227 温和，且高 l 成分幅度 ~r0^{l+1}
本就极小。

读数窗口的教训（本轮首跑发现）：p1031 的 R_max=80、T_win=(60,95) 里，
波 t=40 到达外边界、反射 t=80 起回到探针——窗口后段被反射污染，一维
l=0 的带符号读数因此偏 88 度（l=0 无内边界问题，纯污染）。G3/G4 改用
第 1023 号干净参数（R_max=200、T_win=(100,145)，反射 t=240 之后），
带符号读数的解析符号表为 (-1,+1,-1)（sin 源约定下 e^{i(wt-wr)} 出射波
的 (-i)^{L+1} 相位，实部提取），与 c_L 的符号结构全局差一个负号，
比值链不受影响。

判据 G1 至 G5。设计与理论期望见
内部草稿/判据设计-内边界五点修复与三模分离重跑（第1078号）.md
"""
import numpy as np
from scipy.special import spherical_jn, lpmv

H = 0.1
NR = 800
DT = 0.005
TMAX = 100.0
T_WIN = (60.0, 95.0)
R_PROBE = 40.0
NTH = 24
OM = 0.5
W0 = 2 * OM
MU = 0.25
MTOT = 1.0
A_SRC = 2.2
SHELL_W = 0.25
C00 = 1.0 / np.sqrt(4 * np.pi)
C20 = -(2.0 / 7.0) * np.sqrt(5.0 / (4 * np.pi))
C40 = 1.0 / (7.0 * np.sqrt(4 * np.pi))
LMAX = 4
# 干净读数参数（第 1023 号）：反射波 t=240 才回探针，窗口 (100,145) 在其前
PAR_CLEAN = dict(nr=2000, dt=0.01, tmax=150.0, win=(100.0, 145.0))
# 2.5D 干净读数参数：N_theta=48 配 dt=0.0025（角向 CFL），R_max=200 避反射
PAR_CLEAN_25D = dict(nr=2000, dt=0.0025, tmax=150.0, win=(100.0, 145.0))
NTH_READ = 48
FAIL = []


def chk(x, tag):
    ok = np.all(np.isfinite(x))
    if not ok:
        print("  [chk] %s 非有限值（验证规范其六，终止读数）" % tag)
    return ok


def shell(r, a, width=SHELL_W):
    return (4 * np.pi * a ** 2) ** -1 * (2 * np.pi * width ** 2) ** -0.5 \
        * np.exp(-(r - a) ** 2 / (2 * width ** 2))


def lap5(v, ell):
    """全场五点径向二阶导，j=0,1 按阶幂律延拓（l 偶）。"""
    h2 = H * H
    lap = np.empty_like(v)
    lap[2:-2] = (-v[4:] + 16 * v[3:-1] - 30 * v[2:-2]
                 + 16 * v[1:-3] - v[:-4]) / (12 * h2)
    lap[1] = (-v[3] + 16 * v[2] - 30 * v[1] + 17 * v[0]) / (12 * h2)
    lap[0] = (-v[2] + 16 * v[1] + (3.0 ** (ell + 1) - 46.0) * v[0]) / (12 * h2)
    lap[-2] = (v[-3] - 2 * v[-2] + v[-1]) / h2
    lap[-1] = (2 * v[-2] - 2 * v[-1]) / h2
    return lap


def lap3(v):
    """三点对照（第 1031 号同款：j=0 镜像 v_-1=-v0，外边界零梯度）。"""
    h2 = H * H
    lap = np.empty_like(v)
    lap[1:-1] = (v[2:] - 2 * v[1:-1] + v[:-2]) / h2
    lap[0] = (v[1] - 3 * v[0]) / h2
    lap[-1] = (2 * v[-2] - 2 * v[-1]) / h2
    return lap


def run1d(ell, bnd="5pt", tmax=TMAX, dt=DT, nr=NR, pulse=None,
          probes=(R_PROBE,)):
    """一维 l 通道。bnd=5pt（修复版）或 3pt（第 1031 号对照）。

    pulse=None 用第 1023 号薄壳源（源驱动，零起步）；pulse=(rc,sig,amp)
    用高斯波包无源演化（G1），正规起步 v1 = v0 + dt^2/2 L v0。
    """
    r = (np.arange(nr) + 0.5) * H
    geo = ell * (ell + 1.0) / r ** 2
    a_k = (MTOT / OM ** 2) ** (1.0 / 3.0)
    Aq = 2 * MU * a_k ** 2 * OM ** 2
    W = shell(r, A_SRC)
    lapf = (lambda v: lap5(v, ell)) if bnd == "5pt" else lap3
    probes = np.atleast_1d(np.asarray(probes, dtype=float))
    iprs = [int(np.argmin(np.abs(r - rp))) for rp in probes]
    nsteps = int(tmax / dt)
    rec = np.zeros((nsteps, len(iprs)))
    v0 = np.zeros(nr)
    if pulse is not None:
        rc, sig, amp = pulse
        v0 = amp * np.exp(-(r - rc) ** 2 / (2 * sig ** 2))
    v1 = v0.copy()
    if pulse is not None:
        v1 = v0 + 0.5 * dt ** 2 * (lapf(v0) - geo * v0)
    for k in range(nsteps):
        tk = (k + 1) * dt
        src = 0.0 if pulse is not None \
            else r * (8 * np.pi * Aq * np.sin(W0 * tk) * W)
        v2 = 2 * v1 - v0 + dt ** 2 * (lapf(v1) - geo * v1 + src)
        v0, v1 = v1, v2
        rec[k] = v1[iprs]
    t = (np.arange(nsteps) + 1) * dt
    return t, rec, Aq, W, r


def amp_cplx(t, u, win, rp=R_PROBE):
    """复振幅 z e^{-i w r_p}：剥掉传播相位后的完整复数。

    sin 源约定下出射波 sin(w t - w r - (L+1)pi/2) 的带符号读数在实部，
    解析符号表 (-1,+1,-1)（L=0,2,4）。近场相位修正 ~ 1/(w r_p) 量级。
    """
    msk = (t >= win[0]) & (t <= win[1])
    tt = t[msk]
    M = np.column_stack([np.cos(W0 * tt), np.sin(W0 * tt), np.ones_like(tt)])
    coef, *_ = np.linalg.lstsq(M, u[msk], rcond=None)
    z = coef[0] + 1j * coef[1]
    return z * np.exp(-1j * W0 * rp)


def make_grid(nth=NTH):
    th = (np.arange(nth) + 0.5) * (np.pi / nth)
    dth = np.pi / nth
    return th, dth, np.sin(th), np.sin(th + dth / 2), np.sin(th - dth / 2)


def ang_op(u, m, g):
    th, dth, STH, SP, SM = g
    out = np.empty_like(u)
    out[..., 1:-1] = (SP[1:-1] * (u[..., 2:] - u[..., 1:-1])
                      - SM[1:-1] * (u[..., 1:-1] - u[..., :-2])) \
        / (dth ** 2 * STH[1:-1])
    out[..., 0] = SP[0] * (u[..., 1] - u[..., 0]) / (dth ** 2 * STH[0])
    out[..., -1] = -SM[-1] * (u[..., -1] - u[..., -2]) / (dth ** 2 * STH[-1])
    if m != 0:
        out -= m * m / STH ** 2 * u
    return out


class ProjExt(object):
    """j=0 的按阶投影延拓：g(th) = sum_L c_L (3^{L+1}-16) Ybar_L0(th)。

    c_L 是 u0 的离散投影系数（质量矩阵求逆吸收 N_theta=24 的非正交）。
    L_max=4：D_L=3^{L+1} 的大系数放大启动瞬态的高角向分量（首跑 overflow
    实测），只延拓物理目标三档，D_max=227 温和。
    """

    def __init__(self, th, dth, lmax=LMAX):
        Ls = np.arange(0, lmax + 1, 2)
        w = np.cos(th - dth / 2) - np.cos(th + dth / 2)
        Yb = np.array([np.sqrt((2 * L + 1) / (4 * np.pi))
                       * lpmv(0, L, np.cos(th)) for L in Ls])
        P = (Yb * w) @ Yb.T
        self.Pinv = np.linalg.inv(P)
        self.Yb = Yb
        self.w = w
        self.D = 3.0 ** (Ls + 1.0) - 16.0
        print("  投影矩阵 %dx%d，条件数 %.2f；延拓系数 D_L = %s"
              % (P.shape[0], P.shape[0], np.linalg.cond(P),
                 np.array2string(self.D, precision=1)))

    def __call__(self, u0):
        b = self.Yb @ (self.w * u0)
        c = self.Pinv @ b
        return (c * self.D) @ self.Yb


def lap_m0(u, ext, bnd, h2):
    """2.5D 径向五点（bnd=5pt，j=0 投影延拓）或三点（对照）。"""
    lapr = np.empty_like(u)
    if bnd == "5pt":
        lapr[2:-2] = (-u[4:] + 16 * u[3:-1] - 30 * u[2:-2]
                      + 16 * u[1:-3] - u[:-4]) / (12 * h2)
        lapr[1] = (-u[3] + 16 * u[2] - 30 * u[1] + 17 * u[0]) / (12 * h2)
        lapr[0] = (-u[2] + 16 * u[1] - 30 * u[0] + ext(u[0])) / (12 * h2)
        lapr[-2] = (u[-3] - 2 * u[-2] + u[-1]) / h2
        lapr[-1] = (2 * u[-2] - 2 * u[-1]) / h2
    else:
        lapr[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / h2
        lapr[0] = (u[1] - 3 * u[0]) / h2
        lapr[-1] = (2 * u[-2] - 2 * u[-1]) / h2
    return lapr


def run_m0(g, bnd="5pt", tmax=TMAX, dt=DT, nr=NR, pulse=None,
           probes=(R_PROBE,), F=None):
    """2.5D m=0 档（第 1031 号 run_m 的 m=0 分支），j=0 五点+投影延拓。

    F=None 用第 1031 号源剖面 sin^4 theta；也可传单阶剖面（如 Ybar40）
    做单阶退化诊断。
    """
    th, dth, STH, SP, SM = g
    nth = th.size
    r = (np.arange(nr) + 0.5) * H
    h2 = H * H
    a_k = (MTOT / OM ** 2) ** (1.0 / 3.0)
    Aq = 2 * MU * a_k ** 2 * OM ** 2
    W = shell(r, A_SRC)
    if F is None:
        F = np.sin(th) ** 4
    probes = np.atleast_1d(np.asarray(probes, dtype=float))
    iprs = [int(np.argmin(np.abs(r - rp))) for rp in probes]
    nsteps = int(tmax / dt)
    rec = np.zeros((nsteps, len(iprs), nth))
    ext = ProjExt(th, dth) if bnd == "5pt" else None
    inv_r2 = 1.0 / r ** 2
    u0 = np.zeros((nr, nth))
    if pulse is not None:
        rc, sig, amp = pulse
        u0 = amp * np.exp(-(r - rc) ** 2 / (2 * sig ** 2))[:, None] \
            * F[None, :]
    u1 = u0.copy()
    if pulse is not None:
        u1 = u0 + 0.5 * dt ** 2 * (
            lap_m0(u0, ext, bnd, h2) + ang_op(u0, 0, g) * inv_r2[:, None])
    for k in range(nsteps):
        tk = (k + 1) * dt
        lapr = lap_m0(u1, ext, bnd, h2)
        ang = ang_op(u1, 0, g) * inv_r2[:, None]
        if pulse is None:
            src = (r[:, None] * (8 * np.pi * Aq * np.sin(W0 * tk)
                                 * W[:, None])) * F[None, :]
        else:
            src = 0.0
        u2 = 2 * u1 - u0 + dt ** 2 * (lapr + ang + src)
        u0, u1 = u1, u2
        rec[k] = u1[iprs]
    t = (np.arange(nsteps) + 1) * dt
    return t, rec, Aq, W, r


def measure_speed(t, rec2, r_emit, p1, p2, win=8.0):
    """双探针峰到达时差分测速。rec2: (nsteps, 2) 的探针记录。"""
    ta = []
    for j, rp in enumerate([p1, p2]):
        t_exp = rp - r_emit
        msk = (t >= t_exp - win) & (t <= t_exp + win)
        ta.append(t[msk][np.argmax(np.abs(rec2[msk, j]))])
    return (p2 - p1) / (ta[1] - ta[0]), ta


def g1_propagation():
    print("\n[G1] 传播第一判据：波包双探针测速（先于一切本征检验）")
    r_emit, sig = 5.0, 1.5
    p1, p2 = 15.0, 25.0
    lam_rad = PAR_CLEAN["dt"] ** 2 * 62.0 / (12 * H * H)
    dt25 = PAR_CLEAN_25D["dt"]
    dth48 = np.pi / NTH_READ
    lam_ang = dt25 ** 2 * 4.0 / dth48 ** 2 / (0.5 * H) ** 2
    print("  稳定域估计：一维(G3, dt=%.3f) dt2*lam=%.3f，2.5D(N_theta=48, "
          "dt=%.4f) 含角向 dt2*lam=%.3f（<4）"
          % (PAR_CLEAN["dt"], lam_rad, dt25, lam_rad + lam_ang))
    res = {}
    for tag, ell in [("1d l=0", 0), ("1d l=2", 2)]:
        t, rec, *_ = run1d(ell, tmax=40.0, pulse=(r_emit, sig, 1.0),
                           probes=(p1, p2))
        if not chk(rec, "G1 " + tag):
            FAIL.append("G1")
            return res
        v_obs, ta = measure_speed(t, rec, r_emit, p1, p2)
        res[tag] = v_obs
        print("  %s: 到达 t=%.4f/%.4f，速度 %.5f（|v-1|=%.2e）"
              % (tag, ta[0], ta[1], v_obs, abs(v_obs - 1.0)))
    # 2.5D m=0 波包（第 1072 号的教训：传播检查覆盖升维装置，且与 G4 同配置）
    th_eq = NTH_READ // 2
    g = make_grid(NTH_READ)
    t, rec, *_ = run_m0(g, tmax=40.0, dt=dt25, pulse=(r_emit, sig, 1.0),
                        probes=(p1, p2))
    if not chk(rec, "G1 2.5D"):
        FAIL.append("G1")
        return res
    v25, ta = measure_speed(t, rec[:, :, th_eq], r_emit, p1, p2)
    res["2.5D m=0"] = v25
    print("  2.5D m=0（赤道）: 到达 t=%.4f/%.4f，速度 %.5f（|v-1|=%.2e）"
          % (ta[0], ta[1], v25, abs(v25 - 1.0)))
    d0 = abs(res["1d l=0"] - 1.0)
    if d0 > 0.05:
        FAIL.append("G1")
        print("  G1 FAIL：l=0 自由传播速度偏离 %.3f" % d0)
    else:
        print("  G1 PASS（l=0 严格；l=2 与 2.5D 为参考读数）")
    return res


def g2_static():
    print("\n[G2] 五点算子对正则解 r^{l+1} 的静态精确性")
    r = (np.arange(NR) + 0.5) * H
    ok = True
    for ell in [0, 2, 4]:
        v = r ** (ell + 1.0)
        lap = lap5(v, ell)[:-2]
        exact = ell * (ell + 1.0) * v[:-2] / r[:-2] ** 2
        # 检验范围排除最外两点：外边界零梯度格式不是本轮对象（与 p1031 一致）
        if ell == 0:
            err = np.max(np.abs(lap))
            print("  l=0: max|lap| = %.2e（应为 0）" % err)
            ok &= bool(err < 1e-9)
        else:
            rel = np.max(np.abs(lap / exact - 1.0))
            print("  l=%d: 全场 max 相对误差 = %.2e" % (ell, rel))
            ok &= bool(rel < 1e-9)
        if ell == 4:
            j03 = lap3(v)
            print("  [对照] 三点 j=0 相对误差 %+.3f（第 1031 号根源复现）"
                  % (j03[0] / exact[0] - 1.0))
            rel_bad = abs(lap5(v, 2)[0] / exact[0] - 1.0)
            print("  [替身 G5a] 延拓系数焊死 l=2：j=0 相对误差 %.3f（应 >1e-6）"
                  % rel_bad)
            if rel_bad < 1e-6:
                FAIL.append("G5")
    if not ok:
        FAIL.append("G2")


def g3_green():
    print("\n[G3] 一维三档带符号振幅对格林（干净窗口 R_max=200）")
    print("  判据两层：幅值比进 3%；相对相位（对 L=0）对解析")
    print("  -L*pi/2 + L(L+1)/(2*w*r_p)（球 Hankel 渐近近场修正）进 3°。")
    ok = True
    ph0 = None
    for ell in [0, 2, 4]:
        pred = None
        pc = {k: v for k, v in PAR_CLEAN.items() if k != "win"}
        z5 = None
        for tag, bnd in [("五点", "5pt"), ("三点", "3pt")]:
            t, rec, Aq, W, r = run1d(ell, bnd=bnd, **pc)
            if not chk(rec[:, 0], "G3 l=%d %s" % (ell, tag)):
                FAIL.append("G3")
                return
            z = amp_cplx(t, rec[:, 0], PAR_CLEAN["win"])
            if tag == "五点":
                z5 = z
            if pred is None:
                pred = 8 * np.pi * Aq * np.sum(
                    spherical_jn(ell, W0 * r) * W * r ** 2 * H)
            if tag == "三点":
                ph3 = np.degrees(np.angle(z))
        ratio_amp = abs(z5) / pred
        ph = np.degrees(np.angle(z5))
        if ell == 0:
            ph0 = ph
        dth_deg = (ph - ph0
                   - np.degrees(-ell * np.pi / 2
                                + ell * (ell + 1.0) / (2 * W0 * R_PROBE)))
        dth_deg = (dth_deg + 180.0) % 360.0 - 180.0
        print("  l=%d: pred=%.6f  幅值比 %.4f（限 3%%）  相位 %+.2f°，"
              "相对相位对解析偏 %+.2f°（限 3°）"
              % (ell, pred, ratio_amp, ph, dth_deg))
        ok &= bool(abs(ratio_amp - 1.0) < 0.03 and abs(dth_deg) < 3.0)
    if not ok:
        FAIL.append("G3")
        print("  G3 FAIL")
    else:
        print("  G3 PASS：三档幅值进 3%、相对相位进 3°（含近场修正逐位吻合）")


def g4_e1_rerun():
    print("\n[G4] E1 重跑：2.5D m=0 档三模分离（投影延拓五点，干净窗口）")
    print("  三处修正：复振幅投影（实部剖面是相位失配的相干叠加，p1031 E1")
    print("  主伪影）；解析预期用完整积分 ∫j_L W r²dr（单点 j_L(w a) 漏壳宽")
    print("  修正 9%）；N_theta=48 配 dt=0.0025（半格网格投影泄漏 ~Δθ²，")
    print("  N_theta=24 下 l=4 读数超 54%，48 降到 13.5%）。")
    g = make_grid(NTH_READ)
    th, dth = g[0], g[1]
    w = dth * np.sin(th)
    pc25 = {k: v for k, v in PAR_CLEAN_25D.items() if k != "win"}
    win = PAR_CLEAN_25D["win"]
    t, rec, Aq, W, r = run_m0(g, bnd="5pt", **pc25)
    if not chk(rec, "G4"):
        FAIL.append("G4")
        return
    Yb = [np.sqrt((2 * L + 1) / (4 * np.pi)) * lpmv(0, L, np.cos(th))
          for L in [0, 2, 4]]
    gi = [8 * np.pi * Aq * np.sum(spherical_jn(L, W0 * r) * W * r ** 2 * H)
          for L in [0, 2, 4]]
    c = [C00, C20, C40]
    pred = [c[i] * gi[i] for i in range(3)]

    def readout(t_, rec1):
        """复振幅投影：Z(theta) 复数剖面 -> aL_hat（复）。"""
        Z = np.array([amp_cplx(t_, rec1[:, j], win) for j in range(NTH_READ)])
        return [np.sum(Z * Yb[i] * w) / np.sum(Yb[i] ** 2 * w)
                for i in range(3)]

    aL_hat = readout(t, rec[:, 0, :])
    mag = [abs(a) for a in aL_hat]
    ratio_obs = mag[1] / mag[0]
    ratio_pred = abs(pred[1]) / abs(pred[0])
    d20 = abs(ratio_obs / ratio_pred - 1.0)
    ratio_obs4 = mag[2] / mag[0]
    ratio_pred4 = abs(pred[2]) / abs(pred[0])
    d40 = abs(ratio_obs4 / ratio_pred4 - 1.0)
    print("  aL_hat 幅值: L0=%.6e  L2=%.6e  L4=%.6e" % tuple(mag))
    print("  aL_hat 相位: L0=%+.2f°  L2=%+.2f°  L4=%+.2f°"
          % tuple(np.degrees(np.angle(aL_hat))))
    print("  |a2/a0| = %.6f，解析（积分）%.6f，偏差 %.4f（限 0.10）"
          % (ratio_obs, ratio_pred, d20))
    print("  |a4/a0| = %.6e，解析（积分）%.6e，偏差 %.4f（限 0.25）"
          % (ratio_obs4, ratio_pred4, d40))
    if d20 > 0.10 or d40 > 0.25:
        FAIL.append("G4")
        print("  G4 FAIL：多阶混合不符")
    else:
        print("  G4 PASS")
    # 三点对照（p1031 原配置 N_theta=24/dt=0.005/污染窗口，展示伪影构成）
    g24 = make_grid(NTH)
    th24 = g24[0]
    w24 = np.pi / NTH * np.sin(th24)
    Yb24 = [np.sqrt((2 * L + 1) / (4 * np.pi)) * lpmv(0, L, np.cos(th24))
            for L in [0, 2, 4]]
    t3, rec3, *_ = run_m0(g24, bnd="3pt", nr=NR, dt=DT, tmax=TMAX)
    if chk(rec3, "G4 三点对照"):
        Z3 = np.array([amp_cplx(t3, rec3[:, 0, j], T_WIN).real
                       for j in range(NTH)])
        aL3_old = [np.sum(Z3 * Yb24[i] * w24) / np.sum(Yb24[i] ** 2 * w24)
                   for i in range(3)]
        Z3c = np.array([amp_cplx(t3, rec3[:, 0, j], T_WIN)
                        for j in range(NTH)])
        aL3c = [np.sum(Z3c * Yb24[i] * w24) / np.sum(Yb24[i] ** 2 * w24)
                for i in range(3)]
        print("  [对照] 三点版（p1031 原配置）旧实部投影 a2/a0 = %+.6f"
              "（p1031 读数 -0.575）；同读数复投影 |a2/a0| = %.6f"
              % (aL3_old[1] / aL3_old[0], abs(aL3c[1]) / abs(aL3c[0])))
    # 恒真替身（G5b）：去权重
    ratio_flat = abs(c[1]) / abs(c[0])
    d_flat = abs(ratio_obs / ratio_flat - 1.0)
    print("  [替身 G5b] 去权重预期 %.6f，偏离 %.4f（要求 >0.30）"
          % (ratio_flat, d_flat))
    if d_flat <= 0.30:
        FAIL.append("G5")


def g5_variants():
    print("\n[G5c] 恒真链：G1 波幅加倍与 sigma 减半的测速不变性")
    r_emit, p1, p2 = 5.0, 15.0, 25.0
    ok = True
    for tag, amp, sig in [("幅x2", 2.0, 1.5), ("sigma=0.75", 1.0, 0.75)]:
        t, rec, *_ = run1d(0, tmax=40.0, pulse=(r_emit, sig, amp),
                           probes=(p1, p2))
        if not chk(rec, "G5c " + tag):
            FAIL.append("G5")
            return
        v_obs, _ = measure_speed(t, rec, r_emit, p1, p2)
        print("  %s: 速度 %.5f" % (tag, v_obs))
        ok &= bool(abs(v_obs - 1.0) < 0.05)
    if not ok:
        FAIL.append("G5")
        print("  G5c FAIL：测速对幅度/宽度敏感，G1 判据无内容")
    else:
        print("  G5c PASS")


def main():
    print("第 1078 号：内边界五点修复与三模分离重跑")
    g1_propagation()
    g2_static()
    g3_green()
    g4_e1_rerun()
    g5_variants()
    print("\n判据 %d/5" % (5 - len(FAIL))
          + ("，FAIL: %s" % FAIL if FAIL else ""))


if __name__ == "__main__":
    main()
