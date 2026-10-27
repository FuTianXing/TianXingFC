#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1002 号：球谐一维装置下的端到端链路。

把第 994 号的源时程接进球对称一维传播装置，读出远场反比律、推迟时间、四极矩
标度、无色散与行波关系，判"源侧解析 -> 传播 -> 远场读数"是否闭合。
设计与理论期望见
内部草稿/判据设计-球谐一维端到端：从994号源时程到远场反比律与推迟（第1002号）.md

平直背景、l=2 扇区，v = r*h 变换后的方程
    v_tt = v_rr - 6 v / r^2 + r*S(r,t)
    S = 8 pi * Aq * sin(2 omega t) * W(r)

绝对系数不作判据（球谐角向归一化在简化装置里未严格定义），改用比值形式：
S4 判"远场振幅比 = 四极辐射积分比"，角向常数在比值中抵消。
"""
import numpy as np

H = 0.1
R_MAX = 200.0
SIG = 0.8
DT = 0.025
TMAX = 180.0
T_WIN = (110.0, 175.0)
PROBES = [40.0, 60.0, 80.0, 100.0]
MU = 0.25
MTOT = 1.0
FAIL = []


def profile():
    return (np.arange(int(R_MAX / H)) + 0.5) * H


def w3(r, sig):
    return (2 * np.pi * sig ** 2) ** -1.5 * np.exp(-r ** 2 / (2 * sig ** 2))


def run(omega_o=0.5, pot=True, speed=1.0, sig=SIG, ell=2):
    r = profile()
    n = r.size
    h2 = H * H
    geo = ell * (ell + 1.0) / r ** 2 if pot else np.zeros(n)
    W = w3(r, sig)
    a = (MTOT / omega_o ** 2) ** (1.0 / 3.0)
    Aq = 2 * MU * a ** 2 * omega_o ** 2
    fsrc = 2 * omega_o
    ipr = np.array([int(np.argmin(np.abs(r - p))) for p in PROBES])
    nsteps = int(TMAX / DT)
    rv = np.zeros((len(PROBES), nsteps))
    rt = np.zeros_like(rv)
    rr = np.zeros_like(rv)
    v0 = np.zeros(n)
    v1 = np.zeros(n)
    for k in range(nsteps):
        tk = (k + 1) * DT
        lap = np.zeros(n)
        lap[1:-1] = (v1[2:] - 2 * v1[1:-1] + v1[:-2]) / h2
        lap[0] = (v1[1] - 3 * v1[0]) / h2
        lap[-1] = (2 * v1[-2] - 2 * v1[-1]) / h2
        rhs = speed ** 2 * lap - geo * v1
        src = r * (8 * np.pi * Aq * np.sin(fsrc * tk) * W)
        v2 = 2 * v1 - v0 + DT ** 2 * (rhs + src)
        v0, v1 = v1, v2
        rv[:, k] = v1[ipr]
        rt[:, k] = (v1[ipr] - v0[ipr]) / DT
        rr[:, k] = (v1[ipr + 2] - v1[ipr - 2]) / (4 * H)
    return dict(t=(np.arange(nsteps) + 1) * DT, v=rv, vt=rt, vr=rr,
                Aq=Aq, a=a, probes=np.array(PROBES), sig=sig, omega_o=omega_o)


def win(res):
    t = res["t"]
    return (t >= T_WIN[0]) & (t <= T_WIN[1])


def amp(res, i=0):
    s = res["v"][i, win(res)]
    return np.abs(s - s.mean()).max()


def amps(res):
    return np.array([amp(res, i) for i in range(len(PROBES))])


def phase(res, i, ws):
    """单频拟合 s = C cos(ws t) + D sin(ws t) + E，返回初相。"""
    t = res["t"][win(res)]
    s = res["v"][i, win(res)]
    M = np.column_stack([np.cos(ws * t), np.sin(ws * t), np.ones_like(t)])
    coef, *_ = np.linalg.lstsq(M, s, rcond=None)
    return np.arctan2(-coef[1], coef[0])


def delay(res, i, j, dist):
    """点 i 与点 j 之间的传播延迟：相位差的缠绕用几何距离解开。"""
    ws = 2 * res["omega_o"]
    dphi = (phase(res, i, ws) - phase(res, j, ws)) % (2 * np.pi)
    target = (ws * dist) % (2 * np.pi)
    diff = ((dphi - target + np.pi) % (2 * np.pi)) - np.pi
    return (ws * dist + diff) / ws


def quad_moment(sig, r):
    """四极辐射积分 int j2(w r') W(r'; sig) r'^2 dr'（w=1）。"""
    from scipy.special import spherical_jn
    ws = 1.0
    return np.sum(spherical_jn(2, ws * r) * w3(r, sig) * r ** 2 * H)


def diffusion_farfield():
    """扩散替身独立装置：抛物型无有限速度波前，远场应按趋肤深度指数衰减。"""
    h, rmax, dt, tmax = 0.2, 140.0, 0.02, 160.0
    r = (np.arange(int(rmax / h)) + 0.5) * h
    n = r.size
    W = w3(r, 4.0)
    ip10 = int(np.argmin(np.abs(r - 10.0)))
    ip100 = int(np.argmin(np.abs(r - 100.0)))
    v = np.zeros(n)
    rec = np.zeros((2, int(tmax / dt)))
    for k in range(int(tmax / dt)):
        tk = (k + 1) * dt
        lap = np.zeros(n)
        lap[1:-1] = (v[2:] - 2 * v[1:-1] + v[:-2]) / h ** 2
        lap[0] = (v[1] - v[0]) / h ** 2
        lap[-1] = (v[-2] - v[-1]) / h ** 2
        v = v + dt * (lap + r * (8 * np.pi * 0.315 * np.sin(tk) * W))
        rec[0, k] = v[ip10]
        rec[1, k] = v[ip100]
    return np.abs(rec[0]).max(), np.abs(rec[1]).max()


def check(name, ok, detail):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAIL.append(name)


def main():
    print("第 1002 号：球谐一维端到端")
    base = run(omega_o=0.5, pot=True)
    t = base["t"]
    A = amps(base)
    r = profile()
    print(f"  装置：Aq={base['Aq']:.6f}  a={base['a']:.6f}  sig={base['sig']}  "
          f"离心势垒 r*=sqrt(6)/w={np.sqrt(6) / 1.0:.3f}  nsteps={t.size}")

    # S1 因果前兆
    pre = np.abs(base["v"][3, t < 96.0]).max()
    ref = np.abs(base["v"][3, win(base)]).max()
    check("S1 无前兆", pre < 1e-3 * ref,
          f"r=100 处 t<96 时 max|v|={pre:.3e}，稳态={ref:.3e}，比值={pre / ref:.3e}（阈值 1e-3）")

    # S2 远场反比律
    spread = (A.max() - A.min()) / A.mean()
    check("S2 远场反比律", spread < 0.03,
          f"四点振幅 {np.array2string(A, precision=6)}，散布={spread:.4f}（阈值 0.03）")

    # S3 推迟等于距离
    dly = delay(base, 0, 3, 60.0)
    check("S3 推迟等于距离", abs(dly - 60.0) / 60.0 < 0.01,
          f"r=40 与 r=100 相位延迟={dly:.4f}（期望 60），相对偏差={abs(dly - 60) / 60:.5f}")

    # S4 四极矩标度：远场振幅比 = 四极辐射积分比
    s1, s2 = 0.4, 0.6
    q1, q2 = quad_moment(s1, r), quad_moment(s2, r)
    pred4 = q2 / q1
    e1 = run(omega_o=0.5, pot=True, sig=s1)
    e2 = run(omega_o=0.5, pot=True, sig=s2)
    got4 = amp(e2, 0) / amp(e1, 0)
    check("S4 四极矩标度", abs(got4 / pred4 - 1.0) < 0.03,
          f"A(0.6)/A(0.4)={got4:.6f}，四极积分比={pred4:.6f}，比值={got4 / pred4:.6f}"
          f"（若由源总量决定则比值应为 1，实测显著偏离）")

    # S5 无色散：两个频率的相速一致
    h1 = run(omega_o=0.4, pot=True)
    h2 = run(omega_o=0.6, pot=True)
    d1 = delay(h1, 0, 3, 60.0)
    d2 = delay(h2, 0, 3, 60.0)
    check("S5 无色散", abs(d1 - d2) / 60.0 < 0.01,
          f"w=0.8 档延迟={d1:.4f}，w=1.2 档延迟={d2:.4f}，相对差={abs(d1 - d2) / 60:.5f}")

    # S6 行波关系 v_r = -v_t
    seg = win(base)
    dev = []
    for i in range(len(PROBES)):
        vt = base["vt"][i, seg] - base["vt"][i, seg].mean()
        vr = base["vr"][i, seg] - base["vr"][i, seg].mean()
        dev.append(np.abs(vr + vt).mean() / np.abs(vt).mean())
    dev = np.array(dev)
    check("S6 行波关系", dev.max() < 0.05,
          f"四点 |v_r+v_t|/|v_t| = {np.array2string(dev, precision=5)}（阈值 0.05）")

    print("  替身检验：")
    a10, a100 = diffusion_farfield()
    check("T1 扩散替身使 S2 FAIL", a100 / a10 < 1e-3,
          f"扩散档 A(100)/A(10)={a100 / a10:.3e}（波动档 {A[3] / A[0]:.4f}）")

    dsp = run(omega_o=0.5, pot=True, sig=0.4, ell=3)
    dsp2 = run(omega_o=0.5, pot=True, sig=0.6, ell=3)
    got_t2 = amp(dsp2, 0) / amp(dsp, 0)
    check("T2 势项阶数替身使 S4 FAIL", abs(got_t2 / pred4 - 1.0) > 0.03,
          f"l=3 档 A(0.6)/A(0.4)={got_t2:.6f}，j2 预测={pred4:.6f}，"
          f"偏离={abs(got_t2 / pred4 - 1):.4f}")

    sp = run(omega_o=0.5, pot=True, speed=0.97)
    d9 = delay(sp, 0, 3, 60.0)
    check("T3 波速替身使 S3 FAIL", abs(d9 - 60.0) / 60.0 > 0.01,
          f"波速 0.97 档延迟={d9:.4f}（应 61.86 而非 60），偏差={abs(d9 - 60) / 60:.4f}")

    print("  装置读数（不作判据）：")
    npot = run(omega_o=0.5, pot=False)
    print(f"    有势档远场振幅/2Aq = {A.mean() / (2 * base['Aq']):.6f}")
    print(f"    无势档远场振幅/2Aq = {amp(npot, 0) / (2 * base['Aq']):.6f}")
    print(f"    离心势压制因子（有势/无势）= {A.mean() / amp(npot, 0):.6f}")

    print(f"\n判据结果：{6 - len(FAIL)}/6 通过" + ("" if not FAIL else f"，FAIL={FAIL}"))
    return FAIL


if __name__ == "__main__":
    main()
