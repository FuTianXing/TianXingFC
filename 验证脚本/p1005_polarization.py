#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1005 号：偏振——单向绕转导出圆偏振。

沿用第 1002 号的球谐一维装置（平直、l=2、v=rh），两个张量分量 h+ 与 hx 共用
同一方程，源时程只差相位 pi/2。判远场的相位差、等幅与复轨迹圆度。
设计与理论期望见
内部草稿/判据设计-偏振：单向绕转导出圆偏振，两个偏振通道的远场相位差（第1005号）.md

理论：h+ 正比于 -cos(2wt)，hx 正比于 -sin(2wt)，等幅且相位差 pi/2，
复数 z = h+ + i hx 在复平面上画圆（螺旋度单侧）。
"""
import numpy as np

H = 0.1
R_MAX = 200.0
SIG = 0.8
DT = 0.025
TMAX = 180.0
T_WIN = (120.0, 175.0)
PROBES = [40.0, 60.0, 80.0, 100.0]
MU = 0.25
MTOT = 1.0
OM = 0.5
FAIL = []


def profile():
    return (np.arange(int(R_MAX / H)) + 0.5) * H


def w3(r, sig=SIG):
    return (2 * np.pi * sig ** 2) ** -1.5 * np.exp(-r ** 2 / (2 * sig ** 2))


def run(ph=0.0, amp_scale=1.0):
    """ph=0 给 h+ 通道，ph=pi/2 给 hx 通道（源相差 pi/2），amp_scale=0 作置零替身。"""
    r = profile()
    n = r.size
    h2 = H * H
    geo = 6.0 / r ** 2
    W = w3(r)
    a = (MTOT / OM ** 2) ** (1.0 / 3.0)
    Aq = 2 * MU * a ** 2 * OM ** 2 * amp_scale
    fs = 2 * OM
    tr = 2 * 2 * np.pi / fs          # 两个源周期的平滑启动
    ipr = np.array([int(np.argmin(np.abs(r - p))) for p in PROBES])
    nsteps = int(TMAX / DT)
    rv = np.zeros((len(PROBES), nsteps))
    v0 = np.zeros(n)
    v1 = np.zeros(n)
    for k in range(nsteps):
        tk = (k + 1) * DT
        env = 1.0 if tk > tr else np.sin(0.5 * np.pi * tk / tr) ** 2
        lap = np.zeros(n)
        lap[1:-1] = (v1[2:] - 2 * v1[1:-1] + v1[:-2]) / h2
        lap[0] = (v1[1] - 3 * v1[0]) / h2
        lap[-1] = (2 * v1[-2] - 2 * v1[-1]) / h2
        src = r * (8 * np.pi * Aq * env * np.sin(fs * tk - ph) * W)
        v2 = 2 * v1 - v0 + DT ** 2 * (lap - geo * v1 + src)
        v0, v1 = v1, v2
        rv[:, k] = v1[ipr]
    return dict(t=(np.arange(nsteps) + 1) * DT, v=rv, Aq=Aq, ph=ph)


def win(res):
    t = res["t"]
    return (t >= T_WIN[0]) & (t <= T_WIN[1])


def harm_fit(y, t):
    """单频最小二乘 y = C cos(fs t) + D sin(fs t) + E，返回 (振幅, 初相)。

    用拟合幅值而非 max|y-ybar|：后者对窗口是否含整数个周期敏感，实测窗口扫描
    中漂 4%，故不合作判据量。
    """
    fs = 2 * OM
    M = np.column_stack([np.cos(fs * t), np.sin(fs * t), np.ones_like(t)])
    coef, *_ = np.linalg.lstsq(M, y, rcond=None)
    return np.hypot(coef[0], coef[1]), np.arctan2(-coef[1], coef[0])


def fit_phase(res, i):
    return harm_fit(res["v"][i, win(res)], res["t"][win(res)])[1]


def amp(res, i):
    return harm_fit(res["v"][i, win(res)], res["t"][win(res)])[0]


def chirality(rp, rx, i):
    """螺旋度纯度：复数 z = v+ + i vx 按 e^{ifst} 与 e^{-ifst} 分解后的边带比。

    圆偏振是单边谱（比值趋零），线偏振是双边等幅（比值趋 1）。用复最小二乘
    而非 DFT 投影，避免窗口非整数周期造成的泄漏。
    """
    m = win(rp)
    t = rp["t"][m]
    fs = 2 * OM
    z = (rp["v"][i, m] - rp["v"][i, m].mean()) + 1j * (rx["v"][i, m] - rx["v"][i, m].mean())
    M = np.column_stack([np.exp(1j * fs * t), np.exp(-1j * fs * t), np.ones_like(t)])
    coef, *_ = np.linalg.lstsq(M, z, rcond=None)
    return np.abs(coef[1]) / (np.abs(coef[0]) + 1e-30)


def check(name, ok, detail):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAIL.append(name)


def main():
    print("第 1005 号：偏振（单向绕转导出圆偏振）")
    plus = run(ph=0.0)
    cross = run(ph=np.pi / 2)
    print(f"  装置：Aq={plus['Aq']:.6f}  fs={2 * OM}  nsteps={plus['t'].size}  "
          f"探针={PROBES}")

    # S1 相位差 pi/2
    dphi = (fit_phase(plus, 0) - fit_phase(cross, 0)) % (2 * np.pi)
    dev1 = abs(dphi - np.pi / 2) / (np.pi / 2)
    check("S1 相位差 pi/2", dev1 < 0.01,
          f"远场相位差={dphi:.6f}（期望 {np.pi / 2:.6f}），相对偏差={dev1:.5f}")

    # S2 等幅
    ratio = amp(plus, 0) / amp(cross, 0)
    check("S2 等幅", abs(ratio - 1.0) < 0.02,
          f"A+/Ax={ratio:.6f}（A+={amp(plus, 0):.6e}，Ax={amp(cross, 0):.6e}）")

    # S3 螺旋度纯度
    c0 = chirality(plus, cross, 0)
    check("S3 螺旋度纯度", c0 < 0.02,
          f"r=40 处负频/正频幅值比={c0:.6f}（阈值 0.02，线偏振应近 1）")

    # S4 手性反号
    minus = run(ph=-np.pi / 2)
    dphi2 = (fit_phase(plus, 0) - fit_phase(minus, 0)) % (2 * np.pi)
    dev4 = abs(dphi2 - 1.5 * np.pi) / (1.5 * np.pi)
    amp4 = amp(minus, 0) / amp(plus, 0)
    cminus = chirality(plus, minus, 0)
    check("S4 手性反号", dev4 < 0.01 and abs(amp4 - 1.0) < 0.02,
          f"反绕转相位差={dphi2:.6f}（期望 {1.5 * np.pi:.6f} 即 -pi/2），"
          f"相对偏差={dev4:.5f}，振幅比={amp4:.6f}，纯度比={cminus:.6f}（应 >1，反向主导）")

    # S5 偏振随距离不变
    circ = np.array([chirality(plus, cross, i) for i in range(len(PROBES))])
    check("S5 偏振随距离不变", circ.max() < 0.02,
          f"四点纯度 {np.array2string(circ, precision=6)}（阈值 0.02）")

    # S6 无前兆
    t = plus["t"]
    pre = max(np.abs(plus["v"][3, t < 96.0]).max(), np.abs(cross["v"][3, t < 96.0]).max())
    ref = np.abs(plus["v"][3, win(plus)]).max()
    check("S6 无前兆", pre < 1e-3 * ref,
          f"r=100 处 t<96 两通道 max|v|={pre:.3e}，稳态={ref:.3e}，比值={pre / ref:.3e}")

    print("  替身检验：")
    zero = run(ph=np.pi / 2, amp_scale=0.0)
    c_lin = chirality(plus, zero, 0)
    check("T1 线偏振替身使 S3 FAIL", c_lin > 0.5,
          f"hx 源置零后负频/正频比={c_lin:.6f}（线偏振，应近 1）")

    same = run(ph=2 * np.pi)      # 与同相物理等价，但是独立计算
    d_same = (fit_phase(plus, 0) - fit_phase(same, 0)) % (2 * np.pi)
    d_same = min(d_same, 2 * np.pi - d_same)
    check("T2 同相替身使 S1 FAIL", abs(d_same - np.pi / 2) / (np.pi / 2) > 0.01,
          f"同相档相位差={d_same:.6f}（期望 0 而非 pi/2）")

    print(f"\n判据结果：{6 - len(FAIL)}/6 通过" + ("" if not FAIL else f"，FAIL={FAIL}"))

    # 协议稳定性自检：判据量对读数窗口的依赖（不作判据，只登记漂移）
    print("  协议稳定性（窗口扫描，不作判据）：")
    global T_WIN
    base_win = T_WIN
    for w in [(110.0, 175.0), (120.0, 175.0), (130.0, 175.0), (130.0, 165.0)]:
        T_WIN = w
        d = (fit_phase(plus, 0) - fit_phase(cross, 0)) % (2 * np.pi)
        rr = amp(plus, 0) / amp(cross, 0)
        cc = chirality(plus, cross, 0)
        print(f"    [{w[0]:.0f},{w[1]:.0f}]: 相位偏离={abs(d - np.pi / 2):.2e}  "
              f"振幅比={rr:.6f}  纯度={cc:.6f}")
    T_WIN = base_win
    return FAIL


if __name__ == "__main__":
    main()
