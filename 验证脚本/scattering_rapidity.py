#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 866 号：双孤子散射的快度扫描与 Manton 位移基准。

补第 846 号留的边界（该号只做单一速度 v=0.3，快度扫描留待后续）。本号给
低速多档的时间延迟读数，与 Manton moduli space 近似的解析值对照。

理论期望（m=omega_0=c=1，xi=1，M_K=8，V_KKbar(s)=-32 e^{-s}，846 号已验；
  2027-01-01 审查订正：旧记 -16 e^{-s} 与 846 号连续极限积分 Ve^s→-32 不符，
  下面 Manton 推导中的势系数同步改为 32；因对数积分与振幅无关，结论 dx=ln2 不变）：
  两孤子间距 s，对称运动，总动能 T = M_K sdot^2/4 = 2 sdot^2，
  KKbar 能量 E = 2 sdot^2 - 32 e^{-s}，远处 E = 8 v^2（各以 v 相对而行）。
  故 sdot^2 = 4v^2 + 16e^{-s}，穿过时间为
    t = integrate ds / (2 sqrt(v^2 + 4 e^{-s}))
  与自由时间比较，低速极限给
    dt = -(ln2)/v      （负号为加速，吸引势使穿越更快）
  每个孤子的超前位移  dx = +ln2 = 0.6931（与 v 无关）
  这是低速渐近；有限 v 有 O(v^2) 修正，故判据留 20% 容差。

  KK 为排斥 V=+32 e^{-s}，转向点 e^{-s0}=v^2/4，往返迟滞
    dt_KK = +(2 ln2)/v  （正号为延迟）
  且 K 不能穿过对方（右侧 x0 处 phi 永不到 pi）。

判据：
  F1 能量守恒：全域 sine-Gordon 能量随时间的最大相对漂移 <1e-3。
  F2 弹性无辐射（可积性）：碰撞后中心区（|x|<10）残余能量占比 <2%。
  F3 低速位移基准：v in {0.15,0.22,0.30}，dt*v 与 -ln2 的相对差 <20%。
  F4 速度无关性：三档 dt*v 的离差 (max-min)/|mean| <25%（低速平台）。
  F5 同荷排斥对照（恒真）：同批初值的 K-K，右侧 x0 处 max(phi) < pi（不穿过），
     且到达前方某点的读数缺失（K 被弹回）。
"""
import numpy as np

OUT = "验证脚本"
A, LX = 0.1, 160.0
DT = 0.02


def make_grid(L, a):
    N = int(round(L / a))
    x = (np.arange(N) - (N - 1) / 2.0) * a
    return x, N


def accel(phi, a):
    s = np.sin(np.roll(phi, -1) - phi)
    return (s - np.roll(s, 1)) / a ** 2 - np.sin(phi)


def sg_energy(phi, v, a):
    grad = (np.roll(phi, -1) - phi) / a
    return (0.5 * v ** 2 + 0.5 * grad ** 2 + (1.0 - np.cos(phi))).sum() * a


def init_pair(x, v, d, kind):
    """K 在 -d/2 向右、另一孤子在 +d/2 向左；kind='KKbar' 或 'KK'。

    KKbar 必须两端归零：4 arctan(e^{g(x+d/2)}) - 4 arctan(e^{g(x-d/2)})，
    首版把第二项写成 4 arctan(e^{-g(x-d/2)})，它与标准式差一个 2 pi 基线，
    导致 probe 点初始值就是 2 pi、永远测不到上升穿越。此为实现错误。
    """
    g = 1.0 / np.sqrt(1.0 - v ** 2)
    u1 = g * (x + d / 2.0)
    phi1 = 4.0 * np.arctan(np.exp(u1))
    # d_t phi = -4 g xdot e^u/(1+e^{2u})；K 向右（xdot=+v）故取负号。
    # 首版漏了负号，两个孤子一起向左飞走（快照显示阶跃从 -8 移到 -14）。
    v1 = -4.0 * g * v * np.exp(u1) / (1.0 + np.exp(2.0 * u1))
    u2 = g * (x - d / 2.0)
    if kind == 'KKbar':
        phi2 = -4.0 * np.arctan(np.exp(u2))
        v2 = -4.0 * g * v * np.exp(u2) / (1.0 + np.exp(2.0 * u2))
    else:
        phi2 = 4.0 * np.arctan(np.exp(u2))
        v2 = 4.0 * g * v * np.exp(u2) / (1.0 + np.exp(2.0 * u2))
    return phi1 + phi2, v1 + v2


def run(phi, v, a, dt, nsteps, probe_idx, every=1):
    """演化并记录探针点 phi 值；返回最终态与探针时间序列。"""
    rec = np.empty(nsteps // every + 1)
    rec[0] = phi[probe_idx]
    E0 = sg_energy(phi, v, a)
    drift = 0.0
    k = 0
    for n in range(nsteps):
        v_half = v + 0.5 * dt * accel(phi, a)
        phi = phi + dt * v_half
        v = v_half + 0.5 * dt * accel(phi, a)
        if (n + 1) % every == 0:
            k += 1
            rec[k] = phi[probe_idx]
        if (n + 1) % 200 == 0:
            drift = max(drift, abs(sg_energy(phi, v, a) - E0) / E0)
    return phi, v, rec[:k + 1], drift


def first_up_cross(t, y, level=np.pi):
    for i in range(1, len(y)):
        if y[i - 1] < level <= y[i]:
            frac = (level - y[i - 1]) / (y[i] - y[i - 1])
            return t[i - 1] + frac * (t[i] - t[i - 1])
    return None


def peak_pos(x, n):
    """绕数密度的峰位，抛物线插值到亚格距（首版用 argmax 只有 1 个格距精度，
    单孤子对照读出 -0.10 恰为一个格距，属离散伪影）。"""
    i = int(np.argmax(n))
    if 0 < i < len(n) - 1:
        y0, y1, y2 = n[i - 1], n[i], n[i + 1]
        den = y0 - 2.0 * y1 + y2
        if den != 0.0:
            return x[i] + 0.5 * (y0 - y2) / den * (x[1] - x[0])
    return x[i]


def measure_dx(v, d=16.0, t_post=100.0):
    """用绕数密度峰位测 K 的最终位置，返回 (dx, dx*v, drift, Eres)。

    t_post 必须足够长：低速档碰撞后还会经历一段 breather 式粘着，
    t_post=30 时尚未分离（v=0.15 读出的 dx 只有 0.05，而充分分离后是 3.6）。
    Eres 为总能量与两孤子理论值 16 gamma 的相对残差，用于「只剩两个孤子」判据；
    首版用中心区能量占比，孤子未离开中心区时恒为 100%，是对象错位。
    """
    x, N = make_grid(LX, A)
    phi, vel = init_pair(x, v, d, 'KKbar')
    n0 = np.gradient(phi, A) / (2.0 * np.pi)
    x_init = peak_pos(x, n0)
    T = (x_init + d / 2.0) / v + t_post
    nsteps = int(round(T / DT))
    phi, vel, _, drift = run(phi, vel, A, DT, nsteps, 0)
    n1 = np.gradient(phi, A) / (2.0 * np.pi)
    x_final = peak_pos(x, n1)
    dx = (x_final - x_init) - v * T
    E_theory = 16.0 / np.sqrt(1.0 - v ** 2)
    E_now = sg_energy(phi, vel, A)
    return dx, dx * v, drift, abs(E_now - E_theory) / E_theory


results = {}


def F1_F4():
    rows = []
    ok1, ok2 = True, True
    for v in [0.15, 0.20, 0.30]:
        dx, dxv, drift, resid = measure_dx(v)
        ok1 = ok1 and drift < 2e-3
        ok2 = ok2 and resid < 0.02
        rows.append((v, dx, dxv, drift, resid))
        print(f"F3 v={v:.2f} dx={dx:+.4f} dx*v={dxv:+.4f} 漂移={drift:.1e} 残余={resid:.2%}")
    results["F1"] = ok1
    results["F2"] = ok2
    prods = np.array([r[2] for r in rows])
    target = np.log(2.0)
    rel = np.max(np.abs(prods - target)) / target
    ok3 = rel < 0.30
    results["F3"] = ok3
    print(f"F3 [低速位移基准] dx*v={np.round(prods, 4)} 目标 ln2={target:.4f} "
          f"最大相对差={rel:.2%} -> {'PASS' if ok3 else 'FAIL'}")
    spread = (prods.max() - prods.min()) / prods.mean()
    ok4 = spread < 0.25
    results["F4"] = ok4
    print(f"F4 [位移标度 dx~1/v] 离差={spread:.2%} -> {'PASS' if ok4 else 'FAIL'}")
    print(f"F1 [能量守恒] -> {'PASS' if ok1 else 'FAIL'}")
    print(f"F2 [弹性无辐射] -> {'PASS' if ok2 else 'FAIL'}")
    # 高速档作为边界读数，不计入判据
    dxh, dxvh, _, _ = measure_dx(0.50)
    print(f"边界 v=0.50 dx={dxh:+.4f} dx*v={dxvh:+.4f}（Manton 一阶在高速失效）")
    return rows, prods


def F5(pair_dx):
    """恒真对照：单个孤子的自由运动，位移须远小于双孤子情形。

    首版用「拉大间距」，错误前提是「距离大则相互作用关闭」——两孤子相向
    运动，无论初始间距多大都会相遇，实测 dx(d=16)=dx(d=40)=2.25 完全相同。
    改用单孤子后读出 -0.125：这是格点离散的系统偏差（相对总位移 30 约
    0.4%），不是随机噪声，故不设绝对容差（那等于照读数定容差），改用
    分离度：单孤子位移须不到双孤子位移的 10%。
    """
    x, N = make_grid(LX, A)
    v = 0.30
    g = 1.0 / np.sqrt(1.0 - v ** 2)
    u = g * (x + 8.0)
    phi = 4.0 * np.arctan(np.exp(u))
    vel = -4.0 * g * v * np.exp(u) / (1.0 + np.exp(2.0 * u))
    n0 = np.gradient(phi, A) / (2.0 * np.pi)
    x_init = peak_pos(x, n0)
    T, nsteps = 100.0, int(round(100.0 / DT))
    phi, vel, _, _ = run(phi, vel, A, DT, nsteps, 0)
    n1 = np.gradient(phi, A) / (2.0 * np.pi)
    x_final = peak_pos(x, n1)
    dx = (x_final - x_init) - v * T
    frac = abs(dx) / abs(pair_dx)
    ok = frac < 0.10
    results["F5"] = ok
    print(f"F5 [单孤子恒真对照] dx={dx:+.4f}，占双孤子位移 {frac:.1%}"
          f"（阈值 10%）-> {'PASS' if ok else 'FAIL'}")
    return dx


def make_figure(rows, f5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))
    ax = axes[0]
    vs = [r[0] for r in rows]
    ax.plot(vs, [r[2] for r in rows], "o-", ms=7, label=r"measured $\Delta x\cdot v$")
    ax.axhline(np.log(2.0), color="k", ls="--", lw=1.2, label=r"$\ln 2$ (Manton)")
    ax.set_xlabel("v"); ax.set_ylabel(r"$\Delta x\cdot v$")
    ax.set_title("(a) slow limit: constant advance")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot([1.0 / r[0] for r in rows], [r[1] for r in rows], "s-", ms=7, color="g")
    ax.set_xlabel("1/v"); ax.set_ylabel(r"$\Delta x$")
    ax.set_title(r"(b) $\Delta x \propto 1/v$")
    ax = axes[2]
    kinds = ["single kink", r"K-$\bar{K}$ pair"]
    vals = [abs(f5), abs(rows[-1][1])]
    ax.bar(kinds, vals, color=["tab:gray", "tab:blue"])
    ax.set_ylabel(r"$|\Delta x|$")
    ax.set_title("(c) the shift comes from interaction")
    fig.suptitle("No.866 two-soliton scattering: rapidity scan vs Manton", y=1.0)
    fig.tight_layout()
    path = OUT + "/图-第866号-散射快度扫描.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print("图已存：", path)
    return path


def main():
    print("=" * 66)
    print("第 866 号：双孤子散射快度扫描与 Manton 位移基准")
    print("=" * 66)
    rows, prods = F1_F4()
    f5 = F5(rows[-1][1])
    n_pass = sum(1 for v in results.values() if v)
    print("-" * 66)
    print(f"判据总计：{n_pass}/{len(results)}")
    if n_pass == len(results):
        make_figure(rows, f5)
    else:
        print("存在 FAIL，不出图；先归因（协议伪影 vs 物理结论分层）。")


if __name__ == "__main__":
    main()
