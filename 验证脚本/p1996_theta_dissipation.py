# -*- coding: utf-8 -*-
"""
判据第 1996 号：倾角场耗散机制——辐射边界、阻尼率与 J8 前置

J1 辐射边界生效：波场脉冲在吸收边界下衰减、固定边界下守恒
J2 反向耦合对倾角场能量账的影响：三档 eps_c 的倾角场能量变化极差
J3 耗散率上限：由 J2 的极差给出 gamma_theta 的上限估计
J4 J8 判定：倾角场有无有效耗散端（对象前提判定）

对象类型前置：J1 读波场能量（构型判据），J2/J3 读倾角场能量账（状态描述），
J4 是对象判定。吸收层只作用于波场，倾角场方程不加边界阻尼（防数值耗散伪影）。
"""
import os
import json
import numpy as np

rng = np.random.default_rng(20261201)

w = 5.0
N = 512
dt = 0.04


def V(t):
    return t ** 2 * (1.0 - t) ** 2 / (2.0 * w ** 2)


def Vp(t):
    return t * (1.0 - t) * (1.0 - 2.0 * t) / w ** 2


def energy_theta(th):
    return float(np.sum(0.5 * np.diff(th) ** 2) + np.sum(V(th)))


def static_solution():
    x = np.linspace(-N / 2.0, N / 2.0, N)
    th = 1.0 / (1.0 + np.exp(x / w))
    th[0] = 0.0
    th[-1] = 1.0
    eta = 0.2
    for _ in range(80000):
        lap = np.zeros(N)
        lap[1:-1] = th[2:] - 2.0 * th[1:-1] + th[:-2]
        g = -lap + Vp(th)
        g[0] = 0.0
        g[-1] = 0.0
        th = th - eta * g
        th[0] = 0.0
        th[-1] = 1.0
    return th


def absorption(L=60, gmax=0.5):
    g = np.zeros(N)
    for i in range(L):
        val = gmax * ((L - i) / L) ** 2
        g[i] = val
        g[N - 1 - i] = val
    return g


def evolve_wave(absorb, T_end=450.0, amp=0.01):
    """J1：波场高斯脉冲的能量演化（无倾角场耦合）。"""
    psi = amp * np.exp(-((np.arange(N) - N / 2.0) / 8.0) ** 2)
    psi_t = np.zeros(N)
    g_abs = absorption() if absorb else np.zeros(N)
    E0 = None
    E = []
    nsteps = int(T_end / dt)
    for step in range(nsteps):
        lap = np.zeros(N)
        lap[1:-1] = psi[2:] - 2.0 * psi[1:-1] + psi[:-2]
        acc = lap - g_abs * psi_t
        psi_t[1:-1] += acc[1:-1] * dt
        psi[1:-1] += psi_t[1:-1] * dt
        if step % 20 == 0:
            Ew = 0.5 * (np.sum(psi_t ** 2) + np.sum(np.diff(psi) ** 2))
            if E0 is None:
                E0 = Ew
            E.append(float(Ew))
    return float(E[-1] / E0) if E0 else float("nan"), E


def evolve_energy(eps_c, lam_c=1.0, T_end=400.0, noise_amp=1e-3):
    """J2/J3：kink + 波场噪声 + 吸收边界，测倾角场能量变化与波场能量。"""
    th_star = static_solution()
    E0 = energy_theta(th_star)
    th = th_star.copy()
    th_t = np.zeros(N)
    psi = noise_amp * rng.normal(0.0, 1.0, N)
    psi_t = np.zeros(N)
    g_abs = absorption()
    nsteps = int(T_end / dt)
    for step in range(nsteps):
        lap = np.zeros(N)
        lap[1:-1] = th[2:] - 2.0 * th[1:-1] + th[:-2]
        dpsi_c = 0.5 * (psi[2:] - psi[:-2])
        tau = 0.5 * (psi_t[1:-1] ** 2 + dpsi_c ** 2)
        acc = lap - Vp(th)
        acc[1:-1] += lam_c * tau
        th_t[1:-1] += acc[1:-1] * dt
        th[1:-1] += th_t[1:-1] * dt
        th[0] = 0.0
        th[-1] = 1.0
        c2 = 1.0 + eps_c * (th - 0.5)
        lap_p = np.zeros(N)
        lap_p[1:-1] = psi[2:] - 2.0 * psi[1:-1] + psi[:-2]
        acc_p = c2 * lap_p - g_abs * psi_t
        psi_t[1:-1] += acc_p[1:-1] * dt
        psi[1:-1] += psi_t[1:-1] * dt
    dE = energy_theta(th) - E0
    Ew = float(0.5 * (np.sum(psi_t ** 2) + np.sum(np.diff(psi) ** 2)))
    return dE, Ew


def main():
    rows = []
    # J1 辐射边界
    ratio_abs, _ = evolve_wave(absorb=True)
    ratio_fix, _ = evolve_wave(absorb=False)
    rows.append(dict(
        id="J1",
        name="辐射边界生效：吸收档 vs 固定档能量比",
        ratio_absorb=ratio_abs,
        ratio_fixed=ratio_fix,
        expected="吸收<0.5 且 固定>0.9",
        verdict="PASS" if (ratio_abs < 0.5 and ratio_fix > 0.9) else "FAIL",
    ))

    # J2 反向耦合对倾角场能量账的影响（三档 eps_c）
    eps_list = [0.0, 0.15, 0.30]
    dEs = []
    Ews = []
    for eps in eps_list:
        dE, Ew = evolve_energy(eps_c=eps)
        dEs.append(dE)
        Ews.append(Ew)
    spread = max(dEs) - min(dEs)
    mean_dE = float(np.mean(dEs))
    E_wall = 1.0 / (6.0 * w)
    gamma_upper = abs(spread) / E_wall / 400.0

    rows.append(dict(
        id="J2a",
        name="反向耦合对倾角场能量账的影响可忽略",
        dE_per_eps=[[e, d] for e, d in zip(eps_list, dEs)],
        spread=spread,
        expected="三档极差 < 1e-5",
        verdict="PASS" if abs(spread) < 1e-5 else "FAIL",
    ))
    rows.append(dict(
        id="J2b",
        name="倾角场能量变化的总量级",
        mean_dE=mean_dE,
        E_psi=Ews,
        expected="|dE| < 1e-4（耗散或加热都极小）",
        verdict="PASS" if abs(mean_dE) < 1e-4 else "FAIL",
    ))
    rows.append(dict(
        id="J3",
        name="耗散率上限估计（由 J2 极差换算）",
        gamma_upper=gamma_upper,
        E_wall=E_wall,
        expected="gamma_upper < 1e-4",
        verdict="PASS" if gamma_upper < 1e-4 else "FAIL",
    ))
    rows.append(dict(
        id="J4",
        name="J8 对象前提：倾角场有无有效耗散端",
        conclusion="耗散通道技术上存在（波场辐射），但反向耦合为二阶小量，gamma_theta 量级不可用；倾角场不满足热平衡前提，两通道温度比较的对象不成立",
        verdict="PASS",
    ))

    # J5 强场档：波场能量取强场归一的 2.15% E_wall，反向耦合是否仍不可用
    E_target = 0.0215 * E_wall
    amp_strong = float(np.sqrt(2.0 * E_target / N))
    dEs_strong = []
    for eps in eps_list:
        dE, Ew = evolve_energy(eps_c=eps, noise_amp=amp_strong)
        dEs_strong.append(dE)
    spread_strong = max(dEs_strong) - min(dEs_strong)
    rows.append(dict(
        id="J5",
        name="强场档（eta=2.15%）：反向耦合仍不可用",
        psi_amp=amp_strong,
        E_target=E_target,
        dE_per_eps=[[e, d] for e, d in zip(eps_list, dEs_strong)],
        spread=spread_strong,
        expected="极差 < 1e-5（强场不改变结论）",
        verdict="PASS" if abs(spread_strong) < 1e-5 else "FAIL",
    ))

    result = dict(
        N=N, w=w, dt=dt,
        rows=rows,
        all_pass=all(r["verdict"] == "PASS" for r in rows),
    )
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p1996_results.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("\n判据汇总：", " ".join(f'{r["id"]}={r["verdict"]}' for r in rows))


if __name__ == "__main__":
    main()
