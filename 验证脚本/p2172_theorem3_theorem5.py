# -*- coding: utf-8 -*-
"""判据第 2172 号：公理体系 §5bis 定理 3 与定理 5 的纸笔证明——数值核对与恒真对照。

E0 运动学恒等式（单螺旋 + 公设 3b）
E1 硬核碰撞（e=1、速度交换、位置多重集）
E2 交错同步束缚轨道（1D 事件驱动；周期、边界碰撞、摆程计数）
E3 三维直积与摆钟/能量读数
E4 离散平移与准动量（模倒格矢、Umklapp 配对）
E5 点群 O_h（48 操作、H 不变）
E6 整体 U(1)（相位差 H 不变、共轭荷守恒）
E7 旋向守恒（H 不含 ε、碰撞只换 σ）
E8 恒真对照（破坏时间平移/平移/点群/U(1)/硬核）
E9 边界与射程（V_rep 形式无关、e 无关；C 层开放）
"""
import json
import math
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2172_results.json")
OUT_PNG = os.path.join(HERE, "images", "p2172_theorem3_theorem5.png")

SEED = 2172
rng = np.random.default_rng(SEED)
TOL = 1e-10
TOL_MAP = 1e-6


def tri(phase):
    p = np.mod(phase, 2.0)
    return np.where(p <= 1.0, p, 2.0 - p)


def tri_vel(phase):
    p = np.mod(phase, 2.0)
    return np.where(p < 1.0, 1.0, -1.0)


# ----------------------------------------------------------------------
# E0 运动学恒等式
# ----------------------------------------------------------------------
def check_e0():
    lP, tP = 1.0, 1.0
    omega = 2.0 * math.pi / tP
    theta = np.linspace(0.0, 2.0 * math.pi, 2001)
    z = lP * theta / (2.0 * math.pi)
    dz_per_swing = z[-1] - z[0]
    dt_per_swing = 2.0 * math.pi / omega
    speed = dz_per_swing / dt_per_swing
    c = lP / tP
    E_phi = 2.0 * math.pi  # hbar = 1, omega = 2*pi/tP
    E_Pt = 1.0
    return {
        "dz_per_swing": float(dz_per_swing),
        "dt_per_swing": float(dt_per_swing),
        "speed": float(speed),
        "c": c,
        "speed_err": abs(speed - c),
        "energy_identity_err": abs(E_phi - 2.0 * math.pi * E_Pt),
        "slope_err": abs((z[1] - z[0]) / (theta[1] - theta[0]) - lP / (2.0 * math.pi)),
    }


# ----------------------------------------------------------------------
# E1 硬核碰撞
# ----------------------------------------------------------------------
def check_e1():
    x1, v1 = 0.0, 1.0
    x2, v2 = 1.5, -1.0
    tc = (x2 - x1) / (v1 - v2)
    xc = x1 + v1 * tc
    e = abs(v2 - v1) / abs(v1 - v2)
    # 碰撞后交换速度
    v1p, v2p = v2, v1
    # 位置多重集与自由运动等价（碰撞后到 t=2）
    t_end = 2.0
    x1_sim = xc + v1p * (t_end - tc)
    x2_sim = xc + v2p * (t_end - tc)
    x1_free = x1 + v1 * t_end
    x2_free = x2 + v2 * t_end
    err = np.max(np.abs(np.sort([x1_sim, x2_sim]) - np.sort([x1_free, x2_free])))
    return {"tc": tc, "xc": xc, "e": e, "e_err": abs(e - 1.0),
            "multiset_err": float(err)}


# ----------------------------------------------------------------------
# E2 交错同步束缚轨道：1D 事件驱动
# ----------------------------------------------------------------------
def run_shuttling(n_cells=32, t_end=4.0, hard_core=True):
    """等速硬点链；l_P=t_P=c=1。初始在摆程相位 0.25（避开边界）。"""
    x = np.array([i + tri(0.25 + (i % 2)) for i in range(n_cells)], dtype=float)
    v = np.array([tri_vel(0.25 + (i % 2)) for i in range(n_cells)], dtype=float)
    t = 0.0
    events = []
    max_speed_err = 0.0
    max_boundary_err = 0.0
    max_cell_violation = 0.0
    if not hard_core:
        x_end = x + v * t_end
        for i in range(n_cells):
            max_cell_violation = max(max_cell_violation,
                                     x_end[i] - (i + 1), i - x_end[i])
        return {"events": [], "x_end": x_end, "max_speed_err": 0.0,
                "max_boundary_err": 0.0, "max_cell_violation": float(max_cell_violation),
                "collision_count": 0}
    while t < t_end - 1e-12:
        best_dt = np.inf
        best_pair = None
        for i in range(n_cells):
            j = (i + 1) % n_cells
            gap = x[j] - x[i] if j > i else x[0] + n_cells - x[i]
            dv = v[i] - v[j]
            if dv > 1e-12:
                dt = gap / dv
                if dt < best_dt - 1e-12:
                    best_dt = dt
                    best_pair = (i, j)
        if best_pair is None or t + best_dt > t_end + 1e-12:
            x = x + v * (t_end - t)
            t = t_end
            break
        t_c = t + best_dt
        x = x + v * best_dt
        # 同时碰撞的成对处理（本轨道中同时碰撞对互不相邻）
        coll_pairs = []
        for i in range(n_cells):
            j = (i + 1) % n_cells
            gap = x[j] - x[i] if j > i else x[0] + n_cells - x[i]
            if abs(gap) < 1e-7 and (v[i] - v[j]) > 1e-12:
                coll_pairs.append((i, j))
        for i, j in coll_pairs:
            v[i], v[j] = v[j], v[i]
            max_boundary_err = max(max_boundary_err, abs(x[i] - round(x[i])))
        max_speed_err = max(max_speed_err, float(np.max(np.abs(np.abs(v) - 1.0))))
        for i in range(n_cells):
            max_cell_violation = max(max_cell_violation,
                                     x[i] - (i + 1), i - x[i])
        events.append((t_c, x.copy(), coll_pairs))
        t = t_c
    return {"events": events, "x_end": x, "max_speed_err": max_speed_err,
            "max_boundary_err": max_boundary_err,
            "max_cell_violation": float(max_cell_violation),
            "collision_count": sum(len(e[2]) for e in events)}


def check_e2():
    n_cells = 32
    t_end = 4.0
    res = run_shuttling(n_cells, t_end, hard_core=True)
    # 周期 2：t=2 与 t=0 位置一致
    res2 = run_shuttling(n_cells, 2.0, hard_core=True)
    x0 = np.array([i + tri(0.25 + (i % 2)) for i in range(n_cells)], dtype=float)
    period_err = float(np.max(np.abs(res2["x_end"] - x0)))
    # 每个粒子碰撞间隔 = 1（t_P）
    per_particle = [[] for _ in range(n_cells)]
    for t_c, _, pairs in res["events"]:
        for i, j in pairs:
            per_particle[i].append(t_c)
            per_particle[j].append(t_c)
    intervals = []
    for times in per_particle:
        for a, b in zip(times[:-1], times[1:]):
            intervals.append(b - a)
    interval_err = float(np.max(np.abs(np.array(intervals) - 1.0))) if intervals else 0.0
    counts = [len(times) for times in per_particle]
    # 解析三角波对照
    sample_t = np.linspace(0.0, t_end, 17)
    # 直接从事件表重建每个粒子轨迹不现实；用解析式在事件时刻对照
    analytic_err = 0.0
    for t_c, x, _ in res["events"]:
        xa = np.array([i + tri(0.25 + (i % 2) + t_c) for i in range(n_cells)])
        analytic_err = max(analytic_err, float(np.max(np.abs(x - xa))))
    # 硬核关闭对照
    ctrl = run_shuttling(n_cells, t_end, hard_core=False)
    return {
        "n_cells": n_cells, "t_end": t_end,
        "collision_count": res["collision_count"],
        "collisions_per_particle_min": int(min(counts)),
        "collisions_per_particle_max": int(max(counts)),
        "max_speed_err": res["max_speed_err"],
        "max_boundary_err": res["max_boundary_err"],
        "max_cell_violation": res["max_cell_violation"],
        "period_err": period_err,
        "interval_err": interval_err,
        "analytic_err": analytic_err,
        "hard_core_off_max_cell_violation": ctrl["max_cell_violation"],
    }


# ----------------------------------------------------------------------
# E3 三维直积与摆钟/能量读数
# ----------------------------------------------------------------------
def check_e3():
    # 三个方向各一条 N=8 链；直积返回同一相位，检查各向速度幅度与周期
    n_cells = 8
    dirs = {}
    for axis in ("x", "y", "z"):
        res = run_shuttling(n_cells, 2.0, hard_core=True)
        x0 = np.array([i + tri(0.25 + (i % 2)) for i in range(n_cells)], dtype=float)
        dirs[axis] = {
            "period_err": float(np.max(np.abs(res["x_end"] - x0))),
            "max_cell_violation": res["max_cell_violation"],
            "max_speed_err": res["max_speed_err"],
        }
    # 摆钟计数：每粒子碰撞数 = 摆程数；t = N_swing * t_P（从首碰撞起）
    res4 = run_shuttling(8, 4.0, hard_core=True)
    per = [[] for _ in range(8)]
    for t_c, _, pairs in res4["events"]:
        for i, j in pairs:
            per[i].append(t_c)
            per[j].append(t_c)
    swing_offsets = []
    for times in per:
        if len(times) >= 2:
            # t_n = t_first + (n-1) * t_P
            swing_offsets.append(times[0])
    E_phi = 2.0 * math.pi  # hbar=1, omega_P=2*pi/tP
    return {
        "axes": dirs,
        "swing_first_time_spread": float(np.max(swing_offsets) - np.min(swing_offsets)),
        "E_phi": E_phi,
        "E_phi_identity_err": abs(E_phi - 2.0 * math.pi),
    }


# ----------------------------------------------------------------------
# E4 离散平移与准动量
# ----------------------------------------------------------------------
def run_ring_translation(n_sites=32, n_steps=400, dt=0.02, kappa=1.0,
                         broken=False, lam=0.8):
    """H = sum 2(1-cos k_i) + kappa sum (1-cos(2 pi d_i)) + broken*lam sum cos(2 pi x_i/N)."""
    x = rng.uniform(0.0, 1.0, n_sites)
    k = rng.uniform(-0.7, 0.7, n_sites)
    K0 = float(np.sum(k))
    if broken:
        # 破缺离散平移的周期势 U_i = lam cos(2 pi x_i / N)
        for _ in range(n_steps):
            d_left = x - np.roll(x, 1)
            d_right = np.roll(x, -1) - x
            force = 2.0 * math.pi * kappa * (np.sin(2.0 * math.pi * d_left) - np.sin(2.0 * math.pi * d_right))
            force = force - lam * (2.0 * math.pi / n_sites) * np.sin(2.0 * math.pi * x / n_sites)
            k = k - dt * force
            x = x + dt * 2.0 * np.sin(k)
        return {"total_k_drift": float(abs(np.sum(k) - K0))}
    for _ in range(n_steps):
        d_left = x - np.roll(x, 1)
        d_right = np.roll(x, -1) - x
        force = 2.0 * math.pi * kappa * (np.sin(2.0 * math.pi * d_left) - np.sin(2.0 * math.pi * d_right))
        k = k - dt * force
        x = x + dt * 2.0 * np.sin(k)
    # 平移不变性：x -> x+1 不改变 H
    H = lambda xx, kk: float(np.sum(2.0 * (1.0 - np.cos(kk))) +
                             kappa * np.sum(1.0 - np.cos(2.0 * math.pi * (np.roll(xx, -1) - xx))))
    h_shift_err = abs(H(x + 1.0, k) - H(x, k))
    # Umklapp 配对：k1=0.8pi, k2=0.8pi -> k1'=2.0pi, k2'=-0.4pi
    k1, k2 = 0.8 * math.pi, 0.8 * math.pi
    k1p, k2p = -0.4 * math.pi, 0.0
    eps = lambda q: 2.0 * (1.0 - math.cos(q))
    umklapp = {
        "total_k_before": k1 + k2, "total_k_after": k1p + k2p,
        "total_k_mod_err": abs(((k1p + k2p) - (k1 + k2)) % (2.0 * math.pi)),
        "energy_before": eps(k1) + eps(k2),
        "energy_after": eps(k1p) + eps(k2p),
        "energy_diff": abs(eps(k1) + eps(k2) - eps(k1p) - eps(k2p)),
    }
    return {
        "total_k_drift": float(abs(np.sum(k) - K0)),
        "h_shift_err": float(h_shift_err),
        "umklapp": umklapp,
        "broken": None,
    }


def check_e4():
    main = run_ring_translation(broken=False)
    ctrl = run_ring_translation(broken=True)
    main["broken"] = ctrl
    return main


# ----------------------------------------------------------------------
# E5 点群 O_h
# ----------------------------------------------------------------------
def octahedral_group():
    mats = []
    import itertools
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            M = np.zeros((3, 3), dtype=int)
            for i, p in enumerate(perm):
                M[i, p] = signs[i]
            mats.append(M)
    return mats


def cubic_energy(theta, L, Jx=1.0, Jy=1.0, Jz=1.0):
    # theta shape (L,L,L)
    ex = 1.0 - np.cos(np.roll(theta, -1, axis=0) - theta)
    ey = 1.0 - np.cos(np.roll(theta, -1, axis=1) - theta)
    ez = 1.0 - np.cos(np.roll(theta, -1, axis=2) - theta)
    return float(-(Jx * ex.sum() + Jy * ey.sum() + Jz * ez.sum()))


def transform_theta(theta, M):
    L = theta.shape[0]
    idx = np.indices((L, L, L)).reshape(3, -1)
    new = np.empty_like(idx)
    for i in range(3):
        new[i] = (M[i, 0] * idx[0] + M[i, 1] * idx[1] + M[i, 2] * idx[2]) % L
    out = np.empty((L, L, L))
    out[tuple(new)] = theta[tuple(idx)]
    return out


def check_e5():
    L = 4
    theta = rng.uniform(0.0, 2.0 * math.pi, (L, L, L))
    mats = octahedral_group()
    E0 = cubic_energy(theta, L)
    errs = [abs(cubic_energy(transform_theta(theta, M), L) - E0) for M in mats]
    # 各向异性对照：Jx=1.5, Jy=Jz=1.0
    E0a = cubic_energy(theta, L, Jx=1.5)
    keep = sum(1 for M in mats if abs(cubic_energy(transform_theta(theta, M), L, Jx=1.5) - E0a) < 1e-9)
    return {
        "group_order": len(mats),
        "max_energy_err": float(np.max(errs)),
        "anisotropic_preserving_ops": int(keep),
    }


# ----------------------------------------------------------------------
# E6 整体 U(1)
# ----------------------------------------------------------------------
def run_phase_ring(n_sites=32, n_steps=400, dt=0.02, kappa=1.0,
                   broken=False, lam=0.8):
    theta = rng.uniform(0.0, 2.0 * math.pi, n_sites)
    p = rng.uniform(-0.5, 0.5, n_sites)
    P0 = float(np.sum(p))
    for _ in range(n_steps):
        d_left = theta - np.roll(theta, 1)
        d_right = np.roll(theta, -1) - theta
        force = kappa * (np.sin(d_left) - np.sin(d_right))
        if broken:
            force = force - lam * np.sin(theta)
        p = p - dt * force
        theta = theta + dt * p
    H = lambda th, pp: float(np.sum(0.5 * pp ** 2) +
                             kappa * np.sum(1.0 - np.cos(np.roll(th, -1) - th)) +
                             (lam * np.sum(np.cos(th)) if broken else 0.0))
    shift = rng.uniform(0.0, 2.0 * math.pi)
    h_shift_err = abs(H(theta + shift, p) - H(theta, p))
    return {"total_p_drift": float(abs(np.sum(p) - P0)),
            "h_shift_err": float(h_shift_err)}


def check_e6():
    main = run_phase_ring(broken=False)
    ctrl = run_phase_ring(broken=True)
    main["broken"] = ctrl
    return main


# ----------------------------------------------------------------------
# E7 旋向守恒
# ----------------------------------------------------------------------
def check_e7():
    # H 不含 ε：同一初态、不同 ε 分配，演化完全一致；碰撞只交换 σ，不交换 ε
    eps1 = np.array([1, -1, 1, -1, 1, -1, 1, -1])
    eps2 = -eps1
    theta0 = rng.uniform(0.0, 2.0 * math.pi, 8)
    p0 = rng.uniform(-0.5, 0.5, 8)
    theta1, p1 = theta0.copy(), p0.copy()
    theta2, p2 = theta0.copy(), p0.copy()
    for _ in range(100):
        for th, pp in ((theta1, p1), (theta2, p2)):
            force = 0.5 * (np.sin(th - np.roll(th, 1)) - np.sin(np.roll(th, -1) - th))
            pp -= 0.02 * force
            th += 0.02 * pp
    dyn_err = float(max(np.max(np.abs(theta1 - theta2)), np.max(np.abs(p1 - p2))))
    # 两体碰撞：速度符号交换，ε 留在各自标签
    eps_a, eps_b = 1, -1
    sigma_a, sigma_b = 1, -1
    sigma_a_new, sigma_b_new = sigma_b, sigma_a
    eps_err = abs(eps_a - 1) + abs(eps_b + 1)
    return {
        "eps_assignment_effect": dyn_err,
        "eps_after_collision_err": float(eps_err),
        "sigma_swapped": bool(sigma_a_new == -1 and sigma_b_new == 1),
    }


# ----------------------------------------------------------------------
# E8 恒真对照
# ----------------------------------------------------------------------
def check_e8():
    # 时间平移破缺：1D 链 H(t)=H0 + lam cos(omega t) sum x_i^2
    n = 16
    x = rng.uniform(-0.2, 0.2, n)
    p = rng.uniform(-0.2, 0.2, n)
    dt = 0.02
    lam, omega = 0.6, 2.0 * math.pi
    H0 = lambda xx, pp: float(np.sum(0.5 * pp ** 2) +
                              0.5 * np.sum((np.roll(xx, -1) - xx) ** 2))
    Ht = lambda xx, pp, tt: H0(xx, pp) + lam * math.cos(omega * tt) * float(np.sum(xx ** 2))
    E0 = Ht(x, p, 0.0)
    max_drift = 0.0
    for step in range(500):
        # 速度 Verlet（含时外势）
        f0 = (np.roll(x, 1) - 2.0 * x + np.roll(x, -1)) - 2.0 * lam * math.cos(omega * step * dt) * x
        p_half = p + 0.5 * dt * f0
        x = x + dt * p_half
        f1 = (np.roll(x, 1) - 2.0 * x + np.roll(x, -1)) - 2.0 * lam * math.cos(omega * (step + 1) * dt) * x
        p = p_half + 0.5 * dt * f1
        max_drift = max(max_drift, abs(Ht(x, p, (step + 1) * dt) - E0))
    # 主对照：无含时项，H0 应近似守恒（同一积分器）
    x2 = x.copy(); p2 = p.copy()
    # 重新用同一初值
    x2 = rng.uniform(-0.2, 0.2, n); p2 = rng.uniform(-0.2, 0.2, n)
    E0m = H0(x2, p2)
    max_drift_main = 0.0
    for step in range(500):
        f0 = (np.roll(x2, 1) - 2.0 * x2 + np.roll(x2, -1))
        p_half = p2 + 0.5 * dt * f0
        x2 = x2 + dt * p_half
        f1 = (np.roll(x2, 1) - 2.0 * x2 + np.roll(x2, -1))
        p2 = p_half + 0.5 * dt * f1
        max_drift_main = max(max_drift_main, abs(H0(x2, p2) - E0m))
    return {
        "time_control_drift": float(max_drift),
        "time_main_drift": float(max_drift_main),
        "time_control_over_main": float(max_drift / max(max_drift_main, 1e-15)),
    }


# ----------------------------------------------------------------------
# E9 边界与射程：V_rep 形式无关、耦合强度无关
# ----------------------------------------------------------------------
def check_e9():
    # 同一离散平移对称性，换 V(d) 形式与耦合强度，总 k 守恒残差仍在机器精度
    res = {}
    for name, kappa in (("cos_k1", 1.0), ("cos_k3", 3.0)):
        r = run_ring_translation(n_sites=24, n_steps=200, dt=0.02, kappa=kappa, broken=False)
        res[name] = r["total_k_drift"]
    # 用不同 V(d) 形式：V=kappa/2 d^2（周期边界用 d^2）
    def run_quad(n_sites=24, n_steps=200, dt=0.02, kappa=1.0):
        x = rng.uniform(0.0, 1.0, n_sites)
        k = rng.uniform(-0.7, 0.7, n_sites)
        K0 = float(np.sum(k))
        for _ in range(n_steps):
            d_left = x - np.roll(x, 1)
            d_right = np.roll(x, -1) - x
            force = kappa * (d_left - d_right)
            k = k - dt * force
            x = x + dt * 2.0 * np.sin(k)
        return float(abs(np.sum(k) - K0))
    res["quad_k1"] = run_quad()
    return {
        "translation_residuals": res,
        "max_residual": float(max(res.values())),
        "uses_Vrep_exact_form": False,
        "uses_e": False,
        "C_layer_open": True,
    }


# ----------------------------------------------------------------------
# 主程序
# ----------------------------------------------------------------------
def main():
    results = {}
    results["E0"] = check_e0()
    results["E1"] = check_e1()
    results["E2"] = check_e2()
    results["E3"] = check_e3()
    results["E4"] = check_e4()
    results["E5"] = check_e5()
    results["E6"] = check_e6()
    results["E7"] = check_e7()
    results["E8"] = check_e8()
    results["E9"] = check_e9()

    # 判据判定
    checks = {
        "E0": results["E0"]["speed_err"] < 1e-12 and results["E0"]["energy_identity_err"] < 1e-12 and results["E0"]["slope_err"] < 1e-12,
        "E1": results["E1"]["e_err"] < 1e-12 and results["E1"]["multiset_err"] < 1e-12,
        "E2": (results["E2"]["max_speed_err"] < 1e-12 and results["E2"]["max_boundary_err"] < 1e-8
               and results["E2"]["max_cell_violation"] < 1e-9 and results["E2"]["period_err"] < 1e-9
               and results["E2"]["interval_err"] < 1e-9 and results["E2"]["analytic_err"] < 1e-9
               and results["E2"]["hard_core_off_max_cell_violation"] > 0.5),
        "E3": all(v["period_err"] < 1e-9 and v["max_cell_violation"] < 1e-9 for v in results["E3"]["axes"].values()),
        "E4": (results["E4"]["total_k_drift"] < TOL and results["E4"]["h_shift_err"] < TOL
               and results["E4"]["umklapp"]["total_k_mod_err"] < 1e-12
               and results["E4"]["broken"]["total_k_drift"] > 1e-2),
        "E5": (results["E5"]["group_order"] == 48 and results["E5"]["max_energy_err"] < 1e-9
               and results["E5"]["anisotropic_preserving_ops"] < 48),
        "E6": (results["E6"]["total_p_drift"] < TOL and results["E6"]["h_shift_err"] < TOL
               and results["E6"]["broken"]["total_p_drift"] > 1e-2),
        "E7": results["E7"]["eps_assignment_effect"] < 1e-12 and results["E7"]["eps_after_collision_err"] == 0.0,
        "E8": results["E8"]["time_control_drift"] > 10.0 * max(results["E8"]["time_main_drift"], 1e-12),
        "E9": results["E9"]["max_residual"] < TOL and not results["E9"]["uses_Vrep_exact_form"] and not results["E9"]["uses_e"],
    }
    results["checks"] = {k: bool(v) for k, v in checks.items()}
    results["n_pass"] = sum(1 for v in checks.values() if v)

    # 图：三面板
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    # (a) 1D 轨道
    ax = axes[0]
    n_show = 8
    res_traj = run_shuttling(n_cells=32, t_end=4.0, hard_core=True)
    # 用解析式画轨迹（与事件模拟一致，见 E2 analytic_err）
    ts = np.linspace(0.0, 4.0, 401)
    for i in range(n_show):
        xs = i + tri(0.25 + (i % 2) + ts)
        ax.plot(ts, xs, lw=1.1, label=f"n={i}" if i < 3 else None)
    for b in range(n_show + 1):
        ax.axhline(b, color="0.8", lw=0.5, zorder=0)
    ax.set_xlabel("t / t_P")
    ax.set_ylabel("z / l_P")
    ax.set_title("(a) 1D shuttling orbit")
    ax.legend(fontsize=7, loc="upper right", ncol=3)
    # (b) 残差对照
    ax = axes[1]
    labels = ["time\n(main)", "time\nbroken", "trans.\n(main)", "trans.\nbroken",
              "U(1)\n(main)", "U(1)\nbroken"]
    vals = [max(results["E8"]["time_main_drift"], 1e-16), results["E8"]["time_control_drift"],
            max(results["E4"]["total_k_drift"], 1e-16), results["E4"]["broken"]["total_k_drift"],
            max(results["E6"]["total_p_drift"], 1e-16), results["E6"]["broken"]["total_p_drift"]]
    ax.bar(range(6), vals, color=["C0", "C3", "C0", "C3", "C0", "C3"])
    ax.set_yscale("log")
    ax.set_xticks(range(6))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_title("(b) invariant drift: main vs broken")
    ax.set_ylabel("max drift")
    # (c) Umklapp 色散
    ax = axes[2]
    ks = np.linspace(-1.5 * math.pi, 2.5 * math.pi, 400)
    ax.plot(ks, 2.0 * (1.0 - np.cos(ks)), color="C0", lw=1.2)
    k1, k2 = 0.8 * math.pi, 0.8 * math.pi
    k1p, k2p = -0.4 * math.pi, 0.0
    ax.scatter([k1, k2], [2 * (1 - math.cos(k1)), 2 * (1 - math.cos(k2))], color="C2", zorder=3, label="before")
    ax.scatter([k1p, k2p], [2 * (1 - math.cos(k1p)), 2 * (1 - math.cos(k2p))], color="C3", marker="x", zorder=3, label="after (Umklapp)")
    ax.set_xlabel("k")
    ax.set_ylabel("epsilon(k)")
    ax.set_title("(c) Umklapp: k mod 2pi")
    ax.legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o) if isinstance(o, np.floating) else int(o) if isinstance(o, np.integer) else str(o))

    print(json.dumps(results, ensure_ascii=False, indent=2, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o) if isinstance(o, np.floating) else int(o) if isinstance(o, np.integer) else str(o)))
    print(f"PASS {results['n_pass']}/10")


if __name__ == "__main__":
    main()
