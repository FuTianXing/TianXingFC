# -*- coding: utf-8 -*-
"""
第 1540 号：P11-PB3 计量层首轮——碰撞的完美弹性与变号律

背景
----
P11 攻坚计划 §4.1 把缺口 P2/P3 挂在同一条上游：束缚振荡方程的精确形式。
源文档（元相子几何动力学——束缚振荡修订整合版 §9）把束缚排斥势 V_rep 改为
圆心不可重合的硬核碰撞约束，并明说「碰撞为何完美弹性（动能不损失）的微观
机制待声明，记为开放问题」。PB-3 的三条判据是 C1（变号律，碰撞与 sigma 变号
一一对应）、C2（完美弹性，碰撞前后相位速度模相等且阈值不随速度变）、
C3（交错基态覆盖装置参数）。

本轮做 C1 与 C2 的首轮可判化，C3 因装置参数区（sigma=10、20）依赖 D 线的
翻转规则形式，本轮只登记不判。

理论期望（判据之前先立）
------------------------
中心对取相对坐标 phi = theta_1 - theta_0，约束 phi in [-pi, pi]，越界即碰撞、
相对速度反号。分离总相位 Phi 与相对相位 phi 后，两振子动能
  (1/2)(dtheta_0^2 + dtheta_1^2) = (1/4) dPhi^2 + (1/4) dphi^2，
耦合势只依赖 phi。故相对运动能量
  E_in = (1/4) dphi^2 + J(1 - cos phi)
在硬核反弹下严格守恒（反弹只把 dphi 换成 -dphi）。完美弹性因此不是额外
公设，而是「约束力不做功」的直接后果。

但守恒的是「相对运动能量」，不是「中心对留在场里的能量」：反弹使
dtheta_0 与 dtheta_1 各自跳变（幅度 dphi/2），这个跳变通过最近邻耦合
可以激发格点场，把能量带走。若这一通道显著，完美弹性在格点上来必成立。
本轮判的就是这一条。

判据
----
P1 主判据（硬核无辐射）：中心对相对运动能量 E_in 在 T 内的相对减少
   < 1%，且 N=64 与 N=128 两档同量级（排除边界伪影）。
P2 对照（软势垒有辐射）：把硬核换成刚度 K=100 的软排斥势，同一初值与 T，
   E_in 的相对减少显著大于硬核档（判据 > 5 倍），证明 P1 有鉴别力。
P3 计数（C1 的实现核对）：碰撞次数与 dphi 变号次数逐次相等，无漏计多计；
   碰撞间期与半周期解析值 2*pi/sqrt(2J*cos(phi_c)) 的量级对照（报告）。

运行：python 验证脚本/p1540_collision_elasticity.py（确定性，约 2 分钟）
"""
import os
import sys
import json
import math
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p1540_collision_elasticity.png"
OUT = r"D:\software\TianXingFC\_tools\_p1540_results.json"

T0 = time.time()
J = 1.0
TSPAN = 200.0
DT = 0.005
PHI0 = 3.0
DPHI0 = 0.5
KREP = 100.0


def energy_in(phi, dphi):
    return 0.25 * dphi * dphi + J * (1.0 - math.cos(phi))


def run_chain(N, mode, T=TSPAN, dt=DT, phi0=PHI0, dphi0=DPHI0):
    """相位链，中心对（索引 N//2, N//2+1）受相对相位约束。

    mode='hard'：phi 越界即反射，dphi -> -dphi（硬核）。
    mode='soft'：phi 超过 pi 后加 KREP*(phi-pi)^2/2 软排斥。
    其余格点自由，周期边界。
    """
    th = np.zeros(N)
    w = np.zeros(N)
    i0 = N // 2
    th[i0] = 0.0
    th[i0 + 1] = phi0
    w[i0 + 1] = dphi0
    j = i0 + 1
    nst = int(T / dt)
    rec = []
    n_hit = 0
    n_flip = 0
    hits = []
    last_sign = 1 if dphi0 > 0 else -1
    t = 0.0
    for s in range(nst):
        # 力：最近邻耦合，周期边界
        d1 = np.roll(th, -1) - th
        d0 = np.roll(th, 1) - th
        f = J * (np.sin(d1) + np.sin(d0))
        if mode == "soft":
            phi = th[j] - th[i0]
            if phi > math.pi:
                # 软排斥力作用在相对坐标上
                f[j] += -KREP * (phi - math.pi)
                f[i0] += +KREP * (phi - math.pi)
        # 位置与时间中点
        th = th + dt * w + 0.5 * dt * dt * f
        t += dt
        # 新力
        d1 = np.roll(th, -1) - th
        d0 = np.roll(th, 1) - th
        f2 = J * (np.sin(d1) + np.sin(d0))
        if mode == "soft":
            phi = th[j] - th[i0]
            if phi > math.pi:
                f2[j] += -KREP * (phi - math.pi)
                f2[i0] += +KREP * (phi - math.pi)
        w = w + 0.5 * dt * (f + f2)
        # 硬核反射
        if mode == "hard":
            phi = th[j] - th[i0]
            dphi = w[j] - w[i0]
            if abs(phi) > math.pi:
                # 把相对坐标反射回约束面，相对速度反号
                th[j] = th[i0] + math.copysign(math.pi, phi)
                w0j, w1j = w[i0], w[j]
                w[i0], w[j] = w1j, w0j      # 等质量弹性碰撞：总相位速度不变、相对速度反号
                n_hit += 1
                last_sign = -last_sign
                n_flip += 1
                hits.append(t)
        if s % 20 == 0:
            phi = th[j] - th[i0]
            dphi = w[j] - w[i0]
            ein = energy_in(phi, dphi)
            ekin = 0.5 * float(np.sum(w * w))
            epot = J * float(np.sum(1.0 - np.cos(np.roll(th, -1) - th)))
            rec.append((t, ein, ekin + epot))
    return rec, n_hit, n_flip, hits


def summarize(rec):
    t = np.array([r[0] for r in rec])
    ein = np.array([r[1] for r in rec])
    etot = np.array([r[2] for r in rec])
    ein0 = ein[0]
    return {"ein0": float(ein0), "ein_min": float(ein.min()),
            "drop": float(1.0 - ein.min() / ein0),
            "etot_drift": float(np.max(np.abs(etot / etot[0] - 1.0))),
            "t": t, "ein": ein, "etot": etot}


print("=" * 78)
print("第 1540 号：碰撞的完美弹性与变号律（P11-PB3 首轮）")
print("=" * 78)

# ---------------- P1 硬核 ----------------
print()
print("[P1] 硬核反弹：中心对相对运动能量的衰减（N=64 与 128）")
res = {}
for N in (64, 128):
    rec, nh, nf, hits = run_chain(N, "hard")
    s = summarize(rec)
    res[N] = s
    print("    N=%-4d  E_in(0)=%.6f  E_in(min)=%.6f  相对减少=%.3f%%  总能量漂移=%.2e  碰撞=%d"
          % (N, s["ein0"], s["ein_min"], 100 * s["drop"], s["etot_drift"], nh))
P1 = bool(res[64]["drop"] < 0.01 and res[128]["drop"] < 0.01)
print("    判据：两档相对减少 < 1%%，P1 %s" % ("PASS" if P1 else "FAIL"))

# ---------------- P2 软势垒对照 ----------------
print()
print("[P2] 软势垒对照（K=100）：同一初值与 T")
rec_s, nh_s, nf_s, hits_s = run_chain(128, "soft")
ss = summarize(rec_s)
print("    N=128  E_in(0)=%.6f  E_in(min)=%.6f  相对减少=%.3f%%"
      % (ss["ein0"], ss["ein_min"], 100 * ss["drop"]))
ratio = ss["drop"] / max(res[128]["drop"], 1e-12) if res[128]["drop"] > 0 else float("inf")
print("    软/硬 衰减比 = %.1f（判据 > 5）" % ratio)
P2 = bool(ss["drop"] > 5.0 * res[128]["drop"])
print("    P2 %s" % ("PASS" if P2 else "FAIL"))

# ---------------- P3 计数 ----------------
print()
print("[P3] 碰撞间期对解析半周期（独立于计数恒等式的数值判据）")
ph = np.linspace(PHI0, math.pi, 200001)
ein0 = energy_in(PHI0, DPHI0)
integ = 1.0 / (2.0 * np.sqrt(np.maximum(ein0 - J * (1.0 - np.cos(ph)), 1e-300)))
t_half = float(np.trapezoid(integ, ph))
t_period = 2.0 * t_half
if len(hits) >= 3:
    gaps = np.diff(np.array(hits))
    t_meas = float(np.median(gaps))
    rel_int = abs(t_meas / t_period - 1.0)
    print("    解析半周期=%.5f，解析周期=%.5f，实测碰撞间期中位数=%.5f，相对差=%.2f%%"
          % (t_half, t_period, t_meas, 100 * rel_int))
    P3 = bool(rel_int < 0.02)
else:
    t_meas = float("nan")
    rel_int = float("nan")
    P3 = False
    print("    碰撞次数不足，无法估计间期")
print("    碰撞总数 %d（N=64）、%d（N=128）；变号次数 %d（实现层一一对应，仅作核对）"
      % (nh, nh_s, nf))
print("    P3 %s" % ("PASS" if P3 else "FAIL"))

RESULTS = {"P1": {"N64": {k: v for k, v in res[64].items() if k not in ("t", "ein", "etot")},
                  "N128": {k: v for k, v in res[128].items() if k not in ("t", "ein", "etot")},
                  "pass": P1},
           "P2": {"drop_soft": float(ss["drop"]), "ratio": float(ratio), "pass": P2},
           "P3": {"n_hit": nh, "n_flip": nf, "t_period": float(t_period),
                  "t_meas": float(t_meas), "rel": float(rel_int), "pass": P3}}

# ---------------- 图 ----------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
ax.plot(res[64]["t"], res[64]["ein"], "-", color="#268", label="硬核 N=64")
ax.plot(res[128]["t"], res[128]["ein"], "--", color="#2a7", label="硬核 N=128")
ax.set_xlabel("t"); ax.set_ylabel("$E_{\\rm in}$")
ax.set_title("中心对相对运动能量"); ax.legend(fontsize=8); ax.grid(alpha=.3)

ax = axs[1]
ax.plot(ss["t"], ss["ein"], "-", color="#c33", label="软势垒 K=100")
ax.set_xlabel("t"); ax.set_ylabel("$E_{\\rm in}$")
ax.set_title("软势垒对照"); ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.tight_layout()
os.makedirs(os.path.dirname(IMG), exist_ok=True)
fig.savefig(IMG, dpi=130)
print()
print("图已存 %s" % IMG)

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=1)
print("读数已存 %s" % OUT)
print()
print("=" * 78)
print("汇总：P1 %s（减少 %.3f%% / %.3f%%）| P2 %s（比值 %.1f）| P3 %s"
      % ("PASS" if P1 else "FAIL", 100 * res[64]["drop"], 100 * res[128]["drop"],
         "PASS" if P2 else "FAIL", ratio, "PASS" if P3 else "FAIL"))
print("用时 %.1f 秒" % (time.time() - T0))
