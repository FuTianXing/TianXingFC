# -*- coding: utf-8 -*-
r"""
p1675_network_node.py

[1675] 半层能否嵌进位错网络的节点：位错网络的 Burgers 守恒是否作用于半层。

背景：第 1673 号把四类现有元素按 R1 至 R5 筛查，位错网络是唯一「R1 部分」的一类
——节点守恒是结构性的、不靠外场，规模也天然满足；但它守的是 Burgers 矢量不是
层数偏好。半层能否嵌进节点、嵌入后能否在关断偏好势时保持，未测。本轮建最小节点
装置直接判这一格。

装置：标量高度场，三重结由三个半平面枝切面从 z 轴辐射构成，层数跳变
b=(1,1,-2)、和为 0（Burgers 守恒）。背景 u_back=x+y+z（无位错真空）。半层支撑取
节点附近的 125 站立方（|x|,|y|,|z|<=2），初态置 u+0.5，偏好势
K(1-cos2pi(u-1/2)) 只加在支撑上。

判据（先立期望，后跑）：
  M1 构造自检：绕 z 轴一圈的跳变序列 = (1,1,-2)、总 0，u 单值（w=0）。
  M2 节点读数：支撑内 u 的扇区值 {0,1,2}，三条枝切面交于 z 轴。
  M3 有偏好势：face>=0.4、保持 2000 步（复现第 1583 号钉扎）。
  M4 关断测试：撤偏好势后寿命 <400 步（预期判否——节点不约束半层）。
  M5 无节点对照：同一关断测试、纯背景无三重结（复现第 1548 号 free）。
  M6 恒真对照：整数偏好核（u_bias=0）有势也不钉。

运行：python 验证脚本/p1675_network_node.py
确定性，约四分钟。
"""

import numpy as np

k = 1.0
K_BASE = 0.02
K_ANCHOR = 4.0
ETA = 0.01
STEPS = 2000
READ_EVERY = 100
N = 32
CX = CY = CZ = N // 2

IX, IY, IZ = np.indices((N, N, N))
XC, YC, ZC = IX - CX, IY - CY, IZ - CZ
rgrid = np.stack([XC, YC, ZC], axis=-1).astype(float)

# 三重结：三个半平面枝切面，方位角 0、2pi/3、4pi/3，跳变 (1,1,-2)
phi = np.arctan2(YC.astype(float), XC.astype(float))
phi = np.mod(phi, 2.0 * np.pi)
b_list = [1, 1, -2]
phases = [0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0]
u_node = np.zeros((N, N, N), dtype=float)
for bi, ph in zip(b_list, phases):
    u_node += bi * (phi > ph).astype(float)

u_back = (XC + YC + ZC).astype(float)
u_static = u_back + u_node

SUP = (np.abs(XC) <= 2) & (np.abs(YC) <= 2) & (np.abs(ZC) <= 2)


def grad(u, Kfield, ubias):
    p = np.pad(u, 1, mode="edge")
    s = (p[2:, 1:-1, 1:-1] + p[:-2, 1:-1, 1:-1]
         + p[1:-1, 2:, 1:-1] + p[1:-1, :-2, 1:-1]
         + p[1:-1, 1:-1, 2:] + p[1:-1, 1:-1, :-2])
    return k * (6.0 * u - s) + 2.0 * np.pi * Kfield * np.sin(2.0 * np.pi * (u - ubias))


def energy(u, Kfield, ubias):
    eg = 0.0
    for ax in range(3):
        dd = np.diff(u, axis=ax) - 1.0
        eg += 0.5 * k * float(np.sum(dd ** 2))
    ep = float(np.sum(Kfield * (1.0 - np.cos(2.0 * np.pi * (u - ubias)))))
    return eg, ep


def face_support(u):
    vals = np.abs(u[SUP] - np.round(u[SUP]))
    return float(np.median(vals))


def winding_square(u, c0, half=2, ns=5):
    """绕 z 轴的小方回路（在 z=0 平面内）。"""
    c0 = np.array(c0, dtype=float)
    ex = np.array([1.0, 0.0, 0.0])
    ey = np.array([0.0, 1.0, 0.0])
    ez = np.array([0.0, 0.0, 1.0])
    pts = []
    for s in range(ns):
        t = -half + 2.0 * half * s / (ns - 1)
        pts.append(c0 + t * ex - half * ey)
    for s in range(1, ns):
        t = -half + 2.0 * half * s / (ns - 1)
        pts.append(c0 + half * ex + t * ey)
    for s in range(1, ns):
        t = -half + 2.0 * half * s / (ns - 1)
        pts.append(c0 - t * ex + half * ey)
    for s in range(1, ns):
        t = -half + 2.0 * half * s / (ns - 1)
        pts.append(c0 - half * ex - t * ey)
    idx = [(int(round(p[0])), int(round(p[1])), int(round(p[2]))) for p in pts]
    idx2 = [idx[0]]
    for p in idx[1:]:
        if p != idx2[-1]:
            idx2.append(p)
    if idx2[0] != idx2[-1]:
        idx2.append(idx2[0])
    ssum = 0.0
    for a, b in zip(idx2[:-1], idx2[1:]):
        dd = 2.0 * np.pi * float(u[b] - u[a])
        ssum += float(np.angle(np.exp(1.0j * dd)))
    return ssum / (2.0 * np.pi)


def sector_values(u):
    """减去缠绕背景后的扇区值：三重结只取 0、1、2。"""
    vals = np.round((u - u_back)[SUP]).astype(int)
    return sorted(set(vals.tolist()))


def run(tag, u_init, Kanchor, ubias_amp, steps=STEPS, verbose=True):
    Kfield = K_BASE + Kanchor * SUP
    ubias = ubias_amp * SUP
    u = u_init.copy()
    v = np.zeros_like(u)
    lifetime = None
    for step in range(steps):
        v = v - ETA * grad(u, Kfield, ubias)
        u = u + v
        if step % READ_EVERY == 0:
            ff = face_support(u)
            w = winding_square(u, (CX, CY, CZ))
            if (ff < 0.20 or abs(w) > 1e-6) and lifetime is None:
                lifetime = step
    ff = face_support(u)
    w = winding_square(u, (CX, CY, CZ))
    eg, ep = energy(u, Kfield, ubias)
    if verbose:
        print(f"  {tag:26s} face={ff:.3f}  w_node={w:+.6f}  "
              f"寿命={lifetime if lifetime is not None else '>%d' % steps}  E={eg + ep:6.2f}")
    return dict(face=ff, w=w, lifetime=lifetime, E=eg + ep)


print("=" * 100)
print("[1675] 半层嵌入位错网络节点：Burgers 守恒是否作用于半层")
print(f"      N={N} k={k} K_base={K_BASE} K_anchor={K_ANCHOR} ETA={ETA} STEPS={STEPS}")
print("=" * 100)

print("\n[一] 构造自检")
print(f"  三重结跳变 b={b_list}，和={sum(b_list)}（Burgers 守恒）")
u_probe = u_static.copy()
print(f"  支撑内扇区值：{sector_values(u_probe)}")
print(f"  绕节点回路绕数 w={winding_square(u_probe, (CX, CY, CZ)):+.6f}（期望 0）")
print(f"  支撑站数={int(SUP.sum())}")

half_layer = u_static + 0.5 * SUP
no_node = u_back + 0.5 * SUP

print("\n[二] 主档")
rows = {}
rows["有偏好势"] = run("node+pref", half_layer, K_ANCHOR, 0.5)
rows["关断偏好势"] = run("node+off", half_layer, 0.0, 0.0)
rows["无节点+关断"] = run("plain+off", no_node, 0.0, 0.0)
rows["整数偏好核"] = run("node+int", half_layer, K_ANCHOR, 0.0)

print("\n" + "=" * 100)
print("判据小结")
print("=" * 100)
print(f"  M1 构造：总跳变 {sum(b_list)}、绕数 "
      f"{winding_square(u_probe, (CX, CY, CZ)):+.6f}（期望 0）")
print(f"  M2 扇区值 {sector_values(u_probe)}（期望含 0、1、2）")
print(f"  M3 有偏好势：face={rows['有偏好势']['face']:.3f}、"
      f"寿命={rows['有偏好势']['lifetime']}（期望 >=0.4 且 >2000）")
print(f"  M4 关断：face={rows['关断偏好势']['face']:.3f}、"
      f"寿命={rows['关断偏好势']['lifetime']}（先立期望 <400，判否）")
print(f"  M5 无节点对照：face={rows['无节点+关断']['face']:.3f}、"
      f"寿命={rows['无节点+关断']['lifetime']}（期望同样滑）")
print(f"  M6 整数偏好核：face={rows['整数偏好核']['face']:.3f}、"
      f"寿命={rows['整数偏好核']['lifetime']}（期望不钉）")
