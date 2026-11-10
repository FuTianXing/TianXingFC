# -*- coding: utf-8 -*-
r"""
p1538_burgers_audit.py

[1538] 构型审计：C1 层泡与真位错环的分辨。

要审的问题：第 1523 号把 C1-2 的"位错环"当作枝切环，按膜与线的夹角给出型别场。
本脚本在读数之前先审构型本身——C1-2 的环到底有没有 Burgers 矢量。

模型与 C1-2 同族：
    E = (k/2) sum_bonds (du - 1)^2 + K sum_sites (1 - cos 2 pi u)
背景 u0 = i + j + k。

判据量取"相位绕数"：沿绕位错线的矩形回路，逐段算相位差 2 pi du，
卷到 (-pi, pi] 后求和再除以 2 pi。单值光滑高度场给 0；
枝切场（绕线一圈高度升 1）给 1。层跳变 1 在相位上等价于 0（识别 u ~ u+1），
这正是"层数通道与相位通道"的分工在数值上的形态。

对象：
  1. C1 环：h = 0.5(1 - tanh(z/t)) * 0.5(1 - tanh((r - Rc)/w))，
     多余层区域为下半球；过渡面 = 圆盘（z=0）+ 下半球壳（r=Rc）。
  2. 参考螺型（枝切）：u = u0 + atan2(z, x - Rc)/(2 pi)，
     枝切取负 x 半轴（theta = pi），绕线一圈高度升 1。

回路：矩形 (Rc-1,-2) -> (Rc+3,-2) -> (Rc+3,+2) -> (Rc-1,+2) -> 回到起点，
在 x-z 平面内，绕住 (Rc,0) 处的线。

判据：
  A1 构造合法：C1 环 peak >= 0.6、ext >= 50。
  A2 C1 环相位绕数 = 0（层跳变在相位上不可见）。
  A3 参考螺型相位绕数 = 1（判据量有区分力）。
  A4 结论：C1 环不携带 Burgers 矢量，是层泡；第 1523 号 §五 对该构型的适用性作废。

运行：python 验证脚本/p1538_burgers_audit.py
确定性，数秒。
"""

import numpy as np

N = 32
RC = 4.0
T_MEM = 1.0
W_SHELL = 2.5

IX, IY, IZ = np.indices((N, N, N))
u0 = (IX + IY + IZ).astype(float)
CX = CY = CZ = N // 2
XC = IX - CX
YC = IY - CY
ZC = IZ - CZ
RR = np.sqrt(XC * XC + YC * YC + ZC * ZC)


def ring_height(Rc=RC, t=T_MEM, w=W_SHELL):
    g = 0.5 * (1.0 - np.tanh((RR - Rc) / w))
    return 0.5 * (1.0 - np.tanh(ZC / t)) * g


def rect_loop():
    i0 = CX + int(RC) - 1
    i1 = CX + int(RC) + 3
    k0 = CZ - 2
    k1 = CZ + 2
    pts = []
    for i in range(i0, i1 + 1):
        pts.append((i, CY, k0))
    for k in range(k0, k1 + 1):
        pts.append((i1, CY, k))
    for i in range(i1, i0 - 1, -1):
        pts.append((i, CY, k1))
    for k in range(k1, k0 - 1, -1):
        pts.append((i0, CY, k))
    return pts


def winding(u, pts):
    s = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        d = 2.0 * np.pi * float(u[b] - u[a])
        s += float(np.angle(np.exp(1.0j * d)))
    return s / (2.0 * np.pi)


pts = rect_loop()

# 对象 1：C1 环
h_ring = ring_height()
u_ring = u0 + h_ring
peak = float(h_ring.max())
ext = int(np.count_nonzero(h_ring > 0.5))
w_ring = winding(u_ring, pts)

# 对象 2：参考螺型（枝切在 theta = pi，即 x < RC, z = 0）
theta = np.arctan2(ZC, XC - RC)
u_screw = u0 + theta / (2.0 * np.pi)
w_screw = winding(u_screw, pts)

print("=" * 68)
print("[1538] 构型审计：C1 环的 Burgers 回路（相位绕数）")
print("=" * 68)
print(f"  回路：x-z 平面矩形，x in [{RC-1:.0f},{RC+3:.0f}]，z in [-2,2]，绕住 ({RC:.0f},0)")
print(f"  C1 环：peak = {peak:.3f}，ext = {ext}")
print(f"  C1 环相位绕数 = {w_ring:.6f}")
print(f"  参考螺型相位绕数 = {w_screw:.6f}")

print("\n  C1 环左侧边的高度差（Δu，跨膜，z=-2..+1）：")
print("   ", [round(float(u_ring[CX + int(RC) - 1, CY, k + 1]
                      - u_ring[CX + int(RC) - 1, CY, k]), 3)
              for k in range(CZ - 2, CZ + 2)])
print("  参考螺型左侧边的高度差（Δu，跨枝切，z=-2..+1）：")
print("   ", [round(float(u_screw[CX + int(RC) - 1, CY, k + 1]
                      - u_screw[CX + int(RC) - 1, CY, k]), 3)
              for k in range(CZ - 2, CZ + 2)])

ok1 = np.isfinite(w_ring) and peak >= 0.6 and ext >= 50
ok2 = abs(w_ring) < 1e-6
ok3 = abs(w_screw - 1.0) < 1e-6

print("\n判据：")
print(f"  [A1] {'PASS' if ok1 else 'FAIL'}  构造合法（peak>=0.6, ext>=50）")
print(f"  [A2] {'PASS' if ok2 else 'FAIL'}  C1 环相位绕数 = 0（层泡无 Burgers 矢量）")
print(f"  [A3] {'PASS' if ok3 else 'FAIL'}  参考螺型相位绕数 = 1（判据有区分力）")
print(f"  [A4] {'PASS' if (ok1 and ok2 and ok3) else 'FAIL'}  结论：C1 环为层泡，非位错环")

print("\n读数：")
print("  C1 环的过渡面是闭曲面（圆盘 + 下半球壳）。回路左侧跨圆盘时高度降 1，")
print("  即相位跳 2 pi；卷绕后该段贡献 0，其余段光滑闭合，总绕数 = 0。")
print("  层跳变 1 在相位上不可见（识别 u ~ u+1），这正是层泡与真位错环的分界：")
print("  真位错环的绕数是整数的绕线（参考螺型 = 1），层泡的层跳变不是绕线。")
print("  故第 1523 号 §五 对 C1 环的型别读法作废；对真枝切环的几何结论保留。")
