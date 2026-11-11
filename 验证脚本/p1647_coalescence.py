# -*- coding: utf-8 -*-
r"""
p1647_coalescence.py

[1647] S4-F2：两核并合——壁融合、并合程与畴不越支撑。

第 1626 号把 S4 改写成"成核—并合—落面"三步：成核有 BH7 的 15 站定集性读数，
并合与落面未测。第 1631 号判自然淬火不产半层（S4 须外置），但"外置写入的两枚
同号反相核能否并成更大畴"仍未测。本轮隔离并合这一步。

装置：整数缠绕背景 u0=i+j+k，两枚 BH7 的 15 站反相核（3x3x3 方块去 12 条棱中点）
沿 x 轴相距 d；偏好相位 u_bias=0.5 只加在两核支撑的并集上。扫 d=2..20，读
  (a) 两核中心是否在同一半层连通分量（壁融合与并合程 d*），
  (b) 间隙层是否被半层桥接（|frac| 中位数），
  (c) 总能量随 d 的下降（并合的壁能驱动），
  (d) 从 125 站立方初态弛豫是否缩回支撑（畴能否越过写入支撑长大）。

不装枝切环与盘面：并合是核-核问题；落面（F3）另测。

判据：
  F2-1 壁融合：d=2、3 档两核中心在同一半层分量内，支撑中位 |frac| >= 0.4。
  F2-2 并合程：存在 d*，d<d* 同分量、d>d* 分裂；d* 由间隙中位 |frac| 的跌落定。
  F2-3 能量驱动：E(d=2) < E(d=20)，并合降低壁能；E(d) 随 d 不降。
  F2-4 畴不越支撑：125 站立方初态弛豫后，半层站数回到与基线同量级。
  F2-5 尺度账：并合只并支撑（25 站），125 站下限要求写入支撑本身达标。

运行：python 验证脚本/p1647_coalescence.py
确定性，约数分钟。
"""

import numpy as np

k = 1.0
K_BASE = 0.02
K_ANCHOR = 4.0
ETA = 0.01
STEPS = 4000
N = 32

CX = CY = CZ = N // 2
IX, IY, IZ = np.indices((N, N, N))
XC, YC, ZC = IX - CX, IY - CY, IZ - CZ
u_static = (IX + IY + IZ).astype(float)

bnd = np.zeros((N, N, N), dtype=bool)
bnd[0, :, :] = bnd[-1, :, :] = True
bnd[:, 0, :] = bnd[:, -1, :] = True
bnd[:, :, 0] = bnd[:, :, -1] = True


def core_mask(cx):
    """BH7 反相核的精确 15 站形状：3x3x3 方块去掉 12 条棱的中点。"""
    cube = (np.abs(XC - cx) <= 1) & (np.abs(YC) <= 1) & (np.abs(ZC) <= 1)
    edge_mid = (np.abs(XC - cx) + np.abs(YC) + np.abs(ZC)) == 2
    return cube & ~edge_mid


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
        eg += 0.5 * k * float(np.sum(dd * dd))
    ep = float(np.sum(Kfield * (1.0 - np.cos(2.0 * np.pi * (u - ubias)))))
    return eg, ep


def frac_dist(u):
    return np.abs(u - np.round(u))


def label(mask):
    """6-邻接连通分量标号。"""
    lab = -np.ones(mask.shape, dtype=int)
    comp = 0
    for st in np.argwhere(mask):
        st = tuple(int(v) for v in st)
        if lab[st] >= 0:
            continue
        lab[st] = comp
        stack = [st]
        while stack:
            x, y, z = stack.pop()
            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0),
                               (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                nx, ny, nz = x + dx, y + dy, z + dz
                if 0 <= nx < N and 0 <= ny < N and 0 <= nz < N:
                    if mask[nx, ny, nz] and lab[nx, ny, nz] < 0:
                        lab[nx, ny, nz] = comp
                        stack.append((nx, ny, nz))
        comp += 1
    return lab, comp


def pair_region(d):
    """对称放置的两核：中心在相对坐标 -(d//2) 与 +(d-d//2)。"""
    c1 = -(d // 2)
    c2 = c1 + d
    return core_mask(c1) | core_mask(c2), c1, c2


def run(tag, region, d, c1_rel, c2_rel, u_seed=None, from_vacuum=False, steps=STEPS):
    Kfield = K_BASE + K_ANCHOR * region
    ubias = 0.5 * region
    if u_seed is not None:
        v = u_seed - u_static
    elif from_vacuum:
        v = np.zeros_like(u_static)
    else:
        # 标准初态：外置写入把支撑置为半层（势的极小），外部保持整数真空
        v = 0.5 * region
    v[bnd] = 0.0
    u = u_static + v
    for _ in range(steps):
        v = v - ETA * grad(u, Kfield, ubias)
        v[bnd] = 0.0
        u = u_static + v
    eg, ep = energy(u, Kfield, ubias)
    fd = frac_dist(u)
    hm = fd > 0.3
    lab, ncomp = label(hm)
    c1 = (CX + c1_rel, CY, CZ)
    c2 = (CX + c2_rel, CY, CZ)
    l1, l2 = int(lab[c1]), int(lab[c2])
    same = (l1 == l2) and l1 >= 0
    n_half = int(hm.sum())
    n_out = int((hm & ~region).sum())
    n_out40 = int(((fd > 0.4) & ~region).sum())
    sup_med = float(np.median(fd[region]))
    if d >= 4:
        gb = ((XC > c1_rel + 1) & (XC < c2_rel - 1)
              & (np.abs(YC) <= 1) & (np.abs(ZC) <= 1))
        gap_med = float(np.median(fd[gb])) if gb.any() else float("nan")
        gap_n = int(gb.sum())
    else:
        gap_med, gap_n = float("nan"), 0
    print(f"  {tag:12s} d={d:2d}  同分量={str(same):5s} 分量={ncomp:2d}  "
          f"支撑中位={sup_med:.3f}  间隙中位={gap_med:.3f}({gap_n:2d})  "
          f"半层={n_half:3d} 支撑外={n_out:3d}/{n_out40:2d}  "
          f"E={eg + ep:7.2f} (梯度 {eg:6.2f} 势 {ep:6.2f})")
    return dict(tag=tag, d=d, same=same, ncomp=ncomp, sup=sup_med,
                gap=gap_med, gap_n=gap_n, n_half=n_half, n_out=n_out,
                n_out40=n_out40, eg=eg, ep=ep, E=eg + ep, u=u)


print("=" * 100)
print("[1647] S4-F2 两核并合：15 站核 x2，支撑加 u_bias=0.5，扫 d（K=4, K_base=0.02）")
print("=" * 100)

single = core_mask(0)
res = run("单核", single, 0, 0, 0)

print("\n--- 间距扫描 ---")
rows = []
for d in (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20):
    region, c1, c2 = pair_region(d)
    rows.append(run("双核", region, d, c1, c2))

print("\n--- 真空起对照（场从整值背景滑向支撑极小）---")
for d in (2, 8):
    region, c1, c2 = pair_region(d)
    run("真空起", region, d, c1, c2, from_vacuum=True)

print("\n--- d=8 间隙剖面：x 层的中位 |frac| ---")
r8 = next(r for r in rows if r["d"] == 8)
fd8 = frac_dist(r8["u"])
a1 = -(8 // 2)
for xx in range(a1 + 1, a1 + 8):
    band = (XC == xx) & (np.abs(YC) <= 1) & (np.abs(ZC) <= 1)
    print(f"  x={xx:+d}  中位={float(np.median(fd8[band])):.3f}")

print("\n--- 能量试验：理想支撑畴、125 站立方初态 ---")
region2, c1_2, c2_2 = pair_region(2)
Kfield2 = K_BASE + K_ANCHOR * region2
ubias2 = 0.5 * region2
u_ideal = u_static + 0.5 * region2
eg, ep = energy(u_ideal, Kfield2, ubias2)
print(f"  支撑理想畴（25 站全半层）：E={eg + ep:7.2f}（梯度 {eg:6.2f} 势 {ep:6.2f}）")

block125 = ((XC >= c1_2 - 1) & (XC <= c2_2 + 1)
            & (np.abs(YC) <= 2) & (np.abs(ZC) <= 2))
u125 = u_static + 0.5 * block125
eg, ep = energy(u125, Kfield2, ubias2)
print(f"  125 站立方初态（5x5x5 全半层）：E={eg + ep:7.2f}（梯度 {eg:6.2f} 势 {ep:6.2f}）")

print("\n--- 长大对照：125 站初态在 25 站支撑下弛豫 ---")
grow = run("长大对照", region2, 2, c1_2, c2_2, u_seed=u125)

print("\n判据：")
print("  [F2-1] 壁融合：d=2、3 同分量且支撑中位>=0.4")
print("  [F2-2] 并合程：d* 由间隙中位 |frac| 从 >=0.4 跌到 <=0.1 定")
print("  [F2-3] 能量驱动：E(2) < E(20)，E(d) 随 d 不降")
print("  [F2-4] 畴不越支撑：125 站初态弛豫后半层站数回到基线量级")
print("  [F2-5] 尺度账：并合支撑 25 站；钉扎下限 125 站须写入支撑本身达标")
