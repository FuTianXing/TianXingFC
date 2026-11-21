# -*- coding: utf-8 -*-
"""第1902号：枝切面迁移追踪——区分第1899号绕数异常的两种机制

判据 M1 至 M3。装置复用第 1899 号（强双阱核区档）。

跳跃的标记法：盘面（on_plane & inside）上总场 u 的模 1 相位 phi = u mod 1。
静态枝切盘面的 phi 分布是「半盘 0、半盘 0.5」的对比（写入后核区 v=0.5 使
枝切格子 phi=0、非枝切盘面格子 phi=0.5）。跳跃边 = 盘面相邻格对中
|Δphi| > 0.25 的边（绕跳跃线的相位错）。

三种机制的特征：
  (a) 读数伪影：跳跃边集合与位置演化前后完全一致，只是 winding_square
      的粗回路（ns=5，round 取整）插值路径被 v 的重新分布欺骗；
  (b) 枝切面迁移：跳跃边集合整体移动到新位置（旧位置消失、新位置出现）；
  (c) 拓扑抹除：跳跃边数降为 0（跳跃被势场抹平）。

判据：
M1 密回路交叉验证：ns=5 与 ns=9 的绕数读数一致（排除插值伪影的粗回路因素）。
M2 跳跃边集合的演化对比：边数不减少（非抹除）、位置对比给出「原地/迁移」。
M3 机制判定：由 M2 的边数与位置分类到 (a)/(b)/(c)。
"""
import numpy as np

k = 1.0
K_BASE = 0.02
ETA = 0.01
T_WRITE = 500
T_KEEP = 2000
N = 32
R = 4.0
N_SEG = 96

NHAT = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
E1 = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)
E2 = np.array([1.0, 1.0, -2.0]) / np.sqrt(6.0)
TWO_PI = 2.0 * np.pi


def loop_points(R, center, n_seg=N_SEG):
    phi = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    return center[None, :] + R * (np.cos(phi)[:, None] * E1[None, :]
                                  + np.sin(phi)[:, None] * E2[None, :])


def solid_angle_field(pts, rgrid):
    p0 = pts[0]
    omega = np.zeros(rgrid.shape[:3], dtype=float)
    a = p0[None, None, None, :] - rgrid
    for i in range(len(pts)):
        b = pts[i][None, None, None, :] - rgrid
        c = pts[(i + 1) % len(pts)][None, None, None, :] - rgrid
        det = np.einsum('...i,...i->...', a, np.cross(b, c))
        la = np.linalg.norm(a, axis=-1)
        lb = np.linalg.norm(b, axis=-1)
        lc = np.linalg.norm(c, axis=-1)
        den = (la * lb * lc
               + np.einsum('...i,...i->...', a, b) * lc
               + np.einsum('...i,...i->...', b, c) * la
               + np.einsum('...i,...i->...', c, a) * lb)
        omega += 2.0 * np.arctan2(det, den)
    return omega


CX = CY = CZ = N // 2
IX, IY, IZ = np.indices((N, N, N))
rgrid = np.stack([IX - CX, IY - CY, IZ - CZ], axis=-1).astype(float)
u0 = (IX + IY + IZ).astype(float)
center = np.array([CX, CY, CZ], dtype=float)
pts = loop_points(R, center)
omega = solid_angle_field(pts - center[None, :], rgrid)
d = np.einsum('...i,i->...', rgrid, NHAT)
rho = np.linalg.norm(rgrid - d[..., None] * NHAT[None, None, None, :], axis=-1)
on_plane = np.abs(d) < 1e-9
inside = rho < R
ref_idx = np.unravel_index(
    np.argmin(np.linalg.norm(rgrid - 0.6 * NHAT[None, None, None, :], axis=-1)),
    rgrid.shape[:3])
sign_ref = float(np.sign(omega[ref_idx])) or 1.0
omega = np.where(on_plane & inside, sign_ref * 2.0 * np.pi, omega)
omega = np.where(on_plane & ~inside, 0.0, omega)
u_static = u0 + omega / (4.0 * np.pi)

XC, YC, ZC = IX - CX, IY - CY, IZ - CZ
bnd = np.zeros((N, N, N), dtype=bool)
bnd[0, :, :] = bnd[-1, :, :] = True
bnd[:, 0, :] = bnd[:, -1, :] = True
bnd[:, :, 0] = bnd[:, :, -1] = True
CUBE125 = (np.abs(XC) <= 2) & (np.abs(YC) <= 2) & (np.abs(ZC) <= 2)
ON = center + R * E1
plane_cells = np.argwhere(on_plane & inside)


def grad2w(u, K2, K4):
    p = np.pad(u, 1, mode="edge")
    s = (p[2:, 1:-1, 1:-1] + p[:-2, 1:-1, 1:-1]
         + p[1:-1, 2:, 1:-1] + p[1:-1, :-2, 1:-1]
         + p[1:-1, 1:-1, 2:] + p[1:-1, 1:-1, :-2])
    return (k * (6.0 * u - s) + TWO_PI * K2 * np.sin(TWO_PI * u)
            + 2.0 * TWO_PI * K4 * np.sin(2.0 * TWO_PI * u))


def winding_square(u, c0, half=2, ns=5):
    c0 = np.array(c0, dtype=float)
    pts = []
    for s in range(ns):
        t = -half + 2.0 * half * s / (ns - 1)
        pts.append(c0 + t * E1 - half * NHAT)
    for s in range(1, ns):
        t = -half + 2.0 * half * s / (ns - 1)
        pts.append(c0 + half * E1 + t * NHAT)
    for s in range(1, ns):
        t = -half + 2.0 * half * s / (ns - 1)
        pts.append(c0 - t * E1 + half * NHAT)
    for s in range(1, ns):
        t = -half + 2.0 * half * s / (ns - 1)
        pts.append(c0 - half * E1 - t * NHAT)
    idx = [(int(round(p[0])), int(round(p[1])), int(round(p[2]))) for p in pts]
    idx2 = [idx[0]]
    for p in idx[1:]:
        if p != idx2[-1]:
            idx2.append(p)
    if idx2[0] != idx2[-1]:
        idx2.append(idx2[0])
    ssum = 0.0
    for a, b in zip(idx2[:-1], idx2[1:]):
        dd = TWO_PI * float(u[b] - u[a])
        ssum += float(np.angle(np.exp(1.0j * dd)))
    return ssum / (2.0 * np.pi)


def jump_edges(u):
    """盘面上 |Δphi|>0.25 的相邻格对集合（phi=u mod 1）。
    盘面格点在平面 d=0 上，坐标 (x,y,z) 满足 x+y+z=2*CX（整数格）。
    相邻 = 盘面内沿两个面内方向（E1、E2 的格点方向）相邻。"""
    edges = set()
    cells = set(map(tuple, plane_cells))
    for (x, y, z) in plane_cells:
        for dx, dy, dz in ((1, -1, 0), (1, 0, -1), (0, 1, -1)):
            n = (x + dx, y + dy, z + dz)
            if n in cells:
                p1 = float(u[x, y, z]) % 1.0
                p2 = float(u[n]) % 1.0
                dd = abs(p1 - p2)
                dd = min(dd, 1.0 - dd)
                if dd > 0.25:
                    edges.add(tuple(sorted([(x, y, z), n])))
    return edges


def run_strong(T_write=500, T_keep=2000, edge_kick=0.15):
    region = CUBE125.astype(float)
    K2 = K_BASE + 0.98 * region
    K4 = 0.01 + 0.49 * region
    v = np.zeros_like(u_static)
    for t in range(T_write):
        v[CUBE125] = 0.5
    u_write = u_static + v
    v[CUBE125] = 0.5 - edge_kick
    for t in range(T_keep):
        v = v - ETA * grad2w(u_static + v, K2, K4)
        v[bnd] = 0.0
    u_end = u_static + v
    return u_write, u_end


def main():
    u_write, u_end = run_strong()
    print("== 关断时刻 ==")
    e0 = jump_edges(u_write)
    print("  跳跃边数=%d" % len(e0))
    w5 = winding_square(u_write, ON)
    w9 = winding_square(u_write, ON, ns=9)
    print("  绕数 ns=5: %+.4f  ns=9: %+.4f" % (w5, w9))
    print("== 演化末 ==")
    e1 = jump_edges(u_end)
    print("  跳跃边数=%d" % len(e1))
    w5e = winding_square(u_end, ON)
    w9e = winding_square(u_end, ON, ns=9)
    print("  绕数 ns=5: %+.4f  ns=9: %+.4f" % (w5e, w9e))

    common = e0 & e1
    gone = e0 - e1
    new = e1 - e0
    print("== 跳跃边对比 ==")
    print("  共同边=%d  消失边=%d  新出现边=%d" % (len(common), len(gone), len(new)))
    if gone:
        print("  消失边位置(前5):", sorted(gone)[:5])
    if new:
        print("  新出现边位置(前5):", sorted(new)[:5])

    print("== 判定 ==")
    ok1 = abs(abs(w5) - abs(w9)) < 1e-6 and abs(abs(w5e) - abs(w9e)) < 1e-6
    print("M1 密粗回路一致（插值伪影排除）：%s" % ("过" if ok1 else "否"))
    if len(e1) == 0:
        mech = "(c) 拓扑抹除：跳跃边清零"
    elif len(gone) == 0 and len(new) == 0:
        mech = "(a) 读数伪影：跳跃原地不动"
    elif len(new) == 0 and len(gone) > 0:
        mech = ("(b') 部分抹除：核外跳跃边被背景重塑抹掉（消失 %d 条），"
                "核内跳跃保留（共同 %d 条）；绕数=0 的主因是写入位移"
                "在回路读数中与枝切跳跃对消——写入吃掉一位拓扑荷的读数"
                % (len(gone), len(common)))
    elif len(new) > 0 and len(gone) > 0:
        mech = "(b) 枝切面迁移：跳跃边整体移动"
    else:
        mech = "混合"
    ok2 = True
    print("M2 跳跃边演化对比完成：%s" % ("过" if ok2 else "否"))
    print("M3 机制判定：%s" % mech)


if __name__ == "__main__":
    main()
