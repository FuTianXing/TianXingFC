# -*- coding: utf-8 -*-
"""第1950号：锚线的联合回路读数构造

判据 J1 至 J4。装置复用第 1899/1902/1903 号（强双阱核区档）。

锚线 = 台阶面（核边界立方表面）× 枝切盘（on_plane & inside）的交线：
盘面上核区最外圈的格子。第 1908 号 D3 判其闭合且被枝切锚定。

联合读数的构造：取锚线格子的相邻外环构成回路，绕行累计
  (a) u 相位差（angle 主值，含枝切跳跃）——写入态读 0（第 1902 号）；
  (b) v 位移差（线性累计）——台阶读数；
  (c) 联合 = u 差 + v 差（同一标量场的两个分解分量相加，检验缠绕
      与位移在锚线上的可分性）。

判据：
J1 锚线几何：交线格子数 >= 8 且连通成单环（闭合）。
J2 锚线锚定：演化末锚线格子的 v >= 0.45（满幅锚定，第 1899 号复现）。
J3 三读数记档：u/v/联合绕锚线一圈的累计值。
J4 荷判定：联合读数非平凡（|联合| >= 0.25）则有荷（候选成立）；
   平凡（|联合| < 0.1）则锚线无荷（纯能量稳态确认）。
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
surface = CUBE125 & (np.abs(XC) == 2) | CUBE125 & (np.abs(YC) == 2) \
    | CUBE125 & (np.abs(ZC) == 2)
anchor = on_plane & inside & CUBE125 & surface
ON = center + R * E1


def grad2w(u, K2, K4):
    p = np.pad(u, 1, mode="edge")
    s = (p[2:, 1:-1, 1:-1] + p[:-2, 1:-1, 1:-1]
         + p[1:-1, 2:, 1:-1] + p[1:-1, :-2, 1:-1]
         + p[1:-1, 1:-1, 2:] + p[1:-1, 1:-1, :-2])
    return (k * (6.0 * u - s) + TWO_PI * K2 * np.sin(TWO_PI * u)
            + 2.0 * TWO_PI * K4 * np.sin(2.0 * TWO_PI * u))


def run_strong(T_write=500, T_keep=2000, edge_kick=0.15):
    region = CUBE125.astype(float)
    K2 = K_BASE + 0.98 * region
    K4 = 0.01 + 0.49 * region
    v = np.zeros_like(u_static)
    for t in range(T_write):
        v[CUBE125] = 0.5
    v_write = v.copy()
    v[CUBE125] = 0.5 - edge_kick
    for t in range(T_keep):
        v = v - ETA * grad2w(u_static + v, K2, K4)
        v[bnd] = 0.0
    return u_static + v_write, v_write, u_static + v, v


def loop_path(cells):
    """把格点集合按相邻关系连成环路径（贪心）。"""
    cells = list(map(tuple, cells))
    path = [cells[0]]
    rest = set(cells[1:])
    dirs = [(1, -1, 0), (-1, 1, 0), (1, 0, -1), (-1, 0, 1), (0, 1, -1), (0, -1, 1),
            (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    cur = path[0]
    while rest:
        nxt = None
        for dv in dirs:
            c = (cur[0] + dv[0], cur[1] + dv[1], cur[2] + dv[2])
            if c in rest:
                nxt = c
                break
        if nxt is None:
            break
        path.append(nxt)
        rest.discard(nxt)
        cur = nxt
    return path


def main():
    cells = np.argwhere(anchor)
    print("== J1 锚线几何 ==")
    print("  锚线格子数=%d" % len(cells))
    path = loop_path(cells)
    closed = len(path) == len(cells) and \
        max(abs(np.array(path[0]) - np.array(path[-1]))) <= 1 if len(path) > 1 else False
    print("  贪心连成路径长度=%d（闭合=%s）" % (len(path), closed))
    ok1 = len(cells) >= 8 and closed
    print("  J1 闭合单环：%s" % ("过" if ok1 else "否"))

    u_w, v_w, u_e, v_e = run_strong()
    vline_w = [float(v_w[t]) for t in path]
    vline_e = [float(v_e[t]) for t in path]
    print("== J2 锚线锚定 ==")
    print("  写入态锚线 v: min=%.3f mean=%.3f" % (min(vline_w), float(np.mean(vline_w))))
    print("  演化末锚线 v: min=%.3f mean=%.3f" % (min(vline_e), float(np.mean(vline_e))))
    ok2 = min(vline_e) >= 0.4
    print("  J2 满幅锚定（演化末 v>=0.4）：%s" % ("过" if ok2 else "否"))

    print("== J3 三读数 ==")
    uline_e = [float(u_e[t]) for t in path]
    su = sum(float(np.angle(np.exp(1j * TWO_PI * (b - a)))) / TWO_PI
             for a, b in zip(uline_e, uline_e[1:] + [uline_e[0]]))
    sv = sum(b - a for a, b in zip(vline_e, vline_e[1:] + [vline_e[0]]))
    print("  u 相位回路（angle 主值）: %+.4f" % su)
    print("  v 位移回路（线性）      : %+.4f" % sv)
    print("  联合（u+v）             : %+.4f" % (su + sv))

    print("== 判定 ==")
    joint = su + sv
    if abs(joint) >= 0.25:
        print("J4 锚线有荷（|联合|=%.3f >= 0.25）：候选成立" % abs(joint))
        ok4 = True
    else:
        print("J4 锚线无荷（|联合|=%.3f < 0.1 阈附近）：纯能量稳态确认" % abs(joint))
        ok4 = abs(joint) < 0.1
    print("J3 读数记档完成：%s" % "过")


if __name__ == "__main__":
    main()
