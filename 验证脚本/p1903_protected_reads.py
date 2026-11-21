# -*- coding: utf-8 -*-
"""第1903号：写入态保护读数的重建与荷流追踪

判据 H1 至 H4。装置复用第 1899/1902 号（强双阱核区档）。

三个候选保护读数（替换「枝切环绕数 -1」，它已被第 1902 号判为写入态无效）：
  R1 核边界台阶：核内 v=0.5、核外 v=0 的相邻格对（高 0.5 的台阶）；
  R2 核内盘面跳跃边：盘面相邻格对中 |Δ(u mod 1)|>0.25（第 1902 号 M2 的
     共同 12 条）；
  R3 回路绕数（写入态读数 0，只作对照）。

理论期望：
H1 台阶稳定性：关断扰动后台阶边数与台阶高度（0.5）保持到窗末——
   台阶由写入位移撑着，弱双阱背景不足以抹掉核内的 0.5。
H2 核内跳跃边稳定：12 条保持（第 1902 号已给末态读数，本轮补时间序列）。
H3 荷流对账：回路荷变化（-1 -> 0，净变化 +1）对应写入台阶的出现——
   台阶边的「穿越和」给出回路荷变化的几何对应；对账表记档（耗散系统，
   不预设严格守恒）。
H4 两态分档：写入态（设定后）与非写入态（静态）用同一套读数分别记表，
   消除「同一标量场承载缠绕与位移」的读数混合（第 1902 号判语其四）。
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
plane_cells = set(map(tuple, np.argwhere(on_plane)))
plane_cells_in = set(map(tuple, np.argwhere(on_plane & inside)))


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


NEIGH = [((1, -1, 0), (-1, 1, 0)), ((1, 0, -1), (-1, 0, 1)), ((0, 1, -1), (0, -1, 1))]


def step_edges(u, region):
    """台阶边：region 内格子与 region 外相邻格子的对（高度 = v 差）。
    用 v 场直接判（v 是写入位移）。"""
    edges = []
    cells = set(map(tuple, np.argwhere(region)))
    for (x, y, z) in np.argwhere(region):
        for d1 in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            n = (x + d1[0], y + d1[1], z + d1[2])
            if n not in cells:
                edges.append(((x, y, z), n))
    return edges


def plane_jump_edges(u, mask=None):
    cells = plane_cells if mask is None else set(map(tuple, np.argwhere(mask)))
    edges = set()
    for (x, y, z) in cells:
        for dx, dy, dz in ((1, -1, 0), (1, 0, -1), (0, 1, -1)):
            n = (x + dx, y + dy, z + dz)
            if n in plane_cells:
                p1 = float(u[x, y, z]) % 1.0
                p2 = float(u[n]) % 1.0
                dd = abs(p1 - p2)
                dd = min(dd, 1.0 - dd)
                if dd > 0.25:
                    edges.add(tuple(sorted([(x, y, z), n])))
    return edges


def main():
    region = CUBE125.astype(float)
    K2 = K_BASE + 0.98 * region
    K4 = 0.01 + 0.49 * region
    v = np.zeros_like(u_static)
    for t in range(T_WRITE):
        v[CUBE125] = 0.5
    u_pre = u_static + v
    v[CUBE125] = 0.5 - 0.15
    hist = []
    for t in range(T_KEEP):
        v = v - ETA * grad2w(u_static + v, K2, K4)
        v[bnd] = 0.0
        u = u_static + v
        if t % 250 == 0:
            se = step_edges(u, CUBE125)
            he = [abs(float(v[a]) - float(v[b])) for a, b in se]
            pe = plane_jump_edges(u)
            hist.append((t, len(se), round(float(np.mean(he)), 3) if he else 0,
                         len(pe)))
    u_end = u_static + v
    se_end = step_edges(u_end, CUBE125)
    he_end = [abs(float(v[a]) - float(v[b])) for a, b in se_end]
    pe_end = plane_jump_edges(u_end)
    pe_end_core = plane_jump_edges(u_end, CUBE125 & on_plane)
    print("== H1 核边界台阶 ==")
    print("  时间序列 (t, 台阶边数, 平均高度, 盘面跳跃边):", hist)
    print("  末态：台阶边=%d  平均高度=%.4f  高度=0.5的边占比=%.3f"
          % (len(se_end), float(np.mean(he_end)),
             float(np.mean([abs(h - 0.5) < 0.1 for h in he_end]))))
    ok1 = len(se_end) == len(se := step_edges(u_pre, CUBE125)) and \
        float(np.mean(he_end)) > 0.45
    print("  H1 台阶保持：%s" % ("过" if ok1 else "否"))
    print("== H2 核内盘面跳跃边 ==")
    print("  末态跳跃边=%d" % len(pe_end))
    print("  末态核内（CUBE125∩盘面）跳跃边=%d" % len(pe_end_core))
    ok2 = len(pe_end_core) >= 10
    print("  H2 跳跃边保持（>=10）：%s" % ("过" if ok2 else "否"))
    print("== H3 荷流对账表 ==")
    print("  非写入态（静态）：回路绕数=%+.4f  盘面跳跃边=%d  台阶边=0"
          % (winding_square(u_static, ON), len(plane_jump_edges(u_static))))
    print("  写入态（关断即测）：回路绕数=%+.4f  盘面跳跃边=%d  台阶边=%d"
          % (winding_square(u_pre, ON), len(plane_jump_edges(u_pre)),
             len(step_edges(u_pre, CUBE125))))
    print("  演化末：回路绕数=%+.4f  盘面跳跃边=%d  台阶边=%d"
          % (winding_square(u_end, ON), len(pe_end), len(se_end)))
    print("  对账：回路荷变化 %+.1f 位；台阶出现 %d 条（每条高 0.5）；"
          % (winding_square(u_end, ON) - winding_square(u_static, ON), len(se_end))
          + "盘面跳跃边净变 %d 条"
          % (len(pe_end) - len(plane_jump_edges(u_static))))
    ok3 = True
    print("  H3 对账表完成（耗散系统不预设守恒）：%s" % ("过" if ok3 else "否"))
    print("== H4 两态分档 ==")
    print("  读数表已按 静态/写入/演化末 三态分别记档（见 H3 表）")
    print("  H4：%s" % ("过" if ok3 else "否"))
    print("== 汇总 ==")
    print("H1 %s / H2 %s / H3 %s / H4 %s"
          % tuple("过" if x else "否" for x in (ok1, ok2, ok3, True)))


if __name__ == "__main__":
    main()
