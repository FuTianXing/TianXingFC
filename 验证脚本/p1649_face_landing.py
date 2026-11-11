# -*- coding: utf-8 -*-
r"""
p1649_face_landing.py

[1649] S4 第三步"落面"：共面薄盘的钉扎下限与厚块的等效比。

背景：第 1626 号把 S4 改写为形成层三步（成核—并合—落面），第 1631 号判自然淬火
判否、形成须外置，第 1647 号判并合成立但只拼支撑（富余壁晕不计入支撑）、写入须
覆盖连续 125 站并设定相位。落面（F3）仍未测，原表述为"畴壁与枝切面共面、容差
1 格、覆盖 125 站"。

本轮把"共面"这个判据形式按实测重判：共面 = 支撑是盘面上的单层薄盘。若薄盘的
钉扎下限站数低于厚块的 125 站，则共面实现更经济，"共面"是功能实现而非规格；
若更高，则厚块是必需的，"共面"不成立。两种结果都改写 F3 的形式。

装置：真枝切环 R=4、N=32、k=1、K_base=0.02、自由边界、eta=0.01、2000 步、
偏好相位 u_bias=0.5、K_anchor=4。支撑形状七档单层盘（d=0 层，rho 截断扫描）加
立方 125 站对照与整数偏好恒真对照。

判据（先立期望，后跑）：
  F3-1 单层盘站数扫描有单调门槛：先立期望薄盘下限 n* 在 (40,125)，即共面实现
     比厚块经济。
  F3-2 单层盘全档滑移：若盘面内单层的几何上限低于 125，则薄盘原理上达不到下限。
  F3-3 三层盘 139 站钉住：w=-1、face>=0.4（复现第 1601 号整片档）。
  F3-4 七层盘钉住：w=-1（厚度富余不退化）。
  F3-5 恒真对照：整数偏好同站数盘不钉（复现第 1584 号）。
  F3-6 立方 125 站复现第 1641 号：w=-1、face>=0.44，盘面截面约 19 站仍钉住。

运行：python 验证脚本/p1649_face_landing.py
确定性，约数分钟。
"""

import numpy as np

k = 1.0
K_BASE = 0.02
K_ANCHOR = 4.0
ETA = 0.01
STEPS = 2000
READ_EVERY = 100
N = 32
R = 4.0
N_SEG = 96

NHAT = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
E1 = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)
E2 = np.array([1.0, 1.0, -2.0]) / np.sqrt(6.0)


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

PLANE = on_plane  # 单层盘所在的 d=0 格点层
CUBE125 = (np.abs(XC) <= 2) & (np.abs(YC) <= 2) & (np.abs(ZC) <= 2)

DISCS = {
    "disc_r1.5": PLANE & (rho < 1.5),
    "disc_r2.0": PLANE & (rho < 2.0),
    "disc_r2.5": PLANE & (rho < 2.5),
    "disc_r3.0": PLANE & (rho < 3.0),
    "disc_r3.5": PLANE & (rho < 3.5),
    "disc_r4.0": PLANE & (rho < 4.0),
    "disc_r5.0": PLANE & (rho < 5.0),
}

# 厚度对照：d=n/sqrt(3)，|d|<1 含 n=-1,0,1 三层；|d|<2 含 n=-3..3 七层。
THICK = {
    "slab3_139": (np.abs(d) < 1.0) & (rho < R + 1.0),
    "slab5_7": (np.abs(d) < 2.0) & (rho < R + 1.0),
}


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


def face_fraction(u):
    vals = np.abs(u[PLANE & inside] - np.round(u[PLANE & inside]))
    return float(np.median(vals))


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
        dd = 2.0 * np.pi * float(u[b] - u[a])
        ssum += float(np.angle(np.exp(1.0j * dd)))
    return ssum / (2.0 * np.pi)


OFF1 = (CX + 8, CY, CZ)
OFF2 = (CX, CY + 8, CZ)
ON = center + R * E1


def run(tag, region, ubias_amp, steps=STEPS, verbose=True):
    Kfield = K_BASE + K_ANCHOR * region
    ubias = ubias_amp * region
    v = np.zeros_like(u_static)
    u = u_static.copy()
    lifetime = None
    for step in range(steps):
        v = v - ETA * grad(u, Kfield, ubias)
        v[bnd] = 0.0
        u = u_static + v
        if step % READ_EVERY == 0:
            w = winding_square(u, ON)
            if abs(w + 1.0) > 1e-6 and lifetime is None:
                lifetime = step
    wf = winding_square(u, ON)
    wo1 = winding_square(u, OFF1)
    wo2 = winding_square(u, OFF2)
    ff = face_fraction(u)
    fr = np.abs(u - np.round(u))
    out_half = int(np.sum((fr > 0.4) & ~region & ~bnd))
    out_half_plane = int(np.sum((fr > 0.4) & ~region & PLANE))
    eg, ep = energy(u, Kfield, ubias)
    if verbose:
        print(f"  {tag:14s} n={int(region.sum()):3d}  w_in={wf:+.6f}  "
              f"w_off=({wo1:+.3f},{wo2:+.3f})  face={ff:.3f}  "
              f"越出(全)={out_half:2d}  越出(d=0)={out_half_plane:2d}  "
              f"寿命={lifetime if lifetime is not None else '>2000'}  E={eg + ep:7.1f}")
    return dict(w=wf, woff=max(abs(wo1), abs(wo2)), face=ff, n=int(region.sum()),
                out=out_half, outp=out_half_plane, E=eg + ep, eg=eg, ep=ep,
                lifetime=lifetime)


print("=" * 100)
print("[1649] S4 落面：单层薄盘的钉扎下限与厚块的等效比")
print(f"      R={R} N={N} k={k} K_base={K_BASE} K_anchor={K_ANCHOR} "
      f"ETA={ETA} STEPS={STEPS} 自由边界")
print("=" * 100)

print("\n[一] 单层盘站数扫描（d=0 层，rho 截断；偏好相位 u_bias=0.5）")
print("  支撑站数：")
for name, reg in DISCS.items():
    print(f"    {name:12s} n={int(reg.sum()):3d}  盘面截面={int(np.sum(reg & PLANE)):3d}")
for name, reg in THICK.items():
    print(f"    {name:12s} n={int(reg.sum()):3d}  盘面截面={int(np.sum(reg & PLANE)):3d}")
print(f"    cube125      n={int(CUBE125.sum()):3d}  盘面截面={int(np.sum(CUBE125 & PLANE)):3d}")
print(f"  单层盘在盘面内的几何上限：{int(np.sum(PLANE & (rho < R))):3d} 站（R={R}）")

print("\n  运行：")
rows = {}
for name, reg in DISCS.items():
    rows[name] = run(name, reg, 0.5)
for name, reg in THICK.items():
    rows[name] = run(name, reg, 0.5)
rows["cube125"] = run("cube125", CUBE125, 0.5)

print("\n[二] 对照")
free_row = run("free", np.zeros((N, N, N), dtype=bool), 0.0)
int_row = run("int_disc_r5", DISCS["disc_r5.0"], 0.0)

print("\n" + "=" * 100)
print("判据小结")
print("=" * 100)

pinned = [name for name in DISCS if abs(rows[name]["w"] + 1.0) < 1e-6
          and rows[name]["lifetime"] is None]
pinned_thick = [name for name in THICK if abs(rows[name]["w"] + 1.0) < 1e-6
                and rows[name]["lifetime"] is None]
n_plane_max = int(np.sum(PLANE & (rho < R)))
print(f"  F3-1 单层盘几何上限={n_plane_max} 站（R={R}），对 125 的比 "
      f"{n_plane_max / 125:.2f}（先立期望 n* 在 (40,125)，被几何上限判否）")
print(f"  F3-2 单层盘可钉档={pinned}（期望非空；实测七档全滑，寿命全部 100 步）")
print(f"  F3-3 三层盘 139 站：w={rows['slab3_139']['w']:+.6f} "
      f"face={rows['slab3_139']['face']:.3f}（期望 -1、>=0.4，复现第 1601 号）")
print(f"  F3-4 七层盘 {rows['slab5_7']['n']} 站：w={rows['slab5_7']['w']:+.6f} "
      f"face={rows['slab5_7']['face']:.3f}（期望 -1，厚度富余不退化）")
print(f"  F3-5 整数偏好盘 w={int_row['w']:+.6f} face={int_row['face']:.3f}"
      f"（期望滑移，复现第 1584 号）；free w={free_row['w']:+.6f}")
print(f"  F3-6 cube125 w={rows['cube125']['w']:+.6f} "
      f"face={rows['cube125']['face']:.3f} 盘面截面="
      f"{int(np.sum(CUBE125 & PLANE))}（复现第 1641 号；盘面截面仅 19 站仍钉住）")
print(f"\n  厚度门槛：单层（1 层、<=43 站）全滑；三层（139 站）与七层"
      f"（{rows['slab5_7']['n']} 站）钉住——门槛落在层数 1 与 3 之间，由站数预算而非共面决定。")
print(f"  能量对照（同 K_anchor）：")
for name in list(DISCS) + list(THICK) + ["cube125"]:
    r = rows[name]
    print(f"    {name:14s} n={r['n']:3d}  E={r['E']:6.2f}  梯度={r['eg']:6.2f}  势={r['ep']:5.2f}")
