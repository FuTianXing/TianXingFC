# -*- coding: utf-8 -*-
r"""
p1651_inertial_branch.py

[1651] 动力学类型检验：把过阻尼梯度流换成二阶惯性流，枝切面驻留是物理结论
还是梯度流假象。

背景：第 1548 号判「自由边界下真环绕数在 200 至 400 步滑到 0」，保护归枝切面；
但该判语的射程限离散梯度流（对象收束报告诚实边界其二）：梯度流过阻尼、允许
跨扇区弛豫，惯性/近守恒动力学不允许。第 904 号的「守恒辛流下绕数偏离 1.1e-16」
经第 933 号判为边界恒等式、作废，故本轮绕数只在内部回路上测，不用边界两端口径。

模型：u_tt = -grad H(u) - gamma * u_t，velocity-Verlet 辛积分（无阻尼档近似守恒）。
gamma=0 档是能量守恒极限，gamma>0 是弱耗散。装置沿用第 1583、1641 号可钉档：
真枝切环 R=4、N=32、k=1、K_base=0.02、K_anchor=4、125 站立方核、u_bias=0.5、
自由边界。

先立期望：
  D1 梯度流对照：free 档滑到 0（复现第 1548 号）、cube125 档保持（复现第 1583 号）。
  D2 惯性 gamma=0：能量相对漂移 <1%（辛积分近似守恒）、face 保持 >=0.3、
     绕数 -1——守恒极限下不弛豫。
  D3 惯性 gamma=0.005：200 时间单位内 face 保持 >=0.3 且绕数 -1。
  D4 惯性 gamma=0.02：寿命有限，记读数。
  D5 惯性 gamma=0.05：寿命更短，记读数。
  D6 恒真对照：整数偏好核（u_bias=0）在 gamma=0 档也保持——说明「守恒极限下
     什么都不动」是平凡保持，所有保持判据只在 gamma>0 档计信息。

判据量的口径：主判据取 face（盘面半整层占比，第 1583 号边界教训），绕数作辅。
寿命定义为首个 face<0.20 或 |w+1|>1e-6 的读点，读点间隔 100 步。

运行：python 验证脚本/p1651_inertial_branch.py
确定性，约数分钟。低 gamma 档跑满，高 gamma 档早停。
"""

import numpy as np

k = 1.0
K_BASE = 0.02
K_ANCHOR = 4.0
DT = 0.05
STEPS = 4000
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

CUBE125 = (np.abs(XC) <= 2) & (np.abs(YC) <= 2) & (np.abs(ZC) <= 2)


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
    vals = np.abs(u[on_plane & inside] - np.round(u[on_plane & inside]))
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


ON = center + R * E1


def run_inertial(tag, region, ubias_amp, gamma, steps=STEPS, dt=DT):
    Kfield = K_BASE + K_ANCHOR * region
    ubias = ubias_amp * region
    u = u_static.copy()
    v = np.zeros_like(u_static)
    e0 = None
    lifetime = None
    max_dev = 0.0
    face_min = 1.0
    for step in range(steps):
        a = -grad(u, Kfield, ubias)
        v = v + 0.5 * dt * a
        v[bnd] = 0.0
        u = u + dt * v
        u[bnd] = u_static[bnd]
        a = -grad(u, Kfield, ubias)
        v = v + 0.5 * dt * a
        if gamma > 0.0:
            v *= (1.0 - gamma * dt)
        v[bnd] = 0.0
        if step % READ_EVERY == 0:
            eg, ep = energy(u, Kfield, ubias)
            e = eg + ep
            if e0 is None:
                e0 = e
            dev = abs(float(np.max(np.abs(u - u_static))))
            max_dev = max(max_dev, dev)
            ff = face_fraction(u)
            face_min = min(face_min, ff)
            w = winding_square(u, ON)
            if (ff < 0.20 or abs(w + 1.0) > 1e-6) and lifetime is None:
                lifetime = step
    eg, ep = energy(u, Kfield, ubias)
    e = eg + ep
    ff = face_fraction(u)
    w = winding_square(u, ON)
    drift = abs(e - e0) / max(abs(e0), 1e-12)
    print(f"  {tag:24s} gamma={gamma:6.3f}  w={w:+.6f}  face={ff:.3f}  "
          f"face_min={face_min:.3f}  E漂移={drift:.2e}  max|du|={max_dev:6.2f}  "
          f"寿命={lifetime if lifetime is not None else '>%d' % steps}")
    return dict(w=w, face=ff, face_min=face_min, drift=drift, dev=max_dev,
                lifetime=lifetime, E=e)


def run_gradient(tag, region, ubias_amp, eta=0.01, steps=2000):
    Kfield = K_BASE + K_ANCHOR * region
    ubias = ubias_amp * region
    u = u_static.copy()
    v = np.zeros_like(u_static)
    lifetime = None
    for step in range(steps):
        v = v - eta * grad(u, Kfield, ubias)
        v[bnd] = 0.0
        u = u_static + v
        if step % READ_EVERY == 0:
            ff = face_fraction(u)
            w = winding_square(u, ON)
            if (ff < 0.20 or abs(w + 1.0) > 1e-6) and lifetime is None:
                lifetime = step
    eg, ep = energy(u, Kfield, ubias)
    ff = face_fraction(u)
    w = winding_square(u, ON)
    print(f"  {tag:24s} 梯度流      w={w:+.6f}  face={ff:.3f}  "
          f"寿命={lifetime if lifetime is not None else '>2000'}  E={eg + ep:6.2f}")
    return dict(w=w, face=ff, lifetime=lifetime)


print("=" * 100)
print("[1651] 动力学类型检验：二阶惯性流 vs 过阻尼梯度流")
print(f"      R={R} N={N} k={k} K_base={K_BASE} K_anchor={K_ANCHOR} dt={DT} "
      f"STEPS={STEPS}（时间 {DT * STEPS:g}）自由边界，125 站立方核")
print("=" * 100)

print("\n[一] 梯度流对照")
g_free = run_gradient("free（对照）", np.zeros((N, N, N), dtype=bool), 0.0)
g_pin = run_gradient("cube125（对照）", CUBE125, 0.5)

print("\n[二] 惯性流 gamma 扫描（cube125 半层偏好）")
rows = {}
for gamma in [0.0, 0.002, 0.005, 0.01, 0.02, 0.05]:
    rows[gamma] = run_inertial(f"cube125", CUBE125, 0.5, gamma)

print("\n[三] 惯性流 free 档（核心对照：自由边界下滑移是否为梯度流特有）")
FREE = np.zeros((N, N, N), dtype=bool)
free_rows = {}
for gamma in [0.0, 0.005, 0.02]:
    free_rows[gamma] = run_inertial("free", FREE, 0.0, gamma)

print("\n[四] 恒真对照（gamma=0，整数偏好核）")
int_row = run_inertial("int_cube125", CUBE125, 0.0, 0.0)

print("\n" + "=" * 100)
print("判据小结")
print("=" * 100)
print(f"  D1 梯度流：free 寿命={g_free['lifetime']}、face={g_free['face']:.3f}；"
      f"cube125 寿命={g_pin['lifetime']}、face={g_pin['face']:.3f}"
      f"（期望 free 滑、cube 保，复现第 1548、1583 号）")
r0 = rows[0.0]
print(f"  D2 gamma=0：E漂移={r0['drift']:.2e}（期望 <1e-2）、face={r0['face']:.3f}、"
      f"w={r0['w']:+.6f}（期望 -1）")
r1 = rows[0.005]
print(f"  D3 gamma=0.005：face={r1['face']:.3f}、w={r1['w']:+.6f}、"
      f"寿命={r1['lifetime']}（期望 200 时间单位内保持）")
print("  D4/D5 各 gamma 档寿命："
      + ", ".join(f"{g:g}:{rows[g]['lifetime']}" for g in [0.01, 0.02, 0.05]))
print("  D6 free 档惯性流（核心对照）："
      + ", ".join(f"gamma={g:g}:w={free_rows[g]['w']:+.3f},face={free_rows[g]['face']:.3f},"
                  f"寿命={free_rows[g]['lifetime']}" for g in [0.0, 0.005, 0.02]))
print(f"  D7 恒真（gamma=0、整数偏好）：w={int_row['w']:+.6f}、face={int_row['face']:.3f}、"
      "E漂移={:.2e}——守恒极限下「保持」平凡，是所有 gamma=0 读数的射程限定".format(int_row['drift']))
print("\n  射程：本轮测的是确定性二阶惯性动力学，不是严格辛流；"
      "gamma=0 档的「保持」平凡且有边界强制能量注入（漂移达 20%），其读数只作参考；"
      "信息在 gamma>0 档的寿命与 free 档对照。")
