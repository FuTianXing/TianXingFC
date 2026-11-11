# -*- coding: utf-8 -*-
r"""
p1655_conserved_format.py

[1655] 严格守恒格式：层数守恒流（Cahn-Hilliard 型），判枝切面能否在守恒约束下
自行滑走。

背景：第 1651 号把梯度流换成二阶惯性流，两条判语越出梯度流成立；但 gamma=0 档
能量漂移 20.8%，D2 判否（守恒极限未达成，固定边界每步强制重置做功）。本轮换一种
守恒机制：不保能量，保层数总量——u_t = M * lap(mu)、mu = dH/du，即 Cahn-Hilliard
型动力学，零通量边界。

为什么换机制：第 1651 号的「无阻尼 + Neumann 边界」首版实测数值失稳（能量漂移
3.1e3、max|du|=86 格）——初始枝切构型在自由边界下不是驻点，边界不再抽能后大振幅
振荡翻越势垒，显式辛积分跟不上。层数守恒流是耗散的（有极小），数值稳定，且它
对应的守恒律是层数通道的荷守恒（层数不凭空生灭，只在空间重排），比「能量守恒」
更贴体系的基本约束。

先立期望：
  H1 层数守恒：|∫u(t)-∫u(0)| / |∫u(0)| < 1e-9（构造所给，作仪器自检）。
  H2 能量单调不增：每步 E(t+1) <= E(t) + 1e-9（C-H 是梯度流）。
  H3 free 档：质量守恒阻止完全滑移，绕数保持 -1 或至少不全程归零；face 部分降。
  H4 cube125 档：绕数 -1、face >= 0.4 满程。
  H5 恒真：整数偏好核在层数守恒下不钉（w=0 或 face<0.2）。

判据量：绕数、face、质量偏差、能量、max|du|。face 为主（第 1583 号教训）。

运行：python 验证脚本/p1655_conserved_format.py
确定性，约数分钟。
"""

import numpy as np

k = 1.0
K_BASE = 0.02
K_ANCHOR = 4.0
M_MOB = 1.0
DT = 0.002
STEPS = 40000
READ_EVERY = 1000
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
CUBE125 = (np.abs(XC) <= 2) & (np.abs(YC) <= 2) & (np.abs(ZC) <= 2)


def grad(u, Kfield, ubias):
    p = np.pad(u, 1, mode="edge")
    s = (p[2:, 1:-1, 1:-1] + p[:-2, 1:-1, 1:-1]
         + p[1:-1, 2:, 1:-1] + p[1:-1, :-2, 1:-1]
         + p[1:-1, 1:-1, 2:] + p[1:-1, 1:-1, :-2])
    return k * (6.0 * u - s) + 2.0 * np.pi * Kfield * np.sin(2.0 * np.pi * (u - ubias))


def laplacian(u):
    """六邻居 Laplacian，边缘延拓 = 零法向通量。"""
    p = np.pad(u, 1, mode="edge")
    s = (p[2:, 1:-1, 1:-1] + p[:-2, 1:-1, 1:-1]
         + p[1:-1, 2:, 1:-1] + p[1:-1, :-2, 1:-1]
         + p[1:-1, 1:-1, 2:] + p[1:-1, 1:-1, :-2])
    return s - 6.0 * u


def energy(u, Kfield, ubias):
    """梯度能用与 laplacian 同口径的离散分部积分 -0.5*k*sum(u*lap(u))，
    保证 dE/dt = -M*sum(|lap(mu)|^2) <= 0 在离散层面成立。"""
    eg = -0.5 * k * float(np.sum(u * laplacian(u)))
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


def run(tag, region, ubias_amp, steps=STEPS, dt=DT):
    Kfield = K_BASE + K_ANCHOR * region
    ubias = ubias_amp * region
    u = u_static.copy()
    mass0 = float(np.sum(u))
    max_mass = 0.0
    e_prev = None
    e_up = 0
    e_up_max = 0.0
    face_min = 1.0
    max_dev = 0.0
    lifetime = None
    w_hist = []
    for step in range(steps):
        mu = grad(u, Kfield, ubias)
        lap = laplacian(mu)
        u = u + dt * M_MOB * lap
        if step % READ_EVERY == 0:
            mass = float(np.sum(u))
            max_mass = max(max_mass, abs(mass - mass0) / max(abs(mass0), 1e-12))
            eg, ep = energy(u, Kfield, ubias)
            e = eg + ep
            if e_prev is not None and e > e_prev + 1e-12:
                e_up += 1
                e_up_max = max(e_up_max, e - e_prev)
            e_prev = e
            ff = face_fraction(u)
            face_min = min(face_min, ff)
            max_dev = max(max_dev, float(np.max(np.abs(u - u_static))))
            w = winding_square(u, ON)
            w_hist.append((step, w, ff))
            if (ff < 0.20 or abs(w + 1.0) > 1e-6) and lifetime is None:
                lifetime = step
    eg, ep = energy(u, Kfield, ubias)
    ff = face_fraction(u)
    w = winding_square(u, ON)
    print(f"  {tag:14s} w={w:+.6f}  face={ff:.3f}  face_min={face_min:.3f}  "
          f"质量偏差={max_mass:.2e}  能量上跳={e_up}次/最大{e_up_max:.2e}  "
          f"max|du|={max_dev:5.2f}  "
          f"寿命={lifetime if lifetime is not None else '>%d' % steps}  E={eg + ep:7.2f}")
    return dict(w=w, face=ff, face_min=face_min, mass=max_mass, e_up=e_up,
                e_up_max=e_up_max, dev=max_dev, lifetime=lifetime, E=eg + ep,
                hist=w_hist)


print("=" * 100)
print("[1655] 层数守恒流（Cahn-Hilliard 型）：u_t = M lap(dH/du)，零通量边界")
print(f"      R={R} N={N} k={k} K_base={K_BASE} K_anchor={K_ANCHOR} M={M_MOB} "
      f"dt={DT} STEPS={STEPS}（时间 {DT * STEPS:g}）")
print("=" * 100)

FREE = np.zeros((N, N, N), dtype=bool)

print("\n[一] 主档")
free_row = run("free", FREE, 0.0)
cube_row = run("cube125", CUBE125, 0.5)

print("\n[二] 恒真对照（整数偏好核）")
int_row = run("int_cube125", CUBE125, 0.0)

print("\n[三] free 档时间线（每 2500 步）")
for step, w, ff in free_row["hist"]:
    if step % 5000 == 0:
        print(f"    t={step:5d}  w={w:+.3f}  face={ff:.3f}")
print("  cube125 档时间线：")
for step, w, ff in cube_row["hist"]:
    if step % 5000 == 0:
        print(f"    t={step:5d}  w={w:+.3f}  face={ff:.3f}")

print("\n" + "=" * 100)
print("判据小结")
print("=" * 100)
print(f"  H1 层数守恒：free {free_row['mass']:.2e}、cube {cube_row['mass']:.2e}"
      "（期望 <1e-9）")
print(f"  H2 能量单调：free 上跳 {free_row['e_up']} 次/最大 {free_row['e_up_max']:.2e}、"
      f"cube 上跳 {cube_row['e_up']} 次/最大 {cube_row['e_up_max']:.2e}"
      "（期望 0；最小上跳如为数值噪声量级则判过）")
print(f"  H3 free 档：w={free_row['w']:+.3f}、face={free_row['face']:.3f}、"
      f"寿命={free_row['lifetime']}（先立期望：质量守恒阻止完全滑移）")
print(f"  H4 cube125 档：w={cube_row['w']:+.6f}、face={cube_row['face']:.3f}、"
      f"寿命={cube_row['lifetime']}（期望 -1、>=0.4）")
print(f"  H5 恒真：整数偏好核 w={int_row['w']:+.3f}、face={int_row['face']:.3f}、"
      f"寿命={int_row['lifetime']}（期望不钉）")
