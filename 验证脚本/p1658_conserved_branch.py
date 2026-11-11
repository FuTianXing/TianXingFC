# -*- coding: utf-8 -*-
r"""
p1658_conserved_branch.py

[1658] 严格守恒格式下的枝切面动力学：周期边界 + 速度 Verlet，关掉边界强制。

第 1651 号把梯度流换成二阶惯性流，两条判语（自由会滑、百站可钉）都越出
梯度流成立；但 gamma=0 档能量漂移 20.8%，原因是边界强制（u[bnd]=u_static[bnd]）
加非线性辛积分。本轮去掉边界强制：改用周期边界 + 偏离场 v = u - u0
（u0=i+j+k 是固定背景，v 周期）与速度 Verlet，判五件事：

  E1 能量守恒：gamma=0 下相对能量漂移有界，且随 dt 减半而下降。
  E2 边界无强制：边界场自由演化（无 reset），结构上只有周期卷绕。
  E3 百站可钉：cube125 档在守恒极限下 w=-1、face>=0.4 全程。
  E4 自由会滑：free 档在守恒极限下 w 仍离开 -1（预立期望，来自第 1651 号）。
  E5 dt 收敛：cube125 的判语在 dt 减半后不变，能量漂移下降。

装置：N=32, R=4, k=1, K_base=0.02, K_anchor=4, 周期边界，速度 Verlet。
cube125 档先跑 2000 步周期梯度流取平衡态，再以零初速起跑；free 档以
枝切环初态（v_static）起跑。

运行：python 验证脚本/p1658_conserved_branch.py
确定性，约数分钟。
"""

import numpy as np

k = 1.0
K_BASE = 0.02
K_ANCHOR = 4.0
N = 32
R = 4.0
DT = 0.01
STEPS = 20000
READ_EVERY = 100
RELAX_STEPS = 2000
RELAX_ETA = 0.01

NHAT = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
E1 = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)
E2 = np.array([1.0, 1.0, -2.0]) / np.sqrt(6.0)


def loop_points(R, center, n_seg=96):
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
v_static = omega / (4.0 * np.pi)

XC, YC, ZC = IX - CX, IY - CY, IZ - CZ
CUBE125 = (np.abs(XC) <= 2) & (np.abs(YC) <= 2) & (np.abs(ZC) <= 2)
FACE = np.zeros((N, N, N), dtype=bool)
FACE[0, :, :] = FACE[-1, :, :] = True
FACE[:, 0, :] = FACE[:, -1, :] = True
FACE[:, :, 0] = FACE[:, :, -1] = True


def force(v, Kfield, ubias):
    """dH/dv，周期邻居。"""
    s = (np.roll(v, 1, 0) + np.roll(v, -1, 0)
         + np.roll(v, 1, 1) + np.roll(v, -1, 1)
         + np.roll(v, 1, 2) + np.roll(v, -1, 2))
    return k * (6.0 * v - s) + 2.0 * np.pi * Kfield * np.sin(
        2.0 * np.pi * (u0 + v - ubias))


def energy(v, Kfield, ubias):
    eg = 0.0
    for ax in range(3):
        dv = np.roll(v, -1, ax) - v
        eg += 0.5 * k * float(np.sum(dv * dv))
    ep = float(np.sum(Kfield * (1.0 - np.cos(2.0 * np.pi * (u0 + v - ubias)))))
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
    jmax = 0.0
    for a, b in zip(idx2[:-1], idx2[1:]):
        du = abs(float(u[b] - u[a]))
        jmax = max(jmax, du)
        dd = 2.0 * np.pi * float(u[b] - u[a])
        ssum += float(np.angle(np.exp(1.0j * dd)))
    return ssum / (2.0 * np.pi), jmax


ON = center + R * E1


def relax(region, Kanchor, ubias_amp):
    Kfield = K_BASE + Kanchor * region
    ubias = ubias_amp * region
    v = v_static.copy()
    for _ in range(RELAX_STEPS):
        v = v - RELAX_ETA * force(v, Kfield, ubias)
    return v


def run(tag, region, Kanchor, ubias_amp, v0, dt=DT, steps=STEPS):
    Kfield = K_BASE + Kanchor * region
    ubias = ubias_amp * region
    v = v0.copy()
    vel = np.zeros_like(v)
    eg0, ep0 = energy(v, Kfield, ubias)
    E0 = eg0 + ep0
    drift_max = 0.0
    w_dev_max = 0.0
    jump_max = 0.0
    lifetime = None
    face_min = 1.0
    for step in range(steps):
        a = -force(v, Kfield, ubias)
        vel_half = vel + 0.5 * dt * a
        v = v + dt * vel_half
        a_new = -force(v, Kfield, ubias)
        vel = vel_half + 0.5 * dt * a_new
        if step % READ_EVERY == 0:
            eg, ep = energy(v, Kfield, ubias)
            H = eg + ep
            Etot = H + 0.5 * float(np.sum(vel * vel))
            drift = abs(Etot - E0) / max(abs(E0), 1e-12)
            drift_max = max(drift_max, drift)
            u = u0 + v
            w, j = winding_square(u, ON)
            w_dev_max = max(w_dev_max, abs(w + 1.0))
            jump_max = max(jump_max, j)
            ff = face_fraction(u)
            face_min = min(face_min, ff)
            if abs(w + 1.0) > 1e-6 and lifetime is None:
                lifetime = step * dt
            if step % (40 * READ_EVERY) == 0:
                print(f"    t={step * dt:6.1f}  w={w:+.6f}  face={ff:.3f}  "
                      f"E漂移={drift:.2e}")
    eg, ep = energy(v, Kfield, ubias)
    H = eg + ep
    Etot = H + 0.5 * float(np.sum(vel * vel))
    drift_final = abs(Etot - E0) / max(abs(E0), 1e-12)
    u = u0 + v
    w, j = winding_square(u, ON)
    ff = face_fraction(u)
    bnd_dev = float(np.max(np.abs(v - v0)[FACE]))
    print(f"  {tag:22s} dt={dt:.3f}  w={w:+.6f}  face={ff:.3f}  "
          f"face_min={face_min:.3f}  总E漂移 max={drift_max:.2e} 末={drift_final:.2e}  "
          f"w偏离max={w_dev_max:.2e}  回路跳变max={jump_max:.3f}  边界演化={bnd_dev:.3f}  "
          f"寿命={lifetime if lifetime is not None else '>%.0f' % (steps * dt)}")
    return dict(tag=tag, w=w, face=ff, face_min=face_min, drift_max=drift_max,
                drift_final=drift_final, w_dev_max=w_dev_max, jump_max=jump_max, bnd_dev=bnd_dev,
                lifetime=lifetime, E0=E0)


print("=" * 100)
print("[1658] 严格守恒枝切面动力学：周期边界 + 速度 Verlet（N=32, R=4, K=4）")
print("=" * 100)

print("\n--- cube125 周期梯度流平衡态 ---")
v_eq = relax(CUBE125, K_ANCHOR, 0.5)
u_eq = u0 + v_eq
print(f"  平衡态：w={winding_square(u_eq, ON)[0]:+.6f}  face={face_fraction(u_eq):.3f}")

print("\n--- gamma=0, dt=0.01, 200 时间单位 ---")
free1 = run("free", np.zeros((N, N, N), dtype=bool), 0.0, 0.0, v_static)
cube1 = run("cube125", CUBE125, K_ANCHOR, 0.5, v_static)

print("\n--- gamma=0, dt=0.005, 200 时间单位（收敛对照）---")
free2 = run("free", np.zeros((N, N, N), dtype=bool), 0.0, 0.0, v_static,
            dt=DT / 2, steps=2 * STEPS)
cube2 = run("cube125", CUBE125, K_ANCHOR, 0.5, v_static, dt=DT / 2, steps=2 * STEPS)

print("\n判据：")
print("  [E1] 能量守恒：两档 drift_max 有界；dt 减半后下降")
print("  [E2] 边界无强制：代码只用周期卷绕、无 reset；边界演化>0")
print("  [E3] cube125：w=-1、face>=0.4 全程（寿命 > 200）")
print("  [E4] free：w 离开 -1（预立期望，来自第 1651 号）")
print("  [E5] dt 收敛：cube125 判语不变；free 寿命同量级")
