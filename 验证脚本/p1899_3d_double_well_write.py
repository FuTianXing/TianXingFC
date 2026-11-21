# -*- coding: utf-8 -*-
"""第1899号：三维盘的双阱写入装置——把第1641号的偏好势换成双阱势重跑写入—关断—保持

判据 G1 至 G4。装置复用第 1641 号（p1641_s6_compat.py）：N=32、真枝切环
R=4、缠绕背景 u0=i+j+k、立体角跳跃、自由边界、梯度流 ETA=0.01。

势的分档（第 1812 号 H3：双阱可全局施加，但强双阱会重塑立体角微调的背景，
故背景用弱双阱、核区用强双阱；枝切盘面的静态半整数恰好落进双阱的半层阱，
枝切面钉半层从外加偏好势升级为双阱地形自带）：
    K2(x) = 0.02 + 0.98*region    （基频锁定强度：背景 0.02、核区 1）
    K4(x) = 0.01 + 0.49*region    （四谐波强度：背景 0.01、核区 0.5）
    V'(u) = 2 pi K2 sin 2pi u + 4 pi K4 sin 4 pi u
写入 = 直接相位设定（第 1669 号 W2）：region 内每步强制 v=0.5，
T_write=500 步后关断，只留泛函自然演化 T_keep=2000 步（与 1641 同窗）。

理论期望（先立后测）：
G1 写入设定成功：关断时核内（CUBE125）半层占比 = 1。
G2 强双阱关断保持：核内占比 >= 0.9 保持到窗末，枝切环绕数 w_in=-1 全程，
   区外无污染（|w_off|max=0）。
G3 单谐波对照塌：K4≡0（核区标准锁定、半层是极大）时核占比衰减——
   三难第一条的三维形态（复现第 1641 号「关断即滑」的势机制）。
G4 弱双阱对照塌：K2≡0.02、K4≡0.01（无核区强化，边缘势垒不足）时核塌。

稳定性：核区 |V''|max ≈ 4 pi^2 (1+2) = 118，ETA=0.01 -> dt*118=1.18 < 2。
运行：python 验证脚本/p1899_3d_double_well_write.py
"""
import numpy as np

k = 1.0
K_BASE = 0.02
ETA = 0.01
T_WRITE = 500
T_KEEP = 2000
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
OFF1 = (CX + 8, CY, CZ)
OFF2 = (CX, CY + 8, CZ)
ON = center + R * E1


def grad2w(u, K2, K4):
    p = np.pad(u, 1, mode="edge")
    s = (p[2:, 1:-1, 1:-1] + p[:-2, 1:-1, 1:-1]
         + p[1:-1, 2:, 1:-1] + p[1:-1, :-2, 1:-1]
         + p[1:-1, 1:-1, 2:] + p[1:-1, 1:-1, :-2])
    grad_pot = (TWO := 2.0 * np.pi) * K2 * np.sin(TWO_PI * u) \
        + 2.0 * TWO_PI * K4 * np.sin(2.0 * TWO_PI * u)
    return k * (6.0 * u - s) + grad_pot


TWO_PI = 2.0 * np.pi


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


def frac_core(v):
    """核内半层占比：位移场 |v - 0.5| <= 0.25 的站数比例。
    写入对象是位移 v（相对缠绕背景的半层位移），半层判据作用于 v；
    作用于总场 u 会被立体角微调与枝切跳跃污染（第 1675 号同类教训）。"""
    return float(np.mean(np.abs(v[CUBE125] - 0.5) <= 0.25))


def run(tag, K2field, K4field, write=True, T_write=T_WRITE, T_keep=T_KEEP,
        edge_kick=0.0):
    """关断时刻对核内格子施加一次性偏移 edge_kick（0.5 -> 0.5-edge_kick）：
    偏移落在半层阱内则弹回（双阱），落在极大侧则崩向整层（单谐波）。
    确定性梯度流、无噪声，枝切环绕数读数干净。"""
    v = np.zeros_like(u_static)
    hist = []
    lifetime = None
    T = T_write + T_keep if write else T_keep
    for step in range(T):
        if write and step < T_write:
            v[CUBE125] = 0.5
        else:
            if edge_kick > 0 and step == T_write:
                v[CUBE125] = 0.5 - edge_kick
            v = v - ETA * grad2w(u_static + v, K2field, K4field)
            v[bnd] = 0.0
        u = u_static + v
        t_rel = step - T_write if write else step
        if write and step < T_write:
            continue
        if t_rel % READ_EVERY == 0:
            fc = frac_core(v)
            hist.append((t_rel, round(fc, 3)))
            if lifetime is None and fc < 0.5:
                lifetime = t_rel
    fc = frac_core(v)
    w_in = winding_square(u, ON)
    w_off = max(abs(winding_square(u, OFF1)), abs(winding_square(u, OFF2)))
    print("  %-24s 核占比曲线(每500步): %s" % (tag, hist[::5]))
    print("  %-24s 末态核占比=%.4f  w_in=%+.4f  |w_off|max=%.3f  寿命=%s"
          % ("", fc, w_in, w_off, lifetime if lifetime is not None else ">窗末"))
    return dict(fc=fc, w_in=w_in, w_off=w_off, lifetime=lifetime, hist=hist)


def main():
    region = CUBE125.astype(float)
    print("=" * 96)
    print("[1899] 三维双阱写入装置：第1641号装置换双阱势，写入—关断—保持全周期")
    print("      N=%d R=%.1f ETA=%.3f T_write=%d T_keep=%d 自由边界" % (N, R, ETA, T_WRITE, T_KEEP))
    print("=" * 96)

    K2_strong = K_BASE + 0.98 * region
    K4_strong = 0.01 + 0.49 * region
    K2_weak = np.full((N, N, N), K_BASE)
    K4_weak = np.full((N, N, N), 0.01)
    K2_single = K_BASE + 0.98 * region

    print("G1+G2 档A 强双阱核区（K2=1、K4=0.5 核内，关断扰动 0.5->0.35）")
    a = run("A 强双阱", K2_strong, K4_strong, edge_kick=0.15)
    print("G3 档B 单谐波对照（K4=0，半层是极大侧，同扰动）")
    b = run("B 单谐波", K2_single, np.zeros((N, N, N)), edge_kick=0.15)
    print("G4 档C 弱双阱对照（K2=0.02、K4=0.01 全局，同扰动）")
    c = run("C 弱双阱", K2_weak, K4_weak, edge_kick=0.15)

    print("=" * 96)
    ok1 = a["hist"] and a["hist"][0][1] == 1.0
    ok2 = (a["fc"] >= 0.9) and abs(a["w_in"] + 1.0) < 1e-6 and a["w_off"] < 1e-6 \
        and (a["lifetime"] is None)
    ok3 = (b["lifetime"] is not None) and b["fc"] < 0.5
    ok4 = (c["lifetime"] is not None) and c["fc"] < 0.5
    print("G1 写入设定（档A 关断时占比=1）：%s" % ("过" if ok1 else "否"))
    print("G2 强双阱关断保持（占比>=0.9、w_in=-1、区外零污染、不塌）：%s"
          % ("过" if ok2 else "否"))
    print("G3 单谐波对照塌（档B 寿命有限、末态<0.5）：%s" % ("过" if ok3 else "否"))
    print("G4 弱双阱对照塌（档C 寿命有限、末态<0.5）：%s" % ("过" if ok4 else "否"))


if __name__ == "__main__":
    main()
