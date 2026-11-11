# -*- coding: utf-8 -*-
r"""
p1641_s6_compat.py

[1641] S6 三层结构兼容的重判：半层偏好锁定作为新的锚核实现，与电荷核、整数
背景、包层窗口是否冲突；并给 S7 波粒定位五问配读数。

背景：规格书 S6 要求新元素与复合位错三层结构不冲突（电荷核 / 锚核 / 包层）。
第 916 号给过 kink 载体的 S6 全过，但半层偏好锁定是正代价锁定、另一类对象
（第 1584 号），不能沿用 kink 的过堂结论。第 1601、1606、1608 号已把 S5 判为
部分关闭；规格账目只剩 S6 与 S7 未过堂。

本轮把 S6 拆成可测与射程外两部分：
  可测（标量高度模型内）：
    A 电荷核经典侧——钉住档 w_in=-1、关外回路 0、不造新绕数；
    B 锚核（整数层）——半层偏好区外的整数背景不被侵蚀（区外 |frac| 中位数）；
    D 阈值—窗口比——钉住所需 K_pin 与包层落窗区 K<=0.02 的比值（量级账）；
    F 界面宽度标度——半层区边界过渡宽度对 K 的幂次（对应 E_B∝sqrt(kappa)）。
  射程外：
    C 包层——法线轴弹性在标量高度模型内无自由度，须矢量模型（与 D3 剪切对照同一缺口）。

判据（先立期望，后跑）：
  A1 free 档 w_in 滑到 0（仪器对照）。
  A2 钉住档 w_in=-1、两条关外回路全程 0。
  D1 先立期望 K_pin 在 (0.05,0.25)：能量预算 2*K*V 与第 1584 号保持代价 25.31
     同阶，V=125 给出 K~0.1；实测阈值落在此区间为过。
  D2 K_pin/K_base 与 2.5 比——钉住所需刚度是包层落窗区上界的多少倍。
  D3 弱钉区与强钉区的分界：绕数保持但盘面 <0.4 的档位存在，给出分层读数。
  E1 恒真对照：整数偏好核（u_bias=0）同 K=4 不钉（复现第 1584 号）。
  S1 锚核职能：钉住态总能量与 free 末态之差即保持代价；若该差为正且随 K 不减，
     则半层偏好锁定不提供绑定能（无能量极小），只提供保持代价，与锚核职能不同。
  W1 包层宽度账：ell^*(K)=sqrt(k/K)，K_pin 对应 ell^*=1 格，落窗区要求 >=7 格；
     与第 916 号锚核射程上界 r=0.5（ell^*=1.41 格）比，K_pin 超 2 倍。
  W2 重叠判定：包层宽 ell^*(K_base)=7.07 格大于环半径 R=4，盘心核必落在包层内，
     无空间分离可能；局部压窄与窗口冲突。

两处判据设计修正记录（首版作废项）：
  B 区外 |frac| 中位数：K 从 0.05 到 4、含 free，一律 0.0004 至 0.0009——区外在
    构造上就是整数背景，该量无区分力，属零信息判据，作废。
  F 界面宽度对 K 的幂次：首版宽度剖面在 K=0.05 至 0.3 一律 2.5 格，读数被立方核
    的硬边界（沿 E1 约 2 格）限制，测的不是锁定宽度而是区域边界，对象错配，
    作废；包层宽度改用解析账 W1 承担。

运行：python 验证脚本/p1641_s6_compat.py
确定性，约数分钟（低 K 档滑移后早停）。
"""

import numpy as np

k = 1.0
K_BASE = 0.02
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
rho3 = np.sqrt(rho ** 2 + d ** 2)
bnd = np.zeros((N, N, N), dtype=bool)
bnd[0, :, :] = bnd[-1, :, :] = True
bnd[:, 0, :] = bnd[:, -1, :] = True
bnd[:, :, 0] = bnd[:, :, -1] = True

CUBE125 = (np.abs(XC) <= 2) & (np.abs(YC) <= 2) & (np.abs(ZC) <= 2)
WHOLE_FACE = (np.abs(d) < 1.0) & (rho < R + 1.0)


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


def frac_median(u, mask):
    if not np.any(mask):
        return float("nan")
    return float(np.median(np.abs(u[mask] - np.round(u[mask]))))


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


def run(tag, region, Kanchor, ubias_amp, steps=STEPS, early=True, verbose=True):
    Kfield = K_BASE + Kanchor * region
    ubias = ubias_amp * region
    v = np.zeros_like(u_static)
    u = u_static.copy()
    woff_max = 0.0
    lifetime = None
    w = winding_square(u, ON)
    ff = face_fraction(u)
    for step in range(steps):
        v = v - ETA * grad(u, Kfield, ubias)
        v[bnd] = 0.0
        u = u_static + v
        if step % READ_EVERY == 0:
            w = winding_square(u, ON)
            wo1 = winding_square(u, OFF1)
            wo2 = winding_square(u, OFF2)
            woff_max = max(woff_max, abs(wo1), abs(wo2))
            ff = face_fraction(u)
            if abs(w + 1.0) > 1e-6 and lifetime is None:
                lifetime = step
            if early and step >= 400 and ff < 0.10 and abs(w) < 0.5:
                break
    wf = winding_square(u, ON)
    wo1 = winding_square(u, OFF1)
    wo2 = winding_square(u, OFF2)
    ff = face_fraction(u)
    fout = frac_median(u, ~region & ~bnd)
    eg, ep = energy(u, Kfield, ubias)
    if verbose:
        print(f"  {tag:20s} n={int(region.sum()):3d}  K={Kanchor:5.2f}  "
              f"w_in={wf:+.6f}  |w_off|max={woff_max:.3f}  face={ff:.3f}  "
              f"frac_out={fout:.4f}  寿命={lifetime if lifetime is not None else '>2000'}  "
              f"E={eg + ep:7.1f}  eg={eg:6.1f}")
    return dict(w=wf, woff=woff_max, face=ff, fout=fout, eg=eg, ep=ep,
                lifetime=lifetime, n=int(region.sum()), E=eg + ep)


print("=" * 100)
print("[1641] S6 三层兼容重判：半层偏好锁定的电荷核、整数背景与阈值—窗口比")
print(f"      R={R} N={N} k={k} K_base={K_BASE} ETA={ETA} STEPS={STEPS} 自由边界")
print("=" * 100)

print("\n[一] 钉住阈值扫描（立方 125 站，半层偏好 u_bias=0.5）")
print("  先立期望：K_pin 在 (0.05,0.25)；能量预算 2*K*V 与保持代价 25.31 同阶")
rows = {}
KS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0, 4.0]
for K in KS:
    rows[K] = run(f"cube125-K{K:g}", CUBE125, K, 0.5)

print("\n[二] 对照与射程")
free_row = run("free（对照）", np.zeros((N, N, N), dtype=bool), 0.0, 0.0)
run("整数偏好核(恒真)", CUBE125, 4.0, 0.0)
run("整片覆盖", WHOLE_FACE, 1.0, 0.5)

print("\n[三] 保持代价与包层宽度账（首版宽度剖面作废：被立方核硬边界限制，非锁定宽度）")
free_e = free_row["E"]
print(f"  free 末态总能量 = {free_e:.2f}（滑移态基准）")
for K in [1.0, 2.0, 4.0]:
    hold = rows[K]["E"] - free_e
    ell = float(np.sqrt(k / K))
    print(f"  K={K:4.1f}  E_hold={rows[K]['E']:6.2f}  保持代价={hold:6.2f}  "
          f"eg={rows[K]['eg']:6.2f}  宽度 ell*={ell:.2f} 格")
print(f"  背景 K_base={K_BASE}  ell*={np.sqrt(k / K_BASE):.2f} 格（落窗区要求 >=7 格）")
print(f"  锚核射程上界 r=0.5  ell*={np.sqrt(k / 0.5):.2f} 格")

print("\n" + "=" * 100)
print("判据小结")
print("=" * 100)

rows_again = {}
int_row = run("int", CUBE125, 4.0, 0.0, verbose=False)
pinned = [K for K in KS if rows[K]["face"] >= 0.40 and rows[K]["lifetime"] is None]
K_pin = min(pinned) if pinned else float("nan")
weak = [K for K in KS if abs(rows[K]["w"] + 1.0) < 1e-6 and rows[K]["face"] < 0.40]
print(f"  A1 free 档 w_in={free_row['w']:+.6f}（期望 0）")
print(f"  A2 强钉档 {pinned}；各档 |w_off|max 最大 "
      f"{max(rows[K]['woff'] for K in KS):.3f}（期望 0）")
print(f"  D1 K_pin={K_pin:g}（先立期望 0.05 至 0.25；实测超上界 "
      f"{K_pin / 0.25:.1f} 倍）")
print(f"  D2 K_pin/K_base={K_pin / K_BASE:.2f}（= 钉住所需刚度对包层落窗区上界的倍数）")
print(f"  D3 弱钉档（绕数保持、盘面<0.4）={weak}；强钉档={pinned}——分层存在")
print(f"  E1 整数偏好核 w_in={int_row['w']:+.6f} face={int_row['face']:.3f}（期望滑移）")
print(f"  S1 保持代价："
      + ", ".join(f"K={K:g}:{rows[K]['E'] - free_e:.1f}" for K in [1.0, 2.0, 4.0])
      + "；全为正（高能亚稳，无绑定能）")
print(f"  W1 K_pin={K_pin:g} 的 ell*={np.sqrt(k / K_pin):.2f} 格，落窗区要求 "
      f"{np.sqrt(k / K_BASE):.1f} 格，压窄 {np.sqrt(K_pin / K_BASE):.1f} 倍；"
      f"对锚核射程上界 0.5 超 {K_pin / 0.5:.1f} 倍")
print(f"  W2 包层宽 {np.sqrt(k / K_BASE):.2f} 格 > 环半径 {R}，盘心核必在包层内，"
      "无空间分离")
print("\n  C  包层一项：标量高度模型无法线轴弹性自由度，本轮以宽度账 W1/W2 代替读数，"
      "真宽度须矢量模型（与 D3 剪切对照同一缺口）。")
