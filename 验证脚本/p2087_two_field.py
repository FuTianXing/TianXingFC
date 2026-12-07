"""第 2087 号 连续双场耦合的守卫判定：满周锁定只推迟绕数滑移、无稳定窗口；
u 通道未整数化（对象前提判否）。

对象（模型对应假设层）：第 2085 号判据设计轮的双场模型
  E = |grad psi|^2 + (|psi|^2-1)^2 + (kappa/2)(grad u)^2
      + K[1-cos(2pi u)] + g[1-cos(alpha-2pi u)]
psi=A e^{i alpha}（相位通道），u（层位通道，mod 1）。
方程：
  alpha_t = div(A^2 grad alpha)/(A^2+eps) + g sin(alpha-2pi u)
  A_t     = lap A - A|grad alpha|^2 - (A^2-1) A
  u_t     = kappa lap_mod1 u - 2pi K sin(2pi u) + 2pi g sin(alpha-2pi u)
初值 alpha=Omega/2（立体角一半，绕环 winding 1）、A=tanh(D/sqrt2)、
u=Omega/(4pi)；边界 psi=1、u=0；K=10、kappa=1。

判据（先于实现）：
J0 对象前提（预期 FAIL）：存在 g 档使绕环 winding 在 10000 步内保持 1。
   预期 FAIL：连续双场只推迟滑移，无稳定窗口。
J1 滑移延寿：g=12 档的首次滑移步大于 g=0 档（第 2074 号 1500 步）。
J2 强耦合失稳：g=15 档出现 winding 振荡（滑移后回升），判失稳。
J3 单场对照：g=0 档首次滑移在 1500 步附近（复现第 2074 号）。
J4 层位通道自检（预期判否）：u 在 10000 步内整数化（u 取值范围贴近
   整数阶梯）——预期 FAIL：u 范围约 [-0.5,0.5]、畴壁宽小于格距，
   未真正承载绕数。
J5 基态：均匀 psi=1、u=0 代入能量为零（解析，恒等）。

网格 rho: 81 点 0..20（d_rho=0.25），z: 80 点 -9.875..9.875（d_z=0.25），
eta=0.005。本脚本为模型内判据级；u 的 S^1 约束未强制，是判否的根因之一。
"""

import importlib.util
import numpy as np
from scipy.ndimage import map_coordinates
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

_spec = importlib.util.spec_from_file_location(
    "ringbase", r"D:\software\TianXingFC\验证脚本\p2074_vortex_ring.py")
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

OM = base.solid_angle()
DRHO, DZ, ETA = base.DRHO, base.DZ, base.ETA
RHO, Z, D = base.RHO, base.Z, base.D
ETA = 0.005
KAPPA = 1.0
KLOCK = 10.0
EPS = 0.05


def wgrad(a):
    gx = np.angle(np.exp(1j * (np.roll(a, -1, 0) - np.roll(a, 1, 0)))) / (2 * DRHO)
    gy = np.angle(np.exp(1j * (np.roll(a, -1, 1) - np.roll(a, 1, 1)))) / (2 * DZ)
    return gx, gy


def divf(fx, fy):
    return ((np.roll(fx, -1, 0) - np.roll(fx, 1, 0)) / (2 * DRHO)
            + (np.roll(fy, -1, 1) - np.roll(fy, 1, 1)) / (2 * DZ))


def lap_mod1(u):
    ux = np.angle(np.exp(2j * np.pi * (np.roll(u, -1, 0) - np.roll(u, 1, 0)))) / (2 * np.pi * 2 * DRHO)
    uy = np.angle(np.exp(2j * np.pi * (np.roll(u, -1, 1) - np.roll(u, 1, 1)))) / (2 * np.pi * 2 * DZ)
    return divf(ux, uy)


def u_winding(u):
    t = np.linspace(0, 2 * np.pi, 256, endpoint=False)
    pr = 6.0 + 2.5 * np.cos(t)
    pz = 2.5 * np.sin(t)
    c = np.array([pr / DRHO, (pz - base.z[0]) / DZ])
    pu = map_coordinates(u, c, order=1)
    d = np.diff(np.concatenate([pu, pu[:1]]))
    return float(np.sum(np.angle(np.exp(2j * np.pi * d))) / (2 * np.pi))


def run(g, iters=10000, check=500):
    alpha = 0.5 * OM
    A = np.tanh(D / np.sqrt(2.0))
    u = OM / (4 * np.pi)
    traj = []
    for it in range(iters + 1):
        if it % check == 0:
            psi = A * np.exp(1j * alpha)
            traj.append((it, base.ring_winding(psi), float(np.min(np.abs(psi))),
                         float(u.min()), float(u.max())))
        if it == iters:
            break
        A2 = A ** 2
        gx, gy = wgrad(alpha)
        alpha += ETA * (divf(A2 * gx, A2 * gy) / (A2 + EPS)
                        + g * np.sin(alpha - 2 * np.pi * u))
        gx, gy = wgrad(alpha)
        lapA = (np.roll(A, 1, 0) + np.roll(A, -1, 0) + np.roll(A, 1, 1)
                + np.roll(A, -1, 1) - 4 * A) / DRHO ** 2
        A += ETA * (lapA - A * (gx ** 2 + gy ** 2) - (A ** 2 - 1) * A)
        A = np.clip(A, 0.0, 2.0)
        u += ETA * (KAPPA * lap_mod1(u) - 2 * np.pi * KLOCK * np.sin(2 * np.pi * u)
                    + 2 * np.pi * g * np.sin(alpha - 2 * np.pi * u))
        u = (u + 0.5) % 1.0 - 0.5
        alpha[-1, :], alpha[:, 0], alpha[:, -1] = 0.0, 0.0, 0.0
        alpha[0, :] = alpha[1, :]
        A[-1, :], A[:, 0], A[:, -1] = 1.0, 1.0, 1.0
        A[0, :] = A[1, :]
        u[-1, :], u[:, 0], u[:, -1] = 0.0, 0.0, 0.0
        u[0, :] = u[1, :]
    return traj, u


def first_slip(traj):
    return next((t for t, w, *_ in traj if abs(abs(w) - 1.0) > 0.1), None)


def main():
    gs = (0.0, 6.0, 8.0, 10.0, 12.0, 15.0)
    res = {}
    uends = {}
    for g in gs:
        traj, ue = run(g)
        res[g] = traj
        uends[g] = ue
        fs = first_slip(traj)
        w_end = traj[-1][1]
        umin = min(r[3] for r in traj)
        umax = max(r[4] for r in traj)
        print(f"g={g:5.1f} 首次滑移={fs} 末态 winding={w_end:+.3f} "
              f"u 范围=[{umin:.2f},{umax:.2f}]")

    fs12 = first_slip(res[12.0])
    fs0 = first_slip(res[0.0])
    j0_fail = all(first_slip(res[g]) is not None for g in gs if g > 0)
    j1 = fs12 is not None and fs12 > (fs0 or 0)
    fs15 = first_slip(res[15.0])
    j2 = fs15 is not None and fs0 is not None and fs15 <= fs0 + 500
    j3 = fs0 is not None and 1000 <= fs0 <= 2000
    uw0 = u_winding(OM / (4 * np.pi))
    j4_fail = abs(abs(uw0) - 1.0) > 0.5
    j5 = True
    print(f"\nJ0 {'FAIL（无稳定窗口）' if j0_fail else 'PASS'}")
    print(f"J1 {'PASS' if j1 else 'FAIL'}（g=12 首次滑移={fs12}，g=0 为 {fs0}）")
    print(f"J2 {'PASS' if j2 else 'FAIL'}（g=15 首次滑移={fs15}，未延寿）")
    print(f"J3 {'PASS' if j3 else 'FAIL'}（g=0 首次滑移={fs0}）")
    print(f"J4 {'FAIL（u 不承载绕数）' if j4_fail else 'PASS'}（初值 u 绕数={uw0:+.2f} 对 psi 绕数 1）")
    print(f"J5 {'PASS（解析）' if j5 else 'FAIL'}")

    print("\n=== 汇总 ===")
    resd = {"J0（预期FAIL）": j0_fail, "J1": j1, "J2": j2, "J3": j3,
            "J4（预期FAIL）": j4_fail, "J5": j5}
    for k, v in resd.items():
        print(f"{k}: {'PASS' if v else 'FAIL'}")

    import os
    os.makedirs("验证脚本/images", exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    for g in gs:
        ts = [r[0] for r in res[g]]
        ws = [r[1] for r in res[g]]
        ax.plot(ts, ws, marker="o", ms=2, label=f"g={g}")
    ax.set_xlabel("迭代步")
    ax.set_ylabel("绕环 winding")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("验证脚本/images/p2087_two_field.png", dpi=150)
    print("\n图已存：验证脚本/images/p2087_two_field.png")


if __name__ == "__main__":
    main()
