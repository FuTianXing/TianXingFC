"""第 2065 号 2D 径向三层锁相壳层的对象前提判定：包层相位梯度由边界绕数锁定，
与锁定强度无关；份额读数作废。

模型（模型对应假设层）：复场 psi=A e^{i alpha}，能量
  E = (1/2) A^2 |grad alpha|^2 - K(r) A^2 cos(alpha)
      + (1/2) |grad A|^2 + (lambda(r)/4) (A^2-1)^2
三层映射：电荷核 = 绕数 1 的相位奇异（r<R1 内 lambda 大、核心 A 固定 0）；
锚核 = 朝向锁定势 K(r)（R1<=r<=R2）；包层 = 梯度弹性项（r>R2，K=0）。
方程（相位差分全周期化）：
  alpha_t = div(A^2 grad alpha)/(A^2+eps) + K(r) sin(alpha)
  A_t = lap A - A|grad alpha|^2 - lambda(r) A (A^2-1)

判据（先于实现）：
J0 对象前提（预期 FAIL）：锁相壳层可把包层(6<=r<=10)相位钉平——
   平均 |grad alpha| < 0.02。
J1 拓扑锁定：K0 in {4,8,20,50} 的包层平均 |grad alpha| 极差 < 0.02
   （包层梯度由边界绕数决定，与锁定强度无关）。
J2 恒真对照：K0=0 与 K0=4 的包层 |grad alpha| 差 < 0.02；
   均匀场 psi=1 的层间 delta/C 差 < 0.1。
J3 收敛自检：相位方程残差（除以 max A^2）< 1e-3。未达则 delta/C
   读数作废（核心 A 固定使读数依赖格点安排）。
J4 绕数自检：外圈绕数对 1 的偏差 < 0.1。

网格 L=81（x=-20..20，dx=0.5），窗口 7x7（物理 3x3），R1=2、R2=5，
lambda：r<R1 取 4，其余 1；核心 r<0.75 固定 A=0。
本脚本为模型内判据级；三层映射是模型对应假设，不是基准断言。
"""

import numpy as np
from scipy.ndimage import uniform_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

L = 81
HALF = 20.0
DX = 2 * HALF / (L - 1)
R1, R2 = 2.0, 5.0
EPS = 0.05


def wrap_grad(a):
    gx = np.angle(np.exp(1j * (np.roll(a, -1, 0) - np.roll(a, 1, 0)))) / (2 * DX)
    gy = np.angle(np.exp(1j * (np.roll(a, -1, 1) - np.roll(a, 1, 1)))) / (2 * DX)
    return gx, gy


def div_flux(A2, gx, gy):
    dfx = (np.roll(A2 * gx, -1, 0) - np.roll(A2 * gx, 1, 0)) / (2 * DX)
    dfy = (np.roll(A2 * gy, -1, 1) - np.roll(A2 * gy, 1, 1)) / (2 * DX)
    return dfx + dfy


def solve(k0, iters=40000, eta_a=None, eta_A=0.03):
    if eta_a is None:
        eta_a = 0.05 if k0 <= 8.0 else 0.01
    x = np.linspace(-HALF, HALF, L)
    X, Y = np.meshgrid(x, x, indexing="ij")
    r = np.hypot(X, Y)
    alpha = np.arctan2(Y, X)
    A = np.tanh(r)
    bnd_a = np.arctan2(Y, X)
    lam = np.where(r < R1, 4.0, 1.0)
    K = np.where((r >= R1) & (r <= R2), k0, 0.0)
    core_mask = r < 0.75
    res = np.inf
    for it in range(iters):
        gx, gy = wrap_grad(alpha)
        alpha += eta_a * (div_flux(A ** 2, gx, gy) / (A ** 2 + EPS) + K * np.sin(alpha))
        gx, gy = wrap_grad(alpha)
        lapA = (np.roll(A, 1, 0) + np.roll(A, -1, 0)
                + np.roll(A, 1, 1) + np.roll(A, -1, 1) - 4 * A) / DX ** 2
        A += eta_A * (lapA - A * (gx ** 2 + gy ** 2) - lam * A * (A ** 2 - 1))
        A = np.clip(A, 0.0, 2.0)
        A[core_mask] = 0.0
        alpha[0, :], alpha[-1, :] = bnd_a[0, :], bnd_a[-1, :]
        alpha[:, 0], alpha[:, -1] = bnd_a[:, 0], bnd_a[:, -1]
        A[0, :], A[-1, :] = 1.0, 1.0
        A[:, 0], A[:, -1] = 1.0, 1.0
        if it % 2000 == 0:
            gx, gy = wrap_grad(alpha)
            num = np.abs(div_flux(A ** 2, gx, gy) + K * A ** 2 * np.sin(alpha))[1:-1, 1:-1]
            res = float(np.max(num) / np.max(A ** 2))
            if res < 1e-3:
                break
    return X, Y, r, alpha, A, res


def readings(alpha, A):
    z = uniform_filter(np.exp(1j * alpha), size=7, mode="nearest")
    w = uniform_filter(A * np.exp(1j * alpha), size=7, mode="nearest")
    return 1 - np.abs(w), np.abs(z) ** 2


def layer(delta, C, r, lo, hi):
    m = (r >= lo) & (r <= hi)
    return float(delta[m].mean()), float(C[m].mean())


def ring_mean(gm, r, lo, hi):
    m = (r >= lo) & (r <= hi)
    return float(gm[m].mean())


def winding(alpha):
    edge = np.concatenate([alpha[0, :], alpha[1:, -1],
                           alpha[-1, -2::-1], alpha[-2:0:-1, 0]])
    return float(np.sum(np.angle(np.exp(1j * np.diff(edge)))) / (2 * np.pi))


def main():
    print("=== 主档 K0=4 ===")
    X, Y, r, alpha, A, res = solve(4.0)
    gx, gy = wrap_grad(alpha)
    gm = np.hypot(gx, gy)
    gm_anchor = ring_mean(gm, r, R1, R2)
    gm_clad = ring_mean(gm, r, 6.0, 10.0)
    d, C = readings(alpha, A)
    cd, cc = layer(d, C, r, 0.0, R1)
    ad, ac = layer(d, C, r, R1, R2)
    bd, bc = layer(d, C, r, 6.0, 10.0)
    w = winding(alpha)
    j0_fail = gm_clad >= 0.02
    print(f"残差={res:.2e}；|grad alpha| 锚核={gm_anchor:.4f} 包层={gm_clad:.4f} "
          f"-> J0 {'FAIL（对象前提判否）' if j0_fail else 'PASS（异常）'}")
    print(f"份额读数（作废）：delta 核心/锚核/包层={cd:.3f}/{ad:.3f}/{bd:.3f}；"
          f"C={cc:.3f}/{ac:.3f}/{bc:.3f}；绕数={w:.3f}")
    j4 = abs(abs(w) - 1.0) < 0.1
    j3 = res < 1e-3
    print(f"收敛自检残差={res:.2e} -> J3 {'PASS' if j3 else 'FAIL（读数作废）'}；"
          f"绕数 -> J4 {'PASS' if j4 else 'FAIL'}")

    print("\n=== J1 拓扑锁定：四档 K0 ===")
    clads = {"4": gm_clad}
    for k0, iters in ((8.0, 40000), (20.0, 60000), (50.0, 60000)):
        _, _, rk, ak, Ak, rkres = solve(k0, iters=iters)
        gmk = np.hypot(*wrap_grad(ak))
        gmc = ring_mean(gmk, rk, 6.0, 10.0)
        clads[str(k0)] = gmc
        print(f"K0={k0:4.0f} 残差={rkres:.2e} 包层 |grad alpha|={gmc:.4f} "
              f"锚核={ring_mean(gmk, rk, R1, R2):.4f}")
    spread = max(clads.values()) - min(clads.values())
    j1 = spread < 0.02
    print(f"四档极差={spread:.4f} -> J1 {'PASS' if j1 else 'FAIL'}")

    print("\n=== J2 恒真对照 K0=0 与 psi=1 ===")
    X0, Y0, r0, a0, A0, res0 = solve(0.0)
    gm0 = np.hypot(*wrap_grad(a0))
    gm_clad0 = ring_mean(gm0, r0, 6.0, 10.0)
    d1, C1 = readings(np.zeros_like(r), np.ones_like(r))
    cd1, cc1 = layer(d1, C1, r, 0.0, R1)
    bd1, bc1 = layer(d1, C1, r, 6.0, 10.0)
    j2a = abs(gm_clad0 - gm_clad) < 0.02
    j2b = (abs(cd1 - bd1) < 0.1) and (abs(bc1 - cc1) < 0.1)
    j2 = j2a and j2b
    print(f"K0=0 包层 |grad alpha|={gm_clad0:.4f}（K=4 为 {gm_clad:.4f}）；"
          f"psi=1 层间差 {cd1-bd1:+.3f}/{bc1-cc1:+.3f} -> J2 {'PASS' if j2 else 'FAIL'}")

    print("\n=== 汇总 ===")
    resd = {"J0 对象前提（判否）": j0_fail, "J1 拓扑锁定": j1,
            "J2 恒真对照": j2, "J3 收敛（读数作废）": j3, "J4 绕数": j4}
    for k, v in resd.items():
        print(f"{k}: {'PASS' if v else 'FAIL'}")

    import os
    os.makedirs("验证脚本/images", exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, field, title, cmap in (
            (axes[0], A.T, "振幅 A", "viridis"),
            (axes[1], alpha.T, "相位 alpha", "twilight"),
            (axes[2], C.T, "C=|z|^2（读数作废）", "magma"),
            (axes[3], d.T, "delta=1-|w|（读数作废）", "magma")):
        im = ax.imshow(field, cmap=cmap, origin="lower",
                       extent=[-HALF, HALF, -HALF, HALF])
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig("验证脚本/images/p2065_three_layer.png", dpi=150)
    print("\n图已存：验证脚本/images/p2065_three_layer.png")


if __name__ == "__main__":
    main()
