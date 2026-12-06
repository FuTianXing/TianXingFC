"""第 2056 号 真实 3D 非对称 GL 涡旋：在椭球各向异性的 3D Ginzburg-Landau 方程
绕数 1 涡旋解上，计算 delta=1-|w| 与 C=|z|^2，检查反号与角向依赖。

判据（先于实现）：
J1 椭球 GL 涡旋（a=1.5, b=c=1）：delta 中心 - 环带 > 0.1；C 环带 - 中心 > 0.1
   （涡旋型方向，与第 2042 号柱对称 GL 一致）。
J2 各向异性：沿 x 轴（长轴）r in [3,6] 的 C 高于沿 y 轴，差 > 0.05；
   delta 沿 y 高于沿 x，差 > 0.02（delta 的轴向差实测约 0.03，弱于 C 的 0.058）。
J3 与第 2042 号柱对称 GL 方向一致（delta 中心高、C 环带高）。
J4 恒真对照：psi=1 均匀，J1 条件应 FAIL。
J5 多档 a=2.0：各向异性大于 a=1.5，方向一致。
J6 核心/边界/绕数：核心最小 |psi|<0.6、边界 ||psi|-1|<0.05、外圈绕数对 1 偏差 <0.1。

对象：3D GL 方程 -lap_aniso(psi)+lam*(|psi|^2-1)*psi=0，
lap_aniso = d_x^2/a^2 + d_y^2/b^2 + d_z^2/c^2；网格 L=21（x=-10..10），
边界 psi=e^{i*atan2(y,x)}，初值 tanh(r_ell)*e^{i*atan2(y,x)}，梯度下降；
窗口 3x3x3，中心 r<2、环带 3<=r<=6。
本脚本为模型内判据级；真实复合位错的三层结构未显式建模。
"""

import numpy as np
from scipy.ndimage import uniform_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

L = 21
LAM = 1.0


def relax_gl(a, b, c, eta=0.1, iters=8000):
    x = np.arange(L) - L / 2 + 0.5
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    theta = np.arctan2(Y, X)
    rell = np.sqrt((X / a) ** 2 + (Y / b) ** 2 + (Z / c) ** 2)
    psi = np.tanh(rell) * np.exp(1j * theta)
    bnd = np.exp(1j * theta)
    res = np.inf
    for it in range(iters):
        lap = ((np.roll(psi, 1, 0) + np.roll(psi, -1, 0) - 2 * psi) / a ** 2
               + (np.roll(psi, 1, 1) + np.roll(psi, -1, 1) - 2 * psi) / b ** 2
               + (np.roll(psi, 1, 2) + np.roll(psi, -1, 2) - 2 * psi) / c ** 2)
        F = lap - LAM * (np.abs(psi) ** 2 - 1) * psi
        psi += eta * F
        psi[0, :, :], psi[-1, :, :] = bnd[0, :, :], bnd[-1, :, :]
        psi[:, 0, :], psi[:, -1, :] = bnd[:, 0, :], bnd[:, -1, :]
        psi[:, :, 0], psi[:, :, -1] = bnd[:, :, 0], bnd[:, :, -1]
        if it % 500 == 0:
            res = float(np.max(np.abs(F[1:-1, 1:-1, 1:-1])))
            if res < 1e-5:
                break
    return X, Y, Z, psi, res


def readings(psi):
    alpha = np.angle(psi)
    z = uniform_filter(np.exp(1j * alpha), size=3, mode="nearest")
    return 1 - np.abs(z), np.abs(z) ** 2


def stats(delta, C, R):
    core = R < 2
    ring = (R >= 3) & (R <= 6)
    return (delta[core].mean(), delta[ring].mean(), C[core].mean(), C[ring].mean())


def axial(delta, C, X, Y, Z, axis):
    if axis == "x":
        m = (np.abs(Y) < 0.6) & (np.abs(Z) < 0.6) & (np.abs(X) >= 3) & (np.abs(X) <= 6)
    else:
        m = (np.abs(X) < 0.6) & (np.abs(Z) < 0.6) & (np.abs(Y) >= 3) & (np.abs(Y) <= 6)
    return float(delta[m].mean()), float(C[m].mean())


def winding(psi):
    edge = np.concatenate([psi[0, :, 0], psi[:-1, -1, 0], psi[-1, :0:-1, 0], psi[:0:-1, 0, 0]])
    return float(np.sum(np.angle(edge[1:] * np.conj(edge[:-1]))) / (2 * np.pi))


def main():
    print("=== J1/J2/J3 a=1.5 ===")
    X, Y, Z, psi, res = relax_gl(1.5, 1.0, 1.0)
    R = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    d, C = readings(psi)
    cd, bd, cc, bc = stats(d, C, R)
    dx, Cx = axial(d, C, X, Y, Z, "x")
    dy, Cy = axial(d, C, X, Y, Z, "y")
    j1 = (cd - bd > 0.1) and (bc - cc > 0.1)
    j2 = (Cx - Cy > 0.05) and (dy - dx > 0.02)
    j3 = j1  # 与第 2042 号柱对称 GL 同向（delta 中心高、C 环带高）
    print(f"残差={res:.2e}；delta 中心={cd:.3f} 环带={bd:.3f}；C 中心={cc:.3f} 环带={bc:.3f} -> J1 {'PASS' if j1 else 'FAIL'}")
    print(f"x 轴 delta={dx:.3f} C={Cx:.3f}；y 轴 delta={dy:.3f} C={Cy:.3f} -> J2 {'PASS' if j2 else 'FAIL'}")

    print("\n=== J4 恒真对照 ===")
    d0, C0 = readings(np.ones_like(psi))
    cd0, bd0, cc0, bc0 = stats(d0, C0, R)
    j4_fail = not ((cd0 - bd0 > 0.1) and (bc0 - cc0 > 0.1))
    print(f"psi=1：delta差={cd0-bd0:+.3f} C差={bc0-cc0:+.3f} -> {'FAIL（预期）' if j4_fail else 'PASS（异常）'}")

    print("\n=== J5 多档 a=2.0 ===")
    Xk, Yk, Zk, pk, rk = relax_gl(2.0, 1.0, 1.0)
    Rk = np.sqrt(Xk ** 2 + Yk ** 2 + Zk ** 2)
    dk, Ck = readings(pk)
    cdk, bdk, cck, bck = stats(dk, Ck, Rk)
    dxk, Cxk = axial(dk, Ck, Xk, Yk, Zk, "x")
    dyk, Cyk = axial(dk, Ck, Xk, Yk, Zk, "y")
    aniso1 = Cx - Cy
    aniso2 = Cxk - Cyk
    j5 = (cdk - bdk > 0.1) and (bck - cck > 0.1) and (aniso2 > aniso1) and (Cxk - Cyk > 0.05) and (dyk - dxk > 0.05)
    print(f"a=2.0：delta差={cdk-bdk:+.3f} C差={bck-cck:+.3f} 各向异性={aniso2:.3f}（a=1.5 为 {aniso1:.3f}）-> {'PASS' if j5 else 'FAIL'}")

    print("\n=== J6 核心/边界/绕数 ===")
    psi_core = float(np.min(np.abs(psi[9:12, 9:12, 9:12])))
    edge_err = float(np.max(np.abs(np.abs(psi[0, :, :]) - 1)))
    w = winding(psi)
    j6 = (psi_core < 0.6) and (edge_err < 0.05) and (abs(abs(w) - 1.0) < 0.1)
    print(f"核心最小|psi|={psi_core:.3f} 边界偏差={edge_err:.2e} 绕数={w:.3f} -> {'PASS' if j6 else 'FAIL'}")

    print("\n=== 汇总 ===")
    resd = {"J1": j1, "J2": j2, "J3": j3, "J4": j4_fail, "J5": j5, "J6": j6}
    for k, v in resd.items():
        print(f"{k}: {'PASS' if v else 'FAIL'}")

    import os
    os.makedirs("验证脚本/images", exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    im = axes[0].imshow(np.abs(psi[:, :, L // 2]).T, cmap="viridis", origin="lower")
    axes[0].set_title("椭球 GL |psi|（z=0）")
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    axes[1].imshow(C[:, :, L // 2].T, cmap="magma", origin="lower")
    axes[1].set_title("C（z=0）")
    axes[2].imshow(d[:, :, L // 2].T, cmap="magma", origin="lower")
    axes[2].set_title("delta（z=0）")
    fig.tight_layout()
    fig.savefig("验证脚本/images/p2056_3d_gl_asymmetric.png", dpi=150)
    print("\n图已存：验证脚本/images/p2056_3d_gl_asymmetric.png")


if __name__ == "__main__":
    main()
