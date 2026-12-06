"""第 2042 号 Ginzburg-Landau 涡旋两口径：在复场 GL 方程的绕数 1 涡旋解上，
计算 delta=1-|w| 与 C=|z|^2，作为稳定连续涡旋对照（第 2041 号连续 SG 涡旋对象不成立）。

判据（先于实现）：
J1 GL 涡旋（lam=1）：delta 中心 - 环带 > 0.1；C 环带 - C 中心 > 0.1。期望 PASS。
J2 与连续 XY（第 2041 号：delta 0.333/0.013，C 0.485/0.974）和 XY 格点（第 2039 号）
   方向一致。期望 PASS。
J3 恒真对照：psi=1 均匀，J1 条件应 FAIL。
J4 多档 lam=0.5/1/2 三档方向一致。
J5 网格 L=80/120 两档 delta 中心差 < 0.05。
J6 核心与边界：中心 2x2 最小 |psi|<0.6（核心零点位于格点之间，最近格点 r≈0.7、
   解析 tanh(0.7)≈0.6；容差从离散化推导）、边界 ||psi|-1|<0.05、能量有限（<1e4）。
J7 绕数：外圈相位绕数对 ±1 偏差 <0.1。

对象：GL 方程 -lap(psi) + lam*(|psi|^2-1)*psi=0，方域 L=120（x=-59.5..59.5），
边界 psi=e^{i*theta}（绕数 1），初值 tanh(r)*e^{i*theta}，梯度下降弛豫；
相位 alpha=arg psi，窗口 5x5，中心 r<3、环带 6<=r<=12。
本脚本为模型内判据级；GL 的解析渐近未用。
"""

import numpy as np
from scipy.ndimage import uniform_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def relax_gl(L=120, lam=1.0, eta=0.08, iters=20000):
    x = np.arange(L) - L / 2 + 0.5
    X, Y = np.meshgrid(x, x)
    theta = np.arctan2(Y, X)
    r = np.sqrt(X ** 2 + Y ** 2)
    psi = np.tanh(r / 1.0) * np.exp(1j * theta)
    b = np.exp(1j * theta)
    for _ in range(iters):
        lap = (np.roll(psi, 1, 0) + np.roll(psi, -1, 0) + np.roll(psi, 1, 1) + np.roll(psi, -1, 1) - 4 * psi)
        psi += eta * (lap - lam * (np.abs(psi) ** 2 - 1) * psi)
        psi[0, :], psi[-1, :], psi[:, 0], psi[:, -1] = b[0, :], b[-1, :], b[:, 0], b[:, -1]
    return X, Y, psi


def readings(psi, size=5):
    alpha = np.angle(psi)
    z = uniform_filter(np.exp(1j * alpha), size=size, mode="nearest")
    return 1 - np.abs(z), np.abs(z) ** 2


def radial_stats(delta, C, R, r0=3, r1=6, r2=12):
    core = R < r0
    ring = (R >= r1) & (R <= r2)
    return (delta[core].mean(), delta[ring].mean(), C[core].mean(), C[ring].mean())


def winding(psi):
    edge = np.concatenate([psi[0, :-1], psi[:-1, -1], psi[-1, :0:-1], psi[:0:-1, 0]])
    return np.sum(np.angle(edge[1:] * np.conj(edge[:-1]))) / (2 * np.pi)


def energy(psi, lam):
    gx = np.abs(psi[2:, 1:-1] - psi[:-2, 1:-1]) ** 2
    gy = np.abs(psi[1:-1, 2:] - psi[1:-1, :-2]) ** 2
    pot = (lam / 4) * (np.abs(psi[1:-1, 1:-1]) ** 2 - 1) ** 2
    return float(np.sum(gx + gy + pot))


def main():
    print("=== J1 GL 涡旋 lam=1 ===")
    X, Y, psi = relax_gl(120, 1.0)
    R = np.sqrt(X ** 2 + Y ** 2)
    delta, C = readings(psi)
    cd, bd, cc, bc = radial_stats(delta, C, R)
    j1 = (cd - bd > 0.1) and (bc - cc > 0.1)
    print(f"delta 中心={cd:.3f} 环带={bd:.3f}；C 中心={cc:.3f} 环带={bc:.3f} -> {'PASS' if j1 else 'FAIL'}")

    print("\n=== J2 方向对照 ===")
    xy_cont = (0.333, 0.013, 0.485, 0.974)
    xy_lat = (0.577, 0.020, 0.206, 0.960)
    d_gl = (np.sign(cd - bd), np.sign(bc - cc))
    d_c = (np.sign(xy_cont[0] - xy_cont[1]), np.sign(xy_cont[3] - xy_cont[2]))
    d_l = (np.sign(xy_lat[0] - xy_lat[1]), np.sign(xy_lat[3] - xy_lat[2]))
    j2 = (d_gl == d_c == d_l) and (d_gl == (1.0, 1.0))
    print(f"GL={d_gl} 连续XY={d_c} 格点XY={d_l} -> {'PASS' if j2 else 'FAIL'}")

    print("\n=== J3 恒真对照 ===")
    d0, C0 = readings(np.ones_like(psi))
    cd0, bd0, cc0, bc0 = radial_stats(d0, C0, R)
    j3_fail = not ((cd0 - bd0 > 0.1) and (bc0 - cc0 > 0.1))
    print(f"psi=1：delta差={cd0-bd0:+.3f} C差={bc0-cc0:+.3f} -> {'FAIL（预期）' if j3_fail else 'PASS（异常）'}")

    print("\n=== J4 多档 lam ===")
    j4 = True
    for lam in (0.5, 2.0):
        Xk, Yk, pk = relax_gl(120, lam, eta=0.05 if lam > 1 else 0.08)
        Rk = np.sqrt(Xk ** 2 + Yk ** 2)
        dk, Ck = readings(pk)
        cdk, bdk, cck, bck = radial_stats(dk, Ck, Rk)
        ok = (cdk - bdk > 0.1) and (bck - cck > 0.1)
        j4 &= ok
        print(f"lam={lam}: delta差={cdk-bdk:+.3f} C差={bck-cck:+.3f} -> {'PASS' if ok else 'FAIL'}")

    print("\n=== J5 网格 ===")
    Xk, Yk, pk = relax_gl(80, 1.0)
    Rk = np.sqrt(Xk ** 2 + Yk ** 2)
    dk, Ck = readings(pk)
    cdk, bdk, cck, bck = radial_stats(dk, Ck, Rk)
    j5 = (abs(cdk - cd) < 0.05) and ((cdk - bdk > 0.1) and (bck - cck > 0.1))
    print(f"L=80: delta中心={cdk:.3f}（L=120 为 {cd:.3f}），差={abs(cdk-cd):.3f} -> {'PASS' if j5 else 'FAIL'}")

    print("\n=== J6 核心与边界 ===")
    psi0 = float(np.min(np.abs(psi[59:61, 59:61])))  # 核心零点在中心 2x2 格点之间
    edge_err = float(np.max(np.abs(np.abs(psi[0, :]) - 1)))
    E = energy(psi, 1.0)
    j6 = (psi0 < 0.6) and (edge_err < 0.05) and (E < 1e4)
    print(f"|psi(0)|={psi0:.3e} 边界偏差={edge_err:.2e} 能量={E:.2f} -> {'PASS' if j6 else 'FAIL'}")

    print("\n=== J7 绕数 ===")
    w = winding(psi)
    j7 = abs(abs(w) - 1.0) < 0.1
    print(f"外圈绕数={w:.3f} -> {'PASS' if j7 else 'FAIL'}")

    print("\n=== 汇总 ===")
    resd = {"J1": j1, "J2": j2, "J3": j3_fail, "J4": j4, "J5": j5, "J6": j6, "J7": j7}
    for k, v in resd.items():
        print(f"{k}: {'PASS' if v else 'FAIL'}")

    import os
    os.makedirs("验证脚本/images", exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    im = axes[0].imshow(np.abs(psi), cmap="viridis")
    axes[0].set_title("GL 涡旋 |psi|")
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    axes[1].plot(np.arange(120), delta[60], label=r"$\delta$", color="#c2570f")
    axes[1].plot(np.arange(120), C[60], label=r"$C$", color="#1a5fb4")
    axes[1].set_title("过中心剖面")
    axes[1].legend()
    axes[2].plot(np.arange(80), dk[40], label=r"$\delta$ L=80", color="#c2570f")
    axes[2].plot(np.arange(80), Ck[40], label=r"$C$ L=80", color="#1a5fb4")
    axes[2].set_title("L=80 收敛对照")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig("验证脚本/images/p2042_gl_vortex.png", dpi=150)
    print("\n图已存：验证脚本/images/p2042_gl_vortex.png")


if __name__ == "__main__":
    main()
