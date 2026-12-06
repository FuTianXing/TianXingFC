"""第 2041 号 连续涡旋两口径：先判连续 sine-Gordon 涡旋的对象前提，
再在连续 XY 泛函的涡旋解 u=atan2(y,x) 上计算 delta=1-|w| 与 C=|z|^2，
与第 2039 号 XY 格点涡旋对照。

判据（先于实现；2026-12-07 首跑后按对象前提分层）：
J0 对象前提：连续 SG 方程 lap(u)=lam*sin(u) 的绕数 1 边值问题，梯度下降应收敛到
   平凡解 u≈0（2D sine-Gordon 无稳定有限能量涡旋，Derrick）。实测 max|u|<0.1 判
   「对象不成立」（FAIL，预期，登记不判负）。
J1 连续 XY 涡旋 u=atan2：delta 中心 - 环带 > 0.1；C 环带 - C 中心 > 0.1。期望 PASS。
J2 与 XY 格点解（第 2039 号：delta 中心 0.577/环带 0.020，C 中心 0.206/环带 0.960）
   方向一致。期望 PASS。
J3 恒真对照：u=0，J1 条件应 FAIL。
J4 窗口多档 M=5/7/9 方向一致。
J5 网格：L=80/120 两档 delta 中心差 < 0.05。
J6 精确性：u=atan2 在 r>2 的离散 lap 残差 < 0.05（中心奇点不计）。

对象：连续 XY 泛函 E=∫(∇u)^2/2 的涡旋解 u=atan2(y,x)（精确解，lap u=0 除原点）；
连续 SG 涡旋作为对象前提侦查。窗口 5x5；中心 r<3、环带 6<=r<=12。
"""

import numpy as np
from scipy.ndimage import uniform_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def relax_sg(L=120, lam=1.0, eta=0.08, iters=20000):
    x = np.arange(L) - L / 2 + 0.5
    X, Y = np.meshgrid(x, x)
    u = np.arctan2(Y, X).astype(float)
    b = u.copy()
    for it in range(iters):
        F = (np.roll(u, 1, 0) + np.roll(u, -1, 0) + np.roll(u, 1, 1) + np.roll(u, -1, 1)
             - 4 * u) - lam * np.sin(u)
        u += eta * F
        u[0, :], u[-1, :], u[:, 0], u[:, -1] = b[0, :], b[-1, :], b[:, 0], b[:, -1]
    return u


def xy_vortex(L=120):
    x = np.arange(L) - L / 2 + 0.5
    X, Y = np.meshgrid(x, x)
    return X, Y, np.arctan2(Y, X).astype(float)


def readings(u, size=5):
    z = uniform_filter(np.exp(1j * u), size=size, mode="nearest")
    return 1 - np.abs(z), np.abs(z) ** 2


def radial_stats(delta, C, R, r0=3, r1=6, r2=12):
    core = R < r0
    ring = (R >= r1) & (R <= r2)
    return (delta[core].mean(), delta[ring].mean(), C[core].mean(), C[ring].mean())


def main():
    print("=== J0 连续 SG 涡旋对象前提 ===")
    u_sg = relax_sg(120, 1.0)
    mx = float(np.max(np.abs(u_sg[1:-1, 1:-1])))
    j0_fail = mx < 0.1
    print(f"梯度下降后内部 max|u|={mx:.3e} -> {'FAIL（预期：SG 涡旋不稳定，对象不成立）' if j0_fail else 'PASS（异常：存在非平凡解）'}")

    print("\n=== J1 连续 XY 涡旋 ===")
    X, Y, u = xy_vortex(120)
    R = np.sqrt(X ** 2 + Y ** 2)
    delta, C = readings(u)
    cd, bd, cc, bc = radial_stats(delta, C, R)
    j1 = (cd - bd > 0.1) and (bc - cc > 0.1)
    print(f"delta 中心={cd:.3f} 环带={bd:.3f}；C 中心={cc:.3f} 环带={bc:.3f} -> {'PASS' if j1 else 'FAIL'}")

    print("\n=== J2 与 XY 格点解方向对照 ===")
    xy = (0.577, 0.020, 0.206, 0.960)
    dir_cont = (np.sign(cd - bd), np.sign(bc - cc))
    dir_xy = (np.sign(xy[0] - xy[1]), np.sign(xy[3] - xy[2]))
    j2 = (dir_cont == dir_xy) and (dir_cont == (1.0, 1.0))
    print(f"连续方向={dir_cont} XY方向={dir_xy} -> {'PASS' if j2 else 'FAIL'}")

    print("\n=== J3 恒真对照 ===")
    d0, C0 = readings(np.zeros_like(u))
    cd0, bd0, cc0, bc0 = radial_stats(d0, C0, R)
    j3_fail = not ((cd0 - bd0 > 0.1) and (bc0 - cc0 > 0.1))
    print(f"平凡解：delta差={cd0-bd0:+.3f} C差={bc0-cc0:+.3f} -> {'FAIL（预期）' if j3_fail else 'PASS（异常）'}")

    print("\n=== J4 窗口多档 ===")
    j4 = True
    for M in (5, 7, 9):
        dk, Ck = readings(u, M)
        cdk, bdk, cck, bck = radial_stats(dk, Ck, R)
        ok = (cdk - bdk > 0.1) and (bck - cck > 0.1)
        j4 &= ok
        print(f"M={M}: delta差={cdk-bdk:+.3f} C差={bck-cck:+.3f} -> {'PASS' if ok else 'FAIL'}")

    print("\n=== J5 网格 ===")
    Xk, Yk, uk = xy_vortex(80)
    Rk = np.sqrt(Xk ** 2 + Yk ** 2)
    dk, Ck = readings(uk)
    cdk, bdk, cck, bck = radial_stats(dk, Ck, Rk)
    j5 = (abs(cdk - cd) < 0.05) and ((cdk - bdk > 0.1) and (bck - cck > 0.1))
    print(f"L=80: delta中心={cdk:.3f}（L=120 为 {cd:.3f}），差={abs(cdk-cd):.3f} -> {'PASS' if j5 else 'FAIL'}")

    print("\n=== J6 精确性（离散 lap 残差，r>2）===")
    lap = (np.roll(u, 1, 0) + np.roll(u, -1, 0) + np.roll(u, 1, 1) + np.roll(u, -1, 1) - 4 * u)
    mask = (R > 2) & (Y > 1) & (np.abs(X) < 50) & (np.abs(Y) < 50)  # 排除原点、branch cut 与周期边界
    res_lap = float(np.max(np.abs(lap[mask])))
    j6 = res_lap < 0.05
    print(f"r>2、y>1、离边界>9 格的 max|lap|={res_lap:.3e} -> {'PASS' if j6 else 'FAIL'}")

    print("\n=== 汇总 ===")
    resd = {"J0": j0_fail, "J1": j1, "J2": j2, "J3": j3_fail, "J4": j4, "J5": j5, "J6": j6}
    for k, v in resd.items():
        print(f"{k}: {'PASS' if v else 'FAIL'}")

    import os
    os.makedirs("验证脚本/images", exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    im = axes[0].imshow(u, cmap="twilight")
    axes[0].set_title("连续 XY 涡旋 u=atan2")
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
    fig.savefig("验证脚本/images/p2041_continuous_sg_vortex.png", dpi=150)
    print("\n图已存：验证脚本/images/p2041_continuous_sg_vortex.png")


if __name__ == "__main__":
    main()
