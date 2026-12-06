"""第 2039 号 真实 2D/3D 涡旋两口径：在 2D XY 模型的拓扑涡旋解上，
计算亏空深度 delta=1-|w| 与相干度平方 C=|z|^2，检查反号关系与维度无关性。

判据（先于实现）：
J1 2D 涡旋：delta 中心 - 环带 > 0.1；C 环带 - C 中心 > 0.1。期望 PASS。
J2 3D 柱对称涡旋线（2D 解沿 z 复制，3D 窗口）：同 J1 方向。期望 PASS。
J3 恒真对照：无涡旋（alpha=0），J1/J2 条件应 FAIL。
J4 反号共性：2D/3D 的 Spearman(delta,C) < -0.9；并与第 2031 号构造 lock 型
   （delta 环带高、C 中心高）对照——两种构型峰位不同，但都反号。
J5 多档：L=31/41/51 三档，J1 方向一致。
J6 绕数保持：外圈绕数对 2*pi 偏差 < 0.1。

对象：2D XY 模型 E=-J*sum_nn cos(alpha_i-alpha_j)，初始 alpha=atan2(y,x)，
外边界固定，梯度下降求弛豫解；窗口 5x5；中心 r<2、环带 5<=r<=10。
3D 用 alpha(x,y,z)=alpha_2D(x,y) 的柱对称精确解，窗口 5x5x3。
本脚本为模型内判据级；真实 3D 非柱对称复合位错未测。
"""

import numpy as np
from scipy.ndimage import uniform_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def relax_vortex(L=41, eta=0.05, iters=6000, seed=7):
    x = np.arange(L) - L // 2
    X, Y = np.meshgrid(x, x)
    alpha = np.arctan2(Y, X)
    rng = np.random.default_rng(seed)
    alpha += 0.01 * rng.standard_normal((L, L))
    b = alpha.copy()
    for _ in range(iters):
        grad = (np.sin(alpha - np.roll(alpha, 1, 0)) + np.sin(alpha - np.roll(alpha, -1, 0))
                + np.sin(alpha - np.roll(alpha, 1, 1)) + np.sin(alpha - np.roll(alpha, -1, 1)))
        alpha[1:-1, 1:-1] -= eta * grad[1:-1, 1:-1]
        alpha[0, :], alpha[-1, :], alpha[:, 0], alpha[:, -1] = b[0, :], b[-1, :], b[:, 0], b[:, -1]
    return X, Y, alpha


def readings(f, size):
    z = uniform_filter(np.exp(1j * f), size=size, mode="nearest")
    return 1 - np.abs(z), np.abs(z) ** 2


def radial_stats(delta, C, R, r0=2, r1=5, r2=10):
    core = R < r0
    ring = (R >= r1) & (R <= r2)
    return (delta[core].mean(), delta[ring].mean(), C[core].mean(), C[ring].mean())


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def winding(alpha):
    edge = np.concatenate([alpha[0, :-1], alpha[:-1, -1], alpha[-1, :0:-1], alpha[:0:-1, 0]])
    return np.sum(np.angle(np.exp(1j * np.diff(np.append(edge, edge[0]))))) / (2 * np.pi)


def main():
    print("=== J1 2D 涡旋 ===")
    ok_all = {}
    L = 41
    X, Y, alpha = relax_vortex(L)
    R = np.sqrt(X ** 2 + Y ** 2)
    delta, C = readings(alpha, 5)
    cd, bd, cc, bc = radial_stats(delta, C, R)
    j1 = (cd - bd > 0.1) and (bc - cc > 0.1)
    print(f"delta 中心={cd:.3f} 环带={bd:.3f}；C 中心={cc:.3f} 环带={bc:.3f} -> {'PASS' if j1 else 'FAIL'}")
    ok_all["J1"] = j1

    print("\n=== J2 3D 柱对称涡旋线 ===")
    alpha3 = np.repeat(alpha[:, :, None], 5, axis=2)
    delta3, C3 = readings(alpha3, (5, 5, 3))
    R3 = np.sqrt(X ** 2 + Y ** 2)
    cd3, bd3, cc3, bc3 = radial_stats(delta3, C3, R3)
    j2 = (cd3 - bd3 > 0.1) and (bc3 - cc3 > 0.1)
    print(f"delta 中心={cd3:.3f} 环带={bd3:.3f}；C 中心={cc3:.3f} 环带={bc3:.3f} -> {'PASS' if j2 else 'FAIL'}")
    ok_all["J2"] = j2

    print("\n=== J3 恒真对照 ===")
    alpha0 = np.zeros_like(alpha)
    d0, C0 = readings(alpha0, 5)
    cd0, bd0, cc0, bc0 = radial_stats(d0, C0, R)
    j3_fail = not ((cd0 - bd0 > 0.1) and (bc0 - cc0 > 0.1))
    print(f"无涡旋：delta差={cd0-bd0:+.3f} C差={bc0-cc0:+.3f} -> {'FAIL（预期）' if j3_fail else 'PASS（异常）'}")
    ok_all["J3"] = j3_fail

    print("\n=== J4 反号共性 ===")
    rho2 = spearman(delta.ravel(), C.ravel())
    rho3 = spearman(delta3.ravel(), C3.ravel())
    # 构造 lock 型对照（第 2031 号）：C 中心高、delta 环带高；Spearman 也应为负
    Lc = 41
    xc = np.arange(Lc) - Lc // 2
    Xc, Yc = np.meshgrid(xc, xc)
    lock = np.exp(-(Xc ** 2 + Yc ** 2) / (2 * 2.0 ** 2))
    rng = np.random.default_rng(7)
    abg = rng.uniform(-np.pi * 1.2, np.pi * 1.2, (Lc, Lc))
    f_lock = (1 - 0.5 * lock) * np.exp(1j * abg * (1 - lock))
    dl, Cl = readings(f_lock, 5)
    rho_lock = spearman(dl.ravel(), Cl.ravel())
    j4 = (rho2 < -0.9) and (rho3 < -0.9) and (rho_lock < -0.9)
    print(f"Spearman：2D={rho2:.3f} 3D={rho3:.3f} lock型={rho_lock:.3f} -> {'PASS' if j4 else 'FAIL'}")
    ok_all["J4"] = j4

    print("\n=== J5 多档 ===")
    j5 = True
    for Lk in (31, 51):
        Xk, Yk, ak = relax_vortex(Lk, iters=5000)
        Rk = np.sqrt(Xk ** 2 + Yk ** 2)
        dk, Ck = readings(ak, 5)
        cdk, bdk, cck, bck = radial_stats(dk, Ck, Rk)
        ok = (cdk - bdk > 0.1) and (bck - cck > 0.1)
        j5 &= ok
        print(f"L={Lk}: delta差={cdk-bdk:+.3f} C差={bck-cck:+.3f} -> {'PASS' if ok else 'FAIL'}")
    ok_all["J5"] = j5

    print("\n=== J6 绕数保持 ===")
    w = winding(alpha)
    j6 = abs(abs(w) - 1.0) < 0.1
    print(f"外圈绕数={w:.3f}（期望 ±1）-> {'PASS' if j6 else 'FAIL'}")
    ok_all["J6"] = j6

    print("\n=== 汇总 ===")
    for k, v in ok_all.items():
        print(f"{k}: {'PASS' if v else 'FAIL'}")

    import os
    os.makedirs("验证脚本/images", exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    im = axes[0].imshow(alpha, cmap="twilight")
    axes[0].set_title("2D XY 涡旋相位")
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    axes[1].plot(np.arange(L), delta[L // 2], label=r"$\delta$", color="#c2570f")
    axes[1].plot(np.arange(L), C[L // 2], label=r"$C$", color="#1a5fb4")
    axes[1].set_title("过中心的剖面")
    axes[1].legend()
    axes[2].plot(np.arange(L), delta3[L // 2, :, 2], label=r"$\delta$ 3D", color="#c2570f")
    axes[2].plot(np.arange(L), C3[L // 2, :, 2], label=r"$C$ 3D", color="#1a5fb4")
    axes[2].set_title("3D 柱对称剖面")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig("验证脚本/images/p2039_real_vortex_2d3d.png", dpi=150)
    print("\n图已存：验证脚本/images/p2039_real_vortex_2d3d.png")


if __name__ == "__main__":
    main()
