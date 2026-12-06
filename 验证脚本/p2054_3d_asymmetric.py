"""第 2054 号 非柱对称 3D 两口径：在椭球锚核与偏离轴的双锚核 3D 构型上，
计算 delta=1-|w| 与 C=|z|^2，检查反号关系与非柱对称下的角向依赖。

判据（先于实现）：
J1 椭球单核（a=3.5,b=c=2.0）：delta 环带 - 中心 > 0.1；C 中心 - 环带 > 0.1。
J2 各向异性：沿 x 轴（长轴）r in [3,6] 的 C 高于沿 y 轴，差 > 0.05；
   delta 沿 y 高于沿 x，差 > 0.05。
J3 非对称双核（中心 (0,0,0) 与 (4,3,0)）：delta 环带 - 中心 > 0.1；C 中心 - 环带 > 0.1。
J4 恒真对照：关闭锁定（lock=0），J1 差值均 < 0.1，应 FAIL。
J5 多档：a=4.5 的 C 各向异性（C_x-C_y）大于 a=3.5，且方向一致。
J6 与第 2037 号 lock 型方向一致：delta 环带高、C 中心高。

对象：3D 网格 L=29（x=-14..14），相位 alpha=alpha_bg*(1-lock)，幅度 A=1-0.5*lock，
lock 为椭球/双核高斯，窗口 3x3x3，5 个背景种子平均；中心 r<2、环带 3<=r<=6。
本脚本为模型内判据级；真实 3D 复合位错的非对称解未用。
"""

import numpy as np
from scipy.ndimage import uniform_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

L = 29
A0 = 0.5
SEEDS = (7, 17, 27, 37, 47)


def field(a, b, c, centers=None, lock_on=True, seed=7, L=L):
    x = np.arange(L) - L / 2 + 0.5
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    rng = np.random.default_rng(seed)
    abg = rng.uniform(-np.pi * 1.2, np.pi * 1.2, (L, L, L))
    lock = np.zeros((L, L, L))
    if lock_on:
        if centers is None:
            lock = np.exp(-(X ** 2 / (2 * a ** 2) + Y ** 2 / (2 * b ** 2) + Z ** 2 / (2 * c ** 2)))
        else:
            for cx, cy, cz in centers:
                lock += np.exp(-((X - cx) ** 2 / (2 * a ** 2) + (Y - cy) ** 2 / (2 * b ** 2) + (Z - cz) ** 2 / (2 * c ** 2)))
            lock = np.clip(lock, 0, 1)
    alpha = abg * (1 - lock)
    amp = 1 - A0 * lock
    return X, Y, Z, amp * np.exp(1j * alpha), alpha


def readings(f):
    z = uniform_filter(f, size=3, mode="nearest")
    return 1 - np.abs(z), np.abs(z) ** 2


def stats(delta, C, R):
    core = R < 2
    ring = (R >= 3) & (R <= 6)
    return (delta[core].mean(), delta[ring].mean(), C[core].mean(), C[ring].mean())


def axial_vals(delta, C, X, Y, Z, axis):
    if axis == "x":
        m = (np.abs(Y) < 0.6) & (np.abs(Z) < 0.6) & (np.abs(X) >= 3) & (np.abs(X) <= 6)
    else:
        m = (np.abs(X) < 0.6) & (np.abs(Z) < 0.6) & (np.abs(Y) >= 3) & (np.abs(Y) <= 6)
    return float(delta[m].mean()), float(C[m].mean())


def avg_over_seeds(fn):
    vals = [fn(s) for s in SEEDS]
    return np.mean(vals, axis=0)


def main():
    print("=== J1/J2 椭球单核 a=3.5 ===")
    def run1(seed):
        X, Y, Z, f, _ = field(3.5, 2.0, 2.0, seed=seed)
        d, C = readings(f)
        R = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
        s = stats(d, C, R)
        dx, Cx = axial_vals(d, C, X, Y, Z, "x")
        dy, Cy = axial_vals(d, C, X, Y, Z, "y")
        return (*s, dx, Cx, dy, Cy)
    cd, bd, cc, bc, dx, Cx, dy, Cy = avg_over_seeds(run1)
    j1 = (bd - cd > 0.1) and (cc - bc > 0.1)
    j2 = (Cx - Cy > 0.05) and (dy - dx > 0.05)
    print(f"delta 中心={cd:.3f} 环带={bd:.3f}；C 中心={cc:.3f} 环带={bc:.3f} -> J1 {'PASS' if j1 else 'FAIL'}")
    print(f"x 轴 delta={dx:.3f} C={Cx:.3f}；y 轴 delta={dy:.3f} C={Cy:.3f} -> J2 {'PASS' if j2 else 'FAIL'}")

    print("\n=== J3 非对称双核 ===")
    def run3(seed):
        X, Y, Z, f, _ = field(2.0, 2.0, 2.0, centers=[(0, 0, 0), (4, 3, 0)], seed=seed)
        d, C = readings(f)
        R = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
        return stats(d, C, R)
    cd3, bd3, cc3, bc3 = avg_over_seeds(run3)
    j3 = (bd3 - cd3 > 0.1) and (cc3 - bc3 > 0.1)
    print(f"delta 中心={cd3:.3f} 环带={bd3:.3f}；C 中心={cc3:.3f} 环带={bc3:.3f} -> {'PASS' if j3 else 'FAIL'}")

    print("\n=== J4 恒真对照 ===")
    def run4(seed):
        X, Y, Z, f, _ = field(3.5, 2.0, 2.0, lock_on=False, seed=seed)
        d, C = readings(f)
        R = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
        return stats(d, C, R)
    cd0, bd0, cc0, bc0 = avg_over_seeds(run4)
    j4_fail = not ((bd0 - cd0 > 0.1) and (cc0 - bc0 > 0.1))
    print(f"关闭锁定：delta差={bd0-cd0:+.3f} C差={cc0-bc0:+.3f} -> {'FAIL（预期）' if j4_fail else 'PASS（异常）'}")

    print("\n=== J5 多档 a=4.5 ===")
    def run5(seed):
        X, Y, Z, f, _ = field(4.5, 2.0, 2.0, seed=seed)
        d, C = readings(f)
        dx, Cx = axial_vals(d, C, X, Y, Z, "x")
        dy, Cy = axial_vals(d, C, X, Y, Z, "y")
        return dx, Cx, dy, Cy
    dx2, Cx2, dy2, Cy2 = avg_over_seeds(run5)
    aniso1 = Cx - Cy
    aniso2 = Cx2 - Cy2
    j5 = (aniso2 > aniso1) and (Cx2 - Cy2 > 0.05) and (dy2 - dx2 > 0.05)
    print(f"a=3.5 C各向异性={aniso1:.3f}；a=4.5 C各向异性={aniso2:.3f} -> {'PASS' if j5 else 'FAIL'}")

    j6 = j1 and (bd - cd > 0.1) and (cc - bc > 0.1)
    print(f"\nJ6 与第 2037 号 lock 型方向一致 -> {'PASS' if j6 else 'FAIL'}")

    print("\n=== 汇总 ===")
    resd = {"J1": j1, "J2": j2, "J3": j3, "J4": j4_fail, "J5": j5, "J6": j6}
    for k, v in resd.items():
        print(f"{k}: {'PASS' if v else 'FAIL'}")

    import os
    os.makedirs("验证脚本/images", exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    X, Y, Z, f, _ = field(3.5, 2.0, 2.0, seed=7)
    d, C = readings(f)
    axes[0].imshow(C[:, :, L // 2].T, cmap="viridis", origin="lower")
    axes[0].set_title("椭球 C（z=0 切面）")
    axes[1].imshow(d[:, :, L // 2].T, cmap="magma", origin="lower")
    axes[1].set_title("椭球 delta（z=0 切面）")
    X2, Y2, Z2, f2, _ = field(2.0, 2.0, 2.0, centers=[(0, 0, 0), (4, 3, 0)], seed=7)
    d2, C2 = readings(f2)
    axes[2].imshow(C2[:, :, L // 2].T, cmap="viridis", origin="lower")
    axes[2].set_title("非对称双核 C（z=0 切面）")
    fig.tight_layout()
    fig.savefig("验证脚本/images/p2054_3d_asymmetric.png", dpi=150)
    print("\n图已存：验证脚本/images/p2054_3d_asymmetric.png")


if __name__ == "__main__":
    main()
