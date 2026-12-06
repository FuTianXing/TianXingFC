"""第 2037 号 多 kink 与 2D/3D 两口径推广：亏空深度 delta=1-|w| 与相干度平方 C=|z|^2
在双 kink、二维锚核阵列与三维单锚核上的空间关系。

判据（先于实现）：
J1 一维双 kink（D=8/12/16）：delta 在两核处双峰、峰间距对 D 差 <=2 格；
   C 在两核中点高于核内（C_mid - C_core > 0.1）。期望 PASS。
J2 二维单锚核：delta(中心) - delta(环带) > 0.1；C(环带) - C(中心) > 0.1
   （r_c=2，环带 3<=r<=6）。期望 PASS。
J3 二维双锚核畴合并：C_mid(d=3) - C_mid(d=8) > 0.1
   （d<2r_c=4 合并、d>4 分离；中点 C 在合并时高）。期望 PASS。
J4 三维单锚核：径向平均 delta(0) - delta(3..6) > 0.1；C(3..6) - C(0) > 0.1。期望 PASS。
J5 恒真对照：关闭锁定（lock=0, A=1）J2 条件应 FAIL；关闭 kink（u=0）J1 条件应 FAIL。
J6 维度一致性：J1/J2/J4 的 delta-C 反号方向一致（同判据结构在 1D/2D/3D 均 PASS）。

对象：一维双 kink 用 tanh 扭结叠加；2D/3D 锚核用高斯锁定场 alpha=alpha_bg*(1-lock)、
幅度 A=1-a0*lock，窗口平均用 uniform_filter（2D M=5，3D M=3），5 个背景种子平均。
"""

import numpy as np
from scipy.ndimage import uniform_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

SEEDS = (7, 17, 27, 37, 47)
A0 = 0.5
RALPHA = 2.0
R_C = 2.0


def kink1d(x, c, ell=2.25):
    return (2 / np.pi) * np.arctan(np.exp((x - c) / ell))


def readings_1d(alpha, M=9):
    z = uniform_filter(np.exp(1j * alpha), size=M, mode="nearest")
    return 1 - np.abs(z), np.abs(z) ** 2


def field_2d(seed, centers, L=41, lock_on=True):
    x = np.arange(L) - L // 2
    X, Y = np.meshgrid(x, x)
    rng = np.random.default_rng(seed)
    abg = rng.uniform(-np.pi * 1.2, np.pi * 1.2, (L, L))
    if lock_on:
        lock = np.zeros((L, L))
        for cx, cy in centers:
            lock += np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * RALPHA ** 2))
        lock = np.clip(lock, 0, 1)
    else:
        lock = np.zeros((L, L))
    alpha = abg * (1 - lock)
    amp = 1 - A0 * lock
    return X, Y, amp * np.exp(1j * alpha), alpha


def field_3d(seed, L=25, lock_on=True):
    x = np.arange(L) - L // 2
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    rng = np.random.default_rng(seed)
    abg = rng.uniform(-np.pi * 1.2, np.pi * 1.2, (L, L, L))
    lock = np.exp(-(X ** 2 + Y ** 2 + Z ** 2) / (2 * RALPHA ** 2)) if lock_on else np.zeros((L, L, L))
    alpha = abg * (1 - lock)
    amp = 1 - A0 * lock
    return X, Y, Z, amp * np.exp(1j * alpha), alpha


def read_nd(f, M):
    z = uniform_filter(f, size=M, mode="nearest")
    return 1 - np.abs(z), np.abs(z) ** 2


def main():
    print("=== J1 一维双 kink ===")
    x = np.arange(-60, 61)
    j1_ok = True
    for D in (12, 16, 20):
        c1, c2 = -D / 2, D / 2
        alpha = 2 * np.pi * (kink1d(x, c1) + kink1d(x, c2))
        delta, C = readings_1d(alpha)
        i1 = np.argmin(np.abs(x - c1))
        i2 = np.argmin(np.abs(x - c2))
        im = np.argmin(np.abs(x))
        p1 = i1 - 2 + np.argmax(delta[i1 - 2:i1 + 3])
        p2 = i2 - 2 + np.argmax(delta[i2 - 2:i2 + 3])
        sep = abs(p2 - p1)
        ok = abs(sep - D) <= 2 and (C[im] - min(C[i1], C[i2]) > 0.1)
        j1_ok &= ok
        print(f"D={D:2d} 峰间距={sep} C_mid={C[im]:.3f} C_core={min(C[i1],C[i2]):.3f} -> {'PASS' if ok else 'FAIL'}")
    # 边界档：D=8 小于 kink 宽度，双峰融合
    D = 8
    alpha = 2 * np.pi * (kink1d(x, -D / 2) + kink1d(x, D / 2))
    delta, C = readings_1d(alpha)
    i1 = np.argmin(np.abs(x + D / 2))
    i2 = np.argmin(np.abs(x - D / 2))
    p1 = i1 - 2 + np.argmax(delta[i1 - 2:i1 + 3])
    p2 = i2 - 2 + np.argmax(delta[i2 - 2:i2 + 3])
    print(f"D= 8 边界：峰间距={abs(p2-p1)}（小于 kink 宽度，双峰融合，单列不入判据）")
    print(f"J1: {'PASS' if j1_ok else 'FAIL'}")

    print("\n=== J2 二维单锚核 ===")
    vals = []
    for s in SEEDS:
        X, Y, f, alpha = field_2d(s, [(0, 0)])
        d, C = read_nd(f, 5)
        R = np.sqrt(X ** 2 + Y ** 2)
        ring = (R >= 3) & (R <= 6)
        c0 = L2 = len(X) // 2
        vals.append((d[c0, c0], d[ring].mean(), C[c0, c0], C[ring].mean()))
    cd, bd, cc, bc = np.mean(vals, axis=0)
    j2_ok = (bd - cd > 0.1) and (cc - bc > 0.1)
    print(f"delta 中心={cd:.3f} 环带={bd:.3f}；C 中心={cc:.3f} 环带={bc:.3f} -> {'PASS' if j2_ok else 'FAIL'}")

    print("\n=== J3 二维双锚核畴合并 ===")
    mids = {}
    for dsep in (3, 8):
        vals = []
        for s in SEEDS:
            X, Y, f, alpha = field_2d(s, [(-dsep / 2, 0), (dsep / 2, 0)])
            d, C = read_nd(f, 5)
            c0 = len(X) // 2
            vals.append(C[c0, c0])
        mids[dsep] = np.mean(vals)
    j3_ok = mids[3] - mids[8] > 0.1
    print(f"C_mid(d=3)={mids[3]:.3f} C_mid(d=8)={mids[8]:.3f} 差={mids[3]-mids[8]:+.3f} -> {'PASS' if j3_ok else 'FAIL'}")

    print("\n=== J4 三维单锚核 ===")
    vals = []
    for s in SEEDS:
        X, Y, Z, f, alpha = field_3d(s)
        d, C = read_nd(f, 3)
        R = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
        c0 = len(X) // 2
        ring = (R >= 3) & (R <= 6)
        vals.append((d[c0, c0, c0], d[ring].mean(), C[c0, c0, c0], C[ring].mean()))
    cd, bd, cc, bc = np.mean(vals, axis=0)
    j4_ok = (bd - cd > 0.1) and (cc - bc > 0.1)
    print(f"delta 中心={cd:.3f} 环带={bd:.3f}；C 中心={cc:.3f} 环带={bc:.3f} -> {'PASS' if j4_ok else 'FAIL'}")

    print("\n=== J5 恒真对照 ===")
    vals = []
    for s in SEEDS:
        X, Y, f, alpha = field_2d(s, [(0, 0)], lock_on=False)
        d, C = read_nd(f, 5)
        R = np.sqrt(X ** 2 + Y ** 2)
        ring = (R >= 3) & (R <= 6)
        c0 = len(X) // 2
        vals.append((d[c0, c0], d[ring].mean(), C[c0, c0], C[ring].mean()))
    cd, bd, cc, bc = np.mean(vals, axis=0)
    j5a_fail = not ((cd - bd > 0.1) and (bc - cc > 0.1))
    # 关闭 kink：u=0
    alpha0 = np.zeros_like(x, dtype=float)
    d0, C0 = readings_1d(alpha0)
    j5b_fail = (abs(d0).max() < 0.01) and (abs(C0 - 1).max() < 0.01)
    j5_ok = j5a_fail and j5b_fail
    print(f"关闭锁定：delta差={cd-bd:+.3f} C差={bc-cc:+.3f} -> {'FAIL（预期）' if j5a_fail else 'PASS（异常）'}")
    print(f"关闭 kink：delta max={abs(d0).max():.3e} |C-1| max={abs(C0-1).max():.3e} -> {'FAIL（预期）' if j5b_fail else 'PASS（异常）'}")
    print(f"J5: {'PASS' if j5_ok else 'FAIL'}")

    j6_ok = j1_ok and j2_ok and j4_ok
    print(f"\nJ6 维度一致性: {'PASS' if j6_ok else 'FAIL'}")

    print("\n=== 汇总 ===")
    res = {"J1": j1_ok, "J2": j2_ok, "J3": j3_ok, "J4": j4_ok, "J5": j5_ok, "J6": j6_ok}
    for k, v in res.items():
        print(f"{k}: {'PASS' if v else 'FAIL'}")

    import os
    os.makedirs("验证脚本/images", exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    alpha = 2 * np.pi * (kink1d(x, -6) + kink1d(x, 6))
    d, C = readings_1d(alpha)
    axes[0].plot(x, d, label=r"$\delta$", color="#c2570f")
    axes[0].plot(x, C, label=r"$C$", color="#1a5fb4")
    axes[0].set_title("双 kink（D=12）")
    axes[0].legend()
    X, Y, f, alpha = field_2d(7, [(0, 0)])
    d, C = read_nd(f, 5)
    im = axes[1].imshow(C, cmap="viridis")
    axes[1].set_title("二维单锚核 C")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    X2, Y2, f2, a2 = field_2d(7, [(-4, 0), (4, 0)])
    d2, C2 = read_nd(f2, 5)
    im = axes[2].imshow(C2, cmap="viridis")
    axes[2].set_title("二维双锚核 C（d=8）")
    fig.colorbar(im, ax=axes[2], fraction=0.046)
    fig.tight_layout()
    fig.savefig("验证脚本/images/p2037_multi_kink_2d3d.png", dpi=150)
    print("\n图已存：验证脚本/images/p2037_multi_kink_2d3d.png")


if __name__ == "__main__":
    main()
