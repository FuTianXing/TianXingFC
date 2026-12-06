"""第 2048 号 GL 涡旋 C 远场解析：把 C(r) 的远场 1/r^2 逼近与 delta(r) 的解析式对住。

判据（先于实现）：
J1 B(r)=(1-C)r^2 的远场平台均值（r in [8,20]）与解析 R^2/3 之比在 [0.5,2]。
J2 平台稳定性：B 在 r in [8,20] 的标准差/均值 < 0.1。
J3 窗口 M=5/7/9：J1 全过。
J4 恒真对照：psi=1 无涡旋，B 全零，J1 比值约 0，应 FAIL。
J5 delta 与 C 的解析系数同源：B_plateau/(2*A_fit) 在 [0.9,1.1]
   （A_fit 由 delta 曲线独立拟合；1-C=(1-delta)^2 的远场一阶给 B 约 2A）。
J6 网格 L=80/120：B_plateau 差 < 0.1。

对象：复用第 2042 号 GL 方程 -lap(psi)+lam*(|psi|^2-1)*psi=0 的 L=120 涡旋解，
相位 alpha=arg psi，窗口 5x5 默认；径向 bin 宽 1。
本脚本为模型内判据级；解析式为远场展开（R/r<<1）。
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
    psi = np.tanh(r) * np.exp(1j * theta)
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


def radial_bins(delta, C, R, rmax=30, w=1.0):
    rs, ds, cs = [], [], []
    for k in range(int(rmax / w)):
        m = (R >= k * w) & (R < (k + 1) * w)
        if m.any():
            rs.append((k + 0.5) * w)
            ds.append(delta[m].mean())
            cs.append(C[m].mean())
    return np.array(rs), np.array(ds), np.array(cs)


def fit_power(r, d, lo=8, hi=20):
    m = (r >= lo) & (r <= hi) & (d > 1e-6)
    p, logA = np.polyfit(np.log(r[m]), np.log(d[m]), 1)
    return float(p), float(np.exp(logA))


def plateau_B(r, C, lo=8, hi=20):
    m = (r >= lo) & (r <= hi)
    B = (1 - C[m]) * r[m] ** 2
    return float(B.mean()), float(B.std() / max(B.mean(), 1e-12))


def main():
    print("=== J1/J2/J5 M=5 ===")
    X, Y, psi = relax_gl(120)
    R = np.sqrt(X ** 2 + Y ** 2)
    delta, C = readings(psi, 5)
    r, d, c = radial_bins(delta, C, R)
    p, A = fit_power(r, d)
    B, rel = plateau_B(r, c)
    Rwin = 5 // 2
    ratio1 = B / (Rwin ** 2 / 3)
    j1 = 0.5 <= ratio1 <= 2.0
    j2 = rel < 0.1
    ratio5 = B / (2 * A)
    j5 = 0.9 <= ratio5 <= 1.1
    print(f"delta 斜率 p={p:.3f}，A={A:.4f}")
    print(f"B_plateau={B:.4f}（相对散布 {rel*100:.1f}%）；R^2/3={Rwin**2/3:.4f}，比={ratio1:.3f}")
    print(f"B/(2A)={ratio5:.3f}")
    print(f"J1 {'PASS' if j1 else 'FAIL'} | J2 {'PASS' if j2 else 'FAIL'} | J5 {'PASS' if j5 else 'FAIL'}")

    print("\n=== J3 窗口多档 ===")
    j3 = True
    for M in (5, 7, 9):
        dk, Ck = readings(psi, M)
        rk, dkb, ckb = radial_bins(dk, Ck, R)
        Bk, relk = plateau_B(rk, ckb)
        ratio = Bk / ((M // 2) ** 2 / 3)
        ok = (0.5 <= ratio <= 2.0) and (relk < 0.1)
        j3 &= ok
        print(f"M={M}: B={Bk:.4f} R^2/3={(M//2)**2/3:.4f} 比={ratio:.3f} 散布={relk*100:.1f}% -> {'PASS' if ok else 'FAIL'}")

    print("\n=== J4 恒真对照 ===")
    d0, C0 = readings(np.ones_like(psi), 5)
    r0, d0b, c0b = radial_bins(d0, C0, R)
    B0, _ = plateau_B(r0, c0b)
    ratio0 = B0 / (Rwin ** 2 / 3)
    j4_fail = ratio0 < 0.1
    print(f"无涡旋 B={B0:.2e} 比={ratio0:.2e} -> {'FAIL（预期）' if j4_fail else 'PASS（异常）'}")

    print("\n=== J6 网格 ===")
    Xk, Yk, pk = relax_gl(80)
    Rk = np.sqrt(Xk ** 2 + Yk ** 2)
    dk, Ck = readings(pk, 5)
    rk, dkb, ckb = radial_bins(dk, Ck, Rk)
    Bk, _ = plateau_B(rk, ckb)
    j6 = abs(Bk - B) < 0.1
    print(f"L=80 B={Bk:.4f}（L=120 为 {B:.4f}），差={abs(Bk-B):.4f} -> {'PASS' if j6 else 'FAIL'}")

    print("\n=== 汇总 ===")
    resd = {"J1": j1, "J2": j2, "J3": j3, "J4": j4_fail, "J5": j5, "J6": j6}
    for k, v in resd.items():
        print(f"{k}: {'PASS' if v else 'FAIL'}")

    import os
    os.makedirs("验证脚本/images", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    axes[0].plot(r, c, "o-", label="C(r) 数值", color="#1a5fb4")
    axes[0].plot(r, 1 - Rwin ** 2 / (3 * r ** 2), "--", label="1-R^2/(3r^2)", color="#c2570f")
    axes[0].set_xlabel("r"); axes[0].set_ylabel("C"); axes[0].legend()
    axes[0].set_title("C 远场解析")
    axes[1].plot(r, (1 - c) * r ** 2, "o-", label="B=(1-C)r^2", color="#6b3fa0")
    axes[1].axhline(Rwin ** 2 / 3, ls="--", color="#c2570f", label="R^2/3")
    axes[1].set_xlabel("r"); axes[1].set_ylabel("B"); axes[1].legend()
    axes[1].set_title("B 平台")
    fig.tight_layout()
    fig.savefig("验证脚本/images/p2048_c_asymptotic.png", dpi=150)
    print("\n图已存：验证脚本/images/p2048_c_asymptotic.png")


if __name__ == "__main__":
    main()
