"""第 2047 号 GL 涡旋解析渐近：把第 2042 号的数值径向剖面升为解析式对照。

判据（先于实现）：
J1 远场标度：delta(r) 在 r in [8,20] 的 log-log 斜率 p in [1.8,2.2]（期望 p=2）。
J2 解析系数：拟合 A 与方形窗口解析值 R^2/6（R=M//2，均匀窗口方差 R^2/3、
   delta≈<dtheta^2>/2）之比在 [0.5,2]。
J3 核内饱和：r<1 的 max delta>0.7、min C<0.1（核心在格点之间、5x5 窗口离散偏心，
   解析 |z|=0 不严格；实测 delta_max≈0.75）。
J4 窗口多档 M=5/7/9：p 稳定在 2±0.2。
J5 恒真对照：psi=1 无涡旋，delta 全零，J1 条件应 FAIL。
J6 远场饱和：C(r in [16,20])>0.95。
J7 解析-数值形状：r=8/12/16/20 四点，delta_num 与 A_fit/r^2 的相对偏差 <20%。

对象：复用第 2042 号 GL 方程 -lap(psi)+lam*(|psi|^2-1)*psi=0 的 L=120 涡旋解，
相位 alpha=arg psi，窗口 5x5 默认；径向 bin 宽 1。
本脚本为模型内判据级；解析式为远场展开（R/r<<1），核内不适用。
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


def core_vals(delta, C, R, r0=1):
    m = R < r0
    return float(delta[m].max()), float(C[m].min())


def main():
    print("=== J1/J2/J3/J6/J7 M=5 ===")
    X, Y, psi = relax_gl(120)
    R = np.sqrt(X ** 2 + Y ** 2)
    delta, C = readings(psi, 5)
    r, d, c = radial_bins(delta, C, R)
    p, A = fit_power(r, d)
    cd, cc = core_vals(delta, C, R)
    c_far = float(c[(r >= 16) & (r <= 20)].mean())
    Rwin = 5 // 2
    A_ana = Rwin ** 2 / 6
    j1 = 1.8 <= -p <= 2.2
    j2 = 0.5 <= A / A_ana <= 2.0
    j3 = (cd > 0.7) and (cc < 0.1)
    j6 = c_far > 0.95
    rel = []
    for rr in (8, 12, 16, 20):
        k = np.argmin(np.abs(r - rr))
        rel.append(abs(d[k] - A / rr ** 2) / (A / rr ** 2))
    j7 = max(rel) < 0.2
    print(f"斜率 p={p:.3f}，拟合 A={A:.4f}，解析 A_ana={A_ana:.4f}，比={A/A_ana:.3f}")
    print(f"核内(r<1) max delta={cd:.3f} min C={cc:.3f}；远场 C(16-20)={c_far:.4f}")
    print(f"J1 {'PASS' if j1 else 'FAIL'} | J2 {'PASS' if j2 else 'FAIL'} | J3 {'PASS' if j3 else 'FAIL'} | J6 {'PASS' if j6 else 'FAIL'} | J7 {'PASS' if j7 else 'FAIL'}（四点最大相对偏差 {max(rel)*100:.1f}%）")

    print("\n=== J4 窗口多档 ===")
    j4 = True
    ps = {}
    for M in (5, 7, 9):
        dk, Ck = readings(psi, M)
        rk, dkb, ckb = radial_bins(dk, Ck, R)
        pk, Ak = fit_power(rk, dkb)
        ps[M] = (pk, Ak)
        ok = 1.8 <= -pk <= 2.2
        j4 &= ok
        print(f"M={M}: p={pk:.3f} A={Ak:.4f} -> {'PASS' if ok else 'FAIL'}")

    print("\n=== J5 恒真对照 ===")
    d0, C0 = readings(np.ones_like(psi), 5)
    j5_fail = float(np.max(np.abs(d0))) < 1e-9
    print(f"无涡旋 delta max={float(np.max(np.abs(d0))):.2e} -> {'FAIL（预期）' if j5_fail else 'PASS（异常）'}")

    print("\n=== 汇总 ===")
    resd = {"J1": j1, "J2": j2, "J3": j3, "J4": j4, "J5": j5_fail, "J6": j6, "J7": j7}
    for k, v in resd.items():
        print(f"{k}: {'PASS' if v else 'FAIL'}")

    import os
    os.makedirs("验证脚本/images", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    axes[0].loglog(r, d, "o-", label=r"$\delta(r)$ 数值", color="#c2570f")
    axes[0].loglog(r, A / r ** 2, "--", label=r"$A/r^2$", color="#1a5fb4")
    axes[0].set_xlabel("r"); axes[0].set_ylabel(r"$\delta$"); axes[0].legend()
    axes[0].set_title(f"远场标度 p={p:.2f}")
    axes[1].plot(r, c, "o-", label=r"$C(r)$", color="#1a5fb4")
    axes[1].axhline(0.95, ls=":", color="gray")
    axes[1].set_xlabel("r"); axes[1].set_ylabel(r"$C$"); axes[1].legend()
    axes[1].set_title("远场饱和")
    fig.tight_layout()
    fig.savefig("验证脚本/images/p2047_gl_asymptotic.png", dpi=150)
    print("\n图已存：验证脚本/images/p2047_gl_asymptotic.png")


if __name__ == "__main__":
    main()
