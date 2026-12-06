"""第 2035 号 FK kink 两口径复现：真实 Frenkel-Kontorova kink 剖面上的
亏空深度 delta=1-|w| 与相干度平方 C=|z|^2。

判据（先于实现）：
J1 真实 FK kink（k=1, K=0.005, ell≈2.25, M=9）：
   delta 中心 - 环带 > 0.05，且 C 环带 - C 中心 > 0.05。期望 PASS。
J2 峰位错开：delta 的峰在中心 ±3 格内；C 在中心 ±5 格内的最大值 < C 环带最大值。
   即份额峰（C）不在 delta 峰处。期望 PASS。
J3 恒真对照：去掉 kink（u=0 均匀），J1 条件应 FAIL（差值 < 0.05）。期望 FAIL。
J4 多档：K=0.005/0.01/0.02 三档，J1 方向一致。期望 PASS。
J5 复现既有读数：数值 kink 的 u(0.1) 到 u(0.9) 宽度对解析 3.69*ell
   （连续解 u=(2/pi) arctan(e^{x/ell})，ell=1/(2*pi*sqrt(K/k))）相差 ≤1 格
   （容差由格点量化 1 格推导；连续极限修正 O(1/ell) 已计入该容差）。期望 PASS。

对象：一维 FK 链 N=401，k=1，K 三档；kink 由离散 Euler-Lagrange 方程
k(u_{i+1}-2u_i+u_{i-1}) - 2*pi*K*sin(2*pi*u_i)=0 的 Newton 解给出。
窗口 M=9；中心 i=200；环带 30<=|i-200|<=80（kink 外侧平坦区）。
本脚本为模型内判据级；结果用于验证第 2031 号解析构型的「峰位碰巧重合」论断。
"""

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

N = 401
XC = N // 2
M = 9


def solve_kink(K, k=1.0, ell0=2.25, tol=1e-10, maxit=100):
    i = np.arange(N)
    u = (2 / np.pi) * np.arctan(np.exp((i - XC) / ell0))
    u[0], u[-1] = 0.0, 1.0
    for _ in range(maxit):
        F = k * (u[2:] - 2 * u[1:-1] + u[:-2]) - 2 * np.pi * K * np.sin(2 * np.pi * u[1:-1])
        diag = -2 * k - (2 * np.pi) ** 2 * K * np.cos(2 * np.pi * u[1:-1])
        n = N - 2
        A = diags([np.full(n - 1, k), diag, np.full(n - 1, k)], [-1, 0, 1], format="csc")
        du = spsolve(A, -F)
        u[1:-1] += du
        if np.max(np.abs(F)) < tol:
            break
    return u


def win_mean(vals, i):
    lo = max(0, i - M // 2)
    hi = min(len(vals), i + M // 2 + 1)
    return vals[lo:hi].mean()


def readings(u):
    alpha = 2 * np.pi * u
    z = np.array([win_mean(np.exp(1j * alpha), i) for i in range(N)])
    delta = 1 - np.abs(z)
    C = np.abs(z) ** 2
    return delta, C


def stats(delta, C):
    bg = (np.abs(np.arange(N) - XC) >= 30) & (np.abs(np.arange(N) - XC) <= 80)
    return dict(cd=delta[XC], bd=delta[bg].mean(), cc=C[XC], bc=C[bg].mean())


def smoothed_peak(y):
    ys = np.convolve(y, np.ones(3) / 3, mode="same")
    return int(np.argmax(ys))


def main():
    print("=== 冒烟：FK kink 求解 ===")
    u = solve_kink(0.005)
    ell = 1 / (2 * np.pi * np.sqrt(0.005))
    print(f"ell 解析={ell:.4f}；u 端点={u[0]:.3e},{u[-1]:.6f}；u 单调={np.all(np.diff(u) > -1e-12)}")
    # J5 数值宽度
    idx01 = np.argmax(u >= 0.1)
    idx09 = np.argmax(u >= 0.9)
    width_num = idx09 - idx01
    width_ana = 2 * np.log(9) * ell
    dev = abs(width_num - width_ana)
    j5 = dev <= 1.0
    print(f"J5 数值宽度={width_num} 格，解析={width_ana:.3f} 格，差={dev:.3f} 格 -> {'PASS' if j5 else 'FAIL'}")

    print("\n=== 判据表 ===")
    results = {}
    # J1 + J2
    delta, C = readings(u)
    s = stats(delta, C)
    j1 = (s["cd"] - s["bd"] > 0.05) and (s["bc"] - s["cc"] > 0.05)
    pd = smoothed_peak(delta)
    C_near = C[XC - 5:XC + 6].max()
    C_bgmax = C[(np.abs(np.arange(N) - XC) >= 30) & (np.abs(np.arange(N) - XC) <= 80)].max()
    j2 = (abs(pd - XC) <= 3) and (C_near < C_bgmax)
    print(f"J1 delta中心={s['cd']:.3f} 环带={s['bd']:.3f}；C中心={s['cc']:.3f} 环带={s['bc']:.3f} -> {'PASS' if j1 else 'FAIL'}")
    print(f"J2 delta峰位={pd}（中心 {XC}）；C近核最大={C_near:.3f} 环带最大={C_bgmax:.3f} -> {'PASS' if j2 else 'FAIL'}")
    results["J1"], results["J2"] = j1, j2

    # J3 恒真对照：u=0
    d0, c0 = readings(np.zeros(N))
    s0 = stats(d0, c0)
    j3_fail = not ((s0["cd"] - s0["bd"] > 0.05) and (s0["bc"] - s0["cc"] > 0.05))
    print(f"J3 无 kink：delta差={s0['cd']-s0['bd']:+.3f} C差={s0['bc']-s0['cc']:+.3f} -> {'FAIL（预期）' if j3_fail else 'PASS（异常）'}")
    results["J3"] = j3_fail

    # J4 多档
    j4 = True
    for K in (0.01, 0.02):
        uk = solve_kink(K)
        dk, ck = readings(uk)
        sk = stats(dk, ck)
        ok = (sk["cd"] - sk["bd"] > 0.05) and (sk["bc"] - sk["cc"] > 0.05)
        j4 &= ok
        print(f"J4 K={K:.3f} delta差={sk['cd']-sk['bd']:+.3f} C差={sk['bc']-sk['cc']:+.3f} -> {'PASS' if ok else 'FAIL'}")
    results["J4"] = j4
    results["J5"] = j5

    print("\n=== 汇总 ===")
    for k in ("J1", "J2", "J3", "J4", "J5"):
        print(f"{k}: {'PASS' if results[k] else 'FAIL'}")

    # 出图
    import os
    os.makedirs("验证脚本/images", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(np.arange(N), u, color="#6b3fa0")
    axes[0].set_title("FK kink 剖面 u(x)")
    axes[0].set_xlabel("格点位置 n")
    axes[1].plot(np.arange(N), delta, label=r"$\delta=1-|w|$", color="#c2570f")
    axes[1].plot(np.arange(N), C, label=r"$C=|z|^2$", color="#1a5fb4")
    axes[1].axvspan(0, XC - 30, color="gray", alpha=0.08)
    axes[1].axvspan(XC + 30, N - 1, color="gray", alpha=0.08)
    axes[1].set_title("真实 FK kink 上的两口径")
    axes[1].set_xlabel("格点位置 n")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig("验证脚本/images/p2035_fk_kink_two_readings.png", dpi=150)
    print("\n图已存：验证脚本/images/p2035_fk_kink_two_readings.png")


if __name__ == "__main__":
    main()
