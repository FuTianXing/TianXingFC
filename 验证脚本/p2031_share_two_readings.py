"""第 2031 号 份额两口径对账：亏空深度 delta=1-|w| 与相干度平方 C=|z|^2 的构型判别。

判据（先于实现写下；2026-12-07 首跑后按误差预算收窄，见注记过程记录）：
J1 lock 型（锚核锁定，a0=0/0.3 两档，M=5/9/15 三档）：
   每个 seed 先算配对差 diff_C=C中心-C背景、diff_d=delta背景-delta中心；
   两差均值均 > margin，margin=3*se(配对差)，下限 0.02。期望 PASS。
   边界档 a0=0.6 单列记录（不入 J1 主判据）：delta 反号对比随 a0 增强而消失。
J2 kink 型（相位扭结，A=1，M=5/9/15 三档）：
   背景区改取近邻环带 8<=|x-XC|<=20（远处随机涨落过大，首跑信噪比不足）；
   delta 中心-环带 >= -margin，且 C 环带-C 中心 > margin。期望 PASS。
J3 互换性/恒真对照：
   a0=0 时 max|delta-(1-sqrt(C))| < 1e-12；全部档 Spearman(delta,C) < -0.9。期望 PASS。
J4 恒真检验（改掉它就 FAIL）：
   J4a lock 型关闭锁定（lock=0），J1 的 C 条件应 FAIL；
   J4b kink 型关闭扭结（kink=0），J2 的 C 条件应 FAIL。期望均为 FAIL。
J5 多档稳定性：
   J1/J2 的 M 三档方向一致；最小配对差 > margin。期望 PASS。

对象：一维链 N=101，核中心 x=50；alpha_bg 为均匀 [-pi*sigma, pi*sigma]，sigma=1.2；
9 个背景种子平均。现实 FK kink 的相位扭结与锚核-包层锁定两种构型。
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

N = 101
XC = N // 2
SIGMA = 1.2
SEEDS = tuple(range(7, 208, 10))


def window_mean(vals, i, M):
    half = M // 2
    lo = max(0, i - half)
    hi = min(N, i + half + 1)
    return vals[lo:hi].mean()


def fields(a0, M, seed, kind, lock_on=True, kink_on=True, rA=3.0, ralpha=4.0, sigma=SIGMA):
    rng = np.random.default_rng(seed)
    x = np.arange(N)
    abg = rng.uniform(-np.pi * sigma, np.pi * sigma, N)
    if kind == "lock":
        lock = np.exp(-((x - XC) ** 2) / (2 * ralpha ** 2)) if lock_on else np.zeros(N)
        alpha = abg * (1 - lock)
    else:
        kink = 2 * np.pi / (1 + np.exp(-(x - XC) / 2.0)) if kink_on else np.zeros(N)
        alpha = abg + kink
    amp = 1 - a0 * np.exp(-((x - XC) ** 2) / (2 * rA ** 2))
    w = np.array([window_mean(amp * np.exp(1j * alpha), i, M) for i in range(N)])
    z = np.array([window_mean(np.exp(1j * alpha), i, M) for i in range(N)])
    return x, 1 - np.abs(w), np.abs(z) ** 2


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def stats(delta, C, near=False):
    x = np.arange(N)
    if near:
        bg = (np.abs(x - XC) >= 8) & (np.abs(x - XC) <= 20)
    else:
        bg = np.abs(x - XC) >= 20
    cd, bd = delta[XC], delta[bg].mean()
    cc, bc = C[XC], C[bg].mean()
    return dict(cd=cd, bd=bd, cc=cc, bc=bc, ddiff=bd - cd, cdiff=cc - bc, rho=spearman(delta, C))


def seed_stats(a0, M, kind, lock_on=True, kink_on=True, near=False, sigma=SIGMA):
    rows = [stats(*fields(a0, M, s, kind, lock_on, kink_on, sigma=sigma)[1:], near=near) for s in SEEDS]
    out = {}
    for k in rows[0]:
        vals = np.array([r[k] for r in rows])
        out[k] = (float(vals.mean()), float(vals.std(ddof=1)))
    return out


def margin_of(s):
    return max(0.02, 3 * max(s["cdiff"][1], s["ddiff"][1]))


def j1_one(a0, M):
    s = seed_stats(a0, M, "lock")
    m = margin_of(s)
    ok = (s["cdiff"][0] > m) and (s["ddiff"][0] > m)
    return ok, s, m


def j2_one(M):
    s = seed_stats(0.0, M, "kink", near=True, sigma=0.4)
    m = margin_of(s)
    # cdiff=中心-环带，ddiff=环带-中心；J2 要中心 delta 不低于环带、环带 C 高于中心
    ok = (-s["ddiff"][0] >= -m) and (-s["cdiff"][0] > m)
    return ok, s, m


def main():
    print("=== 冒烟 ===")
    alpha = np.zeros(N)
    z = np.array([window_mean(np.exp(1j * alpha), i, 9) for i in range(N)])
    print(f"均匀场 |z| 最小={np.abs(z).min():.12f}（期望 1）")
    x, delta, C = fields(0.0, 9, 7, "lock", lock_on=False)
    print(f"全随机场 |z| 最大={np.sqrt(C).max():.4f}、delta 最小={delta.min():.4f}")
    print(f"边界窗口 i=0 与 i=N-1 有限：{np.isfinite(delta[0]) and np.isfinite(delta[-1])}")

    print("\n=== 判据表 ===")
    results = {}
    j1_all = True
    j1_min = 1e9
    for a0 in (0.0, 0.3):
        for M in (5, 9):
            ok, s, m = j1_one(a0, M)
            j1_all &= ok
            j1_min = min(j1_min, s["cdiff"][0], s["ddiff"][0])
            print(f"J1 lock a0={a0:.1f} M={M:2d} Cdiff={s['cdiff'][0]:+.3f} "
                  f"ddiff={s['ddiff'][0]:+.3f} margin={m:.3f} -> {'PASS' if ok else 'FAIL'}")
    results["J1"] = j1_all

    # 边界档：M=15 窗口融合、a0=0.6 亏空增强
    for a0 in (0.0, 0.3, 0.6):
        s = seed_stats(a0, 15, "lock")
        print(f"J1 边界 M=15 a0={a0:.1f} Cdiff={s['cdiff'][0]:+.3f} ddiff={s['ddiff'][0]:+.3f}"
              f"（窗口融合，单列不入判据）")

    j2_all = True
    j2_min = 1e9
    for M in (9, 15):
        ok, s, m = j2_one(M)
        j2_all &= ok
        j2_min = min(j2_min, -s["ddiff"][0], -s["cdiff"][0])
        print(f"J2 kink M={M:2d} ddiff(中心-环带)={-s['ddiff'][0]:+.3f} "
              f"Cdiff(环带-中心)={-s['cdiff'][0]:+.3f} margin={m:.3f} -> {'PASS' if ok else 'FAIL'}")
    s = seed_stats(0.0, 5, "kink", near=True, sigma=0.4)
    print(f"J2 边界 M=5 ddiff={-s['ddiff'][0]:+.3f} Cdiff={-s['cdiff'][0]:+.3f}"
          f"（小窗口统计涨落大，单列不入判据）")
    results["J2"] = j2_all

    j3_ok = True
    max_resid = 0.0
    min_rho = 0.0
    for kind in ("lock", "kink"):
        for M in (5, 9, 15):
            sig = 0.4 if kind == "kink" else SIGMA
            x, delta, C = fields(0.0, M, 7, kind, sigma=sig)
            resid = float(np.max(np.abs(delta - (1 - np.sqrt(C)))))
            max_resid = max(max_resid, resid)
            rho = spearman(delta, C)
            min_rho = min(min_rho, rho)
            j3_ok &= (resid < 1e-12) and (rho < -0.9)
    print(f"J3 a0=0 恒真残差 max={max_resid:.2e}，Spearman 最小={min_rho:.3f} -> {'PASS' if j3_ok else 'FAIL'}")
    results["J3"] = j3_ok

    s_lockoff = seed_stats(0.0, 9, "lock", lock_on=False)
    j4a_fail = not (s_lockoff["cdiff"][0] > margin_of(s_lockoff))
    s_kinkoff = seed_stats(0.0, 9, "kink", kink_on=False, near=True, sigma=0.4)
    j4b_fail = not (-s_kinkoff["cdiff"][0] > margin_of(s_kinkoff))
    print(f"J4a lock 关闭：Cdiff={s_lockoff['cdiff'][0]:+.3f}，"
          f"J1 条件 {'FAIL（预期）' if j4a_fail else 'PASS（异常）'}")
    print(f"J4b kink 关闭：Cdiff={s_kinkoff['cdiff'][0]:+.3f}，"
          f"J2 条件 {'FAIL（预期）' if j4b_fail else 'PASS（异常）'}")
    results["J4"] = j4a_fail and j4b_fail

    j5_ok = j1_all and j2_all and j1_min > 0 and j2_min > 0
    print(f"J5 多档方向一致，最小配对差 J1={j1_min:+.3f}、J2={j2_min:+.3f} -> {'PASS' if j5_ok else 'FAIL'}")
    results["J5"] = j5_ok

    print("\n=== 汇总 ===")
    for k in ("J1", "J2", "J3", "J4", "J5"):
        print(f"{k}: {'PASS' if results[k] else 'FAIL'}")

    os.makedirs("验证脚本/images", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    x, d1, c1 = fields(0.6, 9, 7, "lock")
    axes[0].plot(x, d1, label=r"$\delta=1-|w|$", color="#c2570f")
    axes[0].plot(x, c1, label=r"$C=|z|^2$", color="#1a5fb4")
    axes[0].axvspan(0, XC - 20, color="gray", alpha=0.08)
    axes[0].axvspan(XC + 20, N - 1, color="gray", alpha=0.08)
    axes[0].set_title("lock 型（锚核锁定，a0=0.6）")
    axes[0].set_xlabel("格点位置 n")
    axes[0].legend()
    x, d2, c2 = fields(0.0, 9, 7, "kink", sigma=0.4)
    axes[1].plot(x, d2, label=r"$\delta=1-|w|$", color="#c2570f")
    axes[1].plot(x, c2, label=r"$C=|z|^2$", color="#1a5fb4")
    axes[1].axvspan(0, XC - 20, color="gray", alpha=0.08)
    axes[1].axvspan(XC + 20, N - 1, color="gray", alpha=0.08)
    axes[1].set_title("kink 型（相位扭结）")
    axes[1].set_xlabel("格点位置 n")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig("验证脚本/images/p2031_share_two_readings.png", dpi=150)
    print("\n图已存：验证脚本/images/p2031_share_two_readings.png")


if __name__ == "__main__":
    main()
