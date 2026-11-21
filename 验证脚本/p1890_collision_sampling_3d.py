# -*- coding: utf-8 -*-
r"""
p1890_collision_sampling_3d.py

[第1890号 第1885号方法三维推广] 格点气按份额抽样的维度无关性

以 p1885 为骨架：draw_excitation/draw_collision/tv/slope 四函数沿用，
只把份额剖面从一维束缚模换成三维各向同性谐振子解析基态 rho ∝ exp(-K r^2)
（构造性展示，非实测剖面），L -> L^3 周期边界，碰撞归属率 w ∝ rho^2 同律。
判据先于实现写定；期望写错时改判据并记教训，不改判据迁就读数。

要判什么
--------
第1885号在一维判明"激发计按份额收敛、碰撞计停密度平方平台"，射程限一维。
本轮判定该判据结构是否维度无关：维度改变平台数值（rho 剖面变了），
不改变"激发收敛/碰撞平台/二者不等"的判据结构。第100号"按碰撞计≠按激发计"跨维稳健。

判据（第1890号设计注记，先立）
------------------------------
D1 收敛阶对比：激发计 TVD 显著收敛（首末档比 >3）、碰撞计斜率近 0（|s|<0.10）；
   -1/2 渐近阶引用第37号J4，本轮不重测（末档触统计地板）。
D2 总变差标度：激发计末档 <0.02；碰撞计停在 >0.08 平台且大于激发计末档。
  平台数值记录为重测量，不作维度无关断言。
D3 冒烟/恒真敏感：归一化 <1e-12；换均匀档划分 TVD 变化 >0.05。
D4 恒真对照：碰撞计对均匀目标 TVD 变化 >0.02（不得用打乱归属，第1885号教训）。
D5 维度无关性：1D 与 3D 的 D1/D2 判定方向一致（收敛/平台/大小关系）；
  1D 基准取第1885号实测（激发 0.0039->0.0009、碰撞平台约0.21）。

确定性种子 20261121。图存 images/p1890_collision_sampling_3d.png。
"""
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

L = 32                      # 每轴格点数，L^3 = 32768 站
K = 0.5                     # 谐振子曲率（解析高斯基态宽度）
SEED = 20261121
NS = np.array([5000, 20000, 80000, 320000, 1000000])
NBINS = 3
# 1D 基准（第1885号脚本实测），用于 D5 跨维方向对比
REF_1D_EXC = (0.0039, 0.0009)
REF_1D_COL_PLATFORM = 0.21

def mode_profile_3d(L, K):
    """三维各向同性谐振子解析基态 rho ∝ exp(-K r^2)，周期边界最小像。"""
    ax = np.arange(L, dtype=float)
    d = ax - L / 2
    d = np.where(d > L / 2, d - L, d)
    X, Y, Z = np.meshgrid(d, d, d, indexing="ij")
    r2 = X ** 2 + Y ** 2 + Z ** 2
    rho = np.exp(-K * r2)
    return (rho / rho.sum()).ravel()

def bin_targets(rho, K=3):
    edges = np.linspace(0.0, rho.max(), K + 1)
    idx = np.clip(np.digitize(rho, edges[1:-1]), 0, K - 1)
    masses = np.array([rho[idx == b].sum() for b in range(K)], dtype=float)
    masses /= masses.sum()
    return masses, idx

def draw_excitation(rho, masses, idx, rng, n):
    sites = rng.choice(len(rho), size=n, p=rho)
    return np.bincount(idx[sites], minlength=len(masses)).astype(float) / n

def draw_collision(rho, masses, idx, rng, n, target=None):
    """碰撞计：归属率 ∝ rho^2（密度平方）；target 为对比目标分布（D4 换均匀）。"""
    w = rho ** 2
    w = w / w.sum()
    sites = rng.choice(len(rho), size=n, p=w)
    return np.bincount(idx[sites], minlength=len(masses)).astype(float) / n

def tv(freq, target):
    return 0.5 * np.abs(freq - target).sum()

def slope(ns, errs):
    return float(np.polyfit(np.log(ns), np.log(errs), 1)[0])

def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    rho = mode_profile_3d(L, K)
    masses, idx = bin_targets(rho, NBINS)
    print("=" * 72)
    print("第1890号 三维推广：格点气按份额抽样的维度无关性")
    print(f"站点数 L^3 = {len(rho)}；份额归一化误差 = {abs(rho.sum()-1.0):.2e}；档目标份额 = {np.round(masses,4)}")
    print("=" * 72)
    assert np.isfinite(rho).all() and abs(rho.sum() - 1.0) < 1e-12, "份额非法"

    exc_tv, col_tv = [], []
    for n in NS:
        exc_tv.append(tv(draw_excitation(rho, masses, idx, rng, n), masses))
        col_tv.append(tv(draw_collision(rho, masses, idx, rng, n), masses))
    exc_tv = np.array(exc_tv); col_tv = np.array(col_tv)
    s_col = slope(NS, col_tv)

    d1 = (exc_tv[0] / exc_tv[-1] > 3) and (abs(s_col) < 0.10)
    print(f"\n[D1 收敛阶对比] 激发计 TVD {exc_tv[0]:.4f} -> {exc_tv[-1]:.4f}（比 {exc_tv[0]/exc_tv[-1]:.1f}）"
          f"；碰撞计斜率 {s_col:.3f} -> {'通过' if d1 else '未通过'}")

    d2 = exc_tv[-1] < 0.02 and col_tv[-1] > 0.08 and col_tv[-1] > exc_tv[-1]
    print(f"[D2 总变差标度] 激发计末档 {exc_tv[-1]:.4f}；碰撞计平台 {col_tv[-1]:.4f}"
          f"（三维重测值，1D 基准 {REF_1D_COL_PLATFORM}）-> {'通过' if d2 else '未通过'}")

    uniform = np.ones(len(rho)) / len(rho)
    _, idx_u = bin_targets(uniform, NBINS)
    tvd_u = tv(draw_excitation(rho, masses, idx_u, rng, NS[-1]), masses)
    d3 = abs(tvd_u - exc_tv[-1]) > 0.05
    print(f"[D3 冒烟/恒真敏感] 换均匀档划分 TVD {tvd_u:.4f}（差 {abs(tvd_u-exc_tv[-1]):.4f}）-> {'通过' if d3 else '未通过'}")

    masses_u = np.ones(NBINS) / NBINS
    tvd_col_u = tv(draw_collision(rho, masses_u, idx, rng, NS[-1]), masses_u)
    d4 = abs(tvd_col_u - col_tv[-1]) > 0.02
    print(f"[D4 恒真对照] 碰撞计对均匀目标 TVD {tvd_col_u:.4f}（差 {abs(tvd_col_u-col_tv[-1]):.4f}）-> {'通过' if d4 else '未通过'}")

    # D5 跨维方向一致：1D 与 3D 的激发收敛、碰撞平台、平台>激发 三方向一致
    d5 = (REF_1D_EXC[0] > REF_1D_EXC[1]) and d1 and d2
    print(f"[D5 维度无关性] 1D(激发收敛、碰撞平台) 与 3D 判定方向{'一致 -> 通过' if d5 else '不一致 -> 未通过'}")

    passed = sum([d1, d2, d3, d4, d5])
    print(f"\n判据合计 {passed}/5 通过；耗时 {time.time()-t0:.1f}s")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].loglog(NS, exc_tv, "o-", label="激发计 3D（按份额）")
    ax[0].loglog(NS, col_tv, "s-", label="碰撞计 3D（密度平方）")
    ax[0].set_xlabel("样本数 n"); ax[0].set_ylabel("总变差 TVD")
    ax[0].set_title("D1/D2 三维：激发计收敛、碰撞计停平台")
    ax[0].legend(); ax[0].grid(True, alpha=0.3)
    ax[1].bar([0, 1], [REF_1D_COL_PLATFORM, col_tv[-1]], color=["gray", "steelblue"])
    ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["1D 平台（第1885号）", "3D 平台（本轮）"])
    ax[1].set_ylabel("碰撞计平台 TVD")
    ax[1].set_title("D5 维度无关：平台存在、数值随维数变")
    ax[1].grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig("images/p1890_collision_sampling_3d.png", dpi=120)
    print("图存 images/p1890_collision_sampling_3d.png")

    assert exc_tv[-1] < col_tv[-1], "碰撞计平台应大于激发计末档（第100号结论跨维）"
    assert np.isfinite(col_tv).all(), "判据量出现非有限值"
    print("实现层断言全过")

if __name__ == "__main__":
    main()
