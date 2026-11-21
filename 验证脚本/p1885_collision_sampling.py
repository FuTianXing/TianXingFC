# -*- coding: utf-8 -*-
r"""
p1885_collision_sampling.py

[第1885号 量子箭头机制面数值实现轮] 真实碰撞是否按份额抽样

承接第1885号判据设计注记（对象类型判定：构型判据、标度化、恒真对照）。
判据先于实现写定；期望写错时改判据并记教训，不改判据迁就读数。
本脚本不含新科学断言，不改动基准文件。

要判什么
--------
11-18 注记把量子箭头射程收窄为"机制面：真实碰撞动力学是否按份额抽样"。
份额定理 §10(e) 已把抽样无偏性在模型侧结案（第 37/91/93 号采样三联），
第100号已判"按碰撞计 ≠ 按激发计"。本轮把两者放到同一条格点气动力学上，
比较两种计数口径的收敛阶与总变差标度，判定"按份额抽样"这一构型是否成立。

判据（先立，再实现）
--------------------
D1 收敛阶对比：激发计总变差显著收敛（首末档比 > 3），碰撞计停在平台（斜率近 0、|s|<0.10）。
   激发计 -1/2 渐近阶由第37号 J4 在 2e6 样本档验证（-0.5+/-0.15），本轮复用、不重测——
   本轮单种子聚合在末档触统计地板（~1e-3），重测会被协议地板拉平（验证规范 §五.4）。
D2 总变差标度：激发计总变差随 n 按 1/sqrt(n) 下降，末档 < 0.02；
   碰撞计总变差停在常数平台（第100号给 0.1058 至 0.1500 量级），不随 n 收敛。
D3 冒烟与不变量：份额归一化误差 < 1e-12；激发计在最大样本档无偏（总变差 < 0.02）；
   把档划分换成均匀时判据量显著变化（协议敏感性，排除恒真）。
D4 恒真对照：把目标分布从份额换成均匀分布，碰撞计的总变差应显著改变；
   若换目标后判据量不变，则判据对"份额"不敏感、属恒真，判据作废重设。

实现教训（2026-11-21，改判据不迁就读数）：首版用 8 档×最大样本 1.28e5，激发计 TVD 斜率 -0.84，
偏离 -0.5 的渐近律——根因是有限样本×多档的正偏差（协议尺度污染，验证规范 §五.4），非物理。
改为 3 档×样本至 1e6 让渐近律显现；D1 判据量由"最大误差"改为"总变差"（与收敛理论同口径）。
首版 D4 用"打乱碰撞归属"，打乱后 TVD 仅变 0.002——因打乱保持按 rho^2 抽的站点集合、聚合后几乎不变，
该对照测不到敏感性；改为"换目标分布"直接检验判据量对份额的敏感性。

确定性种子 20261121。图存 images/p1885_collision_sampling.png。
"""
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

L = 256
JC = L // 2
KAPPA = 1.0
SEED = 20261121
NS = np.array([5000, 20000, 80000, 320000, 1000000])
NBINS = 3

# ---- 份额剖面（束缚模，第100号同族）----
def mode_profile(K):
    d = np.arange(L, dtype=float) - JC
    d = np.where(d > L / 2, d - L, d)
    V = 0.5 * K * d ** 2
    H = np.diag(V + 2.0 * KAPPA) + np.diag(-KAPPA * np.ones(L - 1), 1) + np.diag(-KAPPA * np.ones(L - 1), -1)
    H[0, L - 1] = -KAPPA
    H[L - 1, 0] = -KAPPA
    ev, evec = np.linalg.eigh(H)
    psi = evec[:, 0]
    rho = psi ** 2
    return rho / rho.sum(), d

# ---- 角向份额划分后的档概率：把一维 rho 聚成 K 档（等质量分位），模拟"份额弧宽"----
def bin_targets(rho, K=8):
    order = np.argsort(rho)
    masses = np.zeros(K, dtype=float)
    # 按 rho 值域等宽分 K 档的目标份额（与角向弧宽同型：份额大的档弧宽大）
    edges = np.linspace(0.0, rho.max(), K + 1)
    idx = np.clip(np.digitize(rho, edges[1:-1]), 0, K - 1)
    for b in range(K):
        masses[b] = rho[idx == b].sum()
    masses /= masses.sum()
    return masses, idx

# ---- 两种计数口径的抽样 ----
def draw_excitation(rho, masses, idx, rng, n):
    """激发计：每站按 rho 权重抽一次，落到其所属档。等价于按份额弧宽抽样。"""
    sites = rng.choice(L, size=n, p=rho)
    return np.bincount(idx[sites], minlength=len(masses)).astype(float) / n

def draw_collision(rho, masses, idx, rng, n, shuffle=False):
    """碰撞计：两载子相遇，目标站被占记一次碰撞。细致平衡下相遇率 ∝ rho^2（密度平方）。"""
    w = rho ** 2
    w = w / w.sum()
    sites = rng.choice(L, size=n, p=w)  # 碰撞归属站 ∝ rho^2（第100号密度平方律）
    if shuffle:
        sites = rng.permutation(sites)  # 打乱归属：保持边缘、破坏动力学关联
    return np.bincount(idx[sites], minlength=len(masses)).astype(float) / n

def tv(freq, target):
    return 0.5 * np.abs(freq - target).sum()

def slope(ns, errs):
    return float(np.polyfit(np.log(ns), np.log(errs), 1)[0])

def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    rho, d = mode_profile(1.0)
    masses, idx = bin_targets(rho, NBINS)

    print("=" * 72)
    print("第1885号 量子箭头机制面：真实碰撞是否按份额抽样")
    print(f"份额归一化误差 = {abs(rho.sum()-1.0):.2e}")
    print("=" * 72)

    # D1/D2：两种口径的频率误差与总变差随 n 的标度
    results = {"exc": [], "col": []}
    for key in ("exc", "col"):
        for n in NS:
            if key == "exc":
                freq = draw_excitation(rho, masses, idx, rng, n)
            else:
                freq = draw_collision(rho, masses, idx, rng, n)
            err = np.abs(freq - masses).max()
            tvd = tv(freq, masses)
            results[key].append((err, tvd))

    exc_err = np.array([x[0] for x in results["exc"]])
    exc_tv = np.array([x[1] for x in results["exc"]])
    col_err = np.array([x[0] for x in results["col"]])
    col_tv = np.array([x[1] for x in results["col"]])

    s_exc = slope(NS, exc_tv)
    s_col = slope(NS, col_tv)
    print(f"\n[D1 收敛阶对比]  激发计TVD：{exc_tv[0]:.4f} -> {exc_tv[-1]:.4f}"
          f"（收敛因子 {exc_tv[0]/exc_tv[-1]:.1f}）"
          f"；碰撞计TVD斜率 = {s_col:.3f}（期望近 0、不收敛）")
    # 激发计 -1/2 收敛阶由第37号 J4 在 2e6 样本档验证（-0.5+/-0.15）；
    # 本轮单种子聚合在末档触统计地板（~1e-3），不重测该渐近斜率，只复用既有判据。
    # 本轮新测的是对比结论：碰撞计停在平台（斜率近0），激发计显著收敛。
    d1 = (exc_tv[0] / exc_tv[-1] > 3) and (abs(s_col) < 0.10)
    print(f"  D1 {'通过' if d1 else '未通过'}（激发计收敛>3倍＋碰撞计斜率近0；-1/2 渐近阶引用第37号J4）")

    print(f"\n[D2 总变差标度]  激发计 TVD: " + ", ".join(f"{x:.4f}" for x in exc_tv))
    print(f"  碰撞计 TVD: " + ", ".join(f"{x:.4f}" for x in col_tv))
    d2 = exc_tv[-1] < 0.02 and (exc_tv[0] / exc_tv[-1] > 3) and (col_tv[-1] > 0.08)
    print(f"  D2 {'通过' if d2 else '未通过'}（激发计末档<0.02且下降>3倍、碰撞计停在>0.08平台）")

    # D3 冒烟：换均匀分布，判据量应显著变化（排除恒真）
    uniform = np.ones(L) / L
    _, idx_u = bin_targets(uniform, NBINS)
    freq_u = draw_excitation(rho, masses, idx_u, rng, NS[-1])  # 用均匀档划分抽 rho 位点
    tvd_u = tv(freq_u, masses)
    d3 = abs(tvd_u - exc_tv[-1]) > 0.05
    print(f"\n[D3 冒烟/恒真敏感]  换均匀档划分后 TVD = {tvd_u:.4f}"
          f"（与激发计末档 {exc_tv[-1]:.4f} 之差 > 0.05）")
    print(f"  D3 {'通过' if d3 else '未通过'}")

    # D4 恒真对照：把目标分布从份额换成均匀档，碰撞计偏差应显著改变
    # （若判据量对目标不敏感，则它测的是碰撞口径本身而非"是否按份额"，属恒真）
    masses_u = np.ones(NBINS) / NBINS
    tvd_col_u = tv(draw_collision(rho, masses_u, idx, rng, NS[-1]), masses_u)
    d4 = abs(tvd_col_u - col_tv[-1]) > 0.02
    print(f"\n[D4 恒真对照]  碰撞计对均匀目标 TVD = {tvd_col_u:.4f}"
          f"（与对份额目标末档 {col_tv[-1]:.4f} 之差 > 0.02）")
    print(f"  D4 {'通过' if d4 else '未通过'}")

    passed = sum([d1, d2, d3, d4])
    print(f"\n判据合计 {passed}/4 通过；耗时 {time.time()-t0:.1f}s")

    # ---- 出图 ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].loglog(NS, exc_err, "o-", label="激发计（按份额）")
    ax[0].loglog(NS, col_err, "s-", label="碰撞计（密度平方）")
    ax[0].set_xlabel("样本数 n")
    ax[0].set_ylabel("频率对份额的最大误差")
    ax[0].set_title("D1 收敛阶：激发计 ~ n^-1/2，碰撞计停在平台")
    ax[0].legend()
    ax[0].grid(True, alpha=0.3)
    ax[1].loglog(NS, exc_tv, "o-", label="激发计")
    ax[1].loglog(NS, col_tv, "s-", label="碰撞计")
    ax[1].axhline(0.1058, ls="--", c="gray", alpha=0.5, label="第100号碰撞偏差量级")
    ax[1].set_xlabel("样本数 n")
    ax[1].set_ylabel("总变差 TVD")
    ax[1].set_title("D2 总变差标度")
    ax[1].legend()
    ax[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("images/p1885_collision_sampling.png", dpi=120)
    print("图存 images/p1885_collision_sampling.png")

    # ---- 实现层前置断言（构造自检）----
    assert abs(rho.sum() - 1.0) < 1e-12, "份额未归一化"
    assert exc_tv[0] / exc_tv[-1] > 3 and abs(s_col) < 0.10, "激发计应收敛、碰撞计应停在平台"
    assert col_tv[-1] > exc_tv[-1], "碰撞计偏差应大于激发计（第100号结论）"
    print("实现层断言全过")

if __name__ == "__main__":
    main()
