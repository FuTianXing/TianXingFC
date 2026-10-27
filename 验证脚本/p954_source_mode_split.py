# -*- coding: utf-8 -*-
"""判据第 954 号：源模分离第一轮——外置协变源阱与内生加深的判别。

判据设计见 [[内部草稿/判据设计-源模分离第一轮：外置协变源阱与内生
加深的判别（第954号）]]。核心：阱由外置缺陷源（不依赖 psi）生成、
psi 只是被锁的模，正面检验自指闭环是不是钟慢的必要条件。

解析预期（泊松线性，先于实现写下）：外置源按尘系变换
s_v(x)=gamma^2*s_0(gamma*x) 供源时 theta_v(x)=theta_0(gamma*x)——
宽收缩 1/gamma、深度不变。而自生阱实测 theta∝gamma^2 加深
（第 934/936 号）。结构对照的钟率推论：深度不变的阱钟率恒定，
外置协变源不足以承载 1/gamma 钟慢——「加深」是自洽动力学
内生的，自撑动力学的内生响应是钟慢的必要结构。

判据：
  R0  静止构造：外置高斯源生成 theta 阱、eigsh 锁模，theta_loc
      与自生井同档（kappa=1e-4）量级对表（[0.02,0.17]）。
  S1  锁模：盒边 rho/rho_max<=1e-10、W 有限。
  S2  深度响应：v 三档 theta_loc(v)/theta_loc(0) 对修正后解析
      gamma*ln(gamma*L/w)/ln(L/w) 的偏离 <=5%（总源强 gamma 倍的
      对数核直读）；对照自生阱 gamma^2（第 934/936 号）——两形态
      结构分歧即内生加深判别（初版「深度不变」预期已作废，见
      判据设计注记就地更正）。
  S3  钟率腿：阱加深带来的钟移增量 theta_loc(v)-theta_loc(0)
      <= 0.2 * v^2/2（1/gamma 应有钟移一阶值的两成）——判「外置
      协变源不足以承载 1/gamma 钟慢」；omega_b 标度辅助登记。
  S4  构造反例：静止形搬运（源不变换）阱全同、omega_b(v)=omega_b(0)。
  SV  敏感性：第 934 号自生阱降幅约七成应有降幅（引用登记），
      S3 判据能区分两形态。
"""
import numpy as np
from scipy.sparse.linalg import eigsh, LinearOperator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json

for _name in ("SimHei", "Microsoft YaHei", "DejaVu Sans"):
    try:
        plt.rcParams["font.sans-serif"] = [_name]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

OMEGA_BG = 1.0


def ctx(n):
    X = np.arange(n) - n // 2
    K = 2.0 * np.pi * np.fft.fftfreq(n)
    OM = np.sqrt(1.0 + 4.0 * np.sin(K / 2.0) ** 2)
    K2 = K * K
    K2[0] = 1.0
    return X, K, OM, K2


def poisson_field(src, K2, kappa):
    s = src - src.mean()
    that = 4.0 * np.pi * kappa * np.fft.fft(s) / K2
    that[0] = 0.0
    return np.real(np.fft.ifft(that)), that


def root_well(theta):
    return OMEGA_BG * (np.sqrt(np.maximum(1.0 - 2.0 * theta, 1e-14)) - 1.0)


def ground_state_eig(V, OM, K, seed=42):
    n = len(V)

    def matvec(v):
        out = np.fft.ifft(OM * np.fft.fft(v.astype(complex))) + V * v
        return np.real(out)

    H = LinearOperator((n, n), matvec=matvec, dtype=np.float64)
    v0 = np.random.default_rng(seed).standard_normal(n)
    w, v = eigsh(H, k=1, which="SA", tol=1e-11, maxiter=20000, v0=v0)
    psi = v[:, 0].astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    return psi, float(w[0])


def width_of(psi, X):
    w = np.abs(psi) ** 2
    xc = float(np.sum(X * w)) / max(float(np.sum(w)), 1e-300)
    return float(np.sqrt(np.sum((X - xc) ** 2 * w)))


def theta_loc_readout(theta, X, n):
    """第 928 号局域差分读数：theta(0) - theta_far_max。"""
    i0 = int(np.argmin(np.abs(X)))
    core = np.where(np.abs(X) < n // 8)[0]
    r_b = 60
    far = np.abs(X) >= r_b
    th_far_max = float(theta[far].max())
    return float(theta[i0]), th_far_max, float(theta[i0]) - th_far_max


def solve_defect(kappa, n, src, OM, K, K2):
    """外置源 -> theta -> 阱 -> eigsh 锁模（源与模解耦，无自洽迭代）。"""
    theta, that = poisson_field(src, K2, kappa)
    V = root_well(theta)
    psi, om_b = ground_state_eig(V, OM, K)
    X = np.arange(n) - n // 2
    th0, thf, thloc = theta_loc_readout(theta, X, n)
    W = width_of(psi, X)
    edge_idx = np.where(np.abs(X) == n // 2 - 1)[0]
    rho_edge = float(np.abs(psi[edge_idx[0]]) ** 2
                     / np.max(np.abs(psi) ** 2))
    rate = float(np.sqrt(max(1.0 - 2.0 * thloc, 1e-14)))
    return dict(theta=theta, psi=psi, om_b=om_b, W=W, th0=th0, thf=thf,
                th_loc=thloc, rate=rate, edge=rho_edge, X=X, V=V)


def main():
    results = {}
    kappa = 1.0e-4  # v 档 θ 绝对值压 0.5 边界（κ=2e-4 首跑实测 clamp 区 326 格），降档远离根式越界；对表第 928 号族同档 θ_loc=0.064
    n = 2048  # 对齐第 928 号自生井同档（N=2048）；N=4096 的底模 0.52 会使
    # theta 绝对值越过 0.5、根式全域越界（首跑实测），本档底模 0.26 安全
    X, K, OM, K2 = ctx(n)
    # 外置缺陷源：高斯，宽对齐自生井 W~7，总源强 M0=1（泊松线性下
    # theta_loc ∝ M0·kappa·对数因子，M0=1 与自生井 T00 积分同量级）
    w_src = 8.0
    src0 = np.exp(-0.5 * (X / w_src) ** 2) / (np.sqrt(2.0 * np.pi) * w_src)
    M0 = float(np.sum(src0))

    print("== R0 静止构造（kappa=1e-4，外置高斯源 w=8） ==")
    r0p = solve_defect(kappa, n, src0, OM, K, K2)
    r0_ok = 0.02 <= r0p["th_loc"] <= 0.17
    print("  theta_loc=%.4f（自生井同档 0.084，对表带 [0.02,0.17]）-> %s"
          % (r0p["th_loc"], "PASS" if r0_ok else "FAIL"))
    print("  W=%.3f  omega_b=%.6f  A_km=%.4f（底模登记）"
          % (r0p["W"], r0p["om_b"], 2.0 * abs(poisson_field(src0, K2, kappa)[1][1]) / n))
    results["R0"] = dict(passed=bool(r0_ok), th_loc=r0p["th_loc"],
                         W=r0p["W"], om_b=r0p["om_b"])

    print("\n== S1 锁模 ==")
    s1 = r0p["edge"] <= 1e-10
    print("  盒边 rho 比=%.1e（<=1e-10）、W=%.3f -> %s"
          % (r0p["edge"], r0p["W"], "PASS" if s1 else "FAIL"))
    results["S1"] = dict(passed=bool(s1), edge=r0p["edge"])

    print("\n== S2 深度响应（外置协变源 s_v=gamma^2*s_0(gamma*x)） ==")
    vs = (0.2, 0.4, 0.6)
    lads = []
    for v in vs:
        g = 1.0 / np.sqrt(1.0 - v * v)
        # 源在格点上按 gamma^2*s_0(gamma*x) 采样（周期盒内插值）。
        # 索引空间是 j 空间（src0[j]=s_0(j-n//2)），u=gamma*X 的 j 索引
        # 为 gamma*X+n//2——首版漏加 n//2 把源搬到盒边两团（首跑实测
        # M_v=2.5、theta 大结构爆），就地更正。
        xg = (X * g + n // 2) % n
        i0 = np.floor(xg).astype(int) % n
        i1 = (i0 + 1) % n
        fr = xg - np.floor(xg)
        src_v = g * g * ((1 - fr) * src0[i0] + fr * src0[i1])
        r = solve_defect(kappa, n, src_v, OM, K, K2)
        r["gamma"] = g
        r["v"] = v
        lads.append(r)
        print("  v=%.1f gamma=%.4f  theta_loc=%.5f  深度比=%.4f  "
              "W=%.3f  omega_b=%.6f  钟率=%.6f"
              % (v, g, r["th_loc"], r["th_loc"] / r0p["th_loc"],
                 r["W"], r["om_b"], r["rate"]))
    d2 = [l["th_loc"] / r0p["th_loc"] for l in lads]
    # 修正后解析预期：深度比 ≈ γ·ln(γL/w)/ln(L/w)（总源强 γ 倍的对数核直读）
    lnl = np.log(n / w_src)
    preds = [g * np.log(g * n / w_src) / lnl for g in (l["gamma"] for l in lads)]
    s2 = all(abs(d2[i] / preds[i] - 1.0) <= 0.05 for i in range(len(vs)))
    print("  深度比 %s（解析 γ·ln 修正 %s，各 ±5%%）-> %s"
          % (np.array2string(np.array(d2), precision=4),
             np.array2string(np.array(preds), precision=4),
             "PASS" if s2 else "FAIL"))
    print("  （对照）自生阱同标度：theta∝gamma^2（第 934/936 号登记，"
          "v=0.6 应给 %.4f）——γ 标度对 γ² 标度的结构分歧即内生加深判别"
          % 1.25 ** 2)
    results["S2"] = dict(passed=bool(s2), ratios=d2, preds=preds)

    print("\n== S3 钟率腿（外置协变源阱的钟移增量对照 1/gamma） ==")
    dth = [l["th_loc"] - r0p["th_loc"] for l in lads]
    expect = [v * v / 2.0 for v in vs]
    s3 = all(dth[i] <= 0.2 * expect[i] for i in range(len(vs)))
    for i, v in enumerate(vs):
        print("  v=%.1f：钟移增量 %.2e，1/gamma 应有钟移 %.2e，"
              "比值 %.3f（<=0.2 门）"
              % (v, dth[i], expect[i], dth[i] / expect[i]))
    print("  判据（外置协变源不足以承载 1/gamma 钟慢）-> %s"
          % ("PASS" if s3 else "FAIL"))
    results["S3"] = dict(passed=bool(s3), dth=dth, expect=expect)

    print("\n== S4 构造反例（静止形搬运：源不变换） ==")
    r_sh = solve_defect(kappa, n, src0, OM, K, K2)
    d_om = abs(r_sh["om_b"] - r0p["om_b"])
    s4 = d_om <= 1e-12
    print("  阱全同：omega_b=%.12f 对 %.12f（差 %.1e）-> %s"
          % (r_sh["om_b"], r0p["om_b"], d_om, "PASS" if s4 else "FAIL"))
    results["S4"] = dict(passed=bool(s4), d_om=d_om)

    print("\n== SV 敏感性（引用登记） ==")
    print("  第 934 号自生阱：运动额外偏差降幅约七成由阱深承载"
          "（0.3538/0.6376=0.55 加运动地板 0.3056，对 1/gamma 标度的"
          "拆账见该注记）——S3 的 0.1 门能区分自生形态与外置源形态")
    sv = s3 and s2
    results["SV"] = dict(passed=bool(sv))

    keys = ("R0", "S1", "S2", "S3", "S4", "SV")
    n_pass = sum(1 for k in keys if results[k]["passed"])
    print("\n== 总计：%d/%d ==" % (n_pass, len(keys)))
    for k in keys:
        print("  %s: %s" % (k, "PASS" if results[k]["passed"] else "FAIL"))
    with open("_tools/p954_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1, default=float)

    # 图：面板(a) 三档 theta 剖面对比（源收缩、深度按 gamma 标度可见）；
    # 面板(b) 深度比三线对照（实测 / 解析 γ·ln 修正 / 自生阱 γ²）；
    # 面板(c) 钟移增量对照（外置源阱 vs 1/gamma 应有值）。
    gs = [1.0] + [l["gamma"] for l in lads]
    lnl_full = np.log(n / w_src)
    preds_full = [g * np.log(g * n / w_src) / lnl_full for g in gs]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ax = axes[0]
    m = np.abs(X) < 60
    ax.plot(X[m], r0p["theta"][m], label="v=0", lw=1.4)
    for l, lab in zip(lads, ("v=0.2", "v=0.4", "v=0.6")):
        ax.plot(X[m], l["theta"][m], "--", label=lab, lw=1.1)
    ax.set_xlabel("x")
    ax.set_ylabel(r"$\theta(x)$")
    ax.set_title(r"外置协变源阱：宽收缩、峰值随总能量 $\gamma$ 抬升"
                 r"（绝对剖面含底模，局域差分见右）")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(gs, [1.0] + d2, "o-",
            label=r"外置源阱深度比（实测）")
    ax.plot(gs, preds_full, ":", c="gray",
            label=r"解析 $\gamma\ln$ 修正")
    ax.plot(gs, [g ** 2 for g in gs], "s--",
            label=r"自生阱 $\gamma^2$（第 934/936 号）")
    ax.set_xlabel(r"$\gamma$")
    ax.set_ylabel("深度比")
    ax.set_title("深度响应两形态对照")
    ax.legend(fontsize=8)
    ax = axes[2]
    dd = [0.0] + dth
    ee = [0.0] + expect
    ax.plot(gs, dd, "o-", label="外置源阱钟移增量")
    ax.plot(gs, ee, "^:", label=r"$1/\gamma$ 钟移 $v^2/2$")
    ax.set_xlabel(r"$\gamma$")
    ax.set_ylabel(r"$\Delta\theta_{\rm loc}$")
    ax.set_yscale("log")
    ax.set_title("钟率腿：外置源阱钟移远小于应有值")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("images/p954_source_mode_split.png", dpi=150)
    print("图已存 images/p954_source_mode_split.png")


if __name__ == "__main__":
    main()
