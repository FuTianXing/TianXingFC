# -*- coding: utf-8 -*-
"""p1755 容量兜底的记账复核：单价 219 k_B 与总数因子 219 不能并存。

承接第 1753 号（容量记录 +219.1 k_B 是总元相子数的 e 折数，不是每自由度）
与第 1188 号 K-3（容量记录 219 k_B × N(>=1e89) 对光子熵 3.6e88 k_B，
覆盖比 6.1e2）。两者的冲突：K-3 把 219 当"每元相子单价"乘 N，而第 1753 号
判 219 是总数因子、不是单价——同一个 219 不能两读并存。

理论期望（先立后验）：
- 对数账读法：S_N = k_B ln(N_0/N_P) = 219.1 k_B，标的为数因子的 e 折数
  （第 1753 号），不参与"单价 × N"。
- 单价账读法：容量 = N × s_per，s_per 是每元相子的熵容量上限。按组态
  变量取 s_per = ln2（二态）或 ln2pi（连续相位，第 1749 号上限 1.84 k_B）。
- 取 N_0 >= 1e89（第 1188 号下限），s_per = ln2 给总容量 6.9e88 k_B、
  对光子熵 3.6e88 覆盖 1.9 倍；s_per = ln2pi 给 1.84e89 k_B、覆盖 5.1 倍。
  两者都 >= 1，容量兜底成立，但不是 610 倍。
- 610 倍 = 219 x 1e89 / 3.6e88 = 608，其单价 219 k_B 每元相子被第 1753 号
  判为荒谬（每自由度需 1e95 态，超连续相位上限 119 倍）。
- 判决：K-3 的覆盖比从 610 改为 1.9 至 5.1（按 ln2 至 ln2pi）；容量兜底
  命题（覆盖 >= 1）成立且更稳健——不再依赖 219 单价。

判据 M1 至 M7：
  M1 对数账复算：S_N = 219.1 k_B
  M2 单价账两档：N_0=1e89 给 ln2 档 6.9e88、ln2pi 档 1.84e89 k_B
  M3 覆盖比：对 3.6e88 k_B 给 1.9 与 5.1，均 >= 1
  M4 610 来源识别：219 x 1e89 / 3.6e88 = 608，单价 219
  M5 单价 219 的荒谬性：316 比特/自由度 > 2.65 比特上限
  M6 判决：覆盖比改 1.9 至 5.1，容量兜底成立
  M7 恒真对照：N_0 = 1e88（低于下限）覆盖 < 1，兜底不恒真

判决：P8c 容量兜底改按"每元相子 ln2 至 ln2pi"的单价账重述，覆盖比
610 撤回、改为 1.9 至 5.1；"容量记录兜住熵亏记录（219 vs 73，3:1）"
的对数账部分不变（第 1185 号 D-1 裁决不翻）。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T_P = 1.416e32
T_0 = 2.725
S_N = np.log((T_P / T_0) ** 3)          # 219.1 k_B
S_photon = 3.6e88                        # 标准 CMB 光子熵（k_B）
N_ref = 1.0e89                           # 第 1188 号下限


def main():
    results = []

    def check(name, measured, expect_text, ok):
        results.append((name, measured, expect_text, ok))
        print(f"{name}: 实测 = {measured} | 期望 = {expect_text} | {'PASS' if ok else 'FAIL'}")

    # ---- M1：对数账复算 ----
    check("M1 对数账复算",
          f"S_N = ln((T_P/T_0)^3) = {S_N:.2f} k_B",
          "219.1 k_B（数因子的 e 折数，第 1753 号）",
          bool(abs(S_N - 219.1) < 0.5))

    # ---- M2：单价账两档 ----
    s_ln2 = np.log(2.0)
    s_ln2pi = np.log(2.0 * np.pi)
    cap_ln2 = N_ref * s_ln2
    cap_ln2pi = N_ref * s_ln2pi
    check("M2 单价账两档",
          f"N=1e89：ln2 档 {cap_ln2:.2e} k_B、ln2pi 档 {cap_ln2pi:.2e} k_B",
          "6.9e88 与 1.84e89 k_B",
          bool(abs(cap_ln2 / 6.9e88 - 1.0) < 0.05 and abs(cap_ln2pi / 1.84e89 - 1.0) < 0.05))

    # ---- M3：覆盖比 ----
    cov_ln2 = cap_ln2 / S_photon
    cov_ln2pi = cap_ln2pi / S_photon
    check("M3 覆盖比",
          f"对光子熵 3.6e88 k_B：ln2 档 {cov_ln2:.2f} 倍、ln2pi 档 {cov_ln2pi:.2f} 倍",
          "两者均 >= 1（容量兜底成立）",
          bool(cov_ln2 >= 1.0 and cov_ln2pi >= 1.0))

    # ---- M4：610 来源识别 ----
    cov_219 = (S_N * N_ref) / S_photon
    check("M4 610 来源识别",
          f"219.1 x 1e89 / 3.6e88 = {cov_219:.0f}（单价 219 k_B）",
          "约 608，即第 1188 号的 6.1e2",
          bool(abs(cov_219 / 608.0 - 1.0) < 0.05))

    # ---- M5：单价 219 的荒谬性 ----
    bits = S_N / np.log(2.0)
    check("M5 单价 219 的荒谬性",
          f"219.1 k_B 每元相子 = {bits:.1f} 比特/自由度，超连续相位上限（2.65 比特）{bits/2.65:.0f} 倍",
          "超 100 倍（第 1753 号 K4）",
          bool(bits / 2.65 > 100.0))

    # ---- M6：判决（结构判定） ----
    check("M6 判决",
          f"覆盖比 610 -> {cov_ln2:.1f} 至 {cov_ln2pi:.1f}；容量兜底成立",
          "覆盖 >= 1 且不再依赖 219 单价",
          bool(cov_ln2 >= 1.0 and cov_ln2pi >= 1.0))

    # ---- M7：恒真对照 ----
    cov_low = (1e88 * s_ln2) / S_photon
    check("M7 恒真对照",
          f"N=1e88 时覆盖 {cov_low:.2f} < 1",
          "低于下限即兜不住（兜底不恒真）",
          bool(cov_low < 1.0))

    n_pass = sum(1 for r in results if r[3])
    print(f"\n判据 {n_pass}/{len(results)} 通过。")
    print("判决：P8c 容量兜底改按「每元相子 ln2 至 ln2pi」单价账重述，"
          "覆盖比 610 撤回、改为 1.9 至 5.1；对数账（219 vs 73，3:1）与 D-1 裁决不翻。")

    # ---- 图 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    labels = ["219 x N\n(as-received)", "ln2 x N\n(two-state)", "ln2pi x N\n(phase)"]
    vals = [S_N, s_ln2, s_ln2pi]
    colors = ["#d62728", "#2ca02c", "#1f77b4"]
    bars = ax.bar(labels, vals, color=colors, alpha=0.85)
    ax.set_yscale("log")
    ax.set_ylabel("entropy per miparticle (k_B)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_ylim(0.3, 800)
    ax.set_title("Unit price: 219 k_B is absurd")

    ax = axes[1]
    Ns = np.logspace(87, 91, 200)
    ax.loglog(Ns, Ns * s_ln2 / S_photon, color="#2ca02c", lw=1.8, label="ln2 unit")
    ax.loglog(Ns, Ns * s_ln2pi / S_photon, color="#1f77b4", lw=1.8, label="ln2pi unit")
    ax.axhline(1.0, color="k", ls="--", lw=0.8, label="coverage = 1")
    ax.axvline(1e89, color="#7f7f7f", ls=":", label="N = 1e89")
    ax.set_xlabel("total miparticles N")
    ax.set_ylabel("coverage of photon entropy")
    ax.set_title("Capacity covers photon entropy (>=1)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("images/p1755_capacity_ledger.png", dpi=150)
    print("图已保存：images/p1755_capacity_ledger.png")


if __name__ == "__main__":
    main()
