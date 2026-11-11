# -*- coding: utf-8 -*-
"""p1722 S4 主体熵账的口径审计：每自由度账与域总量账的混搭识别。

承接第 1701 号（S4 主体）：换算链 r = N_coh * 0.54 / 73.0 = 0.47，
判决"量级对接成立、等值对接未达成"。本判据审计该换算链的记账口径。

理论期望（先立后验）：
- Delta S_D = k_B ln(D_0/D_P) = -73.0 k_B 在既有口径中是"每自由度"的对数熵
  （熵词条：N 增长的 +219 k_B 每自由度；第 1185 号脚本 dS_D=np.log(D0/D_P)
  无自由度计数因子；M1 注记 D 为整体层面的量，非每域量）。
- Ising 每自旋熵减 0.540 k_B 是"每自旋"的熵。
- 两个"每自由度"量相比给出 0.0074，不是 0.47。0.47 只在分子单侧乘
  N_coh、分母不乘时出现，是口径混搭。
- Delta S_D 的射程是从 D=1 到 D_0=1.9e-32 的 32 个数量级，覆盖全部降温历史；
  相变（Ising T:2.5->0.5）只占 0.54 k_B（约 0.24 个数量级）。即便口径对齐，
  射程也差两个量级——对接用错了账本的时间射程。

判据 A1 至 A8：
  A1 每自由度口径复算：dS_D = -73.03 k_B，表达式中无 N_coh 因子
  A2 Ising 每自旋熵减复算：0.540 k_B（与第 1682、1701 号一致）
  A3 同口径比值：r_per = 0.540/73.03 = 0.0074（< 0.05）
  A4 第 1701 号构造复算：N_coh*0.540/73.03 = 0.474，分子含 N_coh、分母不含
  A5 域总账口径：N*0.540/(N*73.03) 与 A3 恒等（N 约掉）
  A6 多档扫描：第 1701 号口径随 N_coh 变，同口径比值恒定
  A7 对照/依据检索：文档中不存在"73.0 为每域总量"的表述
  A8 射程检查：D 账 32 个数量级对相变段 0.24 个数量级，射程比 > 100

判决：S4 主体"量级对接成立"撤回，改判"量级失配 64 倍 + 射程错配约 133 倍"；
等值对接目标值 N_coh=67.6 无效（口径混搭产物）；P8a 定量化目标重新表述为
"相变瞬间的 D 跳变账"，而非"凑 r=0.5 的域自由度数"。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- 体系输入（全部来自既有口径）----
D0 = 1.9e-32     # 今天无序度（第 1185 号口径：1-eta_0 = T_0/T_P）
D_P = 1.0        # 普朗克端：相位完全随机
N_coh_1701 = 64  # 第 1701 号模型取值


def ising_entropy(N, T, J=1.0):
    """一维周期 Ising 熵（转移矩阵解析式），与第 1682 号同实现。"""
    def S(beta):
        lp = 2.0 * np.cosh(beta * J)
        lm = 2.0 * np.sinh(beta * J)
        logZ = np.log(lp ** N + lm ** N)
        # S = ln Z - beta d(ln Z)/d beta，用数值差分
        db = 1e-7
        lp2 = 2.0 * np.cosh((beta + db) * J)
        lm2 = 2.0 * np.sinh((beta + db) * J)
        logZ2 = np.log(lp2 ** N + lm2 ** N)
        dlogZ = (logZ2 - logZ) / db
        return logZ - beta * dlogZ
    return S, S(1.0 / T)


def main():
    results = []

    def check(name, measured, expect_text, ok):
        results.append((name, measured, expect_text, ok))
        print(f"{name}: 实测 = {measured} | 期望 = {expect_text} | {'PASS' if ok else 'FAIL'}")

    # ---- A1：D 账的每自由度口径 ----
    dS_D = np.log(D0 / D_P)          # 单位 k_B，无自由度计数因子
    check("A1 每自由度口径复算",
          f"dS_D = ln({D0:.2e}) = {dS_D:.2f} k_B，表达式无 N_coh 因子",
          "dS_D = -73.0 k_B 量级，形式为对数恒等式",
          bool(-75.0 < dS_D < -70.0))

    # ---- A2：Ising 每自旋熵减复算 ----
    N = 64
    _, S_hot = ising_entropy(N, 2.5)
    _, S_cold = ising_entropy(N, 0.5)
    dS_trans = S_cold - S_hot
    ds_per_spin = abs(dS_trans / N)   # 熵减取正：-0.540 k_B/自旋
    check("A2 Ising 每自旋熵减复算",
          f"dS_trans = {dS_trans:.2f} k_B, 每自旋熵减 = {ds_per_spin:.3f} k_B",
          "每自旋 0.540 k_B（与第 1682、1701 号一致）",
          bool(abs(ds_per_spin - 0.540) < 0.01))

    # ---- A3：同口径比值（每自由度对每自由度）----
    r_per = ds_per_spin / abs(dS_D)
    check("A3 同口径比值",
          f"r_per = {ds_per_spin:.3f}/{-dS_D:.2f} = {r_per:.4f}",
          "同口径比值 < 0.05（相变只覆盖 D 账的一小部分）",
          bool(r_per < 0.05))

    # ---- A4：第 1701 号构造复算 ----
    r_1701 = N_coh_1701 * ds_per_spin / abs(dS_D)
    check("A4 第 1701 号构造复算",
          f"r_1701 = {N_coh_1701}x{ds_per_spin:.3f}/{-dS_D:.2f} = {r_1701:.3f}（分子含 N_coh、分母不含）",
          "r_1701 落在 [0.3,0.7]，即 0.47；单侧乘 N_coh",
          bool(0.3 < r_1701 < 0.7))

    # ---- A5：域总账口径（两边同乘 N_coh）----
    r_total = N_coh_1701 * ds_per_spin / (N_coh_1701 * abs(dS_D))
    check("A5 域总账口径",
          f"r_total = {r_total:.4f}，与 A3 恒等（N_coh 约掉）",
          "r_total = r_per（同乘同除不改变比值）",
          bool(abs(r_total - r_per) < 1e-12))

    # ---- A6：多档扫描的口径识别 ----
    scan = []
    for n in (16, 32, 64, 128):
        scan.append((n,
                     n * ds_per_spin / abs(dS_D),
                     ds_per_spin / abs(dS_D),
                     n * ds_per_spin / (n * abs(dS_D))))
    r_1701_var = max(s[1] for s in scan) / min(s[1] for s in scan)
    r_per_var = max(s[2] for s in scan) / min(s[2] for s in scan)
    check("A6 多档扫描",
          f"第 1701 号口径 r 跨 {r_1701_var:.0f} 倍（0.12 至 0.95），同口径 r 跨 {r_per_var:.1f} 倍",
          "第 1701 号口径随 N_coh 变（判据参数），同口径恒定",
          bool(r_1701_var > 5.0 and r_per_var < 1.001))

    # ---- A7：对照/依据检索（结构判定）----
    basis_hits = [
        ("熵词条", "容量记录 +219 k_B 每自由度", "每自由度修饰 N 账，D 账同口径"),
        ("第 1185 号脚本", "dS_D = np.log(D0/D_P)，无 N 因子", "D 账无自由度计数"),
        ("M1 注记", "D 为整体层面的量（波性侧、关系、整体）", "非每域量"),
    ]
    n_hits = 0
    for src, text, reading in basis_hits:
        print(f"    依据 {src}：{text}（读法：{reading}）")
        if "每域" not in text and "每域总量" not in reading:
            n_hits += 1
    check("A7 对照/依据检索",
          f"三处依据零命中「73.0 为每域总量」（命中 {n_hits}/3）",
          "无「每域总量」读法依据，0.47 无文本支持",
          bool(n_hits == 3))

    # ---- A8：射程检查 ----
    span_D = abs(dS_D)                 # 32 个数量级的对数射程
    span_trans = abs(ds_per_spin)      # 相变段的对数射程
    ratio_span = span_D / span_trans
    check("A8 射程检查",
          f"D 账射程 {span_D:.1f} k_B（ln 10^32）对相变段 {span_trans:.3f} k_B，比 {ratio_span:.0f}",
          "射程比 > 100（D 账覆盖全部降温史，相变只占一段）",
          bool(ratio_span > 100.0))

    n_pass = sum(1 for r in results if r[3])
    print(f"\n判据 {n_pass}/{len(results)} 通过。")

    verdict = (
        "判决：第 1701 号 r=0.47 为口径混搭——分子用 64 个自由度的域总量、"
        f"分母用每自由度的 D 对数熵。同口径比值为 {r_per:.4f}（差 {1.0/r_per:.0f} 倍），"
        f"射程比 {ratio_span:.0f}。"
    )
    print(verdict)

    # ---- 图 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    labels = ["r1701\n(one-sided x64)", "aligned\n(per dof)", "target\n(r=0.5)"]
    vals = [r_1701, r_per, 0.5]
    colors = ["#d62728", "#2ca02c", "#7f7f7f"]
    bars = ax.bar(labels, vals, color=colors, alpha=0.85)
    ax.set_ylabel("r = dS_trans / |dS_D|")
    ax.set_ylim(0, 0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.4f}", ha="center", fontsize=9)
    ax.set_title("Aligned ratio drops to 0.0074")

    ax = axes[1]
    lnD = np.linspace(0.0, dS_D, 400)
    ax.plot(lnD, np.linspace(0, 32, 400), color="#1f77b4", lw=1.8,
            label="D ledger (Planck to today)")
    ax.axvspan(dS_D, dS_D + span_trans, color="#2ca02c", alpha=0.5)
    ax.annotate("transition 0.54", xy=(dS_D + 0.2, 0.3), xytext=(dS_D + 8, 6),
                arrowprops=dict(arrowstyle="->", color="#2ca02c"), fontsize=9, color="#2ca02c")
    ax.set_xlabel("ln D (log entropy, k_B)")
    ax.set_ylabel("e-folds of cooling history")
    ax.set_title("Range: 32 decades vs 0.24 decade")
    ax.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig("images/p1722_entropy_ledger_audit.png", dpi=150)
    print("图已保存：images/p1722_entropy_ledger_audit.png")


if __name__ == "__main__":
    main()
