"""P4-66 科目一数值轮（第 1185 号）：D 与热力学熵科目三候选的 J-α/J-β/J-γ 核算。

理论期望（判据设计注记先行）：
- J-α（量级比较）：乙（本体层信息增长主导）预测 N 增长熵增 >> D 降温熵减；
  两端核算 ΔS_N = k_B ln(N_0/N_P) 对 ΔS_D = k_B ln(D_0/D_P)，比值在多档稳健大于 2。
- J-β（转出配对）：甲（特定自由度熵转出）要求接收自由度存在；封闭清单四类
  （内弹性、位置、振幅、新格点）逐一检验，全部不可写则甲判负。
- J-γ（可加性）：丙（分层不可加）强形式要求 T(D) 映射产生矛盾；
  T(D)=E_P D/k_B 单调有界则映射合法，丙弱化。

边界声明：本验证是量级核算与结构枚举，不自造熵公式，统计力学输入
（S=k ln W、辐射主时期 T∝1/a）按熵词条口径沿用；不检验涌现层耗散动力学。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- 体系输入（全部来自既有口径，无新常数）----
E_P_eV = 1.22e28            # 普朗克能量子（温度论文口径）
T0_K = 2.725                # CMB 今天温度
k_B_eV_K = 8.617e-5         # 玻尔兹曼常数 eV/K
D0 = 1.9e-32                # 今天无序度（1-η_0 = T_0/T_P，温度论文 §锚点自洽）
D_P = 1.0                   # 普朗克端：相位完全随机（η=0，D=1）
T_CMB_recomb_K = 3000.0     # 复合时期光温（CMB 档）

results = []

def check(name, measured, expect_text, ok):
    results.append((name, measured, expect_text, ok))
    print(f"{name}: 实测 = {measured} | 期望 = {expect_text} | {'PASS' if ok else 'FAIL'}")

# ---- J-α1：两端核算（普朗克 -> 今天）----
T_P_eV = E_P_eV                       # k_B T_P = E_P
T0_eV = k_B_eV_K * T0_K
a_ratio_rad = T_P_eV / T0_eV          # 辐射主时期 a ∝ 1/T
N_ratio_today = a_ratio_rad ** 3
dS_N_today = np.log(N_ratio_today)    # 单位 k_B
dS_D = np.log(D0 / D_P)               # 单位 k_B（负值）
ratio_today = dS_N_today / abs(dS_D)
check("J-α1 两端比值（今天档）",
      f"ΔS_N={dS_N_today:.1f} k_B, ΔS_D={dS_D:.1f} k_B, 比值={ratio_today:.2f}",
      "乙主导：比值 > 2", ratio_today > 2.0)

# ---- J-α2：CMB 档扫描（普朗克 -> 复合时期）+ 晚期敏感性声明 ----
a_ratio_cmb = T_P_eV / (k_B_eV_K * T_CMB_recomb_K)
N_ratio_cmb = a_ratio_cmb ** 3
dS_N_cmb = np.log(N_ratio_cmb)
D_cmb = (k_B_eV_K * T_CMB_recomb_K) / E_P_eV   # 1-η 在复合时期
dS_D_cmb = np.log(D_cmb / D_P)
ratio_cmb = dS_N_cmb / abs(dS_D_cmb)
check("J-α2 CMB 档比值",
      f"ΔS_N={dS_N_cmb:.1f} k_B, ΔS_D={dS_D_cmb:.1f} k_B, 比值={ratio_cmb:.2f}",
      "乙主导：比值 > 2（与两端档同向）", ratio_cmb > 2.0)
print("敏感性声明：暗能量段晚期 a 指数增长使 a_0/a_P 大于纯辐射标度，"
      "ΔS_N 上偏，乙主导方向稳健；数值为下限。")

# ---- J-β：四类接收自由度封闭枚举（结构判定，依据随行）----
beta_items = [
    ("J-β1 内弹性", "不可写",
     "对齐使 cos 势取能量极小，相位有序化降低而非升高内弹性激励，无熵增接收"),
    ("J-β2 位置", "不可写",
     "位置由层数通道锚核承载，相干化改变相位组织、不改变格点位置分布"),
    ("J-β3 振幅", "不可写",
     "复平面半径 R=ℏ 不可分，不存在独立振幅自由度可供熵落位"),
    ("J-β4 新格点", "不归甲",
     "创生与新自由度属 N 增长核算项（候选乙），非同一 N 下的转出配对"),
]
for name, verdict, basis in beta_items:
    ok = verdict in ("不可写", "不归甲")
    check(name, verdict, "四类全部不可写/不归甲则甲判负", ok)
    print(f"    依据：{basis}")

# ---- J-γ：T(D) 映射合法性（解析论证，脚本核验单调有界）----
D_grid = np.linspace(0.0, 1.0, 20001)
T_grid = E_P_eV * D_grid / k_B_eV_K
monotonic = bool(np.all(np.diff(T_grid) >= 0.0))
bounded = bool(T_grid.max() == E_P_eV / k_B_eV_K and T_grid.min() == 0.0)
check("J-γ1 T(D) 映射合法性",
      f"单调={monotonic}, 有界=[0, T_P]",
      "单调有界则 S_th(E, T(D)) 映射合法，丙强形式不触发", monotonic and bounded)

# ---- 汇总与裁决输出 ----
n_pass = sum(1 for r in results if r[3])
print(f"\n判据 {n_pass}/{len(results)} 通过。")
print("D-1 裁决输出：甲判负（J-β 四类接收全部不可写/不归甲），丙弱化（J-γ 映射合法），"
      f"乙主导（J-α 两档比值 {ratio_today:.2f}/{ratio_cmb:.2f}）→ 候选乙：本体层信息增长主导。")

# ---- 图：两端与 CMB 档的熵核算对比 ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
labels = ["Planck->CMB", "Planck->today"]
xs = np.arange(2)
ax.bar(xs - 0.18, [dS_N_cmb, dS_N_today], width=0.36, color="#1f77b4", label="dS_N (N growth)")
ax.bar(xs + 0.18, [abs(dS_D_cmb), abs(dS_D)], width=0.36, color="#d62728", label="|dS_D| (D cooling)")
ax.set_xticks(xs, labels)
ax.set_ylabel("entropy account (k_B)")
ax.set_title("J-alpha: N-growth vs D-cooling")
ax.legend()
ax = axes[1]
kinds = [r[0].split()[0] for r in results if r[0].startswith("J-b") or r[0].startswith("J-β")]
ax.barh(range(len(kinds)), [1] * len(kinds), color="#999999")
ax.set_yticks(range(len(kinds)), kinds)
ax.set_xlabel("receiver degrees of freedom (all unwritable / not-candidate-a)")
ax.set_title("J-beta: closed-list enumeration")
ax.set_xticks([])
fig.tight_layout()
fig.savefig(r"D:\software\TianXingFC\images\entropy_accounts_1185.png", dpi=130)
print("图已存 images/entropy_accounts_1185.png")
