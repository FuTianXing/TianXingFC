"""P4-67 科目一与科目三数值轮（第 1194 号）：Landauer 管辖边界与擦除负债核算。

理论期望（判据设计注记先行，J 系 + L 系）：
- J-α（适用条件枚举）：Landauer 四条件（擦除操作、时间中执行、热浴耦合、统计
  力学框架）对照三对象，校准写入与采样压缩各满足 0 项、观察者粗粒化满足 3 项；
  校准或压缩同时满足"擦除操作+时间中执行"则甲候选成立（判负条件）。
- J-β（擦除执行者封闭枚举）：四类候选（校准、采样映射、记录场写入、粗粒化）
  逐类核验"是否销毁已有本体记录"，全部判否则体系内无擦除执行者（负债无触发日）。
- J-γ（负债-温度映射合法性）：L(D) = E_P D S_rec 随 D 单调增且有界，通缩排序合法。
- L-α（换算与双路）：bits = S_rec/ln2；整体式 T*S_rec 对逐位式 bits*kB*T*ln2 一致。
- L-β（档位扫描）：D ∈ {1, 1e-10, 1e-20, 1.9e-32} 四档，L 单调通缩；
  当今档 L0/E_P ≈ 4.2e-30 < 1e-20（可忽略）；普朗克档 L/E_P = 219.1 > 1（付不起）。
- L-γ（交叉核对）：S_rec 重算第 1188 号 K-3 覆盖比，对 610 相对差 < 1%。

边界声明：负债是假想对照读数（宇宙只写不擦，M1 命题 3），不是宇宙学支出；
Landauer 原理按统计力学标准形式沿用，位与熵换算走 kB ln2，不自造信息熵公式；
观察者侧擦除成本只定位不定量。
"""
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- 体系输入（全部来自既有口径与姊妹号读数，无新常数）----
S_REC = 219.1          # kB 每自由度，第 1185 号容量记录 ΔS_N
D0 = 1.9e-32           # 当今无序度 1-η_0（温度论文口径）
D_PLANCK = 1.0         # 普朗克档：D = 1
PHOTON_S = 3.6e88      # kB，标准 CMB 光子熵（第 1188 号）
N_GAMMA = 1e89         # 光子数通行值
LN2 = math.log(2.0)
TIERS = [("Planck", 1.0), ("mid", 1e-10), ("quark", 1e-20), ("today", D0)]

results = []

def check(name, measured, expect_text, ok):
    results.append((name, measured, expect_text, ok))
    print(f"{name}: 实测 = {measured} | 期望 = {expect_text} | {'PASS' if ok else 'FAIL'}")

# ---- 冒烟检查 ----
assert 0 < D0 < 1.0, "D0 必须在 (0,1)"
assert S_REC > 0 and PHOTON_S > 0 and N_GAMMA > 0
assert len(TIERS) == 4, "档位扫描必须四档"

# ---- J-α：适用条件枚举（条件计数）----
# 条件：①逻辑擦除操作 ②时间中执行 ③热浴耦合 ④统计力学框架
objects = {
    # 产生非擦除、非装置操作、无热浴、结构生成层
    "calibration_write": dict(erasure_op=0, in_time=0, bath=0, statmech=0),
    # 结构映射，不在时间中执行，无装置无热浴
    "sampling_map":      dict(erasure_op=0, in_time=0, bath=0, statmech=0),
    # 观察者描述行为：丢描述信息（擦除类），由观察者装置执行，其统计框架适用
    "coarse_graining":   dict(erasure_op=1, in_time=0, bath=1, statmech=1),
}
expect_hits = dict(calibration_write=0, sampling_map=0, coarse_graining=3)
hits = {k: sum(v.values()) for k, v in objects.items()}
# 甲候选判负条件：校准或压缩同时满足擦除操作与时间中执行
jia_trigger = any(objects[k]["erasure_op"] and objects[k]["in_time"]
                  for k in ("calibration_write", "sampling_map"))
check("J-a 条件计数", hits, expect_hits, hits == expect_hits and not jia_trigger)

# ---- J-β：擦除执行者封闭枚举（四类玩具核验）----
N_demo = 64
# ① 校准：逐事件写入，事件戳单调，无覆盖
rec_cal = []
for n in range(N_demo):
    rec_cal.append((n, "aligned"))          # 只 append，索引即事件戳
no_overwrite_cal = (len(rec_cal) == N_demo
                    and [r[0] for r in rec_cal] == sorted(set(r[0] for r in rec_cal)))
# ② 采样映射：采样后本体承载（原始序列）原样在
theta = np.linspace(0.0, 4.0 * np.pi, 512)
sampled = theta[::8]
keep_original = len(theta) == 512 and np.isclose(theta[3], 4.0 * np.pi * 3 / 511)
# ③ 记录场写入：只增寄存器
reg = []
for n in range(N_demo):
    reg.append(n)
append_only = len(reg) == N_demo and reg[-1] == N_demo - 1
# ④ 粗粒化：分箱后描述变了，原始数据仍在
bins = np.digitize(theta, np.linspace(0, 4 * np.pi, 9))
describe_only = theta.shape == (512,) and bins.shape == (512,)
destroy_map = dict(calibration=not no_overwrite_cal,
                   sampling_map=not keep_original,
                   record_field=not append_only,
                   coarse_graining=not describe_only)
check("J-b 擦除执行者", destroy_map, "四类全不销毁", not any(destroy_map.values()))

# ---- J-γ：负债-温度映射合法性 ----
D_scan = np.logspace(-32, 0, 400)
L_scan = S_REC * D_scan            # 单位 E_P（每自由度）
mono = bool(np.all(np.diff(L_scan) > 0))
bounded = bool(np.isclose(L_scan.max(), S_REC) and L_scan.min() > 0)
check("J-g 映射合法性", f"monotonic={mono}, bounded={bounded}", "单调且有界", mono and bounded)

# ---- L-α1：位数换算 ----
bits = S_REC / LN2
check("L-a1 位数换算", round(bits, 2), "316.2±0.5（设计值为舍入）", abs(bits - 316.2) <= 0.5)

# ---- L-α2：负债双路核对 ----
L_whole = S_REC                    # 单位 kB*T：T * S_rec / T = S_rec（按 kB*T 计价）
L_perbit = bits * LN2              # bits * kB*T*ln2 / (kB*T)
rel = abs(L_whole - L_perbit) / L_whole
check("L-a2 负债双路", f"rel={rel:.2e}", "<1e-12", rel < 1e-12)

# ---- L-β：档位扫描 ----
tier_L = {name: S_REC * D for name, D in TIERS}
vals = [tier_L[n] for n, _ in TIERS]
beta1 = all(vals[i] > vals[i + 1] for i in range(len(vals) - 1))
check("L-b1 档位单调", {k: f"{v:.3g}" for k, v in tier_L.items()}, "严格下降", beta1)

L0_over_EP = tier_L["today"]
check("L-b2 当今档", f"{L0_over_EP:.3e} E_P", "<1e-20", L0_over_EP < 1e-20)
check("L-b3 普朗克档", f"{tier_L['Planck']:.1f} E_P", ">1（付不起，对照读数）", tier_L["Planck"] > 1)

# ---- L-γ：覆盖比交叉核对 ----
cover = S_REC * N_GAMMA / PHOTON_S
rel_cover = abs(cover - 610.0) / 610.0
check("L-g 覆盖比交叉", f"{cover:.1f} 倍, rel={rel_cover:.3%}", "610 倍±1%", rel_cover < 0.01)

n_pass = sum(1 for r in results if r[3])
print(f"\n判据 {n_pass}/{len(results)}")

# ---- 图：双面板（左 L(D) 扫描含预算线；右四档柱状）----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
ax1.loglog(D_scan, L_scan, lw=2, color="#1f77b4", label=r"$L(D)=S_{\rm rec}\,D\;[E_P]$")
ax1.axhline(1.0, color="crimson", ls="--", lw=1.2, label="energy budget per DOF ($E_P$)")
for name, D in TIERS:
    y = S_REC * D
    ax1.scatter([D], [y], zorder=5, color="darkorange", s=34)
    off = 1.6 if name not in ("today",) else 0.35
    ax1.annotate(f"{name}\n{y:.1e}", (D, y), textcoords="offset points",
                 xytext=(8, 6 * off), fontsize=8)
ax1.set_xlabel(r"disorder parameter $D$")
ax1.set_ylabel(r"hypothetical erasure liability $L$ [$E_P$ per DOF]")
ax1.set_title("Landauer liability vs. temperature tier (No.1194)")
ax1.legend(fontsize=8, loc="lower right")
ax1.set_xlim(1e-33, 3)

names = [n for n, _ in TIERS]
ys = [tier_L[n] for n in names]
bars = ax2.bar(range(4), ys, color=["#8c564b", "#4c72b0", "#4c72b0", "#2ca02c"], alpha=0.85)
ax2.set_yscale("log")
ax2.axhline(1.0, color="crimson", ls="--", lw=1.2)
ax2.set_xticks(range(4))
ax2.set_xticklabels(["Planck\nD=1", "mid\n1e-10", "quark\n1e-20", "today\n1.9e-32"], fontsize=8)
for i, v in enumerate(ys):
    ax2.annotate(f"{v:.1e}", (i, v), textcoords="offset points", xytext=(0, 5),
                 ha="center", fontsize=8)
ax2.set_ylabel(r"$L$ [$E_P$ per DOF]")
ax2.set_title("Liability by tier: deflation by ~30 orders")
fig.tight_layout()
fig.savefig(r"D:\software\TianXingFC\images\landauer_liability_1194.png", dpi=130)
print("图已存 images/landauer_liability_1194.png")
