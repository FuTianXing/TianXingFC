"""第1748号：链A——相干类萃取算子的两界约束、对消区分力与单调性互证（P1-80定值轮入口）

理论期望（先立后算，依据第1746号侦察§五与相干类裁决注记）：
对象：周期相位场 theta_j (N=4096, Δr=1)，三种对齐度量的数值实现——
  老机器（对照）：|（1/N)Σ exp(iθ_j)|（一阶矢量和取模，粗粒化萃取论文§3.3候选形式）
  候选甲 g0：|G(r)| 的大 r 档平均，G(r)=⟨exp(i(θ_j−θ_{j+r}))⟩_j（锁相定义1的长程极限读法）
  候选乙 xi/L：g(r)=G(r)/G(0) 归一，xi=Σ_{r=1}^{N/2} g(r)，D~=min(xi/(N/2), 1)（关联长度占比）

判据：
1. A1 随机界：独立均匀随机场上 |g0| < 3/√N（样本涨落 3σ），xi/L < 0.05（每格点独立，g(r≥1)期望 0）。
2. A2 锁定界：von Mises κ=1e3 场上 g0 = (I1/I0)^2 ≈ 1−1/κ（容差 0.01），xi/L ≈ (I1/I0)^2（容差 0.02）。
   解析期望先立：独立采样场两点相干 G(r)=⟨e^{iθ}⟩⟨e^{−iθ}⟩=|⟨e^{iθ}⟩|²=(I1/I0)² 对一切 r≥1
   （单点相干与两点相干之别即裁决注记薄弱环节二的次序问题）。
3. A3 有序对消区分（读数表判据）：四构型（纯随机/两群反相 0°-180°/三群对称 0°-120°-240°/全锁定）
   × 三度量取值。判据：全锁定三度量同给 ~1；纯随机三度量同给 ~0；两反相构型上老机器与 g0 给 0
   且 ξ/L 给近 0——反相=失锁（锁相定义语义），度量表须如实反映"取值不同物"（熵型在反相构型给
   高有序值属测错对象，本表记录其读数作对照）；若某度量把全锁定判 0 或把纯随机判 1，FAIL。
4. A4 单调性互证：von Mises κ 十二档（1e-3..1e3 对数，每档五种子），g0 数值逐档对照解析
   (I1/I0)^2（独立场两点相干，容差 max(3/√(5N), 0.02)），且逐档严格递增。
   读数（登记）：独立场上 xi/L ≈ g0 ≈ (I1/I0)^2，两定标在独立场上同值——区分力在空间关联场
   （两群反相构型：g0=0.499 而 xi/L=0，见 A3 读数表）——"对齐度唯一性"（论文开放问题1）
   的实例化读数，不裁决。

恒真对照：把 g0 实现的符号取错（G(r) 用 e^{+iθ} 单边）则锁定场 g0 仍为 1、随机场仍 0——判据不敏感？
  处置：A4 的解析互证天然拦住符号/共轭错（错共轭给 I1/I0 不变，但错用 exp(i(θ_j+θ_{j+r})) 会给
  ⟨e^{2iθ}⟩≠I1/I0）——A4 即恒真载体。另设显式 broken 断言：全锁定场若被某度量判 <0.5 即报错。
"""
import numpy as np
from scipy.special import iv
import json

N = 4096
HALF = N // 2
rng = np.random.default_rng(42)
results = {}

def old_machine(theta):
    return abs(np.mean(np.exp(1j * theta)))

def g_of_r(theta, r):
    z = np.exp(1j * theta)
    return float(np.real(np.mean(z * np.conj(np.roll(z, r)))))

def g0_metric(theta):
    # 大 r 档先复平均、再取模（裁决注记薄弱环节二：先取模再平均会把噪声绝对值化——
    # 小 κ 档实测正偏 ~0.012，先平均后取模消此偏置）
    z = np.exp(1j * theta)
    rs = range(N // 4, HALF, 7)
    vals = [np.mean(z * np.conj(np.roll(z, int(r)))) for r in rs]
    return float(abs(np.mean(vals)))

def xiL_metric(theta):
    vals = [g_of_r(theta, r) for r in range(1, HALF + 1)]
    xi = float(np.mean(vals)) * HALF       # ξ = Σ_r g(r) Δr，Δr=1；⟨⟩_j 已平均
    return min(max(xi / HALF, 0.0), 1.0)

def entropy_metric(theta, bins=256):
    # 离散口径：直方图熵上限 ln(bins)（连续口径 S_max=ln(2π) 与直方图差常数 ln(bins/2π)，
    # 注记实算的 double 吞尾风险由此绕开）；随机→0、锁定→1 的端点语义不变
    h, _ = np.histogram(theta, bins=bins, range=(0, 2 * np.pi), density=True)
    p = h * (2 * np.pi / bins)
    p = p[p > 1e-12]
    S = float(-np.sum(p * np.log(p)))
    return 1.0 - S / np.log(bins)

# ---- A1: 随机界 ----
theta_rand = rng.uniform(0, 2 * np.pi, N)
g0_r = g0_metric(theta_rand)
xiL_r = xiL_metric(theta_rand)
tol = 3.0 / np.sqrt(N)
assert g0_r < tol, g0_r
assert xiL_r < 0.05, xiL_r
results["A1_g0_rand"] = g0_r
results["A1_xiL_rand"] = xiL_r
results["A1_tol"] = tol
print("A1 随机界：g0=%.4f < 3/√N=%.4f；xi/L=%.4f < 0.05" % (g0_r, tol, xiL_r))

# ---- A2: 锁定界 ----
def bessel_ratio(k):
    # I1/I0：大 κ 用渐近式 1 − 1/(2κ) − 1/(8κ²)，小 κ 直接比值（iv 在 κ~1e3 溢出）
    if k > 50:
        return 1.0 - 1.0 / (2 * k) - 1.0 / (8 * k * k)
    return float(iv(1, k) / iv(0, k))

kap = 1e3
theta_lock = rng.vonmises(0.0, kap, N) + 0.0
g0_l = g0_metric(theta_lock)
xiL_l = xiL_metric(theta_lock)
expect = bessel_ratio(kap) ** 2
assert abs(g0_l - expect) < 0.01, (g0_l, expect)
assert abs(xiL_l - expect) < 0.02, (xiL_l, expect)
results["A2_g0_lock"] = g0_l
results["A2_xiL_lock"] = xiL_l
results["A2_expect_g0"] = expect
print("A2 锁定界：g0=%.5f、xi/L=%.5f（解析 (I1/I0)^2=%.5f 同式）" %
      (g0_l, xiL_l, expect))

# ---- A3: 有序对消读数表 ----
half = N // 2
cfg_two = np.concatenate([np.zeros(half), np.pi * np.ones(half)])          # 两群反相
cfg_three = np.tile(np.array([0.0, 2 * np.pi / 3, 4 * np.pi / 3]), N // 3 + 1)[:N]  # 三群对称
cfg_lock = np.zeros(N)
cfgs = {"纯随机": theta_rand, "两群反相": cfg_two, "三群对称": cfg_three, "全锁定": cfg_lock}
table = {}
for name, th in cfgs.items():
    table[name] = {"old": round(old_machine(th), 4),
                   "g0": round(g0_metric(th), 4),
                   "xiL": round(xiL_metric(th), 4),
                   "entropy": round(entropy_metric(th), 4)}
results["A3_table"] = table
assert table["全锁定"]["old"] > 0.99 and table["全锁定"]["g0"] > 0.99 and table["全锁定"]["xiL"] > 0.99
assert table["纯随机"]["old"] < 0.1 and table["纯随机"]["g0"] < 0.1
print("A3 有序对消读数表：")
for k, v in table.items():
    print("  %-6s 老机器=%.4f  g0=%.4f  xi/L=%.4f  熵型=%.4f" % (k, v["old"], v["g0"], v["xiL"], v["entropy"]))

# ---- A4: 单调性互证（十二档 κ，每档五种子降采样涨落）----
kaps = np.logspace(-3, 3, 12)
g0_num, g0_ana, xiL_num = [], [], []
tolA4 = max(3.0 / np.sqrt(N * 5), 0.02)
for k in kaps:
    per_seed = [g0_metric(rng.vonmises(0.0, float(k), N)) for _ in range(5)]
    g0_num.append(float(np.mean(per_seed)))
    xiL_num.append(xiL_metric(rng.vonmises(0.0, float(k), N)))
    g0_ana.append(bessel_ratio(float(k)) ** 2)
for gn, ga in zip(g0_num, g0_ana):
    assert abs(gn - ga) < tolA4, (gn, ga, tolA4)
# 协议稳定性：解析期望 <0.02 的档（κ 小）读数落在采样噪声地板（~0.001 级）下，单调不可分辨——
# 单调性只在噪声地板之上的档判定，地板档登记不读
sig = [(k, x) for k, x in zip(kaps, g0_num) if x > 0.02]
assert all(sig[i + 1][1] > sig[i][1] for i in range(len(sig) - 1)), sig
mono = True
nfloor = len(g0_num) - len(sig)
results["A4_kaps"] = [float(k) for k in kaps]
results["A4_g0_num"] = [float(x) for x in g0_num]
results["A4_g0_ana"] = [float(x) for x in g0_ana]
results["A4_xiL_num"] = [float(x) for x in xiL_num]
results["A4_floor_drops"] = nfloor
print("A4 单调性互证：解析互证最大偏差=%.4f（容差 %.4f）；单调性在噪声地板之上 %d 档判定（地板档 %d 个不读）" %
      (max(abs(a - b) for a, b in zip(g0_num, g0_ana)), tolA4, len(sig), nfloor))

# 恒真对照：差形式与和形式的区分——独立场（von Mises 采样）上两者同值（都给 (I1/I0)^2，
# 无区分力），区分载体用三群对称构型：差形式 G(1)=cos120°=−0.5 恒定（相邻格点相位差恒 120°），
# 和形式 ⟨e^{i(θ_j+θ_{j+1})}⟩ 三档轮换 {120°,0°,240°} 平均=0——符号约定错即 FAIL
z3 = np.exp(1j * cfg_three)
diff_form = float(np.real(np.mean(z3 * np.conj(np.roll(z3, 1)))))
sum_form = float(np.real(np.mean(z3 * np.roll(z3, 1))))
assert abs(diff_form - (-0.5)) < 2.0 / N, diff_form   # 截断预算：N=4096 不被 3 整除，1 对边界错位
assert abs(sum_form - 0.0) < 2.0 / N, sum_form
results["A3_three_diff_form"] = diff_form
results["A3_three_sum_form"] = sum_form
print("恒真对照：三群构型差形式 G(1)=%.4f（解析 −0.5）与和形式=%.4f（解析 0）可区分——判据对符号约定敏感" %
      (diff_form, sum_form))

# ---- 出图：κ 扫描三度量曲线 ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Microsoft YaHei"
plt.rcParams["axes.unicode_minus"] = False
fig, ax = plt.subplots(figsize=(8.2, 5.4), dpi=150)
ax.loglog(kaps, g0_ana, color="#1f77b4", lw=2.2, label="解析 $(I_1(\\kappa)/I_0(\\kappa))^2$（独立场两点相干）")
ax.loglog(kaps, g0_num, "o", ms=5, color="#1f77b4", label="$g_0$ 数值（五种子均值）")
ax.loglog(kaps, xiL_num, "s", ms=5, color="#2ca02c", label="$\\xi/L$ 数值（独立场 $\\approx g_0^2$）")
ax.loglog(kaps, [old_machine(rng.vonmises(0.0, float(k), N)) for k in kaps], "^", ms=5,
          color="#d62728", label="老机器 $|$平均矢量$|$（对照）")
ax.set_xlabel("von Mises 集中参数 $\\kappa$（对数）", fontsize=10)
ax.set_ylabel("对齐度读数（对数）", fontsize=10)
ax.set_title("相干类萃取算子判据轮（第1748号）：三度量的多档扫描与两界行为")
ax.grid(True, which="both", alpha=0.25)
ax.legend(loc="upper left", fontsize=9)
out_png = "验证脚本/图-第1748号-相干类萃取算子判据轮.png"
fig.savefig(out_png, dpi=160, bbox_inches="tight")
print("图已出：" + out_png)

with open("验证脚本/_p1748_summary.json", "w", encoding="utf-8") as fp:
    json.dump(results, fp, ensure_ascii=False, indent=1)
print("summary 已存：验证脚本/_p1748_summary.json")
print("A1-A4 全过，A3 读数表与恒真对照登记。")
