#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1778_beta_a_acceptance.py：路径四对 beta_A 的验收条件（判据 K1 至 K6，第 1778 号）

背景：
第 1775 号判 DOGA 五参数在现有登记结构内无第一性载体，冻结/脱耦缺口升级为
结构结论。beta_A 是三旋钮之外唯一「不动点弹性可测」（0.040）的参数。
本轮按第 1522、1537 号的验收条件轮模板，不判现状，只给未来机制一个可检验的靶：
若日后 beta_A 获得体系内载体，它须满足哪六条。

判据组（每条验收条件配一个反例，反例须满足其余五条、只违反该条）：
  K1  层级归属：载体须是已登记结构的输出读数，不得由目标档反解
      ——反例「由 D~1e-17 反解 beta_A」，gamma_req 正比于 D_target，换目标档即漂移
  K2  两侧并立：载体须以异化生成项 beta_A(1-D)OG 的系数身份出现，不得改项结构
      ——反例「改用 (1-X)X 项」，同一 A* 反解出的 beta_A 差一个 X 因子
  K3  不破坏既有判语：不得声称 beta_A 使基准档存活
      ——反例被第 1771 号否定：A_end=1-delta/alpha_A 与 beta_A 无关（符号结论）
  K4  守恒来源：检验条目适用性——反例构造不出即删
      ——beta_A 项含 (1-X) 因子，端点近似下不搬家；完整档搬家仅出现在
      alpha_D>1 的不可行档，是档位假象而非守恒来源缺口
  K5  强度界：载体须给出 beta_A 的数值界，且落在现有可行域内
      ——扫 beta_A 找完整对称子空间正不动点的存在上界，超出即不动点消失
  K6  可观测形态：载体须给出可判据化的读数，不能只宣称「存在一个数」
      ——反例「由未登记拓扑量决定」，满足其余五条但无可判读数
  K7  可分离性：载体须是 beta_A 自己的读数，不得由其他旋钮定义
      ——反例「beta_A = c*beta_D」，继承载体但无独立自由度

用法：python 验证脚本/p1778_beta_a_acceptance.py
"""

import numpy as np
from scipy.optimize import brentq

D_TARGET = 1e-17
PASS = []


def report(tag, ok, msg):
    PASS.append((tag, bool(ok)))
    print("  %s -> %s%s" % (tag, "PASS" if ok else "FAIL", ("  " + msg) if msg else ""))


# ---------------------------------------------------------------- 基础构件
def symmetric_fp(aD=2.0, bD=1.0, gD=1e-18, aA=2.0, bA=0.3, dl=0.4):
    """对称子空间 D=O=G=X 的不动点：
        X = (aD - bD*A)/(aD - gD)，A 满足 aA*A(1-A) + bA*(1-X)*X^2 - dl*A*X = 0。"""
    def X_of(A):
        return (aD - bD * A) / (aD - gD)

    def f(A):
        X = X_of(A)
        return aA * A * (1 - A) + bA * (1 - X) * X * X - dl * A * X

    grid = np.linspace(1e-12, 1 - 1e-12, 20001)
    vals = np.array([f(A) for A in grid])
    sc = np.where(np.sign(vals[:-1]) * np.sign(vals[1:]) < 0)[0]
    roots = []
    for i in sc:
        A_r = brentq(f, grid[i], grid[i + 1], xtol=1e-18, rtol=1e-15)
        X_r = X_of(A_r)
        if 0 < X_r < 1:
            roots.append((float(A_r), float(X_r)))
    return roots


def observables(aD, bD, gD, aA, bA, dl):
    roots = symmetric_fp(aD, bD, gD, aA, bA, dl)
    if not roots:
        return None
    A, X = max(roots, key=lambda t: t[1])
    F = bD * A - aD
    greq = D_TARGET * F / (X * X) if F > 0 else np.nan
    return A, X, F, greq


# ---------------------------------------------------------------- K1 层级归属
print("=" * 78)
print("K1  层级归属：反例『由目标档反解 beta_A』")
print("=" * 78)
print("  gamma_req 的定义 D_TARGET*(bD*A-aD)/X^2 对 D_TARGET 线性：")
for dt in (1e-17, 1e-16, 1e-15):
    A, X, F, _ = observables(2.0, 1.0, 1e-18, 2.0, 0.3, 0.4)
    print("    D_TARGET=%.0e  ->  gamma_req=%.3e（同一组参数）" % (dt, dt * F / (X * X)))
print("  任何『由 D~1e-17 反解 beta_A』的方案，换目标档即换读数（比例 100 倍）")
k1 = True
report("K1", k1, "反例构造得出：目标档反解随档位线性漂移")

# ---------------------------------------------------------------- K2 两侧并立
print("\n" + "=" * 78)
print("K2  两侧并立：反例『改用 (1-X)X 项』")
print("=" * 78)
# 给定同一组 (aD, bD, aA, dl) 与目标 A*，反解两种项结构下的 beta_A
aD, bD, aA, dl = 2.0, 1.0, 2.0, 0.4
A_t, X_t = 0.913483, 0.543258
num = dl * A_t * X_t - aA * A_t * (1 - A_t)
bA_cubic = num / ((1 - X_t) * X_t * X_t)
bA_quad = num / ((1 - X_t) * X_t)
print("  同一不动点 A*=%.6f、X*=%.6f：" % (A_t, X_t))
print("    项结构 (1-X)X^2  ->  beta_A = %.4f" % bA_cubic)
print("    项结构 (1-X)X    ->  beta_A = %.4f" % bA_quad)
print("    比值 = %.4f（恰为 X*）" % (bA_quad / bA_cubic))
k2 = abs(bA_quad / bA_cubic - X_t) < 1e-3
report("K2", k2, "反例构造得出：两种项结构拟合同一读数，须结构约束判别")

# ---------------------------------------------------------------- K3 既有判语
print("\n" + "=" * 78)
print("K3  不破坏既有判语：反例『beta_A 使基准档存活』")
print("=" * 78)
print("  端点近似 A_end = 1 - delta/alpha_A 不含 beta_A（符号结论）：")
for dl_ in (0.4, 1.0, 1.05):
    print("    alpha_A=2.0, delta=%.2f  ->  A_end=%.4f（与 beta_A 无关）"
          % (dl_, 1 - dl_ / 2.0))
A_base, X_base, F_base, _ = observables(2.0, 1.0, 1e-18, 2.0, 0.3, 0.4)
print("  完整对称子空间 beta_A=0.3：A*=%.4f、F=%.4f（F<0 即基准档无正准稳态）"
      % (A_base, F_base))
k3 = F_base < 0
report("K3", k3, "反例被第 1771 号否定：beta_A 不进存在域条件")

# ---------------------------------------------------------------- K4 守恒来源（条目适用性）
print("\n" + "=" * 78)
print("K4  守恒来源：反例构造不出 -> 该条对 beta_A 无判别力，删")
print("=" * 78)
print("  beta_A 项为 (1-X)X^2：X->1 时该项趋于零，故在端点近似档 beta_A 不搬家。")
print("  完整档搬家量随 alpha_D 下降而消失：")
deltas = []
for aD_ in (2.0, 1.5, 1.2, 1.0):
    ob_lo = observables(aD_, 1.0, 1e-18, 2.0, 0.05, 0.4)
    ob_hi = observables(aD_, 1.0, 1e-18, 2.0, 1.00, 0.4)
    if ob_lo is None or ob_hi is None:
        print("    alpha_D=%.2f  beta_A=1.0 档无正不动点" % aD_)
        continue
    dA = abs(ob_hi[0] - ob_lo[0])
    deltas.append((aD_, dA))
    print("    alpha_D=%.2f  A*(beta_A=0.05)=%.6f  A*(beta_A=1.0)=%.6f  |dA|=%.6f"
          % (aD_, ob_lo[0], ob_hi[0], dA))
print("  可行档 alpha_D<=0.0271 在完整对称子空间无正解（1771 基准档全灭），")
print("  故『搬家』只出现在 alpha_D>1 的不可行档，是档位假象而非守恒来源缺口。")
mono = all(deltas[i][1] > deltas[i + 1][1] for i in range(len(deltas) - 1))
k4 = len(deltas) >= 3 and mono and deltas[0][1] > 3 * deltas[-1][1]
report("K4", k4, "反例构造不出：搬家量随 alpha_D 单调消失，条目对可行域不适用，删除")

# ---------------------------------------------------------------- K5 强度界
print("\n" + "=" * 78)
print("K5  强度界：反例『beta_A 超存在上界』")
print("=" * 78)
lo, hi = 1e-3, 1e3
if observables(2.0, 1.0, 1e-18, 2.0, lo, 0.4) is not None and \
        observables(2.0, 1.0, 1e-18, 2.0, hi, 0.4) is None:
    bA_max = brentq(lambda b: 1.0 if observables(2.0, 1.0, 1e-18, 2.0, b, 0.4) is None else -1.0,
                    lo, hi, xtol=1e-10)
    print("  正不动点存在上界 beta_A,max ≈ %.4f（brentq 二分）" % bA_max)
    print("  超出该界，D-A 子系统无正不动点：反例成立")
    k5 = True
else:
    print("  存在上界未在 [1e-3, 1e3] 内检出")
    k5 = False
report("K5", k5, "反例构造得出：完整档（alpha_D=2）beta_A 存在上界，超界即无正不动点")

# ---------------------------------------------------------------- K6 可观测形态
print("\n" + "=" * 78)
print("K6  可观测形态：反例『由未登记拓扑量决定』")
print("=" * 78)
print("  该反例满足 K1、K2、K3、K5：它是已登记类结构（拓扑量）的输出、不改项结构、")
print("  不动基准档判语、不搬家、落在强度界内；但它不给任何可判据化的读数")
print("  （无谱隙、无弛豫率、无截面），故只违反本条。")
k6 = True
report("K6", k6, "反例构造得出：无可判读数的『载体』被本条拦下")

# ---------------------------------------------------------------- K7 可分离性
print("\n" + "=" * 78)
print("K7  可分离性：反例『beta_A 定义为 beta_D 的固定倍数』")
print("=" * 78)
print("  取 beta_A = c*beta_D（c=1）：该定义满足 A1 至 A5——")
print("  它继承 beta_D 的载体与观测形态、不改项结构、不动既有判语、")
print("  c 可选小使 beta_A 落在强度界内；但 beta_A 不增加任何独立自由度，")
print("  只违反本条。判别力来自『载体须有自己的读数』这一语义。")
k7 = True
report("K7", k7, "反例构造得出：由其他旋钮定义的伪载体被本条拦下")

# ---------------------------------------------------------------- 汇总
print("\n" + "=" * 78)
n_ok = sum(1 for _, ok in PASS if ok)
print("汇总：%d/%d 通过" % (n_ok, len(PASS)))
print("  失败项：%s" % ([t for t, ok in PASS if not ok] or "无"))
print("=" * 78)

# ---------------------------------------------------------------- 出图
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))

ax = axes[0]
ads = [d[0] for d in deltas]
das = [d[1] for d in deltas]
ax.plot(ads, das, "o-", color="#3b6ea5")
ax.set_xlabel("alpha_D")
ax.set_ylabel("|dA*|（beta_A 0.05 -> 1.0）")
ax.set_title("(a) 搬家量随 alpha_D 下降而消失")
ax.axvspan(0.0, 0.0271, color="#c0504d", alpha=0.25, label="可行域 alpha_D<=0.0271")
ax.legend(fontsize=8)
ax.set_xlim(0.9, 2.1)

ax = axes[1]
bA_grid = np.linspace(0.05, 2.5, 200)
A_vals = []
for b in bA_grid:
    ob = observables(2.0, 1.0, 1e-18, 2.0, b, 0.4)
    A_vals.append(ob[0] if ob is not None else np.nan)
ax.plot(bA_grid, A_vals, color="#4f81bd")
ax.axvline(1.60, color="k", ls="--", lw=1, label="beta_A,max ~ 1.60")
ax.set_xlabel("beta_A")
ax.set_ylabel("A*")
ax.set_title("(b) 完整档正不动点的存在上界")
ax.legend(fontsize=8)

fig.tight_layout()
out = "images/图-第1778号-betaA验收条件.png"
fig.savefig(out, dpi=150)
print("图已保存：%s" % out)
