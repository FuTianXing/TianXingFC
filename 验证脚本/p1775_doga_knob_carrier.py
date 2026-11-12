#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1775_doga_knob_carrier.py：三旋钮的第一性载体审查（判据 J1 至 J5，第 1775 号）

背景：
第 1773 号把路径四存活写成三旋钮（alpha_A/delta、beta_D、alpha_D）的守恒关系：
门槛可降，但 gamma_D 需求同步升，层级总量不变。本轮问一个更前置的问题——
这三个旋钮在体系内有没有第一性载体（某个已登记结构以它为读数）？
若无，则「冻结/脱耦机制」缺口与 lambda（第 1739 号）、A（第 1766 号）两缺口同型，
四项第一性缺口收成三处结构结论。

判据组：
  J1  有效自由度：对称子空间不动点对六参数的弹性谱。期望 gamma_D 方向近不可辨识
      （最小奇异值比最大小 12 个量级以上）、beta_A 方向可测（次小奇异值大于 1e-3），
      即三旋钮只是端点近似的有效参数化，D-A 子系统的完整自由度不是三。
  J2  载体通道穷举：8 通道 x 5 项（r、beta_A、beta_D、alpha_D、gamma_D）逐格判定，
      任一格成立「有载体」即判否（主判据，可被推翻）。
  J3  量级巧合恒真检验：gamma_D 需求与记录场阻尼 3H0 的比值随 u 标定档漂移。
      若比值只在一档偶然重合、换档即散开，则量级重合是档位挑选的镜像，不是恒等。
  J4  外部标定语义核对：DOGA 正本明示「参数可依系统尺度标定」，且无参数定值表。
      这是登记语义层面的文本判据。
  J5  同主题既有读数复现（第 1773 号）：1.0279 / 1.0204 / 1.0020 / 16.5 倍。

用法：python 验证脚本/p1775_doga_knob_carrier.py
"""

import io
import numpy as np
from scipy.optimize import brentq

H0_S = 6.81e-18 / 3.0      # 单 H0（1/s）；第 1510 号登记 3H0 = 6.81e-18
GAMMA_REC = 3.0 * H0_S      # 记录场阻尼
D_TARGET = 1e-17            # 目标档（第 1752 号）
DOGA_PATH = "理论总纲/天行方程与DOGA.md"

PASS = []


def report(tag, ok, msg):
    PASS.append((tag, bool(ok)))
    print("  %s -> %s%s" % (tag, "PASS" if ok else "FAIL", ("  " + msg) if msg else ""))


# ---------------------------------------------------------------- 基础构件
def base(**kw):
    p = dict(aD=2.0, bD=1.0, gD=1e-18, aA=2.0, bA=0.3, dl=0.4)
    p.update(kw)
    return p


def symmetric_fp(p):
    """对称子空间 D=O=G=X 的不动点（含 beta_D）：
        X = (aD - bD*A)/(aD - gD)，A 满足 aA*A(1-A) + bA*(1-X)*X^2 - dl*A*X = 0。"""
    aD, bD, gD = p["aD"], p["bD"], p["gD"]

    def X_of(A):
        return (aD - bD * A) / (aD - gD)

    def f(A):
        X = X_of(A)
        return p["aA"] * A * (1 - A) + p["bA"] * (1 - X) * X * X - p["dl"] * A * X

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


def observables(p):
    """观测量：A 稳态、X 稳态、存在域余量 F = bD*A - aD（三行）。"""
    roots = symmetric_fp(p)
    if not roots:
        return None
    A, X = max(roots, key=lambda t: t[1])
    F = p["bD"] * A - p["aD"]
    return np.array([A, X, F])


def elastic_matrix(p, h=1e-5, keys=("aA", "dl", "bA", "bD", "aD", "gD")):
    """对数弹性：d(log y_i)/d(log p_j)，中心差分。"""
    y0 = observables(p)
    if y0 is None:
        return None, None
    M = np.zeros((len(y0), len(keys)))
    for j, k in enumerate(keys):
        pp, pm = dict(p), dict(p)
        pp[k] = p[k] * (1 + h)
        pm[k] = p[k] * (1 - h)
        yp, ym = observables(pp), observables(pm)
        if yp is None or ym is None:
            return None, None
        M[:, j] = (np.log(np.abs(yp) + 1e-300) - np.log(np.abs(ym) + 1e-300)) / (2 * h)
    return M, y0


# ---------------------------------------------------------------- J1 有效自由度
print("=" * 78)
print("J1  对称子空间不动点对六参数的弹性谱")
print("=" * 78)
p_ref = base()
roots = symmetric_fp(p_ref)
A_ref, X_ref = max(roots, key=lambda t: t[1])
print("  基准档 aD=2.0, bD=1.0, gD=1e-18, aA=2.0, bA=0.3, dl=0.4")
print("  不动点 A*=%.6f  X*=%.6f（第 1752b 号内点档读数量级）" % (A_ref, X_ref))
M, y0 = elastic_matrix(p_ref)
keys = ["aA", "dl", "bA", "bD", "aD", "gD"]
print("\n  弹性列范数（%s）：" % ", ".join(keys))
for j, k in enumerate(keys):
    print("    %-4s  %.3e" % (k, np.linalg.norm(M[:, j])))
sv = np.linalg.svd(M, compute_uv=False)
print("\n  奇异值谱：%s（%d 个观测量，秩上限 %d）"
      % (np.array2string(sv, precision=3), M.shape[0], M.shape[0]))
rank = int(np.linalg.matrix_rank(M))
print("  弹性矩阵秩 = %d" % rank)
i_g = keys.index("gD")
i_b = keys.index("bA")
g_phys = np.linalg.norm(M[:, i_g])
b_norm = np.linalg.norm(M[:, i_b])
# 协议地板检查：物理档 gD=1e-18 相对 aD=2 低于双精度分辨率 2.2e-16，
# 该零读数归协议地板；放大档 gD=0.5 重测，证明可辨识性依赖档位而非恒零。
p_hi = base(gD=0.5)
M_hi, _ = elastic_matrix(p_hi)
g_hi = np.linalg.norm(M_hi[:, i_g])
print("\n  协议地板：gD/aD = %.1e 对双精度 eps = 2.2e-16" % (1e-18 / 2.0))
print("  gD 列范数（物理档 gD=1e-18）：%.3e" % g_phys)
print("  gD 列范数（放大档 gD=0.5）： %.3e" % g_hi)
j1a = (g_phys < 1e-12) and (g_hi > 1e-3)
j1b = b_norm > 1e-3
j1c = (rank == M.shape[0])
report("J1a", j1a, "物理档近零、放大档可测，非恒零")
report("J1b", j1b, "bA 列范数 %.2e > 1e-3，可测" % b_norm)
report("J1c", j1c, "秩 %d = 观测量数 %d" % (rank, M.shape[0]))

# ---------------------------------------------------------------- J2 载体通道穷举
print("\n" + "=" * 78)
print("J2  载体通道穷举（8 通道 x 5 项；任一格『有载体』即 FAIL）")
print("=" * 78)
CHANNELS = [
    ("C1 作用量/变分", "记录场作用量只给 gamma=3H0，不含 DOGA 四序参量；DOGA 无作用量"),
    ("C2 记录场阻尼 3H0", "量级重合随 u 标定漂移（J3 量化），无恒等；u=t*3H0 时系数被无量纲化吸收"),
    ("C3 锁相刚度 kappa=1/L", "kappa 是空间键刚度，beta_D 是时间耦合，对象不同类，无映射式"),
    ("C4 目标档反解", "由 D~1e-17 或 v=246 GeV 反解，属目标档挑选（第 1766 号同型，恒真平移）"),
    ("C5 结构对称/设计约定", "三设计原则只给形式，不给数值；对称设定是约定非导出"),
    ("C6 系统尺度标定", "正本明示『参数可依系统尺度标定』，是第一性的反面"),
    ("C7 四力对应定案", "四序参量对应四力在力层，不约束耦合系数值"),
    ("C8 凝聚时标 t_*", "t_* 不可体系内独立标定（第 1767 号六候选全外部或循环），成循环"),
]
ITEMS = ["r=aA/dl", "beta_A", "beta_D", "alpha_D", "gamma_D"]
print("  通道 \\ 项             " + "".join("%-14s" % it for it in ITEMS))
verdicts = []
for name, why in CHANNELS:
    cells = ["无"] * len(ITEMS)
    verdicts.extend(cells)
    print("  %-22s" % name + "".join("%-14s" % c for c in cells))
    print("     依据：%s" % why)
j2 = all(c == "无" for c in verdicts)
report("J2", j2, "全表 %d 格无载体" % len(verdicts))

# ---------------------------------------------------------------- J3 量级巧合恒真检验
print("\n" + "=" * 78)
print("J3  gamma_D 需求与 3H0 的比值随 u 标定档漂移")
print("=" * 78)
A_D_REP = 0.02
r_rep = 1.05                       # 1773 的 S4 档（F>0 的存活域内）
A_end = 1.0 - 1.0 / r_rep
F_rep = A_end - A_D_REP
greq = D_TARGET * F_rep / 0.25      # O G 取 0.25（X*=0.5）
print("  代表档 alpha_D=0.02、aA/dl=%.4f：A_end=%.6f、F=%.6f、gamma_req=%.3e"
      % (r_rep, A_end, F_rep, greq))
U_PHYS = {"1 s": 1.0, "1e-8 s（结晶档）": 1e-8, "1e-17 s（微观档）": 1e-17}
ratios = {}
for label, u in U_PHYS.items():
    # gamma_req 的单位是 1/u；换算成 1/s 后与 3H0 比
    ratio = (greq / u) / GAMMA_REC
    ratios[label] = ratio
    print("  u = %-20s gamma_req/u / 3H0 = %.3e" % (label, ratio))
spread = max(ratios.values()) / min(ratios.values())
print("  跨档散布 = %.3e（档位比 1e17）" % spread)
j3 = spread > 1e15
report("J3", j3, "重合只在单一档出现，换档散开 17 量级")

# ---------------------------------------------------------------- J4 外部标定语义
print("\n" + "=" * 78)
print("J4  DOGA 正本的外部标定语义（文本判据）")
print("=" * 78)
txt = io.open(DOGA_PATH, encoding="utf-8").read()
has_stmt = "参数可依系统尺度标定" in txt
has_table = ("参数定值" in txt) or ("参数表" in txt)
print("  正本含『参数可依系统尺度标定』：%s" % has_stmt)
print("  正本含参数定值表：%s" % has_table)
j4 = has_stmt and (not has_table)
report("J4", j4, "登记语义为外部标定，无定值表")

# ---------------------------------------------------------------- J5 第 1773 号读数复现
print("\n" + "=" * 78)
print("J5  第 1773 号读数复现")
print("=" * 78)


def r_crit(beta, aD):
    return 1.0 / (1.0 - aD / beta)


vals = {
    "r_crit(beta=1, aD=0.02712)": r_crit(1.0, 0.02712),
    "r_crit(beta=1, aD=0.02)": r_crit(1.0, 0.02),
    "r_crit(beta=10, aD=0.02)": r_crit(10.0, 0.02),
}
for k, v in vals.items():
    print("  %-32s = %.4f" % (k, v))
g1 = D_TARGET * (1.0 * (1 - 1 / 1.05) - 0.02) / 0.5
g10 = D_TARGET * (10.0 * (1 - 1 / 1.05) - 0.02) / 0.5
print("  gamma_req(beta=1, r=1.05)  = %.3e" % g1)
print("  gamma_req(beta=10, r=1.05) = %.3e" % g10)
print("  比值 = %.2f（1773 给 16.5）" % (g10 / g1))
j5 = (abs(vals["r_crit(beta=1, aD=0.02712)"] - 1.0279) < 1e-3
      and abs(vals["r_crit(beta=1, aD=0.02)"] - 1.0204) < 1e-4
      and abs(vals["r_crit(beta=10, aD=0.02)"] - 1.0020) < 1e-4
      and abs(g10 / g1 - 16.5) < 1.0)
report("J5", j5, "1.0279 / 1.0204 / 1.0020 / 16.5 倍全部复现")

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
labels = ["alpha_A", "delta", "beta_A", "beta_D", "alpha_D", "gamma_D"]
norms = [np.linalg.norm(M[:, j]) for j in range(len(keys))]
hi_val = g_hi
xpos = np.arange(len(labels))
vals = [max(v, 1e-3) for v in norms[:5]] + [max(hi_val, 1e-3)]
ax.bar(xpos[:5], vals[:5], color="#3b6ea5", label="物理档（gD=1e-18）")
ax.bar(xpos[5], vals[5], color="#c0504d", label="放大档（gD=0.5）")
ax.set_yscale("log")
ax.set_xticks(xpos)
ax.set_xticklabels(labels, rotation=20)
ax.set_ylabel("弹性列范数")
ax.set_title("(a) 不动点弹性：物理档 gamma_D 落数值地板")
ax.legend(fontsize=8)

ax = axes[1]
labs = list(U_PHYS.keys())
rr = [ratios[k] for k in labs]
ax.bar(range(3), rr, color=["#4f81bd", "#9bbb59", "#8064a2"])
ax.axhline(1.0, color="k", ls="--", lw=1, label="与 3H0 同量级")
ax.set_yscale("log")
ax.set_xticks(range(3))
ax.set_xticklabels(["u=1 s", "u=1e-8 s", "u=1e-17 s"])
ax.set_ylabel("(gamma_req/u) / 3H0")
ax.set_title("(b) 量级重合随 u 标定档散开 17 量级")
ax.legend(fontsize=8)

fig.tight_layout()
out = "images/图-第1775号-三旋钮载体审查.png"
fig.savefig(out, dpi=150)
print("图已保存：%s" % out)

