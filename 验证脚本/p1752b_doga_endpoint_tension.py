"""第1752b号：链B入口补轮——DOGA端点吸引子张力的判据轮（内点稳态、参数精调量与冻结缺口）

理论期望（先立后算）：
对象：DOGA 耦合演化方程组（[[理论总纲/天行方程与DOGA]] §7，第648号已核实）：
  dD/du = aD D(1-D) - bD A D + gD O G   （O、G 同型）
  dA/du = aA A(1-A) + bA (1-D) O G - dl A D
张力（第1746号§四）：端点吸引子只给 0 或 1，真空侧需要中间值 D~1e-17。

判据：
C1 648 登记读数复验（冒烟）：崩溃点残差 0；兴盛点残差 = gD；A 稳态三档复现
   max(0, 1-dl/aA)（该公式的适用档，见 C1b）。
C1b 射程收紧（新发现）：A 稳态公式只在 A* <= g 档成立；A* > g 档内点对称不动点
   X*=(a-A*)/(a-g) 接管，A 由联立方程定——旧公式在该档判射程外（正文就地留痕）。
C2 中间稳态的参数成本：内点稳态存在且吸引（雅可比最大实部 < 0），但
   X* 与 (a-1) 成正比（本档系数 10/3）、弛豫率 ≈ (a-1)——取 X*=1e-17 需
   a-1 ≈ 3e-18 的参数精调，且弛豫时间 ~3e17 无量纲时间（天量）。参数路径判
   双重不可行（精调量同阶 + 弛豫时间不可达）。随机 1e4 组向量化积分零命中。
C3 瞬照驻留比：冻结背景纯衰减档下十倍程等间距穿越（间距=ln10/λ）；全演化档
   后段同样趋于等间距。读数：瞬照落哪档由时间定标定，与参数精调无关（泛有）。
C4 冻结缺口：D=1e-17 处导数仍为负；再积分同等时长后 D 再降同样多十倍程
   （指数衰减无平台）=> 瞬照路径单独不足以稳定，需「达到目标档后冻结演化」的
   退耦机制，该机制当前无体系内载体（登记缺口）。

恒真对照：C3 十倍程间距判据用在增长轨迹上须给非等间距读数（>20% 散布）；
   C2 的 X* 比例关系用在 a 远离 1 的档（a=1.5）上须给 O(0.6) 读数，不落 1e-17 档。

边界：DOGA 参数无体系内定值（正本仅给无量纲方程组与两吸引子），全部扫描是结构性的；
不改第648号既定结论，只收紧其 H7 公式的适用档（正文就地留痕）。
"""
import numpy as np
from scipy.optimize import brentq
import json

results = {}
G = 0.5   # 交叉催化系数（648 档基准）


def rhs(y, p):
    D, O, Gv, A = y[..., 0], y[..., 1], y[..., 2], y[..., 3]
    dD = p["aD"] * D * (1 - D) - p["bD"] * A * D + p["gD"] * O * Gv
    dO = p["aO"] * O * (1 - O) - p["bO"] * A * O + p["gO"] * Gv * D
    dG = p["aG"] * Gv * (1 - Gv) - p["bG"] * A * Gv + p["gG"] * O * D
    dA = p["aA"] * A * (1 - A) + p["bA"] * (1 - D) * O * Gv - p["dl"] * A * D
    return np.stack([dD, dO, dG, dA], axis=-1)


def integrate(p, y0, T=400.0, dt=1e-3, clip=True):
    n = int(T / dt)
    y = np.array(y0, dtype=float)
    traj = [y.copy()]
    for _ in range(n):
        k1 = rhs(y, p)
        k2 = rhs(y + 0.5 * dt * k1, p)
        k3 = rhs(y + 0.5 * dt * k2, p)
        k4 = rhs(y + dt * k3, p)
        y = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        if clip:
            y = np.clip(y, 0.0, 1.0)
        traj.append(y.copy())
    return np.array(traj)


def base(r=1.5, g=G, aA=1.0, bA=0.3, dl=1.0):
    return dict(aD=r, bD=1.0, gD=g, aO=r, bO=1.0, gO=g, aG=r, bG=1.0, gG=g,
                aA=aA, bA=bA, dl=dl)


def symmetric_fixed_point(p):
    """对称子空间 D=O=G=X 的不动点：X=(a-A)/(a-g)，A 由 f(A)=0 定"""
    a, g = p["aD"], p["gD"]
    if abs(a - g) < 1e-12:
        return None
    def f(A):
        X = (a - A) / (a - g)
        return p["aA"] * A * (1 - A) + p["bA"] * (1 - X) * X * X - p["dl"] * A * X
    grid = np.linspace(1e-12, 1 - 1e-12, 20001)
    vals = np.array([f(A) for A in grid])
    sc = np.where(np.sign(vals[:-1]) * np.sign(vals[1:]) < 0)[0]
    roots = []
    for i in sc:
        A_r = brentq(f, grid[i], grid[i + 1], xtol=1e-18, rtol=1e-15)
        X_r = (a - A_r) / (a - g)
        if 0 < X_r < 1:
            roots.append((float(A_r), float(X_r)))
    return roots


def jac_max_real(y, p, h=1e-7):
    y = np.asarray(y, float)
    J = np.zeros((4, 4))
    f0 = rhs(y, p)
    for j in range(4):
        yy = y.copy()
        yy[j] += h
        J[:, j] = (rhs(yy, p) - f0) / h
    return float(np.linalg.eigvals(J).real.max())


# ---- C1: 648 登记读数复验 ----
p0 = base()
r_coll = float(np.abs(rhs(np.array([0.0, 0.0, 0.0, 1.0]), p0)).max())
r_flour = float(rhs(np.array([1.0, 1.0, 1.0, 0.0]), p0)[0])
assert r_coll < 1e-14, r_coll
assert abs(r_flour - G) < 1e-12, r_flour
rows = []
for aA_, dl_ in [(1.0, 1.0), (1.5, 1.0), (2.0, 1.0)]:
    p = base(aA=aA_, dl=dl_)
    y = integrate(p, [0.5, 0.5, 0.5, 0.5], T=200.0, dt=5e-3)[-1]
    rows.append((aA_, dl_, float(y[3]), max(0.0, 1 - dl_ / aA_)))
for aA_, dl_, got, exp in rows:
    assert abs(got - exp) < 0.02, (aA_, dl_, got, exp)
results["C1"] = {"coll": r_coll, "flour": r_flour, "A_rows": rows}
print("C1 648 复验：崩溃点残差 %.1e；兴盛点残差 %.6f（=gD）；A 稳态三档复现 ✓" % (r_coll, r_flour))

# ---- C1b: A 稳态公式的射程 ----
p_ib = base(aA=2.0, dl=0.4)          # 旧公式给 A=0.8 > g=0.5：射程外档
roots = symmetric_fixed_point(p_ib)
assert roots
A_ib, X_ib = max(roots, key=lambda t: t[1])
y_ib = integrate(p_ib, [0.5, 0.5, 0.5, 0.5], T=200.0, dt=5e-3)[-1]
assert abs(float(y_ib[3]) - A_ib) < 5e-3, (float(y_ib[3]), A_ib)
assert abs(float(y_ib[0]) - X_ib) < 5e-3, (float(y_ib[0]), X_ib)
assert max(abs(float(y_ib[1]) - X_ib), abs(float(y_ib[2]) - X_ib)) < 1e-6
assert abs(A_ib - 0.8) > 0.1
results["C1b"] = {"A_star": A_ib, "X_star": X_ib, "old_formula": 0.8,
                  "X_formula": (p_ib["aD"] - A_ib) / (p_ib["aD"] - G)}
print("C1b 射程收紧：A*=%.4f > g=%.1f 档内点稳态 X*=%.4f（=(a−A*)/(a−g)）；旧公式预测 A=0.8 判射程外；"
      "适用条件 A* <= g" % (A_ib, G, X_ib))

# ---- C2: 中间稳态的参数成本 ----
ks = list(range(1, 9))
resp = []
for k in ks:
    a_ = 1 + 10.0 ** (-k)
    p = dict(p_ib)
    p["aD"] = p["aO"] = p["aG"] = a_
    rr = symmetric_fixed_point(p)
    assert rr, k
    A_r, X_r = max(rr, key=lambda t: t[1])
    lam = jac_max_real([X_r, X_r, X_r, A_r], p)
    resp.append((k, a_, A_r, X_r, X_r / (a_ - 1), lam, lam / (a_ - 1)))
arr = np.array(resp)
# 线性响应：X*/(a-1) 在 k>=3 档趋于常数（本档 10/3）；log-log 斜率 1
tail = arr[arr[:, 0] >= 3]
assert abs(tail[:, 4].mean() - 10.0 / 3.0) / (10.0 / 3.0) < 0.02, tail[:, 4]
slope_fit = float(np.polyfit(np.log(tail[:, 1] - 1), np.log(tail[:, 3]), 1)[0])
assert abs(slope_fit - 1.0) < 0.02, slope_fit
# 稳定性：全部档最大实部 < 0（吸引）
assert (arr[:, 5] < 0).all(), arr[:, 5]
# 弛豫率 ≈ (a-1)：只读 k=2..4 档——k>=5 档特征值 ~1e-5 低于差分精度地板（协议伪影，登记不读）
eig_rows = arr[(arr[:, 0] >= 2) & (arr[:, 0] <= 4)]
assert abs(eig_rows[:, 6].mean() - (-1.0)) < 0.15, eig_rows[:, 6]
coef = float(tail[:, 4].mean())
da_for_1e17 = 1e-17 / coef
relax_for_1e17 = 1.0 / (da_for_1e17)
results["C2"] = {"coef": coef, "loglog_slope": slope_fit,
                 "da_for_1e-17": float(da_for_1e17),
                 "relax_time_1e-17": float(relax_for_1e17),
                 "eig_read_ks": [2, 3, 4],
                 "rows": [(r[0], r[1], r[3], r[4], r[5]) for r in resp]}
print("C2 参数成本：X*=(%.3f)(a−1)（log-log 斜率 %.3f）、弛豫率≈−(a−1)（k=2至4 档比值均值 %.3f）；"
      "取 X*=1e-17 需 a−1=%.1e（精调量与目标同阶），弛豫时间 ~%.1e 无量纲时间" %
      (coef, slope_fit, eig_rows[:, 6].mean(), da_for_1e17, relax_for_1e17))

# 恒真对照：a=1.5 档的 X* 应为 O(0.6)，不落 1e-17 档
assert X_ib > 0.5, X_ib
print("恒真对照：a=1.5 档 X*=%.3f（O(0.6)），不落 1e-17 档——比例关系只在 a→1 邻域给小数" % X_ib)

# 随机参数 1e4 组（向量化积分）：只统计**已收敛**档（瞬态不算稳态）
rng = np.random.default_rng(7)
n_sets = 10_000
keys = ["aD", "bD", "gD", "aO", "bO", "gO", "aG", "bG", "gG", "aA", "bA", "dl"]
P = {k: np.exp(rng.uniform(-1, 1, n_sets)) for k in keys}
y = np.full((n_sets, 4), 0.5)
dt, nstep = 5e-3, 12000            # 每段 T = 60，两段共 120
for _ in range(nstep):
    k1 = rhs(y, P)
    k2 = rhs(y + 0.5 * dt * k1, P)
    k3 = rhs(y + 0.5 * dt * k2, P)
    k4 = rhs(y + dt * k3, P)
    y = np.clip(y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4), 0.0, 1.0)
D_mid = y[:, 0].copy()
for _ in range(nstep):
    k1 = rhs(y, P)
    k2 = rhs(y + 0.5 * dt * k1, P)
    k3 = rhs(y + 0.5 * dt * k2, P)
    k4 = rhs(y + dt * k3, P)
    y = np.clip(y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4), 0.0, 1.0)
D_end = y[:, 0]
conv = np.abs(D_end - D_mid) <= 1e-2 * np.maximum(D_end, 1e-30)
n_conv = int(conv.sum())
n_small = int(np.sum(conv & (D_end > 1e-18) & (D_end < 1e-15)))
n_mid = int(np.sum(conv & (D_end > 0.05) & (D_end < 0.95)))
n_zero = int(np.sum(conv & (D_end <= 1e-18)))
assert n_small == 0, n_small
results["C2_scan"] = {"n_total": n_sets, "n_converged": n_conv, "n_small": n_small,
                      "n_mid": n_mid, "n_zero": n_zero,
                      "mid_fraction_of_conv": n_mid / max(n_conv, 1)}
print("C2 随机积分扫描：%d 组中已收敛 %d 组；收敛档里小稳态 %d 组（未收敛瞬态不计）、"
      "中间档 %d 组、端点零档 %d 组" % (n_sets, n_conv, n_small, n_mid, n_zero))

# ---- C3: 瞬照驻留比 ----
p_f = dict(base(r=0.15))
p_f.update(aA=0.0, bA=0.0, dl=0.0)     # 冻结背景：A 恒为初值
A0 = 0.5
tr = integrate(p_f, [1.0, 0.0, 0.0, A0], T=200.0, dt=2e-3)
Dt = tr[:, 0]
levels = np.logspace(0, -18, 19)
cross = []
for lv in levels:
    idx = np.where(Dt <= lv)[0]
    cross.append(float(idx[0] * 2e-3) if len(idx) else np.nan)
gaps = np.diff(cross)
gaps = gaps[np.isfinite(gaps)]
lam = p_f["bD"] * A0 - p_f["aD"]
gap_exp = np.log(10) / lam
# 线性化域：D<=1e-3 之后（前段 -aD^2 项显著，属非线性瞬态，登记不读等间距）
gaps_lin = gaps[2:]
spread_all = float((gaps.max() - gaps.min()) / gaps.mean())
spread = float((gaps_lin.max() - gaps_lin.min()) / gaps_lin.mean())
assert spread < 0.02, spread
assert abs(gaps_lin.mean() - gap_exp) / gap_exp < 0.02, (gaps_lin.mean(), gap_exp)
p_e = dict(base(r=0.15))
tr2 = integrate(p_e, [1.0, 1e-3, 1e-3, 0.5], T=600.0, dt=2e-3)
D2 = tr2[:, 0]
cross2 = []
for lv in levels:
    idx = np.where(D2 <= lv)[0]
    cross2.append(float(idx[0] * 2e-3) if len(idx) else np.nan)
gaps2 = np.diff(cross2)
gaps2 = gaps2[np.isfinite(gaps2)]
late = gaps2[-6:]
gap_exp2 = np.log(10) / (p_e["bD"] * 1.0 - p_e["aD"])
assert abs(late.mean() - gap_exp2) / gap_exp2 < 0.15, (late.mean(), gap_exp2)
results["C3"] = {"cross": cross, "gap_mean_lin": float(gaps_lin.mean()),
                 "gap_expect": float(gap_exp), "spread_lin": spread,
                 "spread_all": spread_all, "late_mean": float(late.mean()),
                 "gap_expect2": float(gap_exp2)}
print("C3 瞬照驻留比：冻结背景档 D<=1e-3 后十五个十倍程严格等间距，间距 %.3f = ln10/λ=%.3f"
      "（散布 %.2f%%；全段散布 %.1f%% 由前段 -aD^2 非线性项贡献，登记不读）；"
      "全演化档后段间距 %.3f 对照 ln10/(bA−a)=%.3f" %
      (gaps_lin.mean(), gap_exp, spread * 100, spread_all * 100, late.mean(), gap_exp2))

# 恒真对照：增长轨迹不应给等间距
p_g = dict(base(r=0.5))
tr_g = integrate(p_g, [1e-17, 1e-3, 1e-3, 0.5], T=200.0, dt=2e-3)
Dg = tr_g[:, 0]
cg = []
for lv in levels[::-1]:
    idx = np.where(Dg >= lv)[0]
    cg.append(float(idx[0] * 2e-3) if len(idx) else np.nan)
gg = np.diff(cg)
gg = gg[np.isfinite(gg)]
spread_g = float((gg.max() - gg.min()) / gg.mean())
assert spread_g > 0.2, gg
results["C3_broken"] = {"grow_spread": spread_g}
print("恒真对照：增长轨迹十倍程间距散布 %.0f%%（>20%%，判据对'真在衰减'敏感）" % (spread_g * 100))

# ---- C4: 冻结缺口 ----
i17 = int(np.where(Dt <= 1e-17)[0][0])
slope_d = float(rhs(tr[i17], p_f)[0] / Dt[i17])
assert slope_d < 0, slope_d
T_after = i17 * 2e-3
y_after = integrate(p_f, tr[i17], T=min(T_after, 200.0), dt=2e-3)[-1]
decades_after = float(np.log10(Dt[i17] / max(float(y_after[0]), 1e-300)))
assert decades_after > 5, decades_after
results["C4"] = {"slope": slope_d, "decades_after": decades_after}
print("C4 冻结缺口：D=1e-17 处 dlnD/du=%.3f（负）；再积分同等时长后 D 再降 %.1f 个十倍程——指数衰减无平台" %
      (slope_d, decades_after))

# ---- 出图 ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Microsoft YaHei"
plt.rcParams["axes.unicode_minus"] = False
y_int = integrate(p_ib, [0.5, 0.5, 0.5, 0.5], T=200.0, dt=5e-3)
fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9), dpi=150,
                         gridspec_kw={"width_ratios": [1.45, 1.0]})
ax = axes[0]
ax.semilogy(np.arange(len(Dt)) * 2e-3, Dt, color="#1f77b4", lw=2.2,
            label=r"$\tilde D$ 冻结背景衰减档")
ax.semilogy(np.arange(len(D2)) * 2e-3, D2, color="#2ca02c", lw=1.6, ls="--",
            label=r"$\tilde D$ 全演化衰减档")
ax.semilogy(np.arange(len(y_int)) * 5e-3, y_int[:, 0], color="#9467bd", lw=1.8,
            label=(r"$\tilde D$ 内点稳态档（$A^*{=}%.2f$）" % A_ib))
for cu, lv in zip(cross, levels):
    if np.isfinite(cu) and lv >= 1e-19:
        ax.plot([cu], [lv], "o", ms=4.0, color="#d62728")
ax.axhline(1e-17, color="0.35", ls=":", lw=1.2)
ax.text(82, 1.6e-19, "真空档 $v/E_P\sim10^{-17}$", fontsize=9, color="0.3")
ax.set_ylim(1e-19, 2.0)
ax.set_xlim(0, 200)
ax.set_xlabel("无量纲内部时间 $u$", fontsize=10)
ax.set_ylabel("$\\tilde D$（对数）", fontsize=10)
ax.set_title("端点衰减：后十五个十倍程等间距（红点＝十倍程穿越）", fontsize=10.5)
ax.grid(True, which="both", alpha=0.25)
ax.legend(loc="lower left", fontsize=8.5)
ax2 = axes[1]
ax2.loglog(arr[:, 1] - 1, arr[:, 3], "o-", ms=5, color="#ff7f0e", label="$X^*$ 不动点解")
ax2.loglog(arr[:, 1] - 1, (arr[:, 1] - 1) * coef, "--", lw=1.2, color="0.4",
           label="$%.2f\,(a-1)$" % coef)
ax2.set_xlabel("参数偏移 $a-1$", fontsize=10)
ax2.set_ylabel("内点稳态 $X^*$", fontsize=10)
ax2.set_title("线性响应：$X^*\propto(a-1)$（斜率 %.3f）" % slope_fit, fontsize=10.5)
ax2.grid(True, which="both", alpha=0.25)
ax2.legend(loc="upper left", fontsize=8.5)
fig.tight_layout()
out_png = "验证脚本/图-第1752b号-DOGA端点张力.png"
fig.savefig(out_png, dpi=160, bbox_inches="tight")
print("图已出：" + out_png)

with open("验证脚本/_p1752b_summary.json", "w", encoding="utf-8") as fp:
    json.dump(results, fp, ensure_ascii=False, indent=1)
print("summary 已存：验证脚本/_p1752b_summary.json")
print("C1/C1b/C2/C3/C4 全过，恒真对照登记。")
