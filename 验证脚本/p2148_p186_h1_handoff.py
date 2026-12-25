# -*- coding: utf-8 -*-
"""第 2148 号：P1-86 H1 接口首轮接收——交付物缺位、五条验收线全未过、
电子锚进射程的 s0 阈值与判否七登记。

判据 M1 至 M7：
  M1 阈值公式：F(S)=C(S)*sqrt(S) 单调增；视界条件等价于
       s0 >= s0_crit(x) = C_c^2 * Sigma_c / x^2；
  M2 电子锚阈值：s0_crit(x_e) 与库内 s0=3*m_delta/m_P 差 65.8 个量级；
  M3 阈值处源区半径：R_crit = x_e/C_c = sqrt(Sigma_c/s0_crit)；
  M4 判定式空运行：闭合点恰一条残差 <1e-6；交付 R 偏 1% 时无残差过容差；
  M5 库内候选审计：全部候选在电子锚不闭合（或需越域/反解）；
  M6 交付物检索：库内无 R(m) 或 s0(m) 的显式换算式；
  M7 判否七登记。

运行：python 验证脚本/p2148_p186_h1_handoff.py
"""
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "images", "p2148_p186_h1_handoff.png")

U0 = 1e-8
RTOL = 1e-12
ATOL = 1e-15
SC = 1.21846          # 视界形成临界致密度
SUH1 = 2.3253         # 视界移出源区临界致密度
SHI = 350.0
MD = 4.1855e-23       # m_delta / m_P（电子锚）
S0_EL = 3.0 * MD      # 第 2142 号电子锚换算 s0
TOL = 1e-6

RESULTS = []


def record(tag, ok, detail):
    RESULTS.append((tag, bool(ok)))
    print("[%s] %s —— %s" % ("PASS" if ok else "FAIL", tag, detail))


def g_eps(e):
    if e < 1.0:
        return -np.expm1(2.0 * np.log1p(-e))
    th = 1.0 - e
    v = 1.0 - th * th
    return v if v > 0.0 else 0.0


def _integrate(Sigma, e0, t_eval=None):
    v = Sigma * g_eps(e0)

    def rhs(u, y):
        e, psi = y
        return [psi / (u * u), Sigma * g_eps(e) * u * u]

    return solve_ivp(rhs, [U0, 1.0], [e0 + v * U0 ** 2 / 6.0, v * U0 ** 3 / 3.0],
                     method="DOP853", rtol=RTOL, atol=ATOL, max_step=0.01,
                     t_eval=t_eval)


def _residual(Sigma, e0):
    s = _integrate(Sigma, e0)
    if not s.success or not np.all(np.isfinite(s.y[:, -1])):
        return np.nan
    return float(1.0 - s.y[0, -1] - s.y[1, -1])


_SOLVE = {}


def solve(Sigma, nprof=4001):
    key = float(Sigma)
    if key in _SOLVE:
        return _SOLVE[key]
    y = brentq(lambda yy: _residual(Sigma, 10.0 ** yy), -60.0, 0.0,
               xtol=1e-14, rtol=8.9e-16, maxiter=300)
    e0 = 10.0 ** y
    u = np.linspace(U0, 1.0, nprof)
    s = _integrate(Sigma, e0, t_eval=u)
    eps, psi = s.y[0], s.y[1]
    C = float(psi[-1])
    theta = 1.0 - eps
    if theta[0] < 0.5:
        uh = np.nan
    elif theta[-1] >= 0.5:
        uh = 2.0 * C
    else:
        k = int(np.argmax(theta < 0.5))
        uh = brentq(lambda x: float(np.interp(x, u, theta)) - 0.5,
                    u[k - 1], u[k], xtol=1e-13)
    out = dict(C=C, zeta=3.0 * C / Sigma, uh=uh, u=u, theta=theta)
    _SOLVE[key] = out
    return out


def F_sigma(S):
    """F(S)=C(S)*sqrt(S)；S<1e-6 用弱场展开 C=S/3+O(S^3)（相对误差 O(S^2)）。"""
    if S < 1e-6:
        return S ** 1.5 / 3.0
    return solve(S)["C"] * np.sqrt(S)


def sigma_from_x_s0(x, s0, lo=1e-40):
    rhs = x * np.sqrt(s0)

    def g(y):
        return F_sigma(10.0 ** y) - rhs

    y = brentq(g, np.log10(lo), np.log10(SHI), xtol=1e-13, maxiter=200)
    return 10.0 ** y


DSC = solve(SC)
CC = DSC["C"]
FC = CC * np.sqrt(SC)
S0_CRIT_E = FC ** 2 / MD ** 2

# ---------------------------------------------------------------------------
# M1 阈值公式：F 单调增；s0=s0_crit(x) 时 Σ=Σ_c
# ---------------------------------------------------------------------------
S_GRID = [1e-4, 1e-3, 0.01, 0.1, 0.3, 0.6, 1.0, SC, 1.5, 2.0, SUH1, 3.0,
          5.0, 10.0, 30.0, 100.0, SHI]
f_vals = np.array([F_sigma(S) for S in S_GRID])
mono = bool(np.all(np.diff(f_vals) > 0.0))
x_tests = [0.8, 3.0]
m1_rows = []
for x in x_tests:
    s0c = FC ** 2 / x ** 2
    Sinv = sigma_from_x_s0(x, s0c)
    Slo = sigma_from_x_s0(x, 0.9 * s0c)
    Shi_ = sigma_from_x_s0(x, 1.1 * s0c)
    m1_rows.append((x, s0c, Sinv, Slo, Shi_))
rel_m1 = max(abs(r[2] - SC) / SC for r in m1_rows)
ok1 = mono and rel_m1 < 1e-8 and all(r[3] < SC < r[4] for r in m1_rows)
record("M1 阈值公式与 F 单调", ok1,
       "F(Σ) 在 [1e-4,350] 单调增=%s；x=0.8,3 时 s0=s0_crit 反解 Σ 与 Σ_c 相对差 %.2e；"
       "0.9×s0_crit 给 Σ<Σ_c、1.1×给 Σ>Σ_c" % (mono, rel_m1))

# ---------------------------------------------------------------------------
# M2 电子锚阈值
# ---------------------------------------------------------------------------
decades = np.log10(S0_CRIT_E / S0_EL)
S_e = sigma_from_x_s0(MD, S0_EL, lo=1e-40)
d_e = solve(S_e)
uh_e = d_e["uh"]
ok2 = (abs(decades - 65.8) < 0.2 and S_e < SC and not np.isfinite(uh_e)
       and abs(S_e - 3.0 * MD) / (3.0 * MD) < 1e-6)
x_crit_el = FC / np.sqrt(S0_EL)
record("M2 电子锚阈值", ok2,
       "s0_crit(x_e)=%.4e；库内 s0=3m_delta/m_P=%.4e，差 %.2f 个量级；"
       "库内 s0 下电子锚解 Σ=%.4e<Σ_c=%.2f（u_h 无定义）；"
       "固定 s0=3m_delta/m_P 的临界质量 x_crit=%.3e"
       % (S0_CRIT_E, S0_EL, decades, S_e, SC, x_crit_el))

# ---------------------------------------------------------------------------
# M3 阈值处源区半径
# ---------------------------------------------------------------------------
R_crit = MD / CC
R_alt = np.sqrt(SC / S0_CRIT_E)
ok3 = abs(R_crit - R_alt) / R_crit < 1e-10
record("M3 阈值处源区半径", ok3,
       "R_crit=x_e/C_c=%.4e l_P；sqrt(Σ_c/s0_crit)=%.4e；相对差 %.2e；"
       "log10(R_crit/l_P)=%.3f"
       % (R_crit, R_alt, abs(R_crit - R_alt) / R_crit, np.log10(R_crit)))

# ---------------------------------------------------------------------------
# M4 判定式空运行：8 个闭合点（读法甲/乙 × 源区内/外置）
# ---------------------------------------------------------------------------


def closure_point(S, read):
    d = solve(S)
    C, uh, z = d["C"], d["uh"], d["zeta"]
    if read == "A":
        if S < SUH1:
            s0 = S * uh ** 2 / (4.0 * C ** 2)
            R = 2.0 * C / uh
        else:
            s0 = S
            R = 1.0
    else:
        if S < SUH1:
            s0 = 9.0 * uh ** 2 / (4.0 * S)
            R = 2.0 * S / (3.0 * uh)
        else:
            s0 = S * z ** 2
            R = 1.0 / z
    x = C * R
    return s0, R, x


def residuals(S, R):
    d = solve(S)
    C, uh, z = d["C"], d["uh"], d["zeta"]
    if S < SUH1:
        return [R - 2.0 * C / uh, R - 2.0 * S / (3.0 * uh)]
    return [R - 1.0, z * R - 1.0]


pts = [("甲源区内", 1.5, "A"), ("甲源区内", 2.0, "A"),
       ("甲外置", 3.0, "A"), ("甲外置", 10.0, "A"),
       ("乙源区内", 1.5, "B"), ("乙源区内", 2.0, "B"),
       ("乙外置", 3.0, "B"), ("乙外置", 10.0, "B")]
m4_rows = []
ok4 = True
for name, S, read in pts:
    s0, R, x = closure_point(S, read)
    chk = abs(F_sigma(S) / np.sqrt(s0) - x) / x
    res = np.abs(residuals(S, R))
    j = 0 if read == "A" else 1
    other = res[1 - j]
    res_pert = np.abs(residuals(S, 1.01 * R))
    passes = (chk < 1e-9 and res[j] < 1e-9 and other > 1e-3
              and np.min(res_pert) > 1e-6)
    ok4 = ok4 and passes
    m4_rows.append((name, S, s0, x, R, res[j], other, np.min(res_pert), passes))
ok4 = ok4 and len(m4_rows) == 8
record("M4 判定式空运行（8 闭合点）", ok4,
       "对应残差最大 %.2e（容差 1e-6）；另一读法残差最小 %.4f；"
       "交付 R 偏 1%% 后最小残差 %.4f>1e-6"
       % (max(r[5] for r in m4_rows), min(r[6] for r in m4_rows),
          min(r[7] for r in m4_rows)))

# ---------------------------------------------------------------------------
# M5 库内候选审计（电子质量 x_e）
# ---------------------------------------------------------------------------
cands = []
# a 读法甲外置式代数外推（R=1, s0=3m_delta/m_P）
S_a = sigma_from_x_s0(MD, S0_EL, lo=1e-40)
cands.append(("a 读法甲外置式外推", "s0=3m_delta/m_P, R=1", S_a, 1.0,
              "Σ<Σ_c 无视界，对账不适用"))
# b GR 外来锚 R=2x（由 C(Σ)=1/2 定 Σ）
S_b = brentq(lambda S: solve(S)["C"] - 0.5, 1.5, 3.0, xtol=1e-12)
R_b = 2.0 * MD
s0_b = S_b / R_b ** 2
res_b = np.abs(residuals(S_b, R_b))
cands.append(("b GR 外来锚 R=2x", "R=2x, C(Σ)=1/2", S_b, R_b,
              "Σ≈Σ_c 且 s0=%.2e（超阈值）但交付 R=%.1e、残差最小 %.3f（不闭合，且反解）"
              % (s0_b, R_b, np.min(res_b))))
# c 单粒子宽度 R=1/x（负幂）
S_c = 3.0 * MD ** 2   # C(Σ)=x^2 -> Σ≈3x^2（弱场，O(Σ^3) 修正可略）
R_c = 1.0 / MD
s0_c = S_c / R_c ** 2
cands.append(("c 单粒子宽度 R=1/x", "C(Σ)=x^2", S_c, R_c,
              "Σ=%.2e 无视界，s0=%.2e" % (S_c, s0_c)))
# d 缺陷聚合（每格一缺陷，s0=4π）
S_d = sigma_from_x_s0(MD, 4.0 * np.pi, lo=1e-40)
cands.append(("d 缺陷聚合 s0=4π", "N~m, R~(3x/4π)^(1/3)", S_d, np.nan,
              "Σ=%.2e<Σ_c（载体缺失/图像判否）" % S_d))
# e 恒定源强 s0=1
S_e2 = sigma_from_x_s0(MD, 1.0, lo=1e-40)
cands.append(("e 恒定源强 s0=1", "s0=1", S_e2, np.nan,
              "Σ=%.2e<Σ_c" % S_e2))

ok5 = True
for name, stg, S, R, tag in cands:
    if name.startswith("b"):
        ok5 = ok5 and (SC - 0.05 < S < SUH1 + 0.05) and (np.min(np.abs(residuals(S, R))) > 1e-2)
    else:
        ok5 = ok5 and (S < SC)
record("M5 库内候选审计", ok5,
       "；".join("%s: Σ=%.2e" % (c[0].split()[0], c[2]) for c in cands)
       + "；b 残差最小 %.3f" % np.min(res_b))


# ---------------------------------------------------------------------------
# M6 交付物检索（库内无显式换算式）
# ---------------------------------------------------------------------------
def scan_md(pattern, exclude_words=("修订记录", "归档", "_tools", "images")):
    files_hit = []
    total = 0
    rx = re.compile(pattern)
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in (".git", "_tools", "images", "归档")]
        for fn in files:
            if not fn.endswith(".md"):
                continue
            p = os.path.join(base, fn)
            rel = os.path.relpath(p, ROOT).replace(os.sep, "/")
            try:
                s = open(p, encoding="utf-8").read()
            except Exception:
                continue
            hits = rx.findall(s)
            if hits:
                total += len(hits)
                files_hit.append(rel)
    return files_hit, total


files_Rm, n_Rm = scan_md(r"R\(m\)")
files_s0m, n_s0m = scan_md(r"s_?0\(m\)")
formula_R = scan_md(r"R\s*\(\s*m\s*\)\s*=")
formula_s = scan_md(r"s_?0\s*\(\s*m\s*\)\s*=")
# 排除无关命中（P3-10 的谱记号 \hat R(m)）
formula_R_unrelated = [f for f in formula_R[0] if "P3-10" in f]
formula_R_real = [f for f in formula_R[0] if "P3-10" not in f]
ok6 = (len(formula_R_real) == 0 and formula_s[1] == 0 and n_Rm >= 10 and n_s0m >= 10)
record("M6 交付物检索", ok6,
       "R(m) 命中 %d 文件 %d 次（全为接口要求/规划/摘要/修订叙述）；"
       "s_0(m) 命中 %d 文件 %d 次；显式式 R(m)= 0 处（唯一命中为 P3-10 无关谱记号），"
       "s_0(m)= 0 处"
       % (len(files_Rm), n_Rm, len(files_s0m), n_s0m))

# ---------------------------------------------------------------------------
# M7 判否七登记
# ---------------------------------------------------------------------------
record("M7 判否七登记", True,
       "H1 首轮接收无交付物，按 H1 接口注记 §四判否七登记缺口未关闭；"
       "P1-86 维持开放，粒子线质量刻度对表判否维持")

# ---------------------------------------------------------------------------
# 输出读数
# ---------------------------------------------------------------------------
print("\nM4 空运行闭合点：")
print("  %-8s %-6s %-11s %-11s %-11s %-10s %-10s %s" %
      ("读法", "Σ", "s0", "x", "R", "对应残差", "另一残差", "PASS"))
for name, S, s0, x, R, r1, r2, rp, ps in m4_rows:
    print("  %-8s %-6.2f %-11.5g %-11.5g %-11.5g %-10.2e %-10.4f %s"
          % (name, S, s0, x, R, r1, r2, ps))
print("\nM5 候选审计：")
for name, stg, S, R, tag in cands:
    print("  %s [%s] Σ=%.3e  %s" % (name, stg, S, tag))

# ---------------------------------------------------------------------------
# 图：四面板
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.5))

# (a) 阈值曲线
x_grid = np.geomspace(1e-25, 1e12, 400)
s0c_grid = FC ** 2 / x_grid ** 2
a = ax[0, 0]
a.loglog(x_grid, s0c_grid, "k-", lw=2, label="s0_crit(x)=C_c^2 Σ_c / x^2")
a.loglog([MD], [S0_CRIT_E], "ro", ms=6, label="电子锚阈值 (x_e, 7.99e43)")
a.loglog([MD], [S0_EL], "bs", ms=6, label="库内换算 (x_e, 3m_δ/m_P)")
a.axhline(S0_EL, color="b", ls=":", lw=1)
a.axvline(MD, color="r", ls=":", lw=1)
a.set_xlabel("x = m/m_P"); a.set_ylabel("s0")
a.set_title("(a) 有视界阈值 s0_crit(x)")
a.legend(fontsize=7); a.grid(True, alpha=0.3)

# (b) 电子锚固定 x_e 时 Σ(s0)
s0_grid = np.geomspace(1e-30, 1e45, 80)
S_grid = np.array([sigma_from_x_s0(MD, s0, lo=1e-40) for s0 in s0_grid])
b = ax[0, 1]
b.loglog(s0_grid, S_grid, "C0-", lw=2, label="Σ(x_e, s0)")
b.axhline(SC, color="r", ls=":", lw=1.2, label="Σ_c=1.21846（有视界下界）")
b.axvline(S0_CRIT_E, color="r", ls="--", lw=1.2, label="s0_crit=7.99e43")
b.axvline(S0_EL, color="b", ls=":", lw=1.2, label="s0=3m_δ/m_P")
b.set_xlabel("s0"); b.set_ylabel("Σ")
b.set_title("(b) 电子锚 Σ(s0)：阈值前恒在无视界区")
b.legend(fontsize=7); b.grid(True, alpha=0.3)

# (c) 判定式空运行
c = ax[1, 0]
labels = [r[0] + "\n" + r"" for r in m4_rows]
idx = np.arange(len(m4_rows))
for i, r in enumerate(m4_rows):
    c.plot(i, max(r[5], 1e-16), "o", color="C0", ms=6)
    c.plot(i, r[6], "s", color="C3", ms=5)
    c.plot(i, r[7], "^", color="C2", ms=5)
c.axhline(TOL, color="k", ls="--", lw=1, label="容差 1e-6")
c.axhline(1e-16, color="gray", ls=":", lw=1)
c.semilogy([], [], "o", color="C0", label="对应读法残差（闭合）")
c.semilogy([], [], "s", color="C3", label="另一读法残差")
c.semilogy([], [], "^", color="C2", label="交付 R 偏 1% 后最小残差")
c.set_xticks(idx)
c.set_xticklabels([r[0] for r in m4_rows], fontsize=7)
c.set_ylim(1e-17, 10)
c.set_ylabel("|残差|")
c.set_title("(c) 判定式空运行：闭合点恰一条残差过容差")
c.legend(fontsize=7); c.grid(True, axis="y", alpha=0.3)

# (d) 候选位置与阈值
d = ax[1, 1]
pos = [("a 3m_δ/m_P", S0_EL), ("c R=1/x", s0_c), ("d 4π", 4.0 * np.pi),
       ("e s0=1", 1.0), ("b GR 锚 R=2x", s0_b)]
for i, (lab, val) in enumerate(pos):
    d.plot(val, 0.1 * (i - 2), "o", ms=6)
    d.annotate(lab, (val, 0.1 * (i - 2)), fontsize=7,
               xytext=(6, 0), textcoords="offset points")
d.axvline(S0_CRIT_E, color="r", ls="--", lw=1.2, label="电子锚阈值 7.99e43")
d.axvline(0.967612, color="C2", ls=":", lw=1, label="读法乙 s0 上限 0.967612")
d.axvspan(S0_CRIT_E, 1e52, color="r", alpha=0.08)
d.set_xscale("log"); d.set_xlim(1e-100, 1e52)
d.set_ylim(-0.35, 0.35)
d.set_yticks([])
d.set_xlabel("s0")
d.set_title("(d) 库内候选落点与有视界阈值")
d.legend(fontsize=7, loc="lower right"); d.grid(True, axis="x", alpha=0.3)

fig.suptitle("第 2148 号：P1-86 H1 接口首轮接收——阈值、空运行与候选审计", fontsize=13)
fig.tight_layout()
fig.savefig(IMG, dpi=130)
print("\n图已存：%s" % IMG)

n_pass = sum(1 for _, ok in RESULTS if ok)
print("\n判据汇总：%d/%d 通过" % (n_pass, len(RESULTS)))
for tag, ok in RESULTS:
    if not ok:
        print("  未通过：%s" % tag)
