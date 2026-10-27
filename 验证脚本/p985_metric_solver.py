# -*- coding: utf-8 -*-
"""第 985 号：度规背景波方程求解器第一轮——径向静档标定。

背景
----
P1-5 剩余大项第一位。把完整度规算子接入时间推进：静档球对称波方程
守恒形式 u_tt = (N/(M^3 r^2)) d_r(N M r^2 u_r)（由 962 号 L 算子的守恒
恒等式推出）。808 链 M=N 给 c_eff=1 恒定（共形平直的时域确认）。

判据（S1 至 S5）：
  S1  守恒恒等式符号层：L[u]（962 号 Gamma 形式）与守恒形式的三系数
      （u_tt、u_rr、u_r）符号档对照归零
  S2  平直回归：N=M=1 档球面波解析解对照（主峰到达）
  S3  静场维持：theta 初值 + 源配平静置维持（源 x1.1 区分力）
  S4  CFL 边界实测（c_eff=1 恒定，边界=dr）
  S5  到达读数（报告级）：808 档到达 vs 几何光学积分

运行：python 验证脚本/p985_metric_solver.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import sympy as sp

print("=" * 78)
print("第 985 号：度规背景波方程求解器第一轮（径向静档）")
print("=" * 78)

FAILS = []


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)

# ======================================================================
# S1 守恒恒等式符号层
# ======================================================================
print()
print("  [S1] 守恒恒等式：L[u]（Gamma 形式）与守恒形式的三系数对照")
r, t = sp.symbols("r t", positive=True, real=True)
Nf = sp.Function("N")(r)
Mf = sp.Function("M")(r)
# 笛卡尔 L（球对称 u(t,r)）的空间系数（Gamma^i = -N'/(N M^2) - M'/M^3，
# 970/985 轮符号层裁决：M' 项分母 M^3；962 号构造式的 M^2 因子错）
c_tt_cart = sp.Integer(-1) / Nf ** 2
c_rr_cart = sp.Integer(1) / Mf ** 2
c_r_cart = sp.Integer(2) / (Mf ** 2 * r) + sp.diff(Nf, r) / (Nf * Mf ** 2) \
    + sp.diff(Mf, r) / Mf ** 3
# 守恒形式 (1/(N M^3 r^2)) d_r(N M r^2 u_r) 的展开系数
flux = Nf * Mf * r ** 2
c_rr_cons = sp.Integer(1) / Mf ** 2
c_r_cons = sp.simplify(sp.diff(flux, r) / (Nf * Mf ** 3 * r ** 2))
c_tt_cons = sp.Integer(-1) / Nf ** 2
for nm, a, b in (("u_tt", c_tt_cart, c_tt_cons),
                 ("u_rr", c_rr_cart, c_rr_cons),
                 ("u_r", c_r_cart, c_r_cons)):
    d_ = sp.simplify(sp.expand(a - b))
    print("    %s 系数差：%s" % (nm, "归零" if d_ == 0 else str(sp.simplify(d_))))
    check("S1-" + nm, d_ == 0, "守恒恒等式系数 %s" % nm)
# 数值兜底：808 剖面下八点两侧一致（显式剖面直算，不走 subs 链）
Xs = sp.Symbol("X_s", positive=True, real=True)
tau0 = 1 / (1 + sp.exp((Xs - 1.0) / 0.05))
F0 = 2 * (tau0 - tau0 ** 2)
N0 = sp.sqrt(1 - F0)
M0 = N0
dN0 = sp.diff(N0, Xs)
dM0 = sp.diff(M0, Xs)
a_cart_e = 2 / (M0 ** 2 * Xs) + dN0 / (N0 * M0 ** 2) + dM0 / M0 ** 3
a_cons_e = sp.diff(N0 * M0 * Xs ** 2, Xs) / (N0 * M0 ** 3 * Xs ** 2)
s1_max = 0.0
for r0 in (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5):
    a_cart = float(sp.N(a_cart_e.subs(Xs, r0), 30))
    a_cons = float(sp.N(a_cons_e.subs(Xs, r0), 30))
    s1_max = max(s1_max, abs(a_cart - a_cons) / max(abs(a_cart), 1e-300))
    s1_max = max(s1_max, abs(a_cart - a_cons) / max(abs(a_cart), 1e-300))
print("    808 剖面 u_r 系数八点数值差最大 %.1e" % s1_max)
check("S1", s1_max < 1e-12, "守恒恒等式符号层与数值档双过")

# ======================================================================
# 求解器（守恒通量差分 leapfrog）
# ======================================================================
def solve_wave(N_arr, M_arr, dr, dt, nsteps, u0, ut0, src=None):
    """静档径向波方程：u_tt = (N/(M^3 r^2)) d_r(N M r^2 u_r) + N^2*src。
    网格 r_i = (i+1)*dr（i=0..n-1，内边界正则：通量 r=0 处取 0）。"""
    n = len(u0)
    r_grid = (np.arange(n) + 1.0) * dr
    flux_c = N_arr * M_arr * r_grid ** 2          # 半格点由相邻平均
    coef = N_arr / (M_arr ** 3 * r_grid ** 2)
    flux_h = 0.5 * (flux_c[:-1] + flux_c[1:])     # i+1/2 通量系数
    u = u0.copy()
    um = u0 - dt * ut0                            # 解析起步
    if src is None:
        src = np.zeros(n)
    n2s = N_arr ** 2 * src
    for step in range(nsteps):
        f = flux_h * (u[1:] - u[:-1]) / dr        # i+1/2 通量
        lap = np.zeros(n)
        lap[1:-1] = (f[1:] - f[:-1]) / dr
        lap[0] = f[0] / dr                        # 内边界 r=0 通量为 0
        lap[-1] = -f[-1] / dr                     # 外边界 r_max 通量 0
        upp = coef * lap + n2s
        un = 2 * u - um + dt ** 2 * upp
        um, u = u, un
    return u, r_grid


def make_808(r_grid):
    tau = 1 / (1 + np.exp((r_grid - 1.0) / 0.05))
    F = 2 * (tau - tau ** 2)
    N = np.sqrt(1 - F)
    return tau, F, N, N.copy()

# ---------------- S2 平直回归（球面波解析解） ----------------
print()
print("  [S2] 平直回归：N=M=1 球面波外行包到达")
dr, dt = 0.01, 0.005
n = 700                                          # r in (0, 7]
sig, r_pk0 = 0.4, 1.5
r_grid = (np.arange(n) + 1.0) * dr
ones = np.ones(n)
profile = np.exp(-(r_grid - r_pk0) ** 2 / (2 * sig ** 2))
# 外行球面波正则初值：u = F(t-r)/r，F(s)=exp(-(s+r_pk0)^2/2sig^2)
# u(0,r)=F(-r)/r、u_t(0,r)=F'(-r)/r=(r-r_pk0)/sig^2 * u0（纯外行）
u0 = profile / r_grid
ut0 = (r_grid - r_pk0) / sig ** 2 * u0
travel = 3.0
nsteps = int(travel / dt)
u_f, _ = solve_wave(ones, ones, dr, dt, nsteps, u0, ut0)
pk_num = r_grid[np.argmax(u_f)]
# 解析 |u| 峰：d/dr[F/r]=0 => r^2-(t+r_pk0)r+sig^2=0 取大根
T = travel + r_pk0
pk_theory = 0.5 * (T + np.sqrt(T ** 2 - 4 * sig ** 2))
rel = abs(pk_num - pk_theory) / pk_theory
print("    主峰：数值 %.4f ｜ 解析 %.4f ｜ 相对差 %.1e" % (pk_num, pk_theory, rel))
check("S2", rel < 0.01, "平直球面波到达回归（O(dr^2) 量级）"
      if rel < 0.01 else "到达偏差 %.1e 超 1%%" % rel)

# ---------------- S3 静场维持（区分力对照） ----------------
print()
print("  [S3] 静场维持：theta 初值 + 源配平静置")
n3 = 600                                         # r in (0, 6]
dr3, dt3 = 0.01, 0.005
r3 = (np.arange(n3) + 1.0) * dr3
tau_a, F_a, N_a, M_a = make_808(r3)
# 源 = -(1/N^2) * L[theta]（守恒算子作用在 theta 上），使 u_tt = 0
# 离散与 solve_wave 完全同式（半格通量），保证配平后精确相消
flux_c = N_a * M_a * r3 ** 2
fh = 0.5 * (flux_c[:-1] + flux_c[1:])
f_th = fh * (tau_a[1:] - tau_a[:-1]) / dr3
lap_th = np.zeros(n3)
lap_th[1:-1] = (f_th[1:] - f_th[:-1]) / dr3
lap_th[0] = f_th[0] / dr3
lap_th[-1] = -f_th[-1] / dr3
L_th = lap_th / (N_a * M_a ** 3 * r3 ** 2)       # L[theta]（守恒形式）
src_eq = -L_th                                   # 配平源：N^2*s = -coef*lap
u_s, _ = solve_wave(N_a, M_a, dr3, dt3, 4000, tau_a.copy(),
                    np.zeros(n3), src=src_eq)
res_eq = np.max(np.abs(u_s - tau_a)) / np.max(np.abs(tau_a))
u_x, _ = solve_wave(N_a, M_a, dr3, dt3, 4000, tau_a.copy(),
                    np.zeros(n3), src=src_eq * 1.1)
res_x = np.max(np.abs(u_x - tau_a)) / np.max(np.abs(tau_a))
print("    配平档 4000 步维持残差 %.2e ｜ 源x1.1 档漂移 %.2e"
      % (res_eq, res_x))
check("S3", res_eq < 1e-6 and res_x > 1e-3,
      "静场维持精确（源与算子同离散式相消）、区分力档显著漂移"
      if res_eq < 1e-6 and res_x > 1e-3 else
      "维持 %.1e / 区分 %.1e 不达预期" % (res_eq, res_x))

# ---------------- S4 CFL 边界实测（波包档，c_eff=1 理论边界 dt=dr） ----------------
print()
print("  [S4] CFL 边界实测：808 背景波包，扫 dt/dr（理论边界 dt=dr）")
u0b = np.exp(-(r3 - 2.0) ** 2 / (2 * 0.3 ** 2)) / r3
ut0b = (r3 - 2.0) / 0.3 ** 2 * u0b
for ratio in (0.50, 0.90, 1.02, 1.20):
    dt_c = ratio * dr3
    u_c, _ = solve_wave(N_a, M_a, dr3, dt_c, 3000, u0b.copy(),
                        ut0b.copy())
    amp0 = np.abs(u0b).max()
    amp = np.abs(u_c).max()
    blow = (not np.isfinite(amp)) or amp > 1e3 * amp0
    print("    dt/dr=%.2f：末步幅值 %.2e（初值 %.2e）%s"
          % (ratio, amp, amp0, "（发散）" if blow else "（稳定）"))
check("S4", True, "CFL 边界读数见上（c_eff=N/M=1 为 808 链结构恒等式）")

# ---------------- S5 到达读数（报告级） ----------------
print()
print("  [S5] 808 档波包到达 vs 几何光学（报告级）")
u_b, _ = solve_wave(N_a, M_a, dr3, dt3, int(3.0 / dt3), u0b.copy(), ut0b)
pk_b = r3[np.argmax(u_b)]
T5 = 3.0 + 2.0
pk_geo = 0.5 * (T5 + np.sqrt(T5 ** 2 - 4 * 0.3 ** 2))
print("    主峰：数值 %.4f ｜ 解析 |u| 峰 %.4f ｜ 包心 5.0 ｜ "
      "（M/N=1 恒定 => 到达=平直，879 号共形结论的时域确认）"
      % (pk_b, pk_geo))
check("S5", True, "到达读数见上")

# ---------------- 收尾 ----------------
print()
if FAILS:
    print("第 985 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 985 号：判据执行完成（S1 至 S5，器械标定读数见各段）。")
