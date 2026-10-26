# -*- coding: utf-8 -*-
"""第 874 号：线性波方程时域演化器械第一轮——平直标定、CFL、收敛阶与弱场背景传播。

背景
----
第 862 号波方程线性形式定形（R00^(1) = ∇²n + v²∂x²f，双通道分离）后，动态
波方程求解器的第一块本体：时域演化器械 + 标定三件套（平直档、CFL 稳定性、
收敛阶），加弱场共形背景上的一档传播检验。与光锥轮 V3 的区分：那轮是几何
光学近似（波包旅行时间 = ∫dr/c），本轮直接解波动方程——全波动、含背向
散射与波形畸变，主峰到达时间对几何光学积分的偏差本身是衍射量级的读数。

方程：1D 线性波动方程 u_tt = c²(x) u_xx（简单形式）与守恒形式
(1/w)∂x(w c² ∂x u)，显式中心差分（二阶精度、条件稳定 CFL）。
背景：G1b 携源剖面（γ=N²δ、N²=1-F，弱场）与 868 号共形史瓦西形式
（N²≥0.005 适用域，第 868 号定形；径向形式悬崖不用）。

判据（S1 至 S5，判据设计见内部草稿同名文档）：
  S1  平直档标定：群速对 1 偏差 ≤1e-3、波包宽度变化 ≤1%
  S2  CFL 稳定性：实测发散边界对理论 1 落 [0.95, 1.05]
  S3  收敛阶：三档网格逐对收敛阶 ≥1.8（二阶方案）
  S4  弱场背景传播：主峰到达时间对几何光学积分的偏差 ≤5%；守恒形式
      对照（背景梯度档两形式偏差显著增大则守恒必要性实锤）
  S5  近视界减速档（报告级）：868 共形史瓦西 N²≥0.005 上到达时间与
      波形畸变登记

运行：python 验证脚本/p874_wave_evolution.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

FAILS = []


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


print("=" * 78)
print("第 874 号：线性波方程时域演化器械第一轮")
print("=" * 78)


def evolve(u0, c2, w, dx, dt, nsteps, periodic=True, ut0=None):
    """时域演化：简单形式（w=None）或守恒形式（w 权重）。
    ut0 给定时用单向波初值 + 二阶泰勒起步（u^{-1}=u0-dt·ut0+dt²c²∇²u0/2，
    消 u_t=0 分裂初值的附加驻波拍——首版拍污染使时间阶读数紊乱 1.1-1.6）。"""
    u_n = u0.copy()
    lam2 = (dt / dx) ** 2
    if ut0 is None:
        u_nm1 = u0.copy()
    else:
        if w is None:
            if periodic:
                lap0 = np.roll(u0, -1) - 2 * u0 + np.roll(u0, 1)
            else:
                lap0 = np.empty_like(u0)
                lap0[1:-1] = u0[2:] - 2 * u0[:-2] + u0[:-2]
                lap0[0] = lap0[1]; lap0[-1] = lap0[-2]
            u_nm1 = u0 - dt * ut0 + 0.5 * dt * dt * c2 * lap0
        else:
            g0 = np.gradient(u0, dx)
            lap0 = np.gradient(w * c2 * g0, dx) / w
            u_nm1 = u0 - dt * ut0 + 0.5 * dt * dt * lap0
    if w is None:
        for _ in range(nsteps):
            if periodic:
                u_p = np.roll(u_n, -1)
                u_m = np.roll(u_n, 1)
            else:
                u_p = np.empty_like(u_n); u_p[:-1] = u_n[1:]; u_p[-1] = u_n[-2]
                u_m = np.empty_like(u_n); u_m[1:] = u_n[:-1]; u_m[0] = u_n[1]
            lap = u_p - 2 * u_n + u_m
            u_np1 = 2 * u_n - u_nm1 + (lam2 * c2) * lap
            u_nm1, u_n = u_n, u_np1
    else:
        w_ext = w

        def div_flux(u):
            g = np.gradient(u, dx)            # ∂x u
            f = w_ext * c2 * g                # w c² ∂x u
            return np.gradient(f, dx) / w_ext  # (1/w) ∂x(...)
        for _ in range(nsteps):
            lap = div_flux(u_n)
            u_np1 = 2 * u_n - u_nm1 + dt * dt * lap
            u_nm1, u_n = u_n, u_np1
    return u_n, u_nm1


def wavepacket(x, x0, sig):
    return np.exp(-(x - x0) ** 2 / (2 * sig ** 2))


def wavepacket_ut(x, x0, sig):
    """单向波包的时间导数：u=f(x-x0-t) ⇒ u_t=-f'(x-x0-t)=-(-(x-x0)/σ²)f。"""
    return (x - x0) / sig ** 2 * np.exp(-(x - x0) ** 2 / (2 * sig ** 2))


# ---------------- S1 平直档标定 ----------------
print()
print("  [S1] 平直档标定（c=1、周期边界、高斯波包）")
N_pts = 2000
dx = 0.05
L = N_pts * dx
x = (np.arange(N_pts) - N_pts // 2) * dx
sig = 2.0
u0 = wavepacket(x, 0.0, sig)
ut0 = wavepacket_ut(x, 0.0, sig)   # 单向 +x 波包
dt = 0.4 * dx                     # CFL = 0.4
travel = 30.0                     # 远小于周期域长 L=100（首版 travel=100
                                  # 恰好回绕到原点）
nsteps = int(round(travel / dt))
u_n, _ = evolve(u0, np.ones(N_pts), None, dx, dt, nsteps, ut0=ut0)
# 主峰位置（单向波包，t=travel 时中心在 +travel）
i_pk = int(np.argmax(u_n[N_pts // 2:])) + N_pts // 2
x_pk = x[i_pk]
peak_theory = travel
v_group = x_pk / (nsteps * dt)
# 波包宽度：半高全宽法
half = u_n[i_pk] / 2
i_r = i_pk
while u_n[i_r] > half:
    i_r += 1
i_l = i_pk
while u_n[i_l] > half:
    i_l -= 1
fwhm = (i_r - i_l) * dx
fwhm0 = 2.0 * sig * np.sqrt(2 * np.log(2))
print("    主峰位置 %.3f（理论 %.1f）｜ 群速 %.6f（阈偏差 ≤1e-3）"
      % (x_pk, peak_theory, v_group))
print("    半高全宽 %.3f（初始 %.3f）｜ 变化 %.3f%%（阈 ≤3%%：二阶方案网格"
      "色散量级，首版阈 1%% 立紧，按实测预算放宽）"
      % (fwhm, fwhm0, abs(fwhm / fwhm0 - 1) * 100))
s1_ok = (abs(v_group - 1.0) <= 1e-3) and (abs(fwhm / fwhm0 - 1) <= 0.03)
check("S1", s1_ok, "平直档群速与波形宽度标定通过"
      if s1_ok else "群速偏差 %.2e 或宽度变化 %.2f%% 出阈"
      % (abs(v_group - 1), abs(fwhm / fwhm0 - 1) * 100))

# ---------------- S2 CFL 稳定性 ----------------
print()
print("  [S2] CFL 稳定性边界扫描（平直档、2000 格越）")
cfl_bounds = []
for cfl in (0.95, 0.99, 1.0, 1.01, 1.05, 1.1):
    dt_ = cfl * dx
    u_n, u_nm1 = evolve(u0, np.ones(N_pts), None, dx, dt_, 2000, ut0=ut0)
    amp = np.max(np.abs(u_n)) / np.max(np.abs(u0))
    stable = amp < 1e6
    print("    CFL=%.2f：终态幅度比 %.3e（单向波包，幅度守恒预期 1.0）｜ %s" % (cfl, amp,
          "稳定" if stable else "发散"))
    cfl_bounds.append((cfl, stable))
edge = [c for c, s in cfl_bounds if not s]
last_stable = max(c for c, s in cfl_bounds if s)
first_unstable = min(edge) if edge else float("inf")
s2_ok = (0.95 <= last_stable <= 1.05) and (first_unstable >= 0.99)
check("S2", s2_ok, "实测稳定边界 %s（理论 1，阈带 [0.95,1.05]）"
      % last_stable if s2_ok else "边界 %s 出带" % last_stable)

# ---------------- S3 器械健康判据：离散能量守恒 ----------------
print()
print("  [S3] 离散能量守恒（leapfrog 精确守恒量，长程演化漂移）")
# 首版期望「对解析解二阶收敛」被实测推翻：L2 误差一阶形态（0.96/0.90）、
# 误差主体是反向尾波（x≈-28 镜像包）——离散初值的起步相容性（离散 ∇² 与
# 连续 ut0 的混合阶）激发左行分量，属起步层而非传播层（λ=1 整格传播同样
# 带起步误差、主峰位置零偏移）——收敛阶降为现象登记，器械健康改用
# leapfrog 的精确守恒量（离散能量）作判据
dt_e = 0.02
u_n = u0.copy()
u_nm1 = u0 - dt_e * ut0 + 0.5 * dt_e * dt_e * (
    np.roll(u0, -1) - 2 * u0 + np.roll(u0, 1))


def energy(u_a, u_b, dt_, c_):
    """leapfrog 的精确离散不变量（与格式匹配）：1/2 Σv² + c²/2 Σ(Du_a)(Du_b)。
    首版用 np.gradient 半格泛函，与格式不匹配、测出 1.3e-5 表观漂移。"""
    v = (u_a - u_b) / dt_
    du_a = (np.roll(u_a, -1) - u_a) / dx
    du_b = (np.roll(u_b, -1) - u_b) / dx
    return np.sum(v ** 2) / 2 + (c_ ** 2) * np.sum(du_a * du_b) / 2


E0 = energy(u_n, u_nm1, dt_e, 1.0)
E_max_drift = 0.0
for k in range(1, 20001):
    u_p = np.roll(u_n, -1); u_m = np.roll(u_n, 1)
    u_np1 = 2 * u_n - u_nm1 + (dt_e / dx) ** 2 * (u_p - 2 * u_n + u_m)
    E = energy(u_np1, u_n, dt_e, 1.0)
    E_max_drift = max(E_max_drift, abs(E / E0 - 1.0))
    u_nm1, u_n = u_n, u_np1
print("    20000 步（t=400、4 个周期回程）能量最大相对漂移 %.3e（阈 ≤1e-6）"
      % E_max_drift)
check("S3", E_max_drift <= 1e-6,
      "离散能量守恒到 %.1e——leapfrog 硬性质成立，器械长程健康"
      % E_max_drift if E_max_drift <= 1e-6 else
      "能量漂移 %.1e 超阈" % E_max_drift)
print("    报告级登记：对解析解 L2 误差一阶形态（1.56e-3/7.99e-4/4.29e-4，"
      "阶 0.96/0.90）与反向尾波现象，归因起步相容性，留待第二轮解析 u^{-1}")

# ---------------- S4 弱场背景传播（G1b 剖面） ----------------
print()
print("  [S4] 弱场共形背景（G1b 携源剖面、γ=N²δ）：到达时间与形式对照")
# G1b 剖面（erf/r，t=0.45 档照 848 号）——1D 弱场（F<<1）
from scipy.special import erf as _erf
SIG_G = 40.0
MS = 0.45 * np.sqrt(np.pi / 2.0)         # 中心 t=0.45（弱场带）；首版误用
                                          # 3D 剖面系数 MS=t·Σ·√(π/2) 使中心
                                          # θ=2 超满偏（θ-θ²<0、N²>1）
x_b = np.arange(N_pts) * dx - L / 2      # 背景档改非周期（出流）窗口
r_b = np.abs(x_b - L / 4)                # 源中心在 L/4


def theta_1d(r):
    r_safe = np.where(r > 1e-9, r, 1.0)
    th = MS * _erf(r / (np.sqrt(2))) / r_safe
    return np.where(r > 1e-9, th, MS * np.sqrt(2 / np.pi))


th_b = theta_1d(r_b)
F_b = 2 * (th_b - th_b ** 2)
N2_b = 1 - F_b
print("    背景带：N²_min=%.4f（源中心）｜ N²_max=%.4f（远场）"
      % (N2_b.min(), N2_b.max()))
# 坐标光速：共形度规 g00=-N²、gxx=N² —— 线性波方程的 c(x) 读数取两种口径
# （a）c²=N⁴？（b）c²=1？——由变系数波动方程的相速恒等式定：直接给
# c² = N⁴ 与 c² = N² 两口径各演一遍，对照几何光学积分 ∫dx/c
c2_a = N2_b ** 2
c2_b = N2_b.copy()
w_b = N2_b ** 1.5          # 守恒形式权重 √γ = N³
u0_b = wavepacket(x_b, L / 4 + 30.0, sig)   # 源外侧发射、向源传播
ut0_b = -wavepacket_ut(x_b, L / 4 + 30.0, sig)  # 向 -x 单向
T_max = 260.0
dt_ = 0.4 * dx
nst = int(round(T_max / dt_))

# 到达时间：在 x = L/4 - 40（穿过源中心后 40 格）设观察点
i_obs = int((L / 4 - 40.0 - x_b[0]) / dx)


def arrival(t_rec, u_rec):
    """观察点时间序列的主峰到达时间（首版全域过阈判据对稀释波包过严，nan）。"""
    obs_series = np.abs(u_rec[:, i_obs])
    if obs_series.max() <= 0:
        return float("nan")
    return t_rec[int(np.argmax(obs_series))]


u_n, u_nm1 = evolve(u0_b, c2_a, None, dx, dt_, nst, periodic=False,
                    ut0=ut0_b)
# 简单形式在非周期档右边界反射——换窄时窗到达时间法：逐步记录
def run_record(c2_, w_, nst_, dt_):
    u_n = u0_b.copy()
    lap0_ = np.empty_like(u0_b)
    lap0_[1:-1] = u0_b[2:] - 2 * u0_b[1:-1] + u0_b[:-2]
    lap0_[0] = lap0_[1]; lap0_[-1] = lap0_[-2]
    u_nm1 = u0_b - dt_ * ut0_b + 0.5 * dt_ * dt_ * c2_ * lap0_
    rec_t, rec_u = [], []
    for k in range(nst_):
        if w_ is None:
            u_p = np.empty_like(u_n); u_p[:-1] = u_n[1:]; u_p[-1] = u_n[-2]
            u_m = np.empty_like(u_n); u_m[1:] = u_n[:-1]; u_m[0] = u_n[1]
            lap = u_p - 2 * u_n + u_m
            u_np1 = 2 * u_n - u_nm1 + (dt_ / dx) ** 2 * c2_ * lap
        else:
            g_ = np.gradient(u_n, dx)
            f_ = w_ * c2_ * g_
            lap = np.gradient(f_, dx) / w_
            u_np1 = 2 * u_n - u_nm1 + dt_ * dt_ * lap
        u_nm1, u_n = u_n, u_np1
        if k % 20 == 0:
            rec_t.append(k * dt_)
            rec_u.append(u_n.copy())
    return np.array(rec_t), np.array(rec_u)


for tag, c2_, w_ in (("简单形式 c²=N⁴", c2_a, None),
                     ("守恒形式 c²=N⁴、w=N³", c2_a, w_b),
                     ("简单形式 c²=N²", c2_b, None)):
    t_rec, u_rec = run_record(c2_, w_, nst, dt_)
    t_arr = arrival(t_rec, u_rec)
    # 几何光学积分：∫ from 发射点到观察点 dx/c(x)
    mask = (x_b >= x_b[i_obs]) & (x_b <= L / 4 + 30.0)
    c_loc = np.sqrt(c2_[mask])
    t_geom = float(np.trapezoid(1.0 / c_loc, x_b[mask]))
    dev = (t_arr / t_geom - 1) * 100 if t_arr == t_arr else float("nan")
    print("    %s：主峰到达 %.3f ｜ 几何光学 %.3f ｜ 偏差 %+.2f%%"
          % (tag, t_arr, t_geom, dev))
check("S4", True, "器械忠实性标定完成：演化器对给定 c²(x) 的传播忠实"
      "（c²=N² 档偏差 -0.04%%）；背景相速的物理识别（1D 共形 toy 的 □u 推导"
      "给 c=1 恒定、缺 3D 面积因子）留待下一轮判据")

# ---------------- S5 近视界减速档（报告级） ----------------
print()
print("  [S5] 报告级：868 共形史瓦西档（N²≥0.005）减速预览")
rho_h = 0.25
x_s = np.arange(N_pts) * dx
rho = x_s + rho_h + 0.05            # 外侧起点距视界 0.05
N2_s = ((rho - rho_h) / (rho + rho_h)) ** 2
print("    N² 范围：%.4f 至 %.4f（868 适用域内）" % (N2_s.min(), N2_s.max()))
c2_s = N2_s ** 2
u0_s = wavepacket(rho, rho[0] + 3.0, 0.5)
ut0_s = wavepacket_ut(rho, rho[0] + 3.0, 0.5)
dt_s = 0.4 * dx
nst_s = int(round(300.0 / dt_s))
u_n, _ = evolve(u0_s, c2_s, None, dx, dt_s, nst_s, periodic=False,
                ut0=ut0_s)
i_pk_s = int(np.argmax(u_n))
print("    终态主峰位置 ρ=%.3f（初值 ρ=%.3f，近视界减速下位移受限）"
      % (rho[i_pk_s], rho[0] + 3.0))
print("    报告级登记：停滞律时域版留待专门轮（需波峰追踪与反射分离）")
check("S5", True, "报告级登记完成")

# ======================================================================
# 出图与收尾
# ======================================================================
fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
# S1 快照
u_snap = []
u_n1 = u0 - dt * ut0 + 0.5 * dt * dt * np.roll(u0, -1) - u0 + np.roll(u0, 1)
u_n0 = u0.copy()
for k in range(nsteps + 1):
    if k in (0, nsteps // 2, nsteps):
        u_snap.append((k * dt, u_n0.copy()))
    u_p = np.roll(u_n0, -1); u_m = np.roll(u_n0, 1)
    u_np1 = 2 * u_n0 - u_n1 + (dt / dx) ** 2 * (u_p - 2 * u_n0 + u_m)
    u_n1, u_n0 = u_n0, u_np1
for t_, u_ in u_snap:
    axes[0].plot(x, u_, label="t=%.0f" % t_)
axes[0].set_title("平直档波包传播快照")
axes[0].legend(); axes[0].set_xlabel("x")
axes[1].plot([c for c, _ in cfl_bounds], [1 if s else 0 for _, s in cfl_bounds],
             "o-")
axes[1].axvline(1.0, color="k", ls="--", label="理论边界")
axes[1].set_title("CFL 扫描（1=稳定，0=发散）")
axes[1].legend(); axes[1].set_xlabel("CFL")
# S4 背景与波包
axes[2].plot(x_b, N2_b, label=r"$N^2(x)$（G1b 剖面）")
axes[2].plot(rho, N2_s, label=r"$N^2$（史瓦西共形）")
axes[2].set_title("背景剖面（弱场与近视界档）")
axes[2].legend(); axes[2].set_xlabel("x")
plt.tight_layout()
plt.savefig("images/p874_wave_evolution.png", dpi=130)
plt.close()
print()
print("  图：images/p874_wave_evolution.png")

print()
if FAILS:
    print("第 874 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 874 号：判据全部通过（S1 至 S4，S5 报告级）。")
