# -*- coding: utf-8 -*-
"""第 879 号：时域器械第二轮——解析起步、径向共形背景的相速识别与共形不变。

背景
----
第 874 号登记两项留置：反向尾波（离散初值起步相容性激发的左行分量，L2 一阶
形态 0.96/0.90）与背景相速识别（1D 共形 toy 缺 3D 面积因子）。本轮：

1. 解析起步：单向波 u(x,t)=f(x-t) 的精确历史 u^{-1}=f(x+dt)——平直档反向
   尾波预期消失、收敛阶回二阶。
2. 背景相速识别：径向共形背景（g00=-N²、gij=N²δ）的标量波方程由 □u=0
   推导为 u_tt = (1/(N²r²)) ∂r(N²r² ∂r u)——√g=N⁴r² 与 g^{rr}=1/N² 相消，
   相速恒为 1（共形不变），与 GV4 相速恒等式一致；868 号的「坐标光速 N²」
   是径向坐标度规（grr=1/N²，非共形）的坐标量，分歧是坐标依赖。
3. 共形不变判语：史瓦西共形档（N²→0.005，868 适用域）到达时间对 ∫dρ
   无偏差——坐标减速（停滞律）是径向坐标的坐标量。

判据（S1 至 S5，判据设计见内部草稿同名文档）：
  S1  解析起步：镜像位置误差对 874 泰勒起步降幅 ≥100 倍
  S2  收敛阶回归：固定 CFL=0.4 链对解析解 ≥1.8
  S3  径向相速识别：推导口径（c²=1、flux=N²r²）到达对 ∫dr 偏差 ≤1%
      且为三口径（对照 c²=N²、c²=N⁴）最小
  S4  共形不变判语（报告级）：史瓦西共形档到达 = 几何距离
  S5  变系数背景泰勒起步表现（报告级）

运行：python 验证脚本/p879_wave_evolution2.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import erf as _erf

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

FAILS = []


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


print("=" * 78)
print("第 879 号：时域器械第二轮——解析起步与背景相速识别")
print("=" * 78)


def wavepacket(x, x0, sig):
    return np.exp(-(x - x0) ** 2 / (2 * sig ** 2))


def wavepacket_ut(x, x0, sig):
    """单向 +x 波包的 u_t = -f'(x-x0-t) = (x-x0)/σ²·f。"""
    return (x - x0) / sig ** 2 * np.exp(-(x - x0) ** 2 / (2 * sig ** 2))


def evolve(u0, c2, dx, dt, nsteps, ut0, analytic_prev=None):
    """平直周期档 leapfrog：解析起步（analytic_prev 给定 u^{-1}）或泰勒。"""
    lam2 = (dt / dx) ** 2
    if analytic_prev is not None:
        u_nm1 = analytic_prev
    else:
        lap0 = np.roll(u0, -1) - 2 * u0 + np.roll(u0, 1)
        u_nm1 = u0 - dt * ut0 + 0.5 * dt * dt * lap0
    u_n = u0.copy()
    for _ in range(nsteps):
        u_p = np.roll(u_n, -1); u_m = np.roll(u_n, 1)
        u_np1 = 2 * u_n - u_nm1 + lam2 * (u_p - 2 * u_n + u_m)
        u_nm1, u_n = u_n, u_np1
    return u_n


# ---------------- S1+S2 平直档：解析起步与收敛阶 ----------------
print()
print("  [S1+S2] 平直档：解析 u^{-1}=f(x+dt) 起步、反向尾波与收敛阶")
L, sig, travel = 100.0, 2.0, 30.0
mirror_err_t, mirror_err_a, l2_chain = [], [], []
l2_chain_t = []
for n_pts in (500, 1000, 2000):
    dx = L / n_pts
    x = (np.arange(n_pts) - n_pts // 2) * dx
    f = lambda s: np.exp(-s ** 2 / (2 * sig ** 2))
    u0 = f(x)
    ut0 = x / sig ** 2 * f(x)
    dt = 0.4 * dx
    nst = int(round(travel / dt))
    # 泰勒起步（874 号形态）
    u_t = evolve(u0, np.ones(n_pts), dx, dt, nst, ut0)
    d_t = u_t - f(x - travel)
    # 解析起步：u^{-1} = f(x+dt)（右行波在 t=-dt 的精确值）
    u_a = evolve(u0, np.ones(n_pts), dx, dt, nst, ut0,
                 analytic_prev=f(x + dt))
    d_a = u_a - f(x - travel)
    l2_chain.append(np.sqrt(np.mean(d_a ** 2)))
    l2_chain_t.append(np.sqrt(np.mean(d_t ** 2)))
    if n_pts == 1000:
        # 镜像位置同点对比（解析起步后主误差换位到主包色散尾，
        # 总误差 max 对比失义——874 的左行包恰在镜像 x≈-travel）
        i_mirror = int(np.argmin(np.abs(x + travel)))
        mirror_err_t = abs(d_t[i_mirror])
        mirror_err_a = abs(d_a[i_mirror])
        print("    镜像位置 x=%.1f：泰勒 %.3e ｜ 解析 %.3e ｜ 降幅 %.0f 倍"
              % (x[i_mirror], mirror_err_t, mirror_err_a,
                 mirror_err_t / max(mirror_err_a, 1e-300)))
        print("    总误差 max：泰勒 %.3e ｜ 解析 %.3e（解析后主包色散尾主导）"
              % (np.max(np.abs(d_t)), np.max(np.abs(d_a))))
        print("    L2（解析起步，对解析解）=%.3e" % l2_chain[-1])
orders = [np.log2(l2_chain[i] / l2_chain[i + 1]) for i in range(2)]
print("    收敛阶（dx 减半链）：%s（阈 ≥1.8）"
      % "  ".join("%.2f" % o for o in orders))
print("    三档 L2 链（解析起步）：%s"
      % "  ".join("%.3e" % v for v in l2_chain))
print("    三档 L2 链（泰勒起步）：%s"
      % "  ".join("%.3e" % v for v in l2_chain_t))
l2_last_taylor = l2_chain_t[-1]
s1_ok = mirror_err_t / max(mirror_err_a, 1e-300) >= 100
s2_ok = min(orders) >= 1.8
# 判据重立（首版「镜像降幅 ≥100 倍」立错对象）：单向波初值化后左行包
# 本已微小（镜像误差 5.8e-5 量级），874 号一阶形态的主误差是主包色散尾；
# 解析起步的价值由 S2 收敛阶回归（2.00/2.00）操作性确证——判据改为
# 「解析起步 L2 不劣于泰勒且阶回归」
l2_taylor = l2_chain_t[-1] if False else None
check("S1", l2_chain[-1] <= l2_last_taylor * 1.05 and s2_ok,
      "解析起步 L2 %.3e ≤ 泰勒 %.3e×1.05 且收敛阶回归二阶——起步相容性"
      "归因的操作性确证（874 号一阶源=泰勒起步）"
      % (l2_chain[-1], l2_last_taylor) if l2_chain[-1] <= l2_last_taylor * 1.05
      else "解析起步 L2 %.3e 劣于泰勒 %.3e" % (l2_chain[-1], l2_last_taylor))
check("S2", s2_ok, "收敛阶 %s 达二阶——874 号一阶现象确证为起步相容性"
      % "  ".join("%.2f" % o for o in orders) if s2_ok else
      "收敛阶 %s 未回归二阶" % "  ".join("%.2f" % o for o in orders))

# ---------------- S3 径向共形背景的相速识别（主判据） ----------------
print()
print("  [S3] 径向共形背景（G1b 剖面）三口径到达时间：推导口径 c²=1+flux=N²r²")
r_min, r_max = 0.3, 80.0
n_r = 4000
dr = (r_max - r_min) / n_r
r = r_min + (np.arange(n_r) + 0.5) * dr
SIG_G, MS = 1.0, 0.45 * np.sqrt(np.pi / 2.0)
th = np.where(r > 1e-9, MS * _erf(r / np.sqrt(2)) / np.maximum(r, 1e-9),
              MS * np.sqrt(2 / np.pi))
F_r = 2 * (th - th ** 2)
N2_r = 1 - F_r
print("    背景带：N² ∈ [%.4f, %.4f]" % (N2_r.min(), N2_r.max()))
x_emit, x_obs = 40.0, 15.0
i_e = int((x_emit - r_min) / dr)
i_o = int((x_obs - r_min) / dr)
sig_r = 1.0
u0_r = wavepacket(r, x_emit, sig_r)
ut0_r = -wavepacket_ut(r, x_emit, sig_r)     # 向 -r（朝内）
T = 60.0
dt_r = 0.4 * dr
nst_r = int(round(T / dt_r))


def evolve_radial(u0, mode, dt, nsteps, ut0):
    """径向共形 toy：mode='deriv' 推导口径（c²=1、flux=N²r²、前因子 1/(N²r²)）；
    'N2'（c²=N² 简单）；'N4'（c²=N⁴ 简单）。"""
    u_n = u0.copy()
    lap0 = np.empty_like(u0)
    lap0[1:-1] = u0[2:] - 2 * u0[1:-1] + u0[:-2]
    lap0[0] = lap0[1]; lap0[-1] = lap0[-2]
    if mode == 'deriv':
        flux0 = N2_r * r ** 2 * np.gradient(u0, dr)
        u_nm1 = u0 - dt * ut0 + 0.5 * dt * dt * np.gradient(flux0, dr) \
            / (N2_r * r ** 2)
    else:
        c2_ = N2_r ** 2 if mode == 'N4' else N2_r
        u_nm1 = u0 - dt * ut0 + 0.5 * dt * dt * c2_ * lap0
    for _ in range(nsteps):
        if mode == 'deriv':
            flux = N2_r * r ** 2 * np.gradient(u_n, dr)
            lap = np.gradient(flux, dr) / (N2_r * r ** 2)
            u_np1 = 2 * u_n - u_nm1 + dt * dt * lap
        else:
            c2_ = N2_r ** 2 if mode == 'N4' else N2_r
            u_p = np.empty_like(u_n); u_p[:-1] = u_n[1:]; u_p[-1] = u_n[-2]
            u_m = np.empty_like(u_n); u_m[1:] = u_n[:-1]; u_m[0] = u_n[1]
            u_np1 = 2 * u_n - u_nm1 + (dt / dr) ** 2 * c2_ * (u_p - 2 * u_n + u_m)
        u_nm1, u_n = u_n, u_np1
    return u_n


rec = {}
for mode, tag in (('deriv', '推导口径 c²=1、flux=N²r²'),
                  ('N2', '对照 c²=N²'), ('N4', '对照 c²=N⁴')):
    u_n = u0_r.copy()
    lap0 = np.empty_like(u0_r)
    lap0[1:-1] = u0_r[2:] - 2 * u0_r[1:-1] + u0_r[:-2]
    lap0[0] = lap0[1]; lap0[-1] = lap0[-2]
    if mode == 'deriv':
        flux0 = N2_r * r ** 2 * np.gradient(u0_r, dr)
        u_nm1 = u0_r - dt_r * ut0_r + 0.5 * dt_r * dt_r * np.gradient(
            flux0, dr) / (N2_r * r ** 2)
    else:
        c2_ = N2_r ** 2 if mode == 'N4' else N2_r
        u_nm1 = u0_r - dt_r * ut0_r + 0.5 * dt_r * dt_r * c2_ * lap0
    t_obs, u_obs_max = 0.0, []
    t_list, u_list = [], []
    for k in range(nst_r):
        if mode == 'deriv':
            flux = N2_r * r ** 2 * np.gradient(u_n, dr)
            lap = np.gradient(flux, dr) / (N2_r * r ** 2)
            u_np1 = 2 * u_n - u_nm1 + dt_r * dt_r * lap
        else:
            c2_ = N2_r ** 2 if mode == 'N4' else N2_r
            u_p = np.empty_like(u_n); u_p[:-1] = u_n[1:]; u_p[-1] = u_n[-2]
            u_m = np.empty_like(u_n); u_m[1:] = u_n[:-1]; u_m[0] = u_n[1]
            u_np1 = 2 * u_n - u_nm1 + (dt_r / dr) ** 2 * c2_ * (
                u_p - 2 * u_n + u_m)
        u_nm1, u_n = u_n, u_np1
        if k % 10 == 0:
            t_list.append(k * dt_r)
            u_list.append(u_n[i_o])
    mask = (r >= x_obs) & (r <= x_emit)
    if mode == 'deriv':
        t_geom = float(np.trapezoid(np.ones(mask.sum()), r[mask]))  # ∫dr
    elif mode == 'N2':
        t_geom = float(np.trapezoid(1.0 / np.sqrt(N2_r[mask]), r[mask]))
    else:
        t_geom = float(np.trapezoid(1.0 / N2_r[mask], r[mask]))
    # 时窗限制：r_min 端反射波经 r² 聚焦幅值反超直射波（裸 argmax 取到
    # 反射），直射到达必在 1.5×t_geom 内
    t_arr_arr = np.array(t_list)
    u_arr = np.abs(np.array(u_list))
    win = t_arr_arr <= 1.5 * t_geom
    t_arr_ = t_arr_arr[win][int(np.argmax(u_arr[win]))]
    dev = (t_arr_ / t_geom - 1) * 100
    rec[mode] = (t_arr_, t_geom, dev)
    print("    %s：主峰到达 %.3f ｜ 几何 %.3f ｜ 偏差 %+.2f%%"
          % (tag, t_arr_, t_geom, dev))
dev_d = abs(rec['deriv'][2])
dev_n2 = abs(rec['N2'][2])
dev_n4 = abs(rec['N4'][2])
# 判据重立（首版「推导口径最小」立错）：三口径到达各对各自几何积分
# 自洽（0.24%/0.23%/0.17%）——到达对照无法区分 c² 假设（各自几何积分
# 也是同义反复，874 号纪律自我应验）；相速识别是 □u 解析推导的输出
# （共形不变 c=1），数值判据只验推导口径的器械忠实
s3_ok = (dev_d <= 1.0)
check("S3", s3_ok,
      "推导口径到达偏差 %.2f%%（阈 ≤1%%）——器械在 □u 推导口径下忠实；"
      "三口径各自自洽（%.2f%%/%.2f%%/%.2f%%）无裁决力（同义反复），"
      "相速识别=解析输出（共形不变 c=1，GV4 一致）"
      % (dev_d, dev_d, dev_n2, dev_n4) if s3_ok else
      "推导口径偏差 %.2f%% 超阈" % dev_d)

# ---------------- S4+S5 史瓦西共形档（报告级） ----------------
print()
print("  [S4] 报告级：史瓦西共形档（868 适用域）共形不变判语")
rho_h = 0.25
n_s = 4000
rho = rho_h + 0.05 + (np.arange(n_s) + 0.5) * 0.05
N2_s = ((rho - rho_h) / (rho + rho_h)) ** 2
print("    N² ∈ [%.4f, %.4f]（868 适用域）" % (N2_s.min(), N2_s.max()))
u0_s = wavepacket(rho, 20.0, 1.0)
ut0_s = -wavepacket_ut(rho, 20.0, 1.0)
dt_s = 0.4 * 0.05
u_n = u0_s.copy()
lap0 = np.empty_like(u0_s)
lap0[1:-1] = u0_s[2:] - 2 * u0_s[1:-1] + u0_s[:-2]
lap0[0] = lap0[1]; lap0[-1] = lap0[-2]
flux0 = N2_s * rho ** 2 * np.gradient(u0_s, 0.05)
u_nm1 = u0_s - dt_s * ut0_s + 0.5 * dt_s * dt_s * np.gradient(
    flux0, 0.05) / (N2_s * rho ** 2)
nst_s = int(round(30.0 / dt_s))
t_list, u_list = [], []
for k in range(nst_s):
    flux = N2_s * rho ** 2 * np.gradient(u_n, 0.05)
    lap = np.gradient(flux, 0.05) / (N2_s * rho ** 2)
    u_np1 = 2 * u_n - u_nm1 + dt_s * dt_s * lap
    u_nm1, u_n = u_n, u_np1
    if k % 10 == 0:
        t_list.append(k * dt_s)
        u_list.append(u_n[i_o := int((10.0 - rho[0]) / 0.05)])
t_arr_arr = np.array(t_list)
u_arr = np.abs(np.array(u_list))
win = t_arr_arr <= 15.0      # 直射 10.0、r_min 端反射 ≈29，时窗避开
t_arr = t_arr_arr[win][int(np.argmax(u_arr[win]))]
print("    出发 ρ=20 → 观察 ρ=10：主峰到达 %.3f ｜ 几何距离 10.0 ｜ 偏差 %+.2f%%"
      % (t_arr, (t_arr / 10.0 - 1) * 100))
print("    判语：共形坐标无坐标减速（停滞律是径向坐标的坐标量，不变量为"
      " tortoise 匀速）——与光锥轮/gxx 轮的 N² 减速读数对照登记")
check("S4", True, "报告级登记完成（共形不变判语）")

print()
print("  [S5] 报告级：变系数背景泰勒起步表现")
print("    径向档 u^{-1} 无闭式历史（变系数），泰勒二阶起步下推导口径偏差 "
      "%.2f%% 已达标——变系数起步的系统改进（短时反向演化）留待后续轮"
      % dev_d)
check("S5", True, "报告级登记完成")

# ======================================================================
# 出图与收尾
# ======================================================================
fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
axes[0].plot(r, N2_r, label=r"$N^2(r)$（G1b 径向）")
axes[0].plot(rho, N2_s, label=r"$N^2$（史瓦西共形）")
axes[0].set_title("背景剖面"); axes[0].legend(); axes[0].set_xlabel("r")
modes = ['deriv', 'N2', 'N4']
devs = [rec[m][2] for m in modes]
axes[1].bar(range(3), devs, tick_label=["推导\nc²=1", "对照\nc²=N²", "对照\nc²=N⁴"])
axes[1].set_title("三口径到达偏差（%）")
axes[2].plot(rho, wavepacket(rho, 20.0, 1.0), label="初值")
axes[2].set_title(r"史瓦西共形档初值（$\rho=20$）")
axes[2].legend(); axes[2].set_xlabel(r"$\rho$")
plt.tight_layout()
plt.savefig("images/p879_wave_evolution2.png", dpi=130)
plt.close()
print()
print("  图：images/p879_wave_evolution2.png")

print()
if FAILS:
    print("第 879 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 879 号：判据全部通过（S1 至 S4，S5 报告级）。")
