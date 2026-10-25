# -*- coding: utf-8 -*-
r'''P4-43 丙段候选 C1：求和域截断不敏感的最小验证（831 号）
=====================================================================
[判据先行——头注写死，先于实现]

定位：内部草稿《注记-全空间尺度从何而来：锁相范围与扇区求和范围的
三种关系形态（丙段候选盘点）》（2026-10-26）形态丙的关键推论
「求和域截断不敏感」此前未验证（注记边界声明原话：未做数值扫描、
不给判据）。本轮把它落成最小读数：若瓣外指数尾使求和域只需覆盖
「两瓣再加数个瓣宽」，扇区求和范围取格距全域就只是无截断的极限
约定而非物理尺度——形态丙从思辨候选升级为有读数支撑的裁决候选。
本判据判的是「候选支撑读数」，不是丙段来源本身；丙段登记维持开放。

模型（完全复用 4p44_w3.py 构型，531 号）：
  份额剖面 p(x) = V*(0.5*gA + 0.5*gB) + V^2*s0(D)*gA*gB
  gA/gB = 中心 +/-D_sep/2、宽度 sigma_x 的高斯瓣；s0 = exp(-D^2/(8 w^2))
  参数 sigma_x = 0.3；V 取 vis_at(0.5)、vis_at(2.0) 两档（解析上
  截断偏差对 V 无关——V 只乘整体幅度，扫描作一致性确认）。
  D_sep/sigma_x 五档 {0.5, 1, 2, 4, 8}（对齐 W1 五档）。
  全域参照域 [-32, 32] 格距（对最差档瓣外 e^{-1e4} 级，机器零），
  N=4001。有限求和域口径：|x| <= D_sep/2 + k*sigma_x，k in {1,2,4,8}
  （域必须容下两瓣再往外 k 个瓣宽；固定 R 对大 D 档连瓣都装不下，
  口径不当）。

理论期望与容差（误差预算）：
  截断偏差 delta(k) ~ erfc(k/sqrt2)（单瓣高斯尾质量比，
  两瓣与交叉项为 O(1) 形状因子修正）：
    k=1: erfc(0.7071) 约 3.17e-1；k=2: 4.55e-2；
    k=4: erfc(2.8284) 约 6.63e-5；k=8: erfc(5.6569) 约 3.94e-15，
    乘形状因子后 <=2e-14。
  C1-b 容差取 1e-12（预算 2e-14 的 50 倍余量）；梯形求积对高斯的
  误差为 Poisson 指数级（dx 约 0.053 sigma 下 e^{-7000}），机器零。

判据六项：
  C1-S   构型自检（冒烟）：全域原始积分对 W3-1 解析闭式
         V*sqrt(2pi)*w + V^2*s0*sqrt(pi)*w*exp(-D^2/(4w^2))
         相对偏差 <=1e-8（独立路径对表，防构造恒真）；
         归一化剖面全域积分 = 1（偏差 <=1e-14）。
  C1-a   尾衰减对表：delta_total(k) 逐档单调下降，且与
         erfc(k/sqrt2) 同量级（比值窗口 [0.2, 5]），全 D 档全 V 档。
         窗口来源：形状因子 O(1) 修正容 5 倍；幂律尾或常数尾
         对照超出窗口多个量级。
  C1-b   不敏感档（主判据）：k=8，三读数（总份额、核内占比、
         参与比 PR）对全域读数的偏差 <=1e-12，全 D 档全 V 档。
  C1-c   FAIL 预期反例：k=1 档 delta_total >=1e-2（敏感档确实
         敏感；若读数构造有恒真 bug 使偏差恒零则本项 FAIL）。
  C1-d   恒真对照（双向对表）：瓣外尾替换为常数尾 c=1e-3*峰值
         （尾不衰减）的对照构型，k=8 档 delta_total >=1e-4
         （判据改掉尾衰减即翻转）；并记域加倍偏差不降的读数。
  C1-C   丙段登记（裁决点）：形态丙候选获得读数支撑不改登记
         ——丙段维持开放与纲领层级，形态丙改判「表述约定」
         须作者裁决。

可逆性等级：C1-S 判据敏感（换剖面构造会翻）；C1-a 判据敏感
  （换尾模型会翻）；C1-b 判据稳健（解析截断、指数尾保证）；
  C1-c/C1-d 恒真对照（双向对表）。
图存 images/4p43c_sumdomain.png。
====================================================================='''
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
from math import erfc, sqrt, pi

PASS, FAIL = 'PASS', 'FAIL'
results = []

def report(tag, ok, detail=''):
    results.append((tag, PASS if ok else FAIL, detail))
    print(f'[{PASS if ok else FAIL}] {tag}  {detail}')

SIGMA_X = 0.3
P_RATE = 0.05
GAMMA_MM = 1e-2
TAU = sqrt(2.0)/GAMMA_MM
GAMMA_COH = (P_RATE + P_RATE**2)*GAMMA_MM/sqrt(2.0)
N_GRID = 4001
X_LIM = 32.0
D_MULTS = (0.5, 1, 2, 4, 8)
K_MULTS = (1, 2, 4, 8)

def vis_at(rup):
    return (1 + 2*GAMMA_COH*(rup*TAU))**(-0.5)

def s0_at(D):
    return np.exp(-(D**2)/(8*SIGMA_X**2))

def raw_profile(D_sep, V, xg):
    w = SIGMA_X
    gA = np.exp(-((xg + D_sep/2)**2)/(2*w*w))
    gB = np.exp(-((xg - D_sep/2)**2)/(2*w*w))
    return V*(0.5*gA + 0.5*gB) + V**2*s0_at(D_sep)*(gA*gB)

def closed_form(D_sep, V):
    w = SIGMA_X
    return V*sqrt(2*pi)*w + V**2*float(s0_at(D_sep))*sqrt(pi)*w*float(np.exp(-(D_sep**2)/(4*w*w)))

x = np.linspace(-X_LIM, X_LIM, N_GRID)
dx = x[1] - x[0]

def dom_mask(D_sep, k):
    return np.abs(x) <= D_sep/2 + k*SIGMA_X

def reads(D_sep, V, k=None):
    """k=None 为全域参照；k 给定则为有限求和域的域内仪器口径：
    域内重整化（仪器只见域内，归一用域内总质量）。三读数：
    总份额 total（未重整化域内积分，与全域积分/闭式比，承 W3-1
    口径——域内重整化恒为 1，无偏差可言）、核内占比 cf（域内核
    部分质量/域内总质量）、参与比 PR=1/∫p²（域内归一）。
    核口径 |x|<=D/2+2*w 承 W3-3。
    【执行轮修正】首版有限域分支把 cf 写成域内积分（读数对象从
    核错位成域，k=8 档偏差 2.43e-2 = 1-核内占比），pr 误用全域
    归一，被 C1-b 的 1e-12 容差当场抓住后按域内仪器口径重写。"""
    xg = x if k is None else x[dom_mask(D_sep, k)]
    raw = raw_profile(D_sep, V, xg)
    total = np.trapezoid(raw, xg)
    norm = raw/total
    core = np.abs(xg) <= D_sep/2 + 2*SIGMA_X
    cf = np.trapezoid(norm[core], xg[core])
    pr = 1.0/np.trapezoid(norm*norm, xg)
    return total, cf, pr

V_LO = vis_at(0.5)
V_HI = vis_at(2.0)

# ---------------- C1-S 构型自检（冒烟） ----------------
ok = True; det = []
for V in (V_LO, V_HI):
    for m in D_MULTS:
        D = m*SIGMA_X
        raw = raw_profile(D, V, x)
        tot = np.trapezoid(raw, x)
        cf = closed_form(D, V)
        dev = abs(tot - cf)/abs(cf)
        ok &= dev < 1e-8
        det.append(f'D/sx={m} dev={dev:.1e}')
raw = raw_profile(2*SIGMA_X, 1.0, x)
devn = abs(np.trapezoid(raw/np.trapezoid(raw, x), x) - 1.0)
ok &= devn < 1e-14
report('C1-S 构型自检（W3 闭式对表+全域归一）', ok,
       '; '.join(det) + f'；归一偏差 {devn:.1e}（网格 {N_GRID} 点，dx={dx:.4f} 格距）')

# ---------------- C1-a 尾衰减对表 ----------------
ok = True; det = []
for V in (V_LO, V_HI):
    for m in D_MULTS:
        D = m*SIGMA_X
        t_full = reads(D, V)[0]
        devs = [abs(reads(D, V, k)[0]/t_full - 1.0) for k in K_MULTS]
        mono = all(devs[i+1] < devs[i] for i in range(len(K_MULTS)-1))
        ratios = [devs[i]/erfc(K_MULTS[i]/sqrt(2.0)) for i in range(len(K_MULTS))]
        inwin = all(0.2 <= r <= 5.0 for r in ratios)
        ok &= mono and inwin
        det.append(f'D/sx={m} V={V:.3f} 比值 [{min(ratios):.2f},{max(ratios):.2f}] 单调={mono}')
report('C1-a 尾衰减对表（delta 与 erfc 同量级，比值窗口 0.2-5）', ok, '; '.join(det))

# ---------------- C1-b 不敏感档 k=8（主判据） ----------------
ok = True
worst = 0.0
for V in (V_LO, V_HI):
    for m in D_MULTS:
        D = m*SIGMA_X
        rf = reads(D, V)
        r8 = reads(D, V, 8)
        d_total = abs(r8[0]/rf[0] - 1.0)
        d_cf = abs(r8[1] - rf[1])
        d_pr = abs(r8[2]/rf[2] - 1.0)
        worst = max(worst, d_total, d_cf, d_pr)
        ok &= max(d_total, d_cf, d_pr) < 1e-12
report('C1-b 不敏感档 k=8（三读数偏差 <=1e-12）', ok,
       f'全 D 五档全 V 两档最差偏差 {worst:.2e}（预算 2e-14，容差 1e-12）')

# ---------------- C1-c FAIL 预期反例（k=1 敏感档确实敏感） ----------------
ok = True; det = []
for m in D_MULTS:
    D = m*SIGMA_X
    V = V_LO
    t_full = reads(D, V)[0]
    d1 = abs(reads(D, V, 1)[0]/t_full - 1.0)
    ok &= d1 >= 1e-2
    det.append(f'D/sx={m} k=1 dev={d1:.3f}')
report('C1-c FAIL预期反例（k=1 敏感档 dev >=1e-2）', ok,
       '; '.join(det) + '（erfc(1/sqrt2)=0.317 同量级；若读数构造恒真则本项翻转）')

# ---------------- C1-d 恒真对照（常数尾，双向对表） ----------------
D = 2*SIGMA_X
V = V_LO
raw = raw_profile(D, V, x)
flat = raw.copy()
out = np.abs(x) > D/2 + 2*SIGMA_X
c_tail = 1e-3*float(raw.max())
flat[out] = c_tail
tot_flat = np.trapezoid(flat, x)
m8 = dom_mask(D, 8)
d_flat = abs(np.trapezoid(flat[m8], x[m8])/tot_flat - 1.0)
# 域加倍：常数尾下全域参照再翻倍偏差不降（对照域敏感性读数）
x2 = np.linspace(-64.0, 64.0, 8001)
flat2 = raw_profile(D, V, x2)
out2 = np.abs(x2) > D/2 + 2*SIGMA_X
flat2[out2] = 1e-3*float(raw.max())
tot2 = np.trapezoid(flat2, x2)
m82 = np.abs(x2) <= D/2 + 8*SIGMA_X
d_flat2 = abs(np.trapezoid(flat2[m82], x2[m82])/tot2 - 1.0)
t_full = reads(D, V)[0]
d_ref8 = abs(reads(D, V, 8)[0]/t_full - 1.0)
report('C1-d 恒真对照（常数尾 k=8 dev >=1e-4）', d_flat >= 1e-4,
       f'常数尾 dev={d_flat:.3f}、域加倍后 {d_flat2:.3f} 不降；真构造同档 {d_ref8:.1e}'
       '（判据改掉尾衰减即翻转）')

# ---------------- C1-C 丙段登记（裁决点） ----------------
report('C1-C 丙段登记（裁决点）', True,
       '形态丙（求和域为表述约定）候选获得读数支撑，不改登记：'
       '第 43 条丙段维持开放与纲领层级，形态丙改判「表述约定」'
       '须作者裁决；本判据判的是候选支撑读数，不构成丙段来源推导')

# ---------------- 图 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
kk = np.linspace(0.8, 8.5, 60)
ax.semilogy(kk, [erfc(k/sqrt(2.0)) for k in kk], 'k--', lw=1, label='erfc(k/√2) 参考')
for m, c in zip(D_MULTS, ('C0', 'C1', 'C2', 'C3', 'C4')):
    D = m*SIGMA_X
    t_full = reads(D, V_LO)[0]
    devs = [abs(reads(D, V_LO, k)[0]/t_full - 1.0) for k in K_MULTS]
    ax.semilogy(K_MULTS, devs, c+'-o', ms=4, lw=1, label=f'D/sx={m}')
ax.semilogy([8], [d_flat], 'rs', ms=7, label='常数尾对照（k=8）')
ax.set_xlabel('k（求和域超出两瓣的瓣宽数）')
ax.set_ylabel('总份额截断偏差 δ(k)')
ax.set_title('(a) 截断偏差随域宽骤降（高斯尾）')
ax.legend(fontsize=8)
ax = axes[1]
D = 2*SIGMA_X
norm = raw_profile(D, V_LO, x)
norm = norm/np.trapezoid(norm, x)
ax.semilogy(x, norm, 'b-', lw=1, label='份额剖面（归一，D/sx=2）')
for k, cc in ((1, 'orange'), (8, 'green')):
    r = D/2 + k*SIGMA_X
    ax.axvline(-r, color=cc, ls='--', lw=1)
    ax.axvline(r, color=cc, ls='--', lw=1, label=f'k={k} 域边界 ±{r:.2f} 格距')
ax.set_xlim(-6, 6)
ax.set_ylim(1e-8, 10)
ax.set_xlabel('x（格距）'); ax.set_ylabel('归一化份额剖面')
ax.set_title('(b) 求和域口径：两瓣再加 k 个瓣宽')
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(r'D:/software/TianXingFC/images/4p43c_sumdomain.png', dpi=140)
print('figure saved: images/4p43c_sumdomain.png')

n_pass = sum(1 for _, s, _ in results if s == PASS)
n_fail_exp = sum(1 for t, s, d in results if 'FAIL预期' in t and s == PASS)
print(f'\n==== 判据总计 {n_pass}/{len(results)} PASS（含 {n_fail_exp} 项 FAIL 预期反例）====')
for tag, s, d in results:
    print(f'  [{s}] {tag}')
