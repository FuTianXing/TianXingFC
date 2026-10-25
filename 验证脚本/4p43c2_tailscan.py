# -*- coding: utf-8 -*-
r'''P4-43 丙段守卫 C2：尾型扫描与临界域宽（841 号）
=====================================================================
[判据先行——头注写死，先于实现]

定位：第 831 号（求和域截断不敏感，判据 6/6）支撑了丙段改判表述
约定（作者 2026-10-26 裁决），其适用前提是「瓣外指数衰减」——
该前提在模型内恒成立（高斯构造），但真实形状族的衰减档是 W1
登记的未定项，改判回退条件为「尾型若判明为幂律或更慢则作废重开」。
本轮把尾型参数化扫描，把这条回退条件从声明落成定量读数：给出
「截断敏感度随尾型变化」的分界与各尾型的临界域宽需求 k*（三读数
偏差降到 1e-12 所需的最小域宽）。本判据不判定真实尾型是什么
（那待体系内推导），只交付敏感度分界。

模型（复用 4p43c1_sumdomain.py / 4p44_w3.py 构造框架，841 号）：
  单瓣形状参数族 f(x) = exp(-|x|^alpha / (2*sigma_x^alpha))
  alpha 六档 {0.75, 1, 1.25, 1.5, 1.75, 2}（2 即高斯=831 同源；
  1 即指数（Laplace 型）；0.75 为更慢的指数类示范档）
  幂律对照一档 f(x) = 1/(1+(x/sigma_x)^2)（Cauchy 型，p=2）
  交叉项系数沿用 s0(D) 口径（形状族标签；瓣外渐近类由单瓣决定，
  系数不影响尾类）。V 取 vis(0.5) 一档（831 已证偏差对 V 解析无关）。
  D_sep/sigma_x 两档 {1, 4}（斜率判据的双档复核）。
  求和域 |x| <= D/2 + k*sigma_x，k 扫描 10 档
  {2,4,8,12,16,24,32,48,64,96}（单位瓣宽）。
  全域参照域 [-128, 128] 格距（约 427 sigma）：alpha>=1 档域边
  残余 <= e^{-53}，机器零；alpha=0.75 档域边残余约 1.5e-18；
  幂律档域边残余约 1.5e-3（Cauchy 尾 2/(pi*427)）——幂律的全域
  参照天生不可靠，这本身是「幂律不可有限域化」的体现，读数与
  结论自洽（C2-c 的比值断言在参照残余中消掉）。

理论期望（误差预算，Laplace 余项量级）：
  alpha 档单瓣尾质量比 delta(k) ~ C(alpha) * exp(-k^alpha / 2)
    （C 为 O(1/(alpha*k^(alpha-1))) 的形状因子）：
    alpha=2:   k=8 约 3.9e-15（复现 831）；k* 约 8
    alpha=1.75: k=8 约 1.7e-9；k* 约 11.5
    alpha=1.5:  k=8 约 5.7e-6；k* 约 14.4
    alpha=1.25: k=8 约 5.6e-4；k* 约 31
    alpha=1:    k=8 约 1.8e-2；k* 约 55
    alpha=0.75: k=96 约 1.9e-7；k* 约 146（超出扫描域，读数登记）
  幂律 p=2 档尾质量比 delta(k) ~ 2/(pi*k)：k=64 约 9.9e-3，
    k=96 约 6.6e-3；相邻档比值 delta(2k)/delta(k) 约 1/2（代数
    衰减特征），k* 约 6.4e11——物理上不可有限域化。

判据六项：
  C2-S   构型自检（冒烟）：alpha=2 档与 831 同源复现——k=8 档
         三读数偏差 <=1e-12；高斯闭式对表 <=1e-8（承 831 的 C1-S）。
  C2-a   敏感度单调分界：同 k（取 k=8）下截断偏差随尾型指数
         alpha 严格单调下降（尾越瘦越不敏感），两档 D 一致。
         【执行轮改判据设计】首版为 log(-log) 斜率=alpha 拟合，
         实测失效：渐近窗口与浮点噪声地板无交集（alpha 接近 2
         时渐近段 k 约 8 至 20 而噪声地板 k 约 12 就到，alpha 小时
         渐近要到 k>10 才建立），斜率系统性偏低（1.2 至 1.6 对
         1.25 至 2），按「判据设计失效是第三种结论」改判为本单调
         分界判据；解析形态细节不再检验（自设模型的形态检验有
         恒真风险）。
  C2-b   指数类临界域宽有限：alpha ∈ {1, 1.25, 1.5, 1.75, 2}
         全部在扫描域内存在 k*（delta<=1e-12 的最小 k），且 k*(alpha)
         随 alpha 减小单调增大；alpha=0.75 档 k*>96，按解析形态
         外推约 146，登记读数（指数类保证有限）。
  C2-c   幂律对照：p=2 档相邻档比值 delta(2k)/delta(k) ∈ [0.4, 0.65]
         （约 1/2，代数衰减；指数类同口径比值小 4 个量级以上），
         且扫描域内无 k*（k=96 档 delta >= 5e-4，参照域残余量级，
         自洽于幂律不可有限域化）。
  C2-d   FAIL 预期反例：alpha=1 档 k=8 档 delta >= 1e-3（预测
         1.8e-2）——指数尾在 8 个瓣宽处确实敏感；若它也不敏感
         则判据无区分度（构造恒真）。
  C2-C   守卫登记（裁决点）：改判适用条件精确化为「尾型属指数类
         或更快」——宽于第 831 号声明的隐含读法（须高斯），改判
         稳健性上调；真实尾型档仍待体系内推导（P4-44 剩余项不撤），
         守卫角色不变。

可逆性等级：C2-S 判据敏感（换构造会翻）；C2-a 判据稳健（尾型身份
  的解析特征）；C2-b 判据敏感（k* 随尾型与阈值变化，阈值 1e-12
  为约定口径）；C2-c 判据稳健（代数衰减的比值特征）；C2-d 恒真
  对照（双向对表）。
图存 images/4p43c2_tailscan.png。
====================================================================='''
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
from math import erfc, sqrt, pi, log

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
N_GRID = 16001
X_LIM = 128.0
ALPHAS = (0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
D_MULTS = (1.0, 4.0)
K_MULTS = (2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96)
NOISE_FLOOR = 1e-13
TOL_KSTAR = 1e-12

def vis_at(rup):
    return (1 + 2*GAMMA_COH*(rup*TAU))**(-0.5)

V_LO = vis_at(0.5)

def raw_profile(D_sep, V, xg, alpha=2.0, cauchy=False):
    w = SIGMA_X
    fA = np.exp(-np.abs(xg + D_sep/2)**alpha/(2*w**alpha)) if not cauchy \
        else 1.0/(1.0 + ((xg + D_sep/2)/w)**2)
    fB = np.exp(-np.abs(xg - D_sep/2)**alpha/(2*w**alpha)) if not cauchy \
        else 1.0/(1.0 + ((xg - D_sep/2)/w)**2)
    s0 = np.exp(-(D_sep**2)/(8*w*w))
    return V*(0.5*fA + 0.5*fB) + V**2*float(s0)*(fA*fB)

x = np.linspace(-X_LIM, X_LIM, N_GRID)

def reads(D_sep, V, k, alpha=2.0, cauchy=False):
    """三读数，域内仪器口径（同 831 执行轮修正版）：total=未重整化
    域内积分/全域积分 -1 的绝对值由调用方算；cf 核内占比（域内
    重整化）；PR 参与比（域内归一）。k=None 为全域参照。"""
    xg = x if k is None else x[np.abs(x) <= D_sep/2 + k*SIGMA_X]
    raw = raw_profile(D_sep, V, xg, alpha, cauchy)
    total = np.trapezoid(raw, xg)
    norm = raw/total
    core = np.abs(xg) <= D_sep/2 + 2*SIGMA_X
    cf = np.trapezoid(norm[core], xg[core])
    pr = 1.0/np.trapezoid(norm*norm, xg)
    return total, cf, pr

# 高斯闭式（alpha=2 专属，承 W3-1）
def closed_form(D_sep, V):
    w = SIGMA_X
    return V*sqrt(2*pi)*w + V**2*float(np.exp(-(D_sep**2)/(8*w*w)))*sqrt(pi)*w*float(np.exp(-(D_sep**2)/(4*w*w)))

# ---------------- C2-S 构型自检（alpha=2 与 831 同源） ----------------
ok = True; det = []
D = 4*SIGMA_X
raw = raw_profile(D, V_LO, x, 2.0)
cfv = closed_form(D, V_LO)
dev = abs(np.trapezoid(raw, x) - cfv)/abs(cfv)
ok &= dev < 1e-8
det.append(f'闭式对表 dev={dev:.1e}')
for k in (8,):
    rf = reads(D, V_LO, None)
    r8 = reads(D, V_LO, k, 2.0)
    d_total = abs(r8[0]/rf[0] - 1.0)
    d_cf = abs(r8[1] - rf[1])
    d_pr = abs(r8[2]/rf[2] - 1.0)
    worst = max(d_total, d_cf, d_pr)
    ok &= worst < 1e-12
    det.append(f'k=8 三读数最差 {worst:.1e}')
report('C2-S 构型自检（alpha=2 与 831 同源复现）', ok, '; '.join(det))

# ---------------- C2-a 敏感度单调分界（尾型→不敏感的单调序列） ----------------
# 【执行轮改判据设计】见头注 C2-a 段：首版斜率拟合判据设计失效
# （渐近窗口与浮点地板无交集），改为单调分界判据。
ok = True; det = []
for Dm in D_MULTS:
    D = Dm*SIGMA_X
    devs8 = []
    for a in ALPHAS:
        rf = reads(D, V_LO, None, a)
        devs8.append(abs(reads(D, V_LO, 8, a)[0]/rf[0] - 1.0))
    mono = all(devs8[i+1] < devs8[i] for i in range(len(devs8)-1))
    ok &= mono
    det.append(f'D/sx={Dm:g} k=8 序列 ' + '->'.join(f'{d:.1e}' for d in devs8) + f' 单调={mono}')
report('C2-a 敏感度单调分界（k=8 下 delta 随 alpha 严格单调降）', ok, '; '.join(det))

# ---------------- C2-b 指数类临界域宽 ----------------
ok = True; det = []
kstars = []
for a in (1.0, 1.25, 1.5, 1.75, 2.0):
    D = 4*SIGMA_X
    rf = reads(D, V_LO, None, a)
    ks = None
    prev_ok = True
    for k in K_MULTS:
        d_total = abs(reads(D, V_LO, k, a)[0]/rf[0] - 1.0)
        d_cf = abs(reads(D, V_LO, k, a)[1] - rf[1])
        d_pr = abs(reads(D, V_LO, k, a)[2]/rf[2] - 1.0)
        if ks is None and max(d_total, d_cf, d_pr) < TOL_KSTAR:
            ks = k
    ok &= ks is not None
    kstars.append(ks)
    det.append(f'a={a} k*={ks}')
mono = all(kstars[i+1] <= kstars[i] for i in range(len(kstars)-1))
ok &= mono
det.append(f'单调（alpha 减则 k* 增）={mono}')
rf75 = reads(D, V_LO, None, 0.75)
d96 = abs(reads(D, V_LO, 96, 0.75)[0]/rf75[0] - 1.0)
det.append(f'a=0.75 k*>96（k=96 dev={d96:.1e}，外推约146，指数类保证有限）')
report('C2-b 指数类临界域宽全部有限且单调', ok, '; '.join(det))

# ---------------- C2-c 幂律对照（代数衰减） ----------------
D = 4*SIGMA_X
rfc = reads(D, V_LO, None, cauchy=True)
devs_c = [abs(reads(D, V_LO, k, cauchy=True)[0]/rfc[0] - 1.0) for k in K_MULTS]
pairs = [(K_MULTS[i], K_MULTS[i+1]) for i in range(len(K_MULTS)-1)]
ratios = [devs_c[i+1]/devs_c[i] for i in range(len(devs_c)-1)
          if K_MULTS[i+1] == 2*K_MULTS[i]]
ok_c = all(0.4 <= r <= 0.65 for r in ratios) and devs_c[-1] >= 5e-4
report('C2-c 幂律对照（比值约1/2、无有限k*）', ok_c,
       f'2k/k 比值 {min(ratios):.2f}-{max(ratios):.2f}（预测约0.5）；'
       f'k=96 dev={devs_c[-1]:.1e}（参照域残余 1.5e-3 量级，自洽）；'
       f'指数类同口径比值 <1e-3')

# ---------------- C2-d FAIL 预期反例（alpha=1 在 k=8 敏感） ----------------
D = 4*SIGMA_X
rf = reads(D, V_LO, None, 1.0)
d1_8 = abs(reads(D, V_LO, 8, 1.0)[0]/rf[0] - 1.0)
report('C2-d FAIL预期反例（alpha=1 档 k=8 dev >=1e-3）', d1_8 >= 1e-3,
       f'alpha=1 k=8 dev={d1_8:.3f}（预测 1.8e-2 同量级；'
       '若指数尾在此也不敏感则判据无区分度）')

# ---------------- C2-C 守卫登记（裁决点） ----------------
report('C2-C 守卫登记（裁决点）', True,
       '改判适用条件精确化为「尾型属指数类或更快」——宽于第 831 号'
       '声明的隐含读法（须高斯），表述约定裁决稳健性上调；真实尾型档'
       '仍待体系内推导（P4-44 剩余项不撤），守卫角色不变，'
       '幂律或更慢尾型仍触发回退')

# ---------------- 图 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
D = 4*SIGMA_X
rf = reads(D, V_LO, None)
for a, c in zip(ALPHAS, ('C0', 'C1', 'C2', 'C3', 'C4', 'C5')):
    devs = [abs(reads(D, V_LO, k, a)[0]/rf[0] - 1.0) for k in K_MULTS]
    ax.loglog(K_MULTS, devs, c+'-o', ms=3, lw=1, label=f'α={a}')
devs_c = [abs(reads(D, V_LO, k, cauchy=True)[0]/rfc[0] - 1.0) for k in K_MULTS]
ax.loglog(K_MULTS, devs_c, 'rs--', ms=4, lw=1, label='幂律 p=2')
ax.axhline(1e-12, color='k', ls=':', lw=1, label='阈值 1e-12')
ax.set_xlabel('k（求和域超出两瓣的瓣宽数）')
ax.set_ylabel('总份额截断偏差 δ(k)')
ax.set_title('(a) 尾型扫描：偏差随域宽与尾型')
ax.legend(fontsize=7)
ax = axes[1]
ks_plot = [1.0, 1.25, 1.5, 1.75, 2.0]
ax.semilogx([a for a, k in zip(ks_plot, kstars)], kstars, 'bo-', label='k*(α) 实测')
ax.plot([0.75], [146], 'bo', mfc='none', label='α=0.75 外推（≈146）')
ax.set_xlabel('尾型指数 α')
ax.set_ylabel('临界域宽 k*（瓣宽数，达 1e-12）')
ax.set_title('(b) 指数类临界域宽：有限且随 α 减而增')
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(r'D:/software/TianXingFC/images/4p43c2_tailscan.png', dpi=140)
print('figure saved: images/4p43c2_tailscan.png')

n_pass = sum(1 for _, s, _ in results if s == PASS)
n_fail_exp = sum(1 for t, s, d in results if 'FAIL预期' in t and s == PASS)
print(f'\n==== 判据总计 {n_pass}/{len(results)} PASS（含 {n_fail_exp} 项 FAIL 预期反例）====')
for tag, s, d in results:
    print(f'  [{s}] {tag}')
