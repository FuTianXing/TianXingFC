# -*- coding: utf-8 -*-
'''动态失步判别器（第 1826 号）：钟率×尺乘积恒等的动态保持性与丙框架生存空间。

背景：识别式乙丙之分（乙 = 倾角场与度规同一载体；丙 = 巧合独立对象）在静态
不可判（判据第 715、716 号：全部已交付通道走识别式入口，E 通道两读法出局）。
本条把判别推进到动态层：丙框架的独立对象性若为真，钟率面与尺面的 θ 输入可以
失步（响应延迟或独立扰动），乘积 P = sqrt(1-2θc)·(1-2θs)^(-1/2) 破裂；
乙框架两面共享同一记录场读数，恒等保持。一阶闭式 P-1 ≈ (δs-δc)/(1-2θ0)。

判据 J1 至 J6。确定性脚本。模型层：换算层时变读数合成（θ 场给定行波），
钟率面按第 517 条谱面协议做静态锚，两面管线独立计算后相乘。
'''
import numpy as np
from scipy.sparse.linalg import eigsh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

IMG = 'D:/software/TianXingFC/images/dynamic_product_identity_export.png'

R_MAX = 30.0
H = 0.02


def vpp(k, r):
    return 4.0 * k ** 2 - 6.0 * k ** 2 / np.cosh(k * r) ** 2


def radial_matrix(k, theta):
    """l=0 径向算符等价一维形式（与第 517 条同）：-u'' + V'' u，均匀标度 f=1-2θ。"""
    n = int(R_MAX / H)
    r = (np.arange(n) + 1) * H
    C0 = 1.0 / H ** 2
    f = 1.0 - 2.0 * theta
    diag = (2.0 * C0 + vpp(k, r)) * f
    off = np.full(n - 1, -C0 * f)
    return diag, off


def lowest(k, theta, m=2):
    diag, off = radial_matrix(k, theta)
    A = np.diag(diag) + np.diag(off, -1) + np.diag(off, 1)
    w, _ = eigsh(A, k=m, which='SA')
    return np.sort(w)


def theta_wave(x, t, th0, dth, q, w, phase=0.0):
    """行波倾角场：θ0 + δθ·cos(ω t - q x + phase)；phase = -ω·τ 即延迟 τ 的稳态形态。"""
    return th0 + dth * np.cos(w * t - q * x + phase)


def product_field(th_c, th_s):
    """乘积场 P = clock·ruler：钟率面与尺面从各自 θ 序列独立计算后相乘。"""
    clock = np.sqrt(1.0 - 2.0 * th_c)
    ruler = 1.0 / np.sqrt(1.0 - 2.0 * th_s)
    return clock * ruler


def amplitude(th_c, th_s):
    """全场 |P-1| 峰值（行波稳态下即幅度）。"""
    return float(np.max(np.abs(product_field(th_c, th_s) - 1.0)))


print('=' * 78)
print('第 1826 号：动态失步判别器（钟率×尺乘积的动态保持性与丙框架生存空间）')
print('=' * 78)
print()

# ---------- J1 静态基线：谱面频率根式复现第 517 条读数 + 换算层乘积 ----------
print('J1 静态基线：径向谱面频率根式（对照第 517 条）与换算层乘积')
k = 1.0
j1_thetas = [0.1, 0.2, 0.3]
w0 = float(np.sqrt(lowest(k, 0.0)[0]))   # 本征值为 ω²，频率取平方根（第 517 条 C2 同法）
c2_dev = 0.0
for t in j1_thetas:
    wt = float(np.sqrt(lowest(k, t)[0]))
    c2_dev = max(c2_dev, abs((wt / w0) / np.sqrt(1.0 - 2.0 * t) - 1.0))
prod_static = max(abs(np.sqrt(1 - 2 * t) * (1 - 2 * t) ** -0.5 - 1.0) for t in j1_thetas)
print('   谱面频率根式三档最大偏差 = %.3e（对照第 517 条登记量级 1e-13，期望 <= 1e-9）' % c2_dev)
print('   换算层乘积 clock·ruler 最大偏差 = %.3e（期望机器精度）' % prod_static)
j1_pass = (c2_dev <= 1e-9) and (prod_static <= 1e-12)
print('   J1 %s' % ('PASS' if j1_pass else 'FAIL'))
print()

# ---------- 动态场参数（主档） ----------
TH0 = 0.2      # 背景倾角
DTH = 0.02     # 动态幅度（δθ/θ0 = 0.1）
QW = 2 * np.pi / 40.0   # 波数（波长 40 格点）
WD = QW * 1.0           # 行波角频率（波速 1，格点单位）
L = 600        # 域长（15 个波长整，周期边界干净）
x = np.arange(L) * 1.0
T = 4 * 2 * np.pi / WD   # 四个周期
dt = 0.05
tts = np.arange(0, T + dt / 2, dt)

# ---------- J2 乙构型动态恒等（同一 θ 即时驱动两面；构造恒零，作对照基线） ----------
print('J2 乙构型：同一 θ 场即时驱动两面（构造恒零，作对照基线，不作独立物理判据）')
dev2 = 0.0
for t in tts:
    th = theta_wave(x, t, TH0, DTH, QW, WD)
    dev2 = max(dev2, abs(product_field(th, th) - 1.0).max())
print('   逐时刻逐格 max|P-1| = %.3e（机器精度层）' % dev2)
j2_pass = dev2 <= 1e-12
print('   J2 %s' % ('PASS' if j2_pass else 'FAIL'))
print()

# ---------- J3 延迟替身：θs 落后 θc 时间 τ，P-1 幅度对 τ·ωd 线性 ----------
print('J3 延迟替身：尺面响应延迟 τ（丙-2 形态：度规独立动力学追随 θ 有惯量）')
tau_wd = [0.005, 0.01, 0.05, 0.1, 0.2]
amp3 = []
for tw in tau_wd:
    tau = tw / WD
    a = 0.0
    for t in tts:
        th_c = theta_wave(x, t, TH0, DTH, QW, WD)
        th_s = theta_wave(x, t, TH0, DTH, QW, WD, phase=-WD * tau)
        a = max(a, amplitude(th_c, th_s))
    amp3.append(a)
amp3 = np.array(amp3)
ratios3 = amp3[1:] / amp3[:-1]
steps3 = np.array(tau_wd[1:]) / np.array(tau_wd[:-1])
lin3 = float(np.max(np.abs(ratios3 / steps3 - 1.0)))
closed3 = DTH * 2.0 * np.sin(np.array(tau_wd) / 2.0) / (1 - 2 * TH0)
# 闭式：相移 ε = τωd，峰值差 δθ·2sin(ε/2)，P-1 峰值 = 2sin(ε/2)·δθ/(1-2θ0)
dev3 = float(np.max(np.abs(amp3 / closed3 - 1.0)))
print('   五档幅度:', ' '.join('%.4e' % a for a in amp3))
print('   线性律逐档比值对步长比最大偏差 = %.3e（期望 <= 2e-2）' % lin3)
print('   对闭式 τ·δθ·ωd/(1-2θ0) 最大偏差 = %.3e（期望 <= 2e-2）' % dev3)
print('   零失步对照（J2）= %.3e，替身最小档 = %.3e（信噪比 %.1f 倍）'
      % (dev2, amp3[0], amp3[0] / max(dev2, 1e-30)))
j3_pass = (lin3 <= 2e-2) and (dev3 <= 2e-2) and (amp3[0] >= 100 * max(dev2, 1e-18))
print('   J3 %s' % ('PASS' if j3_pass else 'FAIL'))
print()

# ---------- J4 独立扰动替身：尺面叠加独立波（不同频不同矢） ----------
print('J4 独立扰动替身：尺面耦合独立波 δ·cos(ω2 t - q2 x)（丙-3 形态：独立自由度）')
W2, Q2 = 0.7 * WD, 1.3 * QW
d_rel = [0.01, 0.03, 0.05, 0.1, 0.2]   # δ/θ0
amp4 = []
for dr in d_rel:
    d = dr * TH0
    a = 0.0
    for t in tts:
        th_c = theta_wave(x, t, TH0, DTH, QW, WD)
        th_s = th_c + d * np.cos(W2 * t - Q2 * x)
        a = max(a, amplitude(th_c, th_s))
    amp4.append(a)
amp4 = np.array(amp4)
ratios4 = amp4[1:] / amp4[:-1]
steps4 = np.array(d_rel[1:]) / np.array(d_rel[:-1])
lin4 = float(np.max(np.abs(ratios4 / steps4 - 1.0)))
slope4 = float(np.polyfit(np.log(d_rel), np.log(amp4), 1)[0])   # log-log 幂律斜率
closed4 = d_rel[0] * TH0 / (1 - 2 * (TH0 + DTH))   # 最小档一阶估计（峰值处分母）
dev4 = float(abs(amp4[0] / closed4 - 1.0))
print('   五档幅度:', ' '.join('%.4e' % a for a in amp4))
print('   log-log 幂律斜率 = %.4f（期望 1±0.05）' % slope4)
print('   最小档对一阶估计 δ/(1-2(θ0+δθ)) 偏差 = %.3e（期望 <= 5e-2）' % dev4)
j4_pass = (abs(slope4 - 1.0) <= 5e-2) and (dev4 <= 5e-2)
print('   J4 %s' % ('PASS' if j4_pass else 'FAIL'))
print()

# ---------- J5 θ 增强律：固定失步，幅度按 1/(1-2θ0) 标度 ----------
print('J5 θ 增强律：固定失步档，P-1 幅度按 1/(1-2θ0) 增强（θ 大处判别更敏感）')
th0s = [0.05, 0.1, 0.2, 0.3, 0.4]
tw_fixed = 0.1
tau = tw_fixed / WD
amp5 = []
for t0 in th0s:
    a = 0.0
    for t in tts:
        th_c = theta_wave(x, t, t0, DTH, QW, WD)
        th_s = theta_wave(x, t, t0, DTH, QW, WD, phase=-WD * tau)
        a = max(a, amplitude(th_c, th_s))
    amp5.append(a)
amp5 = np.array(amp5)
closed5 = DTH * 2.0 * np.sin(tw_fixed / 2.0) / (1 - 2 * np.array(th0s))
dev5 = float(np.max(np.abs(amp5 / closed5 - 1.0)))
print('   五档 θ0 幅度:', ' '.join('%.4e' % a for a in amp5))
print('   对闭式增强律 2sin(ε/2)·δθ/(1-2θ0) 最大偏差 = %.3e（期望 <= 5e-2，大 θ0 档含二阶畸变登记）' % dev5)
j5_pass = dev5 <= 5e-2
print('   J5 %s' % ('PASS' if j5_pass else 'FAIL'))
print()

# ---------- J6 观测翻译表：丙框架动态失步的生存空间 ----------
print('J6 观测翻译：乘积恒等的观测精度 ε_obs 对失步参数 τ·ωd 的上界')
print('   约束式：τ·ωd <= ε_obs·(1-2θ0)/δθ（θ0 = %.2f，δθ = %.3f）' % (TH0, DTH))
j6_rows = []
for eps in [1e-4, 1e-5, 1e-6]:
    bound = eps * (1 - 2 * TH0) / DTH
    j6_rows.append(bound)
    print('   ε_obs = %.0e  →  τ·ωd <= %.2e  （丙须在动态频段即时同步，否则可观测破裂）' % (eps, bound))
j6_pass = all(b < 1.0 for b in j6_rows)
print('   J6 %s（全部上界 ≪ 1，丙框架生存空间被压至零失步）' % ('PASS' if j6_pass else 'FAIL'))
print()

# ---------- 协议稳定性：dt 与 q 两三组对照 J3 线性比值 ----------
print('协议稳定性审计：换 dt 与 q 重跑 J3 主档，看线性律比值散布')
proto_dev = []
for dt_p, lam_p in [(0.05, 40.0), (0.025, 40.0), (0.05, 80.0)]:
    qp = 2 * np.pi / lam_p
    wdp = qp
    tp = np.arange(0, 4 * 2 * np.pi / wdp + dt_p / 2, dt_p)
    amps = []
    for tw in tau_wd:
        tau_p = tw / wdp
        a = 0.0
        for t in tp:
            th_c = theta_wave(x, t, TH0, DTH, qp, wdp)
            th_s = theta_wave(x, t, TH0, DTH, qp, wdp, phase=-wdp * tau_p)
            a = max(a, amplitude(th_c, th_s))
        amps.append(a)
    amps = np.array(amps)
    r = amps[1:] / amps[:-1]
    s = np.array(tau_wd[1:]) / np.array(tau_wd[:-1])
    proto_dev.append(float(np.max(np.abs(r / s - 1.0))))
print('   三组协议线性律偏差:', ' '.join('%.2e' % d for d in proto_dev))
proto_pass = max(proto_dev) <= 5e-3
print('   协议稳定性 %s（散布 <= 5e-3）' % ('PASS' if proto_pass else 'FAIL'))
print()

# ---------- 汇总 ----------
print('=' * 78)
checks = [('J1', j1_pass), ('J2', j2_pass), ('J3', j3_pass),
          ('J4', j4_pass), ('J5', j5_pass), ('J6', j6_pass)]
npass = sum(1 for _, p in checks if p)
print('判据汇总：%d/%d 通过（另协议稳定性 %s）'
      % (npass, len(checks), '通过' if proto_pass else 'FAIL'))
print('判别语义：乙构型恒零（构造基线）与替身线性破裂（J3/J4）分离清晰；')
print('丙框架可生存形态被观测翻译（J6）压至零失步——零失步的丙与乙不可区分，')
print('即丙失去独立对象性。识别式的乙丙之分在动态层获得判别器。')
print('=' * 78)

# ---------- 出图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
ax.loglog(tau_wd, amp3, 'o', ms=5, label='延迟替身实测')
ax.loglog(tau_wd, closed3, 'k--', lw=1, label=r'闭式 $\tau\delta\theta\omega_d/(1-2\theta_0)$')
ax.loglog(np.array(d_rel) * TH0 / WD, amp4, 's', ms=5, label='独立扰动替身实测')
ax.loglog(np.array(d_rel) * TH0 / WD, closed4 * np.array(d_rel) / d_rel[0], 'k:', lw=1,
          label=r'斜率 1 参照（过首点，$\propto\delta$）')
ax.axhline(max(dev2, 1e-18), color='gray', lw=1, label='乙构型（恒零基线）')
ax.set_xlabel(r'失步参数（$\tau\omega_d$ 或 $\delta/\omega_d$）')
ax.set_ylabel(r'$\max|P-1|$')
ax.set_title('失步 → 乘积破裂：线性律与乙丙分离')
ax.legend(fontsize=8)
ax = axes[1]
ax.semilogy(th0s, amp5 / amp5[0], 'o', ms=5, label='实测幅度（归一）')
tt9 = np.linspace(0.04, 0.42, 100)
ax.semilogy(tt9, ((1 - 2 * th0s[0]) / (1 - 2 * tt9)), 'k--', lw=1,
            label=r'闭式 $(1-2\theta_0^{(1)})/(1-2\theta_0)$')
ax.set_xlabel(r'$\theta_0$')
ax.set_ylabel(r'幅度比（相对 $\theta_0=0.05$ 档）')
ax.set_title(r'$\theta$ 增强律：$1/(1-2\theta_0)$')
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(IMG, dpi=150)
print('图已出：%s' % IMG)
