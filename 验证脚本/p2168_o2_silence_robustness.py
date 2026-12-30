# -*- coding: utf-8 -*-
r"""p2168_o2_silence_robustness.py

判据第 2168 号：P4-6 判决侧 O2 寂静线的效率、背景与窗位稳健性。

背景：O2 用「早期窗口 [0, T_early] 内有没有事件」区分丙（t_win 前严格零）与
甲（单站指数时钟，早期概率 p0=1-exp(-gamma*T_early)≈4.999e-4）。第 1815 号
D5 给零事件判据 3σ 预算 N>=9/p0≈18005 个候选事件（单站事件；每次测量
L^2=256 个候选，约 70 次测量）。本轮审三条装置条件：
  效率 eta（探测丢失）：p→eta*p0；
  背景 q（每候选事件的假早事件概率）：零事件判据与已知 q 计数比较两条路；
  时刻抖动 sigma_t 与早窗位置 c：甲的事件率在原点一侧有边界（t'≥0），
    且在窗口处按 exp(-gamma*t) 衰减；窗贴原点被边界削半、远离原点被指数衰减；
  丙的 t_win 边界：窗上沿必须离 t_win 至少约 2 sigma_t。

判据先立（J1 至 J7）：
  J1 冒烟：p0=4.999e-4（相对 5e-4 差 <1%）、N0=9/p0≈18005（差 <1%）；
     解析 p_window(0,0)=p0；MC 2e6 次甲事件验证窗口比在 8% 内。
  J2 效率缩放：eta in {1,0.75,0.5,0.25,0.1} 时 N*(eta)=N0/eta；
     零事件判据在 N* 下 P(0|甲)=exp(-9)（差 <5% 算术值）。
  J3 零事件判据的背景上限：q/(eta p0) 五档；P(0|丙)=exp(-9 q/(eta p0))。
     判据：q/(eta p0)<=0.077 时 P0_丙>=0.5（可用下限）；<=0.0117 时 >=0.9；
     =0.5 时 <0.02（失效）。
  J4 已知背景的计数比较：N*(q)/N0 = 1 + 2q/(eta p0)；
     q/(eta p0)=0.5,1,5,10 四档在 N* 下两泊松计数 z>3 的 MC 功效 in [0.40,0.60]。
  J5 时间抖动与窗位：sigma_t=0,0.5,1,3,10 五档，比较 c=0（贴原点）与
     最优 c*（网格搜索 c in [0,100]）的 p(c,sigma)/p0。
     判据：sigma_t=10 时 c=0 比 <=0.55；c* 比 >=0.75 且 c* in [5,40]；
     sigma_t=3 c* 比 >=0.85；sigma_t=1 c* 比 >=0.90；
     并 MC（2e6 次）验证 sigma_t=10、c=20 的比在 8% 内。
  J6 丙的 t_win 边界泄漏（sigma_t=10）：丙的观测时刻 t_win+Exp(G)+N(0,sigma)；
     窗上沿离 t_win 的余量 m=0,10,20,30 时泄漏/p0 分别检查：
     判据：m=0 泄漏 >=0.30；m=20 泄漏 <=0.05；窗整体移到 [t_win, t_win+T]
     时丙的窗概率 >=0.80（零事件判据失效）。
  J7 综合预算与单位：sigma_t=10 时 N*(最优窗)<=2.4e4、N*(贴原点)/N*(最优)>=1.4；
     N0/256 为测量次数换算（单站候选事件 256 个/测量，70.3 次，误差 <1%）；
     前 200 记录事件折算为 70.3*200≈1.41 万个记录事件（不是 1.8 万）。

可逆性等级：判据稳健（解析卷积 + MC 双验；效率与背景为精确泊松/二项关系；
窗位为单调/单峰扫描）。

边界：模型内 L=16、T_early=0.05 拍、t_win=4040.6 拍、模型单位；甲为每站
独立指数时钟、丙为 t_win 平移指数；O2 只统计「单站事件是否落窗」；
不含探测死时间、相关噪声（不改变原点行为）、真实装置；不判哪一候选为真。
"""
import json
import os
import numpy as np
from scipy.special import ndtr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

SEED = 20261227
GAMMA = 1e-2
T_EARLY = 0.05
P_RATE = 0.05
GAMMA_MM = 1e-2
T_WIN = (1.0/0.5**2 - 1.0)/(2.0*((P_RATE + P_RATE**2)*GAMMA_MM/np.sqrt(2.0)))
P0 = 1.0 - np.exp(-GAMMA*T_EARLY)
N0 = 9.0/P0

RESULTS = []


def report(tag, ok, detail=''):
    RESULTS.append((tag, bool(ok), detail))
    print(('[PASS] ' if ok else '[FAIL] ') + tag + '  ' + detail)


# ---- 解析卷积：甲的事件 t'~Exp(G)（t'>=0），加 N(0,sigma)，落在 [c,c+T] 的概率 ----
def p_window(c, sigma):
    if sigma <= 1e-12:
        return float(np.exp(-GAMMA*c) - np.exp(-GAMMA*(c + T_EARLY)))
    tp = np.arange(0.0, 1500.0, 0.005)
    w = GAMMA*np.exp(-GAMMA*tp)
    w = w/np.sum(w)
    return float(np.sum(w*(ndtr((c + T_EARLY - tp)/sigma) - ndtr((c - tp)/sigma))))


# ---- 丙的窗泄漏：t' = T_WIN + Exp(G)；窗 [T_WIN-m-T, T_WIN-m] ----
def bing_early(c_start, sigma):
    """丙的观测时刻落在 [c_start, c_start+T] 内的概率（c_start 以模型零点计）。"""
    u = np.arange(0.0, 1500.0, 0.005)
    w = GAMMA*np.exp(-GAMMA*u)
    w = w/np.sum(w)
    t = T_WIN + u
    if sigma <= 1e-12:
        return float(np.sum(w*((t >= c_start) & (t < c_start + T_EARLY))))
    return float(np.sum(w*(ndtr((c_start + T_EARLY - t)/sigma) - ndtr((c_start - t)/sigma))))


# ================= J1 冒烟与解析/模拟互验 =================
print('=== J1 冒烟 ===')
pw00 = p_window(0.0, 0.0)
rng = np.random.default_rng(SEED)
M1 = 6_000_000
t_sim = rng.exponential(1.0/GAMMA, size=M1)
mc_b = float(np.mean(t_sim < T_EARLY))
an_b = p_window(0.0, 0.0)
ok_j1 = (abs(P0 - 5e-4)/5e-4 < 0.01 and abs(N0 - 18005)/18005 < 0.01
         and abs(pw00 - P0) < 1e-12 and abs(mc_b - an_b)/an_b < 0.08)
report('J1 p0/N0 复现与解析-模拟互验', ok_j1,
       'p0 %.6e（理论 5e-4）；N0 %.1f；p_window(0,0) %.6e；MC %d 次 %.6e（相对差 %.2f%%）'
       % (P0, N0, pw00, M1, mc_b, abs(mc_b-an_b)/an_b*100))

# ================= J2 效率缩放 =================
print('=== J2 效率缩放 ===')
ETAS = [1.0, 0.75, 0.5, 0.25, 0.1]
j2 = {}
for eta in ETAS:
    nstar = N0/eta
    # 算术校验：N* 下甲期望计数 = eta*N*p0 = 9
    mean_jia = eta*nstar*P0
    # 泊松零概率
    pzero_jia = np.exp(-mean_jia)
    j2[eta] = dict(N=nstar, mean_jia=mean_jia, pzero_jia=pzero_jia)
ok_j2 = all(abs(v['mean_jia'] - 9.0) < 1e-9 and abs(v['pzero_jia'] - np.exp(-9.0))/np.exp(-9.0) < 0.05
            for v in j2.values())
report('J2 效率缩放 N*(eta)=N0/eta 与零概率 exp(-9)', ok_j2,
       '; '.join('eta%.2g: N*=%.0f' % (e, j2[e]['N']) for e in ETAS))

# ================= J3 零事件判据的背景上限 =================
print('=== J3 零事件判据背景上限 ===')
QREL3 = [0.0, 0.0117, 0.077, 0.5, 1.0, 5.0, 10.0]
j3 = {}
for qr in QREL3:
    P0C = float(np.exp(-9.0*qr))          # 丙：仅背景
    P0A = float(np.exp(-9.0*(1.0 + qr)))  # 甲：背景+信号
    j3[qr] = (P0C, P0A)
ok_j3 = (abs(j3[0.077][0] - 0.5) < 0.05 and abs(j3[0.0117][0] - 0.9) < 0.05
         and j3[0.5][0] < 0.02 and j3[1.0][0] < 1e-3 and j3[0.0][0] == 1.0)
report('J3 零事件判据背景上限 q/(eta p0)<=0.077 给 >=50%', ok_j3,
       '; '.join('qrel %.4g: P0丙 %.4g / P0甲 %.3g' % (q, j3[q][0], j3[q][1]) for q in QREL3))

# ================= J4 已知背景的计数比较 =================
print('=== J4 已知背景的计数比较 ===')
QREL4 = [0.5, 1.0, 5.0, 10.0]
j4 = {}
rng = np.random.default_rng(SEED + 400)
for qr in QREL4:
    ratio = 1.0 + 2.0*qr
    nstar = N0*ratio
    muA = nstar*(P0*(1.0 + qr))
    muC = nstar*(P0*qr)
    xa = rng.poisson(muA, size=4000)
    xc = rng.poisson(muC, size=4000)
    z = (xa - xc)/np.sqrt(xa + xc + 1e-12)
    pw = float(np.mean(z > 3.0))
    j4[qr] = dict(ratio=ratio, power=pw, muA=muA, muC=muC)
ok_j4 = all(0.40 <= j4[q]['power'] <= 0.60 for q in QREL4)
report('J4 已知背景计数比较：N*/N0=1+2q/(eta p0)，N* 下功效 in [0.40,0.60]', ok_j4,
       '; '.join('qrel %.4g: 比 %.1f、功效 %.3f' % (q, j4[q]['ratio'], j4[q]['power']) for q in QREL4))

# ================= J5 时间抖动与窗位 =================
print('=== J5 时间抖动与窗位 ===')
SIGS = [0.0, 0.5, 1.0, 3.0, 10.0]
CS = np.arange(0.0, 100.0 + 1e-9, 1.0)
j5 = {}
for s in SIGS:
    ratios = np.array([p_window(c, s)/P0 for c in CS])
    i_best = int(np.argmax(ratios))
    j5[s] = dict(r0=p_window(0.0, s)/P0, rbest=float(ratios[i_best]),
                 cbest=float(CS[i_best]))
# MC 互验 sigma=10 的 c=0 与 c=20
rng = np.random.default_rng(SEED + 500)
ts = rng.exponential(1.0/GAMMA, size=M1)
xn = ts + rng.normal(0, 10.0, size=M1)
mc_b10 = float(np.mean((xn >= 0) & (xn < T_EARLY)))
mc_i10 = float(np.mean((xn >= 20.0) & (xn < 20.0 + T_EARLY)))
an_b10 = p_window(0.0, 10.0)
an_i10 = p_window(20.0, 10.0)
ok_j5 = (j5[10.0]['r0'] <= 0.55 and j5[10.0]['rbest'] >= 0.75
         and 5.0 <= j5[10.0]['cbest'] <= 40.0
         and j5[3.0]['rbest'] >= 0.85 and j5[1.0]['rbest'] >= 0.90
         and abs(mc_b10-an_b10)/an_b10 < 0.08 and abs(mc_i10-an_i10)/an_i10 < 0.08)
report('J5 抖动下贴原点损失与最优内窗恢复', ok_j5,
       '; '.join('s%.2g: c=0 %.3f、c*=%.0f %.3f' % (s, j5[s]['r0'], j5[s]['cbest'], j5[s]['rbest'])
                 for s in SIGS)
       + '；MC s10: c0 %.5f(解析 %.5f)、c20 %.5f(解析 %.5f)'
       % (mc_b10, an_b10, mc_i10, an_i10))

# ================= J6 丙的 t_win 边界泄漏 =================
print('=== J6 丙的 t_win 边界泄漏 ===')
MS = [0.0, 10.0, 20.0, 30.0]
j6 = {}
for m in MS:
    j6[m] = bing_early(T_WIN - m - T_EARLY, 10.0)/P0
# 窗整体移到 [t_win, t_win+T]：丙落入概率
win_at_twin = bing_early(T_WIN, 0.0)/P0
ok_j6 = (j6[0.0] >= 0.30 and j6[20.0] <= 0.05 and win_at_twin >= 0.80)
report('J6 丙边界泄漏：m=0 >=30%、m=20 <=5%；窗移到 [t_win,...] 比值 >=80%', ok_j6,
       '; '.join('m%g: %.4f' % (m, j6[m]) for m in MS) + '；窗起于 t_win：%.3f' % win_at_twin)

# ================= J7 综合预算与单位 =================
print('=== J7 综合预算与单位 ===')
n_opt_10 = N0/j5[10.0]['rbest']
n_bnd_10 = N0/j5[10.0]['r0']
shots_256 = N0/256.0
rec_top200 = shots_256*200.0
ok_j7 = (n_opt_10 <= 2.4e4 and n_bnd_10/n_opt_10 >= 1.4
         and abs(shots_256 - 70.3) < 0.7 and abs(rec_top200 - 14062.0) < 150.0)
report('J7 综合预算：sigma=10 最优窗 <=2.4e4、贴原点/最优 >=1.4；N0/256=70.3 次测量', ok_j7,
       'N*(s10,最优 c=%.0f)=%.0f，贴原点=%.0f（比 %.2f）；N0/256=%.1f 次测量；'
       '前200记录事件折算 %.0f（非 1.8 万）'
       % (j5[10.0]['cbest'], n_opt_10, n_bnd_10, n_bnd_10/n_opt_10, shots_256, rec_top200))

# ---------------- 汇总 ----------------
print('=== 汇总 ===')
n_pass = sum(1 for _, ok, _ in RESULTS if ok)
print('%d/%d 通过' % (n_pass, len(RESULTS)))

out = {
    'P0': P0, 'N0': N0, 'T_WIN': T_WIN,
    'J1': {'mc_b': mc_b, 'an_b': an_b},
    'J2': {str(e): j2[e] for e in ETAS},
    'J3': {str(q): j3[q] for q in QREL3},
    'J4': {str(q): j4[q] for q in QREL4},
    'J5': {str(s): j5[s] for s in SIGS},
    'J6': {str(m): j6[m] for m in MS},
    'J7': {'n_opt_10': n_opt_10, 'n_bnd_10': n_bnd_10, 'shots_256': shots_256, 'rec_top200': rec_top200},
}
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '_p2168_results.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

# ---------------- 图（2x3） ----------------
fig, axes = plt.subplots(2, 3, figsize=(16, 9))

ax = axes[0, 0]
for s, col in zip(SIGS, ['#4C78A8', '#54A24B', '#F58518', '#B279A2', '#E45756']):
    ax.plot(CS, [p_window(c, s)/P0 for c in CS], color=col, label='sigma=%.1f' % s)
ax.axhline(1.0, color='gray', ls=':', lw=1)
ax.set_xlim(0, 80)
ax.set_xlabel('早窗起点 c（拍）')
ax.set_ylabel('p(c,sigma)/p0')
ax.set_title('(a) J5 早窗位置与时间抖动')
ax.legend(fontsize=8)

ax = axes[0, 1]
qs = np.logspace(-3, 1.2, 200)
ax.semilogx(qs, np.exp(-9.0*qs), color='#4C78A8')
ax.axhline(0.5, color='gray', ls=':', lw=1)
ax.axhline(0.9, color='gray', ls='--', lw=1)
ax.axvline(0.077, color='#E45756', ls=':', label='0.077')
ax.axvline(0.0117, color='#54A24B', ls=':', label='0.0117')
ax.set_xlabel('q/(eta p0)')
ax.set_ylabel('P(0 early | 丙)')
ax.set_title('(b) J3 零事件判据：背景吞掉丙的零')
ax.legend(fontsize=8)

ax = axes[0, 2]
q4 = np.array(QREL4)
ax.plot([0] + list(q4), [1] + [j4[q]['ratio'] for q in q4], 'o-', color='#4C78A8', label='1+2q/(eta p0)')
ax.set_xlabel('q/(eta p0)')
ax.set_ylabel('N*/N0')
ax.set_title('(c) J4 已知背景的计数预算')
ax.legend(fontsize=8)

ax = axes[1, 0]
ms = np.linspace(0, 40, 81)
ax.plot(ms, [bing_early(T_WIN - m - T_EARLY, 10.0)/P0 for m in ms], color='#F58518')
ax.axhline(0.05, color='gray', ls=':', lw=1)
ax.axvline(20, color='#E45756', ls='--', lw=1, label='m=2 sigma=20 拍')
ax.set_xlabel('窗上沿距 t_win 余量 m（拍）')
ax.set_ylabel('丙的泄漏/p0')
ax.set_title('(d) J6 丙的 t_win 边界泄漏（sigma=10）')
ax.legend(fontsize=8)

ax = axes[1, 1]
ax.plot(ETAS, [N0/e for e in ETAS], 'o-', color='#54A24B')
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel('效率 eta')
ax.set_ylabel('N*=N0/eta')
ax.set_title('(e) J2 效率缩放')

ax = axes[1, 2]
ss = [0.0, 1.0, 3.0, 10.0]
ax.plot(ss, [N0/j5[s]['r0']/1e4 for s in ss], 'o--', color='#E45756', label='贴原点 c=0')
ax.plot(ss, [N0/j5[s]['rbest']/1e4 for s in ss], 'o-', color='#4C78A8', label='最优窗位 c*')
ax.set_xlabel('时间抖动 sigma_t（拍）')
ax.set_ylabel('N*（万候选事件）')
ax.set_title('(f) J7 抖动下的综合预算（eta=1,q=0）')
ax.legend(fontsize=8)

plt.tight_layout()
outfig = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'images', 'p2168_o2_silence_robustness.png')
plt.savefig(outfig, dpi=150)
print('图已存：' + outfig)
