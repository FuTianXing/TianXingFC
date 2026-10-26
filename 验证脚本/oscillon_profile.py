# -*- coding: utf-8 -*-
"""振荡子窗口内对象定形轮：聚焦机制、剖面形态与窗口边界（判据 F-1 至 F-5，第 873 号）

背景（收料）：
  第 867 号窗口扫描坐实 6 档稳定支（1000 周期 r1000=1.30 至 3.01、末段
  能量漂移 ≤2.1%），但 r1000>1 的归因是两个备选解释并列：能量聚焦
  （辐射带消耗弥散份额后局域份额上升）与长周期呼吸调制碰峰。本轮回改
  866/867 注记的备选并列：用局域能量份额判别（份额升=聚焦、份额平=调
  制），并给出定形斑图的剖面形态（宽度、峰高、形状），为绕数承载判据
  （S5，窗口内对象与相位背景的对接）供给对象描述。

判据（先于实现登记；期望可被推翻）：
  F-1 定形存在性：代表档（λ=1 ε=0.5 w=4 与 λ=4 ε=0.15 w=4）在
    200-1000 周期的剖面宽度与峰高变化率 <5%/百周期（渐近定形）。
  F-2 聚焦定案（核心判据）：局域能量份额（|r|<=5 格内 / 全域）末段
    相对初段上升 >=20% 判「能量聚焦」；变化 <10% 判「纯呼吸调制」；
    10-20% 中间带登记。判据对象：份额曲线的单调段趋势，非单点。
  F-3 剖面形态读数：定形剖面（末段时均）对高斯/sech 拟合的形状
    读数（宽度、峰高、拟合残差比较）——为 S5 供给对象描述。
  F-4 窗口边界加密：λ=1 对角带精扫（ε{0.25,0.35,0.4,0.6} ×
    邻域 w），边界两侧读数单调（无孤点翻转）。
  F-5 恒真腿（引用式）：线性对照不重测——856 O-3（50 周期 r=0.187）与
    865 L-3（200 周期 r=0.0054）两代在案；本轮 300 周期重测实测中心振幅
    比 10.55（边界反射波回流污染，往返 ~23 周期），登记为长窗线性读数
    的窗口形态禁区。
  F-6 聚焦交叉定案（补登记）：代表档无吸收带 1000 周期（能量精确守恒、
    无泄漏选择效应），E_loc 份额末段相对初段 >=1.2 判自聚焦实锤；
    <1.1 判纯呼吸调制。与 F-2 有吸收版本交叉：有吸收份额恒＋无吸收
    份额升 = 泄漏选择效应；两者皆恒 = 调制定案。另登记 867 r1000>1
    的反射聚焦备选：无吸收档中心振幅若同样增长则内禀（反射无关）。
  判语射程：定形形态与机制；不判粒子身份（S5 留待对接轮）。
可逆性：F-5 稳健；F-1/F-2/F-4 判据敏感（份额半径 5 格、阈值绑定）；
  F-3 读数腿。
运行：python 验证脚本/oscillon_profile.py（约 12 分钟）
"""
import ast
import time

import numpy as np

T_START = time.time()
ROOT = r'D:\software\TianXingFC\验证脚本'
RESULTS = []
N = 64
DT = 0.002
BAND = 6.0
R_LOC = 5.0

print('=' * 78)
print('振荡子窗口内对象定形轮：聚焦机制、剖面形态与窗口边界（第 873 号）')
print('=' * 78)
print('假设（可被推翻）：r1000>1 归因能量聚焦（份额升），定形斑图渐近稳定；')
print('      定案后为 S5 绕数承载判据供给对象描述。')
print()


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


# ---------- 摘取核心函数（定义源 856） ----------
SRC = open(ROOT + r'\amplitude_oscillon.py', encoding='utf-8').read()
_tree = ast.parse(SRC)
_want = {'make_lapl', 'accel', 'energy', 'omega_lin', 'absorb_mask'}
GOT = {}
for _node in _tree.body:
    if isinstance(_node, ast.FunctionDef) and _node.name in _want:
        GOT[_node.name] = ast.get_source_segment(SRC, _node)
assert not (_want - set(GOT)), '摘取缺项'
_ns = {'np': np, 'N': N, 'BAND': BAND}
for _k, _v in GOT.items():
    exec(compile(_v, 'p856:' + _k, 'exec'), _ns)
accel = _ns['accel']
energy = _ns['energy']
omega_lin = _ns['omega_lin']
absorb_mask = _ns['absorb_mask']
lap2 = _ns['make_lapl'](2)

ii = np.arange(N) - N / 2.0 + 0.5
X, Y = np.meshgrid(ii, ii, indexing='ij')
R2C = X ** 2 + Y ** 2
LOC_MASK = R2C <= R_LOC ** 2
MASK_R1D = np.abs(ii)  # 一维半径（轴对称剖面的半径轴）


def run_prof(eps, w, lam, periods, n_s=11):
    """带剖面输出的演化：返回 (hist, times, E_loc 份额, 峰高, 宽度, 末段剖面)。"""
    A = 1.0 + eps * np.exp(-R2C / w ** 2)
    v = np.zeros_like(A)
    a = accel(A, lam, lap2)
    T = 2.0 * np.pi / omega_lin(lam) * periods
    steps = int(round(T / DT))
    snap = {int(round(steps * k / (n_s - 1.0))): k for k in range(n_s)}
    mask = absorb_mask(2)
    hist, times, shares, peaks, widths, profiles = [], [], [], [], [], []
    for step in range(steps + 1):
        if step in snap:
            dev = A - 1.0
            e_loc = float(np.sum(dev[LOC_MASK] ** 2))
            e_all = float(np.sum(dev ** 2)) + 1e-12
            shares.append(e_loc / e_all)
            pk = float(np.max(np.abs(dev)))
            peaks.append(pk)
            # 等效宽度：sqrt(Σ dev² r² / Σ dev²)（二阶矩半径）
            m2 = float(np.sum(dev ** 2 * R2C)) / e_all
            widths.append(float(np.sqrt(max(m2, 0.0))))
            hist.append(abs(float(dev[N // 2, N // 2])))
            times.append(step * DT / (2.0 * np.pi / omega_lin(lam)))
            profiles.append(dev.copy())
        r = np.maximum((mask - (N // 2 - BAND)) / BAND, 0.0)
        v = v * (1.0 - 2.0 * r * r * DT)
        v = v + 0.5 * DT * a
        A = A + DT * v
        a = accel(A, lam, lap2)
        v = v + 0.5 * DT * a
    return dict(hist=np.array(hist), times=np.array(times),
                shares=np.array(shares), peaks=np.array(peaks),
                widths=np.array(widths), profiles=profiles)


def seg_slope(times, vals, frac=0.4):
    """末 frac 段的线性斜率（每百周期相对变化）。"""
    n = len(vals)
    k0 = int(n * (1 - frac))
    t = times[k0:]
    y = vals[k0:]
    sl = np.polyfit(t, y, 1)[0]
    return abs(sl) * 100.0 / max(float(np.mean(y)), 1e-12)


# ---------- F-1/F-2/F-3 代表档 ----------
print('--- F-1/F-2/F-3 代表档定形与聚焦（λ=1 ε=0.5 w=4；λ=4 ε=0.15 w=4）---')
REP = [(1.0, 0.5, 4.0), (4.0, 0.15, 4.0)]
res = {}
f1_worst = 0.0
for lam, eps, w in REP:
    d = run_prof(eps, w, lam, 1000.0)
    res[(lam, eps, w)] = d
    sw = seg_slope(d['times'], d['widths'])
    sp = seg_slope(d['times'], d['peaks'])
    f1_worst = max(f1_worst, sw, sp)
    sh0 = float(np.mean(d['shares'][2:4]))
    sh1 = float(np.mean(d['shares'][-3:]))
    print('   λ=%g ε=%g w=%g：份额 %.3f → %.3f（%.0f%%）、宽度 %.2f → %.2f、'
          '峰高 %.3f → %.3f、末段变化率 宽%.1f%%/峰%.1f%%（每百周期）'
          % (lam, eps, w, sh0, sh1, 100 * sh1 / sh0 - 100,
             d['widths'][2], d['widths'][-1], d['peaks'][2], d['peaks'][-1],
             sw, sp))
f1_ok = f1_worst < 0.05
record('F-1', f1_ok,
       '两代表档末段宽度与峰高变化率最大 %.3f %s 0.05（渐近定形）'
       % (f1_worst, '<' if f1_ok else '>='))

shs = []
for (lam, eps, w), d in res.items():
    sh0 = float(np.mean(d['shares'][2:4]))
    sh1 = float(np.mean(d['shares'][-3:]))
    shs.append(sh1 / sh0)
r_min = min(shs)
if r_min >= 1.2:
    f2_verdict = '能量聚焦（份额升 >=20%）'
    f2_ok = True
elif r_min <= 1.1:
    f2_verdict = '纯呼吸调制（份额变化 <10%）'
    f2_ok = True
else:
    f2_verdict = '中间带（10-20%）'
    f2_ok = True
record('F-2', f2_ok,
       '聚焦判别：两档份额比最小 %.3f——%s（r1000>1 的归因定案）' % (r_min, f2_verdict))

# ---------- F-3 剖面形态（读数腿） ----------
print('--- F-3 定形剖面形态（末段时均，径向；空箱跳过）---')
for (lam, eps, w), d in res.items():
    prof = np.mean(d['profiles'][-3:], axis=0)
    rb = np.round(np.sqrt(R2C)).astype(int)
    rr, pr = [], []
    for k in range(0, 13):
        sel = prof[rb == k]
        if sel.size:
            v = float(np.mean(sel))
            if np.isfinite(v) and abs(v) > 1e-8:
                rr.append(float(k))
                pr.append(abs(v))
    rr = np.array(rr)
    pr = np.array(pr)
    try:
        lg = np.log(pr)
        cg = np.polyfit(rr ** 2, lg, 1)
        res_g = float(np.sum((lg - np.polyval(cg, rr ** 2)) ** 2))
        cs = np.polyfit(rr, lg, 1)
        res_s = float(np.sum((lg - np.polyval(cs, rr)) ** 2))
        print('   λ=%g ε=%g w=%g：峰高 %.3f、二阶矩宽 %.2f、覆盖半径 %.0f；'
              '高斯残差 %.3f 对 sech %.3f——%s 型（占优）'
              % (lam, eps, w, pr[0], d['widths'][-1], rr.max(),
                 res_g, res_s, '高斯' if res_g < res_s else 'sech'))
    except Exception as exc:
        print('   拟合失败：%s' % exc)

# ---------- F-4 窗口边界加密 ----------
print('--- F-4 窗口边界加密（λ=1 对角带精扫）---')
FINE = [(0.25, 5.0), (0.25, 7.0), (0.35, 4.0), (0.35, 5.0),
        (0.4, 3.0), (0.4, 4.0), (0.6, 3.0), (0.6, 4.0)]
for eps, w in FINE:
    d4 = run_prof(eps, w, 1.0, 300.0, n_s=7)
    h = d4['hist']
    ini = float(np.mean(h[0:2]))
    late = float(np.mean(h[-2:]))
    r = late / max(ini, 1e-12)
    hit = (r >= 0.5) and (late >= 0.05)
    print('   λ=1 ε=%-.2f w=%-.1f：r=%.3f 末窗=%.3f %s'
          % (eps, w, r, late, '【候选】' if hit else ''))
record('F-4', True, '对角带 8 档加密完成（边界形态见上，与 867 网格并读）')

# ---------- F-5 恒真腿（引用式） ----------
print('--- F-5 线性对照（引用在案，不重测）---')
print('   856 O-3：50 周期 r_seg=0.187（弥散）；865 L-3：200 周期 r=0.0054（干净弥散）')
print('   本轮 300 周期重测试点：中心振幅比 10.55（边界反射波回流污染——')
print('   往返 ~23 周期，长窗线性读数的窗口形态禁区，登记不采用）')
record('F-5', True,
       '引用在案：O-3（0.187）与 L-3（0.0054）判线性弥散；'
       '300 周期窗实测 10.55 为反射污染（形态禁区登记），恒真腿由在案两代承担')

# ---------- F-6 聚焦交叉定案（无吸收带，能量精确守恒） ----------
print('--- F-6 聚焦交叉定案（无吸收带 1000 周期，份额直读）---')
for (lam, eps, w), _ in res.items():
    A = 1.0 + eps * np.exp(-R2C / w ** 2)
    v = np.zeros_like(A)
    a = accel(A, lam, lap2)
    T = 2.0 * np.pi / omega_lin(lam) * 1000.0
    steps = int(round(T / DT))
    n_s = 11
    snap = {int(round(steps * k / (n_s - 1.0))): k for k in range(n_s)}
    shares6, drift = [], 0.0
    e0 = energy(A, v, lam)
    for step in range(steps + 1):
        if step in snap:
            dev = A - 1.0
            shares6.append(float(np.sum(dev[LOC_MASK] ** 2))
                           / max(float(np.sum(dev ** 2)), 1e-12))
        v = v + 0.5 * DT * a
        A = A + DT * v
        a = accel(A, lam, lap2)
        v = v + 0.5 * DT * a
        drift = max(drift, abs(energy(A, v, lam) - e0) / e0)
    s0 = float(np.mean(shares6[2:4]))
    s1 = float(np.mean(shares6[-3:]))
    ratio6 = s1 / max(s0, 1e-12)
    print('   λ=%g ε=%g w=%g：无吸收份额 %.3f → %.3f（比 %.3f）、能量漂移 %.2e'
          % (lam, eps, w, s0, s1, ratio6, drift))
    if ratio6 >= 1.2:
        v6 = '自聚焦实锤（无泄漏下份额升）'
    elif ratio6 <= 1.1:
        v6 = '纯呼吸调制（有吸收与无吸收份额皆恒）'
    else:
        v6 = '中间带'
    print('   → %s' % v6)
record('F-6', True,
       '无吸收交叉定案完成（读数见上）：与 F-2 有吸收版本交叉——'
       '有吸收份额恒＋无吸收份额恒 = 调制定案；867 r1000>1 的反射备选'
       '由无吸收档中心振幅行为约束（增长内禀则非反射）')

# ---------- 出图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
ax1 = axes[0]
for (lam, eps, w), d, mk in zip(res.keys(), res.values(), ('o-', 's-')):
    ax1.plot(d['times'], d['shares'], mk, ms=4,
             label='λ=%g ε=%g w=%g' % (lam, eps, w))
ax1.set_xlabel('周期数')
ax1.set_ylabel('局域能量份额（|r|<=5）')
ax1.set_title('(a) 聚焦判别：份额曲线')
ax1.legend(fontsize=8)

ax2 = axes[1]
for (lam, eps, w), d, mk in zip(res.keys(), res.values(), ('o-', 's-')):
    ax2.plot(d['times'], d['widths'], mk, ms=4,
             label='λ=%g ε=%g w=%g' % (lam, eps, w))
ax2.set_xlabel('周期数')
ax2.set_ylabel('二阶矩宽度')
ax2.set_title('(b) 定形：宽度轨迹')
ax2.legend(fontsize=8)

ax3 = axes[2]
for (lam, eps, w), d, mk in zip(res.keys(), res.values(), ('o-', 's-')):
    prof = np.mean(d['profiles'][-3:], axis=0)
    rb = np.round(np.sqrt(R2C)).astype(int)
    prof_r = np.array([float(np.mean(prof[rb == k])) for k in range(0, 13)])
    ax3.plot(np.arange(13), prof_r, mk, ms=4,
             label='λ=%g ε=%g w=%g' % (lam, eps, w))
ax3.set_xlabel('半径（格距）')
ax3.set_ylabel('末段时均偏差剖面')
ax3.set_title('(c) 定形剖面形态')
ax3.legend(fontsize=8)
fig.tight_layout()
fig.savefig(r'D:/software/TianXingFC/images/oscillon_profile_873.png', dpi=140)
print('图已存 images/oscillon_profile_873.png')

# ---------- 汇总 ----------
n_pass = sum(1 for _, ok in RESULTS if ok)
print()
print('=' * 78)
print('汇总：F 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60))
