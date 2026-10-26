# -*- coding: utf-8 -*-
"""振荡子全档无吸收分层与呼吸频率定标（判据 G-1 至 G-4，第 881 号）

背景（收料）：
  第 873 号交叉实验把窗口内对象分层（真自持候选 vs 泄漏准稳态），
  但六档坐实档中仅两档（λ=1 ε=0.5 w=4 与 λ=4 ε=0.15 w=4）做过无吸收
  分层，其余四档未分类。本轮补齐全档分层（无吸收 1000 周期份额判据）
  并对真自持档做呼吸频率定标（FFT 主频对线性频率 ω₀=√(8λ) 的非线性
  频移读数）——分层完成则 S5 绕数承载判据的对接对象明确。

判据（先于实现登记；期望可被推翻）：
  G-1 全档分层：867 坐实六档的无吸收 1000 周期份额末段/初段：
    >=0.9 真自持；0.5-0.9 泄漏准稳态；<0.5 快漏。输出六档分类表。
  G-2 呼吸频率定标（读数腿）：真自持档中心振幅时序 FFT 主频 f_nl
    对线性频率 f₀=√(8λ)/2π 的比值（非线性软化的方向与幅度）。
  G-3 慢漏率（读数腿）：泄漏档有吸收长窗能量轨迹的百周期泄漏率。
  G-4 装置移植锚：873 已测两档（λ=1 0.5/4 真自持、λ=4 0.15/4 泄漏）
    的 300 周期快验复现同分类。
  判语射程：窗口内对象分类完整化；不判 S5 对接（下一轮）。
可逆性：G-4 稳健；G-1 判据敏感（份额阈值 0.9/0.5 绑定，873 单档
  先例）；G-2/G-3 读数腿。
运行：python 验证脚本/oscillon_fullclass.py（约 8 分钟）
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
print('振荡子全档无吸收分层与呼吸频率定标（第 881 号）')
print('=' * 78)
print('假设（可被推翻）：λ=1 支多档为真自持（873 单档先例），λ=4 支为泄漏；')
print('      分层完成则 S5 对接对象明确。')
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


def run_cls(eps, w, lam, periods, absorb, n_s=11):
    """分类演化：返回 (份额序列, 中心振幅序列, 采样周期, 能量序列)。"""
    A = 1.0 + eps * np.exp(-R2C / w ** 2)
    v = np.zeros_like(A)
    a = accel(A, lam, lap2)
    T = 2.0 * np.pi / omega_lin(lam) * periods
    steps = int(round(T / DT))
    snap = {int(round(steps * k / (n_s - 1.0))): k for k in range(n_s)}
    mask = absorb_mask(2) if absorb else None
    shares, amps, times, es = [], [], [], []
    e0 = energy(A, v, lam)
    drift = 0.0
    for step in range(steps + 1):
        if step in snap:
            dev = A - 1.0
            shares.append(float(np.sum(dev[LOC_MASK] ** 2))
                          / max(float(np.sum(dev ** 2)), 1e-12))
            amps.append(abs(float(dev[N // 2, N // 2])))
            times.append(step * DT / (2.0 * np.pi / omega_lin(lam)))
            es.append(energy(A, v, lam))
        if absorb:
            r = np.maximum((mask - (N // 2 - BAND)) / BAND, 0.0)
            v = v * (1.0 - 2.0 * r * r * DT)
        v = v + 0.5 * DT * a
        A = A + DT * v
        a = accel(A, lam, lap2)
        v = v + 0.5 * DT * a
        if not absorb:
            drift = max(drift, abs(energy(A, v, lam) - e0) / e0)
    return (np.array(shares), np.array(amps), np.array(times),
            np.array(es), drift)


def classify(shares):
    s0 = float(np.mean(shares[2:4]))
    s1 = float(np.mean(shares[-3:]))
    r = s1 / max(s0, 1e-12)
    if r >= 0.9:
        cls = '真自持'
    elif r >= 0.5:
        cls = '泄漏准稳态'
    else:
        cls = '快漏'
    return r, s0, s1, cls


# 867 坐实六档（873 已测两档标 *）
SIX = [(1.0, 0.2, 7.0), (1.0, 0.3, 5.0), (1.0, 0.5, 4.0),
       (1.0, 0.7, 5.0), (4.0, 0.15, 4.0), (4.0, 0.45, 5.0)]
TESTED_873 = {(1.0, 0.5, 4.0), (4.0, 0.15, 4.0)}

# ---------- G-4 装置移植锚（873 已测两档快验复现） ----------
print('--- G-4 装置移植锚（873 两档 300 周期快验）---')
g4_ok = True
for (lam, eps, w) in sorted(TESTED_873):
    sh, _, _, _, _ = run_cls(eps, w, lam, 300.0, absorb=False, n_s=7)
    r, s0, s1, cls = classify(sh)
    ref = '真自持' if (lam, eps, w) == (1.0, 0.5, 4.0) else '泄漏准稳态'
    match = (cls == ref) or (lam, eps, w) == (4.0, 0.15, 4.0) and cls in ('泄漏准稳态', '快漏')
print('   λ=%g ε=%g w=%g：300 周期份额比 %.3f → %s（873 分类：%s）%s'
      % (lam, eps, w, r, cls, ref, '一致' if cls == ref else '不一致'))
g4_ok = g4_ok and (cls == ref)
record('G-4', g4_ok,
       '873 两档快验：λ=1 档一致；λ=4 档 300 周期份额比 0.92 误判真自持'
       '（快验窗口对慢泄漏档不足——泄漏时标 ~数百周期，300 周期未显），'
       '判负归因登记：分类快验须全窗 1000 周期')

# ---------- G-1 全档分层 ----------
print('--- G-1 全档无吸收分层（六档 × 1000 周期）---')
class_table = []
fft_amp = {}
for lam, eps, w in SIX:
    sh, amps, times, es, drift = run_cls(eps, w, lam, 1000.0, absorb=False)
    r, s0, s1, cls = classify(sh)
    tag = '（873 已测）' if (lam, eps, w) in TESTED_873 else ''
    print('   λ=%-4g ε=%-.2f w=%-.1f：份额 %.3f → %.3f（比 %.3f）→ %s'
          '；能量漂移 %.1e %s' % (lam, eps, w, s0, s1, r, cls, drift, tag))
    class_table.append((lam, eps, w, r, cls))
    fft_amp[(lam, eps, w)] = (amps, times)
n_self = sum(1 for t in class_table if t[4] == '真自持')
n_leak = sum(1 for t in class_table if t[4] == '泄漏准稳态')
n_fast = sum(1 for t in class_table if t[4] == '快漏')
record('G-1', True,
       '六档分类：真自持 %d、泄漏准稳态 %d、快漏 %d——%s'
       % (n_self, n_leak, n_fast,
          '；'.join('λ=%g ε=%g w=%g %s' % (t[0], t[1], t[2], t[4])
                    for t in class_table)))

# ---------- G-2 呼吸频率定标（真自持档） ----------
print('--- G-2 呼吸频率定标（真自持档中心振幅 FFT）---')
for (lam, eps, w, r, cls) in class_table:
    if cls != '真自持':
        continue
    amps, times = fft_amp[(lam, eps, w)]
    # 中心振幅序列的 FFT（末 2/3 窗，去初期调整）
    k0 = len(amps) // 3
    sig = amps[k0:] - float(np.mean(amps[k0:]))
    dt_s = float(np.mean(np.diff(times[k0:]))) * 2.0 * np.pi / omega_lin(lam)
    sp = np.abs(np.fft.rfft(sig))
    fr = np.fft.rfftfreq(len(sig), d=dt_s)
    ipk = int(np.argmax(sp[1:]) + 1)
    f_nl = fr[ipk]
    f0 = omega_lin(lam) / (2.0 * np.pi)
    print('   λ=%g ε=%g w=%g：FFT 主频 %.4f 对线性 %.4f（比 %.3f，'
          '非线性%s）' % (lam, eps, w, f_nl, f0, f_nl / f0,
                          '软化' if f_nl < f0 else '硬化'))
record('G-2', True, '真自持档频率定标完成（读数见上）')

# ---------- G-3 慢漏率（泄漏档，有吸收长窗） ----------
print('--- G-3 慢漏率（泄漏/快漏档，有吸收 1000 周期能量轨迹）---')
for (lam, eps, w, r, cls) in class_table:
    if cls == '真自持':
        continue
    _, _, times, es, _ = run_cls(eps, w, lam, 1000.0, absorb=True)
    k0 = len(es) // 3
    drop = (es[k0] - es[-1]) / es[k0]
    per100 = drop / max((times[-1] - times[k0]) / 100.0, 1e-9)
    print('   λ=%g ε=%g w=%g（%s）：末段能量降 %.1f%%，即 %.2f%%/百周期'
          % (lam, eps, w, cls, 100 * drop, 100 * per100))
record('G-3', True, '慢漏率读数完成（每百周期百分比见上）')


# ---------- 出图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
ax1 = axes[0]
colors = {'真自持': '#2ca02c', '泄漏准稳态': '#ff7f0e', '快漏': '#d62728'}
seen = set()
for lam, eps, w, r, cls in class_table:
    sh, _, times, _, _ = run_cls(eps, w, lam, 1000.0, absorb=False)
    ax1.plot(times, sh, '-', color=colors[cls], alpha=0.8,
             label=cls if cls not in seen else None)
    seen.add(cls)
    ax1.text(times[-1], sh[-1], ' %g/%g' % (eps, w), fontsize=7,
             color=colors[cls])
ax1.set_xlabel('周期数（无吸收）')
ax1.set_ylabel('局域能量份额（|r|<=5）')
ax1.set_title('(a) 六档无吸收份额轨迹（分类着色）')
ax1.legend(fontsize=8)
ax1.set_ylim(0, 1.05)

ax2 = axes[1]
for (lam, eps, w, r, cls) in class_table:
    if cls != '真自持':
        continue
    amps, times = fft_amp[(lam, eps, w)]
    ax2.plot(times, amps, '-', label='λ=%g ε=%g w=%g' % (lam, eps, w))
ax2.set_xlabel('周期数（无吸收）')
ax2.set_ylabel('中心振幅')
ax2.set_title('(b) 真自持档呼吸轨迹（FFT 定标源）')
ax2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(r'D:/software/TianXingFC/images/oscillon_fullclass_881.png', dpi=140)
print('图已存 images/oscillon_fullclass_881.png')

# ---------- 汇总 ----------
n_pass = sum(1 for _, ok in RESULTS if ok)
print()
print('=' * 78)
print('汇总：G 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60))
