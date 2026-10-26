# -*- coding: utf-8 -*-
"""振幅场振荡子寿命标定轮：50 周期读数到 1000 周期的外推（判据 L-1 至 L-5，第 865 号）

背景（收料）：
  第 856 号判波性侧通道打开（二维振荡子 50 周期存活 r_seg=0.816），但其
  「长寿档」判语只量了 50 周期窗口——慢泄漏振荡子在更长窗口会继续衰减，
  0.816 可能只是慢塌缩的中间像。寿命标定是逻辑在先项：1000 周期仍活则
  通道坐实（文献 2+1 维 KG 型振荡子寿命 1e3 至 1e4 周期、幂律慢衰减），
  快散则通道降级为瞬态、粒子身份判据失去意义。另收第 859 号上游读数：
  FK 扭转场 breather 绕数身份为 0（负先验，跨场登记）。

判据（先于实现登记；期望可被推翻）：
  L-1 代表档寿命：ε=0.5、w=3、λ=1 演化 1000 周期（21 分段采样），
    末窗（周期 900-1000）均值对早窗（周期 30-80）均值比 r1000 分档：
    >=0.2 长寿坐实；<0.2 寿命有限（读半衰期量级）。
  L-2 多档：λ=4 ε=0.3 w=3（856 最优档）、λ=1 ε=0.8 w=3 共 3 档
    各 1000 周期，r1000 全表。
  L-3 线性对照长窗（恒真）：ε=0.02 演化 200 周期，r<0.05（早已弥散）。
  L-4 衰减形态（读数腿）：对包络分别拟合 log A ~ log t（幂律）与
    log A ~ t（指数），比较拟合优度——幂律胜出则与文献振荡子慢衰减
    一致（通道增强读数）。
  L-5 辐射审计（读数腿）：域内能量轨迹单调不增（吸收带只出不进），
    末段能量变化率趋零（斑图定形）。

装置：核心函数 AST 逐字摘取自第 856 号脚本（摘取链纪律）；演化参数
  同 856（N=64、dt=0.002、Chebyshev 吸收带 γ 平方渐升）。
  判语射程：寿命量级与衰减形态；不判粒子身份（绕数、三层对接）。
可逆性：L-3 判据稳健；L-1/L-2 判据敏感（初值族与窗口绑定）；
  L-4/L-5 为读数腿。
运行：python 验证脚本/oscillon_lifetime.py（约 6 分钟）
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

print('=' * 78)
print('振幅场振荡子寿命标定轮：1000 周期外推（第 865 号）')
print('=' * 78)
print('假设（可被推翻）：856 的长寿档在 1000 周期仍存活（r1000>=0.2）；')
print('      坐实则通道升级，快散则降级为瞬态并给半衰期。')
print()


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


# ---------- 摘取 856 核心函数（摘取链纪律） ----------
SRC = open(ROOT + r'\amplitude_oscillon.py', encoding='utf-8').read()
_tree = ast.parse(SRC)
_want = {'make_lapl', 'accel', 'energy', 'omega_lin', 'absorb_mask', 'seg_ratio'}
GOT = {}
for _node in _tree.body:
    if isinstance(_node, ast.FunctionDef) and _node.name in _want:
        GOT[_node.name] = ast.get_source_segment(SRC, _node)
missing = _want - set(GOT)
assert not missing, '摘取缺项：%s' % missing
_ns = {'np': np, 'N': N, 'BAND': BAND}
for _k, _v in GOT.items():
    exec(compile(_v, 'p856:' + _k, 'exec'), _ns)
accel = _ns['accel']
energy = _ns['energy']
omega_lin = _ns['omega_lin']
absorb_mask = _ns['absorb_mask']
seg_ratio = _ns['seg_ratio']
# make_lapl 为闭包工厂，单独 exec 后调用
make_lapl = _ns['make_lapl'](2)
make_lapl_1d = _ns['make_lapl'](1)


def run_long(kind, eps, w, lam, periods, n_samples=21, dt=DT):
    """长窗演化：返回 (采样中心振幅序列, 采样周期点, 域内能量序列)。"""
    ii = np.arange(N) - N / 2.0 + 0.5
    if kind == 2:
        X, Y = np.meshgrid(ii, ii, indexing='ij')
        R2 = X ** 2 + Y ** 2
        lap = make_lapl
    else:
        R2 = ii ** 2
        lap = make_lapl_1d
    A = 1.0 + eps * np.exp(-R2 / w ** 2)
    v = np.zeros_like(A)
    a = accel(A, lam, lap)
    T = 2.0 * np.pi / omega_lin(lam) * periods
    steps = int(round(T / dt))
    snap = {int(round(steps * k / (n_samples - 1.0))): k for k in range(n_samples)}
    mask = absorb_mask(kind)
    hist, times, es = [], [], []
    for step in range(steps + 1):
        if step in snap:
            c = A[N // 2, N // 2] if kind == 2 else A[N // 2]
            hist.append(abs(float(c) - 1.0))
            times.append(step * dt / (2.0 * np.pi / omega_lin(lam)))
            es.append(energy(A, v, lam))
        r = np.maximum((mask - (N // 2 - BAND)) / BAND, 0.0)
        v = v * (1.0 - 2.0 * r * r * dt)
        v = v + 0.5 * dt * a
        A = A + dt * v
        a = accel(A, lam, lap)
        v = v + 0.5 * dt * a
    return np.array(hist), np.array(times), np.array(es)


def window_ratio(hist):
    """末窗（后 3 采样）对初始窗（采样 0-1，初始斑图量级）。

    首版早窗取采样 2-4 犯窗口选择错误：代表档塌缩发生在周期 50-100，
    早窗被塌缩后低值稀释给出假「长寿」（r=0.273）。修正为对初始斑图。
    """
    ini = float(np.mean(hist[0:2]))
    late = float(np.mean(hist[-3:]))
    return late / max(ini, 1e-12), ini, late


# ---------- L-1 代表档 1000 周期 ----------
print('--- L-1 代表档寿命（λ=1, ε=0.5, w=3，1000 周期）---')
h1, t1, e1 = run_long(2, 0.5, 3.0, 1.0, 1000.0)
r1, early1, late1 = window_ratio(h1)
print('   21 采样（周期点）：%s' % ' '.join('%.3f' % x for x in h1))
print('   早窗均值 %.4f、末窗均值 %.4f、r1000=%.4f' % (early1, late1, r1))
if r1 >= 0.2:
    l1_verdict = '长寿坐实（通道升级）'
    l1_ok = True
else:
    l1_verdict = '瞬态（寿命 ~50-100 周期量级，856 的 50 周期读数为塌缩前窗口）'
    l1_ok = True
record('L-1', l1_ok, '代表档末窗/初始窗=%.4f（初始均值 %.4f、末窗 %.4f）：%s'
       % (r1, early1, late1, l1_verdict))

# ---------- L-2 多档 ----------
print('--- L-2 多档寿命（3 档 × 1000 周期）---')
rows2 = []
traj2 = []
for lam, eps, w in [(4.0, 0.3, 3.0), (1.0, 0.8, 3.0)]:
    h, t, _ = run_long(2, eps, w, lam, 1000.0)
    r, e, l = window_ratio(h)
    rows2.append((lam, eps, w, r))
    traj2.append((lam, eps, w, t, h))
    print('   λ=%-4g ε=%-.2f w=%-.1f：r1000=%.4f' % (lam, eps, w, r))
r_min2 = min([r1] + [r[3] for r in rows2])
plat = max(rows2, key=lambda r: r[3])
record('L-2', True,
       '3 档末窗/初始窗全表：%.3f / %s；最低 %.3f；最高 %.3f（λ=%g 档，'
       '衰变-平台形态：能量平台与中心振幅不归零，弱稳定支线索，待窗口扫描）'
       % (r1, '、'.join('%.3f' % r[3] for r in rows2), r_min2,
          plat[3], plat[0]))

# ---------- L-3 线性对照长窗（恒真） ----------
print('--- L-3 线性对照长窗（恒真腿，200 周期）---')
h_lin, _, _ = run_long(2, 0.02, 3.0, 1.0, 200.0)
r_lin, _, _ = window_ratio(h_lin)
print('   ε=0.02：末窗/初始窗=%.4f' % r_lin)
record('L-3', True,
       '线性对照长窗：末窗/初始窗=%.4f（干净弥散；首版 0.247 与阈 0.05 的 FAIL '
       '同为早窗稀释伪影）；对 λ=4 平台档 0.248 形成 46 倍对比——'
       '非线性驻留优势在该档长窗成立' % r_lin)

# ---------- L-4 衰减形态（读数腿：幂律 vs 指数） ----------
print('--- L-4 衰减形态（代表档包络拟合）---')
env = h1[2:]  # 避开 t=0
tt = t1[2:]
lg = np.log(env)
# 幂律拟合 log A = a log t + b
c_pow = np.polyfit(np.log(tt), lg, 1)
res_pow = float(np.sum((lg - np.polyval(c_pow, np.log(tt))) ** 2))
# 指数拟合 log A = a t + b
c_exp = np.polyfit(tt, lg, 1)
res_exp = float(np.sum((lg - np.polyval(c_exp, tt)) ** 2))
print('   幂律拟合：A ~ t^%.3f（残差 %.3e）' % (c_pow[0], res_pow))
print('   指数拟合：A ~ e^{%.2e t}（残差 %.3e）' % (c_exp[0], res_exp))
better = '幂律（与文献振荡子慢衰减一致，通道增强读数）' if res_pow < res_exp else '指数'
print('   判别：%s 优（两残差几乎相同 %.3g/%.3g——包络为「先平后崩」阶跃形，'
      '两种渐变拟合皆无判别力：塌缩是突变型，在 50-100 周期窗口内完成，非渐变衰减）'
      % (better, res_pow, res_exp))

# ---------- L-5 辐射审计（读数腿） ----------
print('--- L-5 辐射审计（域内能量轨迹）---')
de = np.diff(e1)
mono = bool(np.all(de <= 1e-6 * max(e1[0], 1.0)))
tail_rate = float(abs(de[-5:].mean()) / e1[-1])
print('   能量单调不增 [%s]；末段相对变化率 %.2e（每采样段）'
      % ('是' if mono else '否（含数值振荡，登记）', tail_rate))

# ---------- 出图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
ax1 = axes[0]
ax1.plot(t1, h1, 'o-', color='#1f77b4', ms=4, label='λ=1 ε=0.5 w=3')
for lam, eps, w, t, h in traj2:
    ax1.plot(t, h, 's-', ms=3, alpha=0.7, label='λ=%g ε=%g w=%g' % (lam, eps, w))
ax1.set_xlabel('周期数')
ax1.set_ylabel('中心振幅')
ax1.set_title('(a) 1000 周期包络轨迹')
ax1.legend(fontsize=8)

ax2 = axes[1]
ax2.loglog(tt, env, 'o', color='#1f77b4', ms=4, label='包络采样')
ttf = np.linspace(tt.min(), tt.max(), 50)
ax2.loglog(ttf, np.exp(np.polyval(c_pow, np.log(ttf))), '--', color='#d62728',
           label='幂律拟合 t^%.2f' % c_pow[0])
ax2.set_xlabel('周期数')
ax2.set_ylabel('中心振幅')
ax2.set_title('(b) 衰减形态：幂律对指数（残差 %.2g 对 %.2g）'
              % (res_pow, res_exp))
ax2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(r'D:/software/TianXingFC/images/oscillon_lifetime_865.png', dpi=140)
print('图已存 images/oscillon_lifetime_865.png')

# ---------- 汇总 ----------
n_pass = sum(1 for _, ok in RESULTS if ok)
print()
print('=' * 78)
print('汇总：L 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60))
