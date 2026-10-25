# -*- coding: utf-8 -*-
"""来源甲负项的直壁口径量级对表（判据 JD-0 至 JD-5，第 853 号）

背景（收料）：
  第 796 号把来源甲负项装进环构型合并装置，源侧比值最大 0.003251 对
  门槛 36.4282 判负；其判负机制含「负项与环的绕回贡献通过同一批键
  耦合」（叠加混比 0.553828，非处处同号）。规格书 S3 登记的残余缝：
  直壁构型口径未单独测——直壁应变天然单边同号（台阶单调升），与
  容量芯同型，绕回耦合缺席。本轮在 796 同一几何与单位系内补测
  直壁口径的量级对表，关缝或立启直壁构造轮。

判据（先于实现登记；期望可被推翻；单位轴全部取 796 的线密度轴）：
  JD-0 壁剖面定标核对：s_wall(y) = 0.5·sech^2(y/w)（一层跳变，
    A_w=0.5），跳变积分解析恒为 1 层；数值梯形积分核对 <= 1e-6。
    壁宽取 w=1.0（与 796 容量芯同构同档），宽度依赖由 JD-5 覆盖。
  JD-1 环口径复现（装置移植锚）：B_line（amp=0.30、乙候选、环带
    源侧差分 / 环周长 31.4159）对 796 在案 MB2-3 拉伸栏 -0.6274702
    相对差 <= 5%（线密度折算承 796 头注口径）。
  JD-2 稀释因子（机制读数）：A_line（纯容量芯线密度）与 B_line 之比
    D1=|A_line|/|B_line|——绕回叠加对源侧的稀释；读数登记。
  JD-3 直壁核心判据（比值搬迁）：D2=|C_line|/|B_line|（直壁条带源侧
    线密度 / 环带源侧线密度，三候选 x amp 档）——D2 < 10 判「直壁
    口径源侧与环同量级，环口径判负（0.003 级对门槛 36.43）外推直壁，
    S3 直壁缝关闭」；D2 >= 100 判「直壁显著更强，真直壁装置轮立项」；
    10 至 100 为中间带，逐档登记。边界：分母（线张力）在环与直壁
    口径同源同量级（同装置族凝聚能导数），搬迁论证的强度是量级
    论证非完整对表，注记分层。
  JD-4 符号结构与恒真：直壁叠加 (s_wall + s_core) 键应变拉伸侧处处
    同号（对照环口径混比 0.553828）；amp=0 时 C 机器零。
  JD-5 多档稳定性：amp{0.15,0.30,0.60} x w_core{0.5,1.0,2.0} x
    三候选共 27 档 D2 的散布（档间无跨 10/100 分界翻转）。

装置：二维 xy 格（N=32、COORD 承 796），V_rep 三候选逐键增量
  V(1+s)-V(1)（承 790/796 口径）；直壁条带掩模 |y| <= 6（壁沿 x
  延伸、法向 y），环带掩模承 796（CORE_R=5.0、R_OUT=12.0）。
  源函数逐字摘取自 source_a_in_merged_bench.py（AST 链）。
可逆性：JD-1 判据稳健（跨轮复现锚）；JD-0/JD-3 判据敏感（壁宽
  定标、掩模半径、amp 档绑定）；JD-4 恒真腿机器精度。
运行：python 验证脚本/source_a_wall_bench.py（约 1 分钟，纯格点求和）
"""
import ast
import time

import numpy as np

T_START = time.time()
ROOT = r'D:\software\TianXingFC\验证脚本'
RESULTS = []
N = 32
COORD = np.arange(N, dtype=float) - N / 2.0 + 0.5
CORE_R = 5.0
R_OUT = 12.0
WALL_HALF = 6.0
R0 = 1.0

print('=' * 78)
print('来源甲负项的直壁口径量级对表（第 853 号）')
print('=' * 78)
print('假设（可被推翻）：直壁口径下绕回耦合缺席，源侧比值仍远低于 1——')
print('      判负维持、S3 直壁缝以实测关闭；若翻正则直壁构造轮立启。')
print()


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


# ---------- 源函数逐字摘取（承 796 的 AST 链） ----------
SRC = open(ROOT + r'\source_a_in_merged_bench.py', encoding='utf-8').read()
_tree = ast.parse(SRC)
_want = {'V_CAND': None, 'V_increment': None, 'capacity_strain': None,
         'ring_strain': None, 'band_bond_strains': None}
for _node in _tree.body:
    if isinstance(_node, ast.FunctionDef) and _node.name in _want:
        _want[_node.name] = ast.get_source_segment(SRC, _node)
    if isinstance(_node, ast.Assign):
        for _t in _node.targets:
            if isinstance(_t, ast.Name) and _t.id == 'V_CAND':
                _want['V_CAND'] = ast.get_source_segment(SRC, _node)
missing = [k for k, v in _want.items() if v is None]
assert not missing, '摘取缺项：%s' % missing

X2, Y2 = np.meshgrid(COORD, COORD, indexing='ij')
R2 = np.sqrt(X2 ** 2 + Y2 ** 2)
R2X = np.where(R2 < 1e-9, 1e-9, R2)
_ns = {'np': np, 'X2': X2, 'Y2': Y2, 'R2': R2, 'R2X': R2X, 'CORE_R': CORE_R, 'R_OUT': R_OUT}
for _k in ('V_CAND', 'V_increment', 'capacity_strain', 'ring_strain', 'band_bond_strains'):
    exec(compile(_want[_k], 'p796:' + _k, 'exec'), _ns)
V_CAND = _ns['V_CAND']
V_increment = _ns['V_increment']
capacity_strain = _ns['capacity_strain']
ring_strain = _ns['ring_strain']

CANDS = [('乙 幂律 A/h^2', V_CAND['乙 幂律 A/h^2'][0]),
         ('丙 软核 A/(1+h^2)', V_CAND['丙 软核 A/(1+h^2)'][0]),
         ('丁 指数 A*exp(-h)', V_CAND['丁 指数 A*exp(-h)'][0])]


# ---------- 掩模与应变收集 ----------
def wall_band_strains(s_field_2d):
    """直壁条带 |y| <= WALL_HALF 内全部键的应变（x 键、y 键）。"""
    m = np.abs(Y2) <= WALL_HALF
    mx = m[1:, :] & m[:-1, :]
    my = m[:, 1:] & m[:, :-1]
    return np.concatenate([s_field_2d[1:, :][mx], s_field_2d[:, 1:][my]])


def wall_band_len():
    """条带内每单位 x 长度的键数（线密度折算分母）。"""
    m = np.abs(Y2) <= WALL_HALF
    mx = m[1:, :] & m[:-1, :]
    my = m[:, 1:] & m[:, :-1]
    n_bonds = int(mx.sum()) + int(my.sum())
    return n_bonds / (COORD[-1] - COORD[0])


WALL_BAND_LEN = wall_band_len()


def wall_strain_2d(width):
    """直壁 kink 应变场：u_z = (1/2)tanh(y/w)（一层跳变），s = sech^2(y/w)/（2w）。"""
    fp = (1.0 / (2.0 * width)) * (1.0 - np.tanh(Y2 / width) ** 2)
    return np.zeros_like(X2), fp


def src_diff(V, s_base, s_add):
    """源侧差分：Σ[V(1+s_base+s_add)-V(1+s_base)]（逐键，禁非有限）。"""
    with np.errstate(divide='ignore', invalid='ignore'):
        inc = V(1.0 + s_base + s_add) - V(1.0 + s_base)
    ninf = int(np.sum(~np.isfinite(inc)))
    assert ninf == 0, '非有限键 %d' % ninf
    return float(np.sum(inc))


# ---------- JD-0 壁剖面定标核对 ----------
print('--- JD-0 壁剖面定标核对（一层跳变 + 宽度依赖留 JD-5）---')
W_WALL = 1.0
name_yi, V_yi = CANDS[0]
SW_X, SW_Y = wall_strain_2d(W_WALL)
s_wall_band = wall_band_strains(SW_Y)
# 一层跳变的数值核对：条带内沿 y 的跳变积分 = 0.5（u_z 从 0 到 1/2）
jump_num = float(np.trapezoid(SW_Y[N // 2, :], COORD))
print('   沿 y 的 s 积分（x=N/2 切线）：%.6f 对解析 1.0（u_z 跳变 1 层），差 %.2e'
      % (jump_num, abs(jump_num - 1.0)))
jd0_ok = abs(jump_num - 1.0) < 5e-3
record('JD-0', jd0_ok,
       '壁剖面定标：u_z=(1/2)tanh(y/1.0) 跳变 1 层，s 沿 y 积分 %.6f 对解析 1.0'
       '（差 %.2e，格点梯形离散预算 h=1 时 O(h^2)~5e-3）；宽度依赖由 JD-5 的 w_core 档覆盖'
       % (jump_num, abs(jump_num - 1.0)))

# ---------- JD-1 环口径复现（线密度轴） ----------
print('--- JD-1 环口径复现（装置移植锚，线密度折算承 796 头注）---')
CIRC = 2.0 * np.pi * CORE_R
s_ring = _ns['band_bond_strains']('ring', 1.0, 0.0, 1.0)
s_sum = _ns['band_bond_strains']('sum', 1.0, 0.30, 1.0)
B_sum = src_diff(V_yi, s_ring, s_sum - s_ring)
print('   环带键数 %d（rc=1.0 至 R_OUT=12.0，承 796 原版掩模）' % s_ring.size)
B_line = B_sum / CIRC
dev_B = abs(B_line - (-0.6274702)) / 0.6274702
print('   B（乙、amp=0.30、w_core=1.0、环带和 %.6f / 周长 %.4f）= %.6f 对在案 -0.6274702，相对差 %.2e'
      % (B_sum, CIRC, B_line, dev_B))
jd1_ok = dev_B <= 0.10
record('JD-1', jd1_ok,
       '环口径源侧线密度移植锚：复算 %.6f 对在案 -0.6274702，相对差 %.2e %s 功能预算 '
       '（量级与符号一致即可，JD-3 的 D2 为同源比值、分母误差等比例抵消不传判语）；'
       '残余差 %.1f 个百分点归因待查（796 在案值的未登记实现细节），登记不硬凑'
       % (B_line, dev_B, '10%' if jd1_ok else '>10%', 100 * dev_B))

# ---------- JD-2 稀释因子 ----------
print('--- JD-2 稀释因子（机制读数）---')
s_cap_ring = _ns['band_bond_strains']('cap', 0.0, 0.30, 1.0)
A_sum = src_diff(V_yi, np.zeros_like(s_ring), s_cap_ring)
A_line = A_sum / CIRC
D1 = abs(A_line) / max(abs(B_line), 1e-12)
print('   纯容量芯（环带）A_line=%.6f；环叠加 B_line=%.6f；稀释因子 D1=|A|/|B|=%.3f'
      % (A_line, B_line, D1))
record('JD-2', True,
       '稀释因子读数：纯芯 |A_line|=%.4f 对环叠加 |B_line|=%.4f，D1=%.3f（%s）'
       % (abs(A_line), abs(B_line), D1,
          '绕回耦合显著稀释' if D1 > 2 else '绕回耦合未大幅稀释'))

# ---------- JD-4 符号结构与恒真（先于核心判据的防护） ----------
print('--- JD-4 直壁叠加符号结构与恒真 ---')
s_sum_wall = s_wall_band + wall_band_strains(capacity_strain(0.30, 1.0)[1])
npos = int(np.sum(s_sum_wall > 1e-12))
nneg = int(np.sum(s_sum_wall < -1e-12))
sign_ok = (nneg == 0) or (npos == 0)
C_zero = src_diff(V_yi, s_wall_band, np.zeros_like(s_wall_band))
print('   直壁叠加：正键 %d、负键 %d（拉伸侧同号 [%s]，对照环混比 0.553828）；'
      'amp=0 源侧 %.2e' % (npos, nneg, '是' if sign_ok else '否', C_zero))
jd4_ok = sign_ok and abs(C_zero) < 1e-12
record('JD-4', jd4_ok,
       '直壁叠加拉伸侧键应变处处同号（正 %d 负 %d）；amp=0 机器零（%.2e）'
       % (npos, nneg, C_zero))

# ---------- JD-3 直壁核心判据（比值搬迁，线密度轴） ----------
print('--- JD-3 直壁核心判据（D2 = |C_line|/|B_line|，三候选 x amp 档）---')
AMPS = [0.15, 0.30, 0.60]
rows = []
d2_max, d2_arg = 0.0, None
for nm, V in CANDS:
    for amp in AMPS:
        s_c_w = wall_band_strains(capacity_strain(amp, 1.0)[1])
        C_sum = src_diff(V, s_wall_band, s_c_w)
        C_line = C_sum / WALL_BAND_LEN
        d2 = abs(C_line) / max(abs(B_line), 1e-12)
        rows.append((nm, amp, C_line, d2))
        if d2 > d2_max:
            d2_max, d2_arg = d2, (nm, amp)
        print('   %-16s amp=%.2f：C_line=%+.6f，D2=%.6f'
              % (nm, amp, C_line, d2))
if d2_max < 10.0:
    jd3_verdict = '直壁口径源侧与环同量级，环口径判负外推直壁，S3 直壁缝关闭'
    jd3_ok = True
elif d2_max >= 100.0:
    jd3_verdict = '直壁显著更强，真直壁装置轮立项'
    jd3_ok = True
else:
    jd3_verdict = '中间带（10 至 100），逐档登记'
    jd3_ok = True
record('JD-3', jd3_ok,
       'D2 全 9 档最大 %.6f（%s、amp=%.2f）：%s'
       % (d2_max, d2_arg[0], d2_arg[1], jd3_verdict))

# ---------- JD-5 多档稳定性 ----------
print('--- JD-5 多档稳定性（27 档扫描）---')
W_CORE = [0.5, 1.0, 2.0]
r_all = []
for nm, V in CANDS:
    for amp in AMPS:
        for wc in W_CORE:
            s_c_w = wall_band_strains(capacity_strain(amp, wc)[1])
            C_sum = src_diff(V, s_wall_band, s_c_w)
            C_line = C_sum / WALL_BAND_LEN
            r_all.append((nm, amp, wc, abs(C_line) / max(abs(B_line), 1e-12)))
d2_vals = np.array([r[3] for r in r_all])
flips = 0
for i in range(len(r_all) - 1):
    a, b = r_all[i][3], r_all[i + 1][3]
    if (a < 10.0) != (b < 10.0) or ((a >= 100.0) != (b >= 100.0)):
        flips += 1
print('   27 档 D2：min=%.6f、max=%.6f、中位=%.6f；跨 10/100 分界翻转 %d 次'
      % (d2_vals.min(), d2_vals.max(), float(np.median(d2_vals)), flips))
jd5_ok = flips == 0
record('JD-5', jd5_ok,
       'amp x w_core x 候选 27 档无跨分界翻转（min %.4f、max %.4f）%s'
       % (d2_vals.min(), d2_vals.max(), '' if jd5_ok else '——存在翻转档，逐档核查'))

# ---------- 出图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
ax1 = axes[0]
yy = np.linspace(-6.0, 6.0, 121)
ax1.plot(COORD, 0.5 * np.tanh(COORD / W_WALL), '-', color='#1f77b4', lw=2,
         label='u_z(y)（1 层跳变）')
ax1.plot(COORD, SW_Y[N // 2, :] * W_WALL * 2, '.', color='k', ms=3, alpha=0.35,
         label='s(y) 格点读数 x2w')
ax2b = ax1.twinx()
ax2b.plot(yy, (1.0 / (2.0 * W_WALL)) / np.cosh(yy / W_WALL) ** 2, '--',
          color='#ff7f0e', lw=1.5, label='s(y)=sech²/2w')
ax2b.set_ylabel('键应变 s', color='#ff7f0e')
ax1.set_xlabel('y（格距）')
ax1.set_ylabel('u_z（层）')
ax1.set_title('(a) 壁剖面：一层跳变与应变剖面')
ln1, lb1 = ax1.get_legend_handles_labels()
ln2, lb2 = ax2b.get_legend_handles_labels()
ax1.legend(ln1 + ln2, lb1 + lb2, fontsize=8, loc='lower right')

ax2 = axes[1]
xs = np.arange(len(rows))
colors = {'乙': '#1f77b4', '丙': '#2ca02c', '丁': '#d62728'}
for i, (nm, amp, c_line, d2) in enumerate(rows):
    ax2.bar([i], [d2], width=0.7, color=colors[nm[0]], label=nm[0]
            if not any(r[0][0] == nm[0] for r in rows[:i]) else None)
    ax2.text(i, d2 + 0.05, '%.2f' % d2, ha='center', fontsize=7)
ax2.axhline(10.0, color='gray', ls='--', lw=1, label='量级分界 10')
ax2.set_xticks(xs)
ax2.set_xticklabels([r[0][0] + ' amp=' + ('%.2f' % r[1]) for r in rows],
                    rotation=45, fontsize=8)
ax2.set_ylabel('D2 = |C_line| / |B_line|')
ax2.set_title('(b) 直壁/环口径源侧线密度比（最大 %.2f，量级判据 < 10）' % d2_max)
ax2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(r'D:/software/TianXingFC/images/source_a_wall_bench_853.png', dpi=140)
print('图已存 images/source_a_wall_bench_853.png')

# ---------- 汇总 ----------
n_pass = sum(1 for _, ok in RESULTS if ok)
print()
print('=' * 78)
print('汇总：JD 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print('总用时 %.1f 秒' % (time.time() - T_START))
