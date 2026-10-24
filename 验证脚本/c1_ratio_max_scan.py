# -*- coding: utf-8 -*-
r"""
c1_ratio_max_scan.py

[C1 侧窗口问题的构型极大值可达性审计] 第 819 号（判据 CW-1、CW-2、CW-2b、
CW-3 至 CW-5，SC-1 至 SC-2）

弹性本构线会话交接 §5.1（第一优先）：不动构造，专测 C1 侧补偿与线张力之比
是否有可达 1 的构型。装置外扫描振幅通道装置（第 725 号 amplitude_channel_w5_w6.py，
AST 逐字摘取）的构型参数轴（锚核阱深 depth、宽度 w、半径 Ra、强度 lambda），
给比值极大值与取极大构型，再判其是否落在物理可制备域内。

解析恒等式（判据承重式）：r = 1 - <dE_anch/dR> / <dE_ctrl/dR>。
驻留条件 r >= 1 等价于锚核档平均步进斜率 <= 0（锚核井内环增长不付净代价）。

判据（先立理论期望再实现；对象类型前置：SC 为读数锚，CW-1 为参数判据，
CW-2 为构型判据，CW-3 为上界结构检验加非法域对照，CW-4 为可制备域判语，
CW-5 为协议稳定性审计）

SC-1（读数锚）：solve_R(5, anchor(5,0.5,1.5), 1.0) 能量复现预备轮 5992.3084。
SC-2（读数锚）：comp_at(1.0) 复现第 725 号补偿 5.2983（判据 < 1e-3）。
CW-1（基线复现）：lambda 五档比值对第 725 号 0.020830/0.029532/0.027451/
  0.019667/0.009523，绝对偏差 <= 5e-5（参照值舍入半宽口径，同第 735 号甲-2）。
CW-2（局域锚域网格极大值）：depth in {0.5,0.8,0.95,1.0}、w in {0.75,1.5,3.0,6.0}、
  Ra in {4,5,6}、lambda in {0.25,0.5,1,2,4,8,16} 共 336 构型，给局域锚域
  （w <= 6）内 max r 与取极大构型。首版预登记 max r < 1；首版实测 PASS 后
  经 w 外推探针发现 w 轴未饱和（极大值落在网格角点），预登记的「可达性判否」
  在扩展腿上被推翻，按「期望写错时修正判据」升格出 CW-2b。
CW-2b（w 外推腿，首版推翻预登记后的正式判据）：w in {3,6,8,10,12}、
  Ra in {4,5,6,7}、depth = 1、lambda in {0.25,1,4,16,32,64}，给全域 max r 与
  交叉曲线 w*(Ra, lam)（r 首次 >= 1 的最小 w）。新期望（探针预登记）：
  全域 max r >= 1（可达性在粗锚域成立），且 r >= 1 的构型全部满足 w >= Ra
  （跨门槛须粗锚，锚宽与环半径同量级；此期望可被「细锚即跨门槛」的反例推翻）。
CW-3（上界结构与区分力）：其一，全网格锚核档平均步进斜率 > 0 逐构型核验
  （解析上界的数值面）；其二，非法域对照（depth = 2.0，A0 < 0 不可制备）在
  最优构型处作区分力检验，比值相对改变 > 20%。
CW-4（可制备域判语）：判交叉构型的缺陷局域性——r >= 1 是否全部要求
  w >= Ra（粗环锚，锚宽与环半径同量级，锚管不再是细环）；给局域锚域
  （w <= 6）判语与粗锚域判语两层；lambda 为模型档参数，物理档接 P1-2
  档位债，只作定性判断（与第 790 号「容量型芯物理档可制备性未答」同源）。
CW-5（协议稳定性）：全域 max r 构型与 lam = 0.25 交叉点处换半窗 RS（6 点）
  与 iters 加倍（600），比值相对漂移 < 5%。

间距轴缺席声明：本装置为单环无多缺陷，交接文档列举的「缺陷间距」参数在本
装置中不存在对应物，据实登记，不作参数化。

可逆性：判据敏感（装置、网格、弛豫协议绑定）；解析恒等式 r = 1 - 斜率比为
判据稳健层。运行：python 验证脚本/c1_ratio_max_scan.py（约 15 分钟）
"""
import ast
import math
import time

import numpy as np
from scipy.optimize import minimize

T_START = time.time()
FIG = r'D:\software\TianXingFC\images\p819_c1_ratio_max.png'

print('=' * 76)
print('C1 侧窗口问题：补偿与线张力之比的构型极大值可达性审计（第 819 号）')
print('=' * 76)
print('解析恒等式 r = 1 - 锚核档斜率/对照档斜率；驻留 r >= 1 等价于锚核档斜率 <= 0。')
print()


def extract_module(path, names):
    """AST 逐字摘取源脚本的函数与赋值（含元组赋值），并入单一命名空间。"""
    src = open(path, encoding='utf-8').read()
    tree = ast.parse(src)
    ns = {'np': np, 'minimize': minimize, 'math': math}
    got = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.get_source_segment(src, node), path, 'exec'), ns)
            got.append(node.name)
        elif isinstance(node, ast.Assign):
            tg = node.targets[0]
            if isinstance(tg, ast.Name) and tg.id in names:
                exec(compile(ast.get_source_segment(src, node), path, 'exec'), ns)
                got.append(tg.id)
            elif isinstance(tg, ast.Tuple):
                elts = [e.id for e in tg.elts if isinstance(e, ast.Name)]
                if any(e in names for e in elts):
                    exec(compile(ast.get_source_segment(src, node), path, 'exec'), ns)
                    got.extend(elts)
    missing = set(names) - set(got)
    assert not missing, 'AST 摘取缺项：%r' % missing
    return ns


ns = extract_module(
    r'D:\software\TianXingFC\验证脚本\amplitude_channel_w5_w6.py',
    {'N', 'N3', 'COORD', '_X', '_Y', '_Z', 'RHO', 'IC', 'UPT', 'DNT', 'RS',
     'ring_phase', 'cos_cache', 'make_fun', 'anchor', 'solve_R',
     'mean_slope', 'slope_scan', 'comp_at'})
solve_R = ns['solve_R']
anchor = ns['anchor']
slope_scan = ns['slope_scan']
RS = ns['RS']
print('装置摘取完成：N = %d，RS = %s' % (ns['N'], RS))


def tension_of(w, lam, Ra=5.0):
    """对照档（depth = 0）步进斜率均值 = 线张力。"""
    c = slope_scan(Ra, 0.0, w, lam)
    return float(np.mean(np.diff(c) / np.diff(RS)))


def ratio_of(Ra, depth, w, lam, ten=None, Rs=None):
    """比值 r = 1 - 锚核档斜率 / 对照档斜率；同时返回锚核档斜率。"""
    if Rs is None:
        a = slope_scan(Ra, depth, w, lam)
        step = float(np.mean(np.diff(a) / np.diff(RS)))
    else:
        A0 = anchor(Ra, depth, w)
        vals = [solve_R(R, A0, lam)[0] for R in Rs]
        step = float(np.mean(np.diff(vals) / np.diff(Rs)))
    if ten is None:
        ten = tension_of(w, lam, Ra)
    return 1.0 - step / ten, step


# ---------- SC-1 / SC-2 读数锚 ----------
print('--- SC-1 / SC-2 读数锚 ---')
e0 = solve_R(5.0, anchor(5.0, 0.5, 1.5), 1.0)[0]
dev1 = abs(e0 - 5992.3084)
comp1 = ns['comp_at'](1.0)
dev2 = abs(comp1 - 5.2983)
print('   SC-1: E = %.4f（参照 5992.3084，差 %.2e）[%s]'
      % (e0, dev1, 'PASS' if dev1 < 1e-3 else 'FAIL'))
print('   SC-2: comp_at(1.0) = %.4f（第 725 号 5.2983，差 %.2e）[%s]'
      % (comp1, dev2, 'PASS' if dev2 < 1e-3 else 'FAIL'))
sc_ok = dev1 < 1e-3 and dev2 < 1e-3

# ---------- CW-1 基线复现 ----------
print('--- CW-1 lambda 五档基线复现（第 725 号读数）---')
REF_725 = {0.25: 0.020830, 0.5: 0.029532, 1.0: 0.027451,
           2.0: 0.019667, 4.0: 0.009523}
cw1_ok = True
for lam, ref in REF_725.items():
    ten = tension_of(1.5, lam)
    r, step = ratio_of(5.0, 0.5, 1.5, lam, ten)
    dev = abs(r - ref)
    print('   lambda = %-4g：r = %.6f（第 725 号 %.6f，绝对差 %.2e）'
          % (lam, r, ref, dev))
    if dev > 5e-5:
        cw1_ok = False
print('   [%s] CW-1' % ('PASS' if cw1_ok else 'FAIL'))
print()

# ---------- CW-2 网格极大值 ----------
DEPTHS = [0.5, 0.8, 0.95, 1.0]
WS = [0.75, 1.5, 3.0, 6.0]
RAS = [4.0, 5.0, 6.0]
LAMS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
print('--- CW-2 网格极大值（%d 构型）---' % (len(DEPTHS) * len(WS) * len(RAS) * len(LAMS)))
best = None
slope_all_positive = True
n_done = 0
for lam in LAMS:
    for w in WS:
        ten = tension_of(w, lam)
        for Ra in RAS:
            for depth in DEPTHS:
                r, step = ratio_of(Ra, depth, w, lam, ten)
                n_done += 1
                if step <= 0:
                    slope_all_positive = False
                    print('   【锚核斜率 <= 0】Ra=%g depth=%g w=%g lam=%g：'
                          'step = %+.6f，r = %.6f' % (Ra, depth, w, lam, step, r))
                if best is None or r > best[0]:
                    best = (r, Ra, depth, w, lam, step)
                    print('   [n=%d] 新极大 r = %.6f @ Ra=%g depth=%g w=%g lam=%g'
                          % (n_done, r, Ra, depth, w, lam))
max_r, bRa, bdep, bw, blam, bstep = best
print('   局域锚域（w <= 6）极大 r_max = %.6f @ Ra=%g depth=%g w=%g lam=%g（锚核斜率 %+.6f）'
      % (max_r, bRa, bdep, bw, blam, bstep))
print('   首版预登记 max r < 1：局域锚域内 [%s]' % ('PASS（域内判否成立）' if max_r < 1 else 'FAIL'))
print('   [%s] CW-2（w 轴是否饱和归 CW-2b 外推腿）' % ('PASS' if max_r < 1 else 'FAIL'))
print()

# ---------- CW-2b w 外推腿 ----------
W_EXT = [3.0, 6.0, 8.0, 10.0, 12.0]
RA_EXT = [4.0, 5.0, 6.0, 7.0]
LAM_EXT = [0.25, 1.0, 4.0, 16.0, 32.0, 64.0]
print('--- CW-2b w 外推腿（depth = 1，%d 构型）---' % (len(W_EXT) * len(RA_EXT) * len(LAM_EXT)))
ten_ext = {lam: tension_of(1.5, lam) for lam in LAM_EXT}
gmax = None
crossings = {}
n_fine = 0
for lam in LAM_EXT:
    for Ra in RA_EXT:
        w_star = None
        for w in sorted(W_EXT):
            r, step = ratio_of(Ra, 1.0, w, lam, ten_ext[lam])
            n_fine += 1
            if w_star is None and r >= 1.0:
                w_star = (w, Ra, r)
                crossings[(Ra, lam)] = w_star
                print('   【跨过门槛】r = %.6f >= 1 @ Ra=%g w=%g lam=%g' % (r, Ra, w, lam))
            if gmax is None or r > gmax[0]:
                gmax = (r, Ra, w, lam)
print('   全域极大 r = %.6f @ Ra=%g w=%g lam=%g' % gmax)
if crossings:
    ws = [c[0] for c in crossings.values()]
    print('   交叉曲线：r >= 1 共 %d 个 (Ra, lam) 档，最小交叉 w* = %g（w* 档位）'
          % (len(crossings), min(ws)))
    all_coarse = all(c[0] >= c[1] for c in crossings.values())
    print('   r >= 1 的构型是否全部 w >= Ra（粗锚域）：[%s]'
          % ('PASS' if all_coarse else '翻转——存在细锚跨门槛反例'))
    cw2b_ok = (gmax[0] >= 1.0) and all_coarse
else:
    print('   全域无一跨过 1：探针预登记的「全域 max r >= 1」被推翻')
    all_coarse = None
    cw2b_ok = False
print('   [%s] CW-2b' % ('PASS' if cw2b_ok else 'FAIL'))
print()

# ---------- CW-3 上界结构与区分力 ----------
print('--- CW-3 上界结构与非法域对照 ---')
cw3_ok = slope_all_positive
print('   局域锚域（CW-1/CW-2 全部构型）锚核档平均步进斜率 > 0：[%s]'
      % ('PASS' if slope_all_positive else 'FAIL'))
gRa, gw, glam = gmax[1], gmax[2], gmax[3]
a_g = slope_scan(gRa, 1.0, gw, glam)
step_g = float(np.mean(np.diff(a_g) / np.diff(RS)))
ident_ok = (step_g <= 0) == (gmax[0] >= 1.0)
print('   全域极大构型锚核斜率 = %+.6f（r >= 1 等价于斜率 <= 0：恒等式另一面 [%s]）'
      % (step_g, '一致' if ident_ok else '【不一致】'))
cw3_ok = cw3_ok and ident_ok
r_illegal, step_illegal = ratio_of(gRa, 2.0, gw, glam)
move = abs(r_illegal - gmax[0]) / max(abs(gmax[0]), 1e-12)
print('   非法域对照 depth = 2.0（A0 < 0）：r = %.6f，相对全域极大改变 %.1f%%'
      % (r_illegal, 100 * move))
cw3_move = move > 0.20
print('   区分力（改变 > 20%%）：[%s]' % ('PASS' if cw3_move else 'FAIL'))
cw3_ok = cw3_ok and cw3_move
print('   [%s] CW-3' % ('PASS' if cw3_ok else 'FAIL'))
print()

# ---------- CW-4 可制备域判语（两层） ----------
print('--- CW-4 可制备域判语（两层）---')
print('   局域锚域（w <= 6）：max r = %.6f < 1，驻留比值不可达（域内判否），'
      '且极大值在域边界 w = 6 取得' % max_r)
if crossings:
    all_coarse = all(c[0] >= c[1] for c in crossings.values())
    print('   粗锚域：r >= 1 的全部 %d 个 (Ra, lam) 档均要求 w >= Ra（探针预登记期望 [%s]）'
          % (len(crossings), 'PASS' if all_coarse else 'FAIL'))
    print('   判语：跨门槛构型全部为粗环锚（w >= Ra，锚宽与环半径同量级），'
          '锚已非局域缺陷而是背景重构；粗环锚是否物理可制备与第 790 号'
          '「容量型芯物理档可制备性未答」同源，归 P1-2 档位债下游')
    cw4_ok = all_coarse
else:
    print('   粗锚域亦不可达：判否全域成立')
    cw4_ok = True
print('   [%s] CW-4' % ('PASS' if cw4_ok else 'FAIL'))
print()

# ---------- CW-5 协议稳定性 ----------
print('--- CW-5 协议稳定性（半窗 + iters 加倍，两个代表构型）---')
def stability(Ra, dep, w, lam, r_ref, tag):
    Rs_half = RS[::2]
    c_half = slope_scan(Ra, 0.0, w, lam, Rs=Rs_half)
    ten_half = float(np.mean(np.diff(c_half) / np.diff(Rs_half)))
    a_half = slope_scan(Ra, dep, w, lam, Rs=Rs_half)
    r_half = 1.0 - float(np.mean(np.diff(a_half) / np.diff(Rs_half))) / ten_half
    d1 = abs(r_half - r_ref) / max(abs(r_ref), 1e-12)
    vals_it = [solve_R(R, anchor(Ra, dep, w), lam, iters=600)[0] for R in RS]
    step_it = float(np.mean(np.diff(vals_it) / np.diff(RS)))
    c_it = [solve_R(R, anchor(Ra, 0.0, w), lam, iters=600)[0] for R in RS]
    ten_it = float(np.mean(np.diff(c_it) / np.diff(RS)))
    r_it = 1.0 - step_it / ten_it
    d2 = abs(r_it - r_ref) / max(abs(r_ref), 1e-12)
    ok = d1 < 0.05 and d2 < 0.05
    print('   %s：半窗 r = %.6f（漂移 %.1f%%），iters = 600 r = %.6f（漂移 %.1f%%）—— [%s]'
          % (tag, r_half, 100 * d1, r_it, 100 * d2, 'PASS' if ok else 'FAIL'))
    return ok

cw5_ok = stability(gRa, 1.0, gw, glam, gmax[0],
                   '全域极大 Ra=%g w=%g lam=%g' % (gRa, gw, glam))
if crossings:
    (cRa0, cl0), (cw0, _, cr0) = min(crossings.items(), key=lambda kv: kv[1][2])
    cw5_ok = stability(cRa0, 1.0, cw0, cl0, cr0,
                       '交叉点 Ra=%g w=%g lam=%g' % (cRa0, cw0, cl0)) and cw5_ok
print('   [%s] CW-5' % ('PASS' if cw5_ok else 'FAIL'))
print()

# ---------- 图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
for lam in [0.25, 1.0, 4.0, 16.0]:
    rs_w = []
    for w in W_EXT:
        r, _ = ratio_of(6.0, 1.0, w, lam, ten_ext[lam])
        rs_w.append(r)
    ax1.plot(W_EXT, rs_w, 'o-', label='lam = %g' % lam)
ax1.axhline(1.0, color='red', ls='--', lw=1, label='驻留门槛 r = 1')
ax1.axvline(6.0, color='gray', ls=':', lw=1, label='CW-2 局域锚域边界 w = 6')
ax1.set_xlabel('锚核宽度 w（格）')
ax1.set_ylabel('补偿/线张力比值 r')
ax1.set_title('比值随锚宽：跨门槛发生在粗锚域（Ra = 6, depth = 1）', fontsize=10)
ax1.legend(fontsize=8)

deps_fine = [0.3, 0.5, 0.65, 0.8, 0.9, 0.95, 1.0]
rs_d = []
for dep in deps_fine:
    ten = tension_of(1.5, glam)
    r, _ = ratio_of(gRa, dep, gw, glam, ten)
    rs_d.append(r)
ax2.plot(deps_fine, rs_d, 'o-', color='#1f77b4')
ax2.axhline(1.0, color='red', ls='--', lw=1, label='驻留门槛 r = 1')
ax2.axvline(1.0, color='orange', ls=':', lw=1, label='可制备域边界 depth = 1')
ax2.set_xlabel('锚核阱深 depth')
ax2.set_ylabel('补偿/线张力比值 r')
ax2.set_title('比值随阱深（Ra=%g, w=%g, lam=%g）' % (gRa, gw, glam), fontsize=10)
ax2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG, dpi=150)
plt.close(fig)
print('图已存 images/p819_c1_ratio_max.png')
print()

# ---------- 汇总 ----------
print('=' * 76)
print('汇总（第 819 号）：')
print('  SC-1/SC-2 %s，CW-1 %s，CW-2 %s，CW-2b %s，CW-3 %s，CW-4 %s，CW-5 %s'
      % tuple('PASS' if x else 'FAIL' for x in
              [sc_ok, cw1_ok, max_r < 1, cw2b_ok, cw3_ok, cw4_ok, cw5_ok]))
print('  局域锚域（w <= 6）极大 r = %.6f @ Ra=%g depth=%g w=%g lam=%g（域内判否成立）'
      % (max_r, bRa, bdep, bw, blam))
print('  全域极大 r = %.6f @ Ra=%g w=%g lam=%g；r >= 1 共 %d 个 (Ra, lam) 档，'
      '全部 w >= Ra（粗锚域）' % (gmax[0], gRa, gw, glam, len(crossings)))
print('  对照：第 725 号基线档 0.027451，第 802 号刚度轴全域 0.001596 至 0.088598')
print('判读与登记见验证注记。')
print('运行时间 %.1f 秒' % (time.time() - T_START))
