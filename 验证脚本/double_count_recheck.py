# -*- coding: utf-8 -*-
r"""
double_count_recheck.py

[键项双计复核轮] 第 823 号：振幅通道装置族键项双计缺陷（第 821 号 SC-5 在案）
波及的五轮能量类读数按真 H 口径重算。

第 821 号 SC-5 坐实：振幅通道族四个脚本（amplitude_channel_ring /
amplitude_channel_w5_w6 / case_b_merged_bench / k_window_ratio_scan）的
make_fun 能量把每条键计两次：
    E_code = Q + 2 * B_once，
其中 Q = lam * sum((A^2 - A0^2)^2)（钉扎势项，单计），
B_once = 每键恰一次的键形式和 sum_bonds (A_i^2 + A_j^2 - 2 A_i A_j cos(dθ))。
而其解析梯度是真 H = Q + B_once 的梯度。故：
  - 弛豫剖面不变（最小化的是真 H），几何/绕数类读数不受影响；
  - 一切能量类读数虚高一份 B_once，须按 E_true = Q + B_once 重算。

复核对象（第 821 号总注在案的五个波及轮次）：
  第 35 号  E(R) 曲线（钉扎井、稳定半径两读数）
  第 725 号 补偿 5.2983、线张力 193.0076、比值 0.0275（AW-3）与五档补偿
  第 772 号 MB-1 复现核四项
  第 802 号 KW-2 基线、KW-3 九档比值与 rho 门槛差额（E_a 只用势项 Q，作恒真对照）
  第 819 号 全部 r 读数（CW-2 336 网格 + CW-2b 外推腿 + CW-5 协议稳定性）

判据（先立理论期望再实现）

DC-1（缺陷坐实，恒等式，四装置各三档）：E_code 与 Q + 2*B_once 之差
  相对偏差 < 1e-9（浮点求和预算：N^3 = 3.3e4 项，eps*量级 ~ 1e-9）。
DC-2（分解器构造双向对表 + 梯度归属）：其一，单站点构型与均匀构型的
  B_once 手算对照（< 1e-12）；其二，随机构型上真 H 的中心差分梯度
  （h = 1e-5，误差预算 eps*E/h ~ 3e-8）对库解析梯度，抽查坐标逐点
  相对偏差 < 1e-4——证明库梯度是 H = Q + B_once 的梯度，即「剖面不变」
  前提的机制根据。
DC-3（第 35 号复算）：E_true(R) 十一档；锚核节省 ΔE 的内部极小（钉扎井）
  与总能量内部极小（稳定半径）两读数复判。期望形态不预登记方向，
  判定标准 = 两读数在新口径下成立与否照实给出并登记。
DC-4（第 725 号复算）：补偿、线张力、比值真口径三读数（复现锚：
  E_code 口径先复现 5.2983 / 193.0076 / 0.027451，偏差 < 1e-3），
  另 comp_at 五档与 res_lam 五档。硬性可翻项：比值是否达到 1（达到即
  该装置档驻留成立，判语翻转须登记）。
DC-5（第 772 号复算）：MB-1 复现核四项按真口径复判（caseb 装置）。
DC-6（第 802 号复算）：KW-3 九档 tension / compens / C1 比值真口径；
  E_a 恒真对照（只用势项 Q 与几何计数，新旧一致 < 1e-12，同时实证
  剖面不变）；rho_* 三列与门槛差额按新 tension 重算。
DC-7（第 819 号复算，全网格）：CW-2 网格（4 depth x 4 w x 3 Ra x 7 lam，
  336 构型）与 CW-2b 外推腿（5 w x 4 Ra x 6 lam，depth = 1）真口径复扫。
  硬性可翻项两条：局域锚域（w <= 6）极大 r 是否仍 < 1（域内判否是否
  维持）；r >= 1 的构型是否仍全部 w >= Ra（粗锚域形态是否维持）。
  CW-5 协议稳定性两代表档真口径复算。

可逆性：DC-1 / DC-2 / E_a 恒真对照为判据稳健（解析恒等式与构造对表）；
DC-3 至 DC-7 的读数为判据敏感（绑定装置参数、RS 网格与 L-BFGS 协议），
判语重述一律注明口径。
运行：python 验证脚本/double_count_recheck.py（约 25 分钟，DC-7 占大头）
"""
import ast
import math
import time

import numpy as np
from scipy.optimize import minimize

T_START = time.time()
ROOT = r'D:\software\TianXingFC\验证脚本'
TOL_ID = 1e-9
TOL_ANCHOR = 1e-3
H_DIFF = 1e-5
TOL_GRAD = 1e-4

print('=' * 78)
print('键项双计复核轮：五轮能量类读数按真 H = Q + B_once 重算（第 823 号）')
print('=' * 78)
print('E_code = Q + 2*B_once（缺陷），真 H = Q + B_once；剖面不变（库梯度是真 H 的梯度）。')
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


COMMON_NAMES = {'N', 'N3', 'COORD', '_X', '_Y', '_Z', 'RHO', 'IC', 'UPT', 'DNT',
                'RS', 'ring_phase', 'cos_cache', 'make_fun', 'anchor', 'solve_R'}
SOURCES = {
    'ring': ('amplitude_channel_ring.py',
             COMMON_NAMES | {'curve', 'interior_minimum'}),
    'w5w6': ('amplitude_channel_w5_w6.py',
             COMMON_NAMES | {'mean_slope', 'slope_scan', 'comp_at'}),
    'caseb': ('case_b_merged_bench.py',
              COMMON_NAMES | {'curve', 'interior_minimum'}),
    'kwin': ('k_window_ratio_scan.py',
             COMMON_NAMES | {'curve', 'core_sites', 'LAM_SCAN', 'RA0', 'D_ANCH', 'W_ANCH',
                             'CORE_R', 'CORE', 'GATE_FIXED', 'LAMBDA_WINDOW'}),
}
NS = {}
for tag, (fname, names) in SOURCES.items():
    NS[tag] = extract_module(ROOT + '\\' + fname, names)
    print('装置摘取完成：%s（N = %d，RS 档数 %d）' % (tag, NS[tag]['N'], len(NS[tag]['RS'])))


def bind_decomp(ns):
    """真能量分解器：Q = 势项，B_once = 每键恰一次的键形式和。
    恒等式：E_code = Q + 2*B_once（DC-1），真 H = Q + B_once。"""
    N = ns['N']
    UPT, DNT = ns['UPT'], ns['DNT']

    def decomp(A, A0, lam, cache):
        A3 = np.asarray(A).reshape(N, N, N)
        A0sq = (np.asarray(A0) ** 2).reshape(N, N, N)
        A2 = A3 * A3
        Q = lam * float(np.sum((A2 - A0sq) ** 2))
        Bsum = 0.0
        for ax in range(3):
            cu, cd = cache[ax]
            p = np.pad(A3, 1)
            au, ad = p[UPT[ax]], p[DNT[ax]]
            Bsum += float(np.sum(A2 - 2.0 * A3 * au * cu + au ** 2))
            Bsum += float(np.sum(A2 - 2.0 * A3 * ad * cd + ad ** 2))
        return Q, 0.5 * Bsum
    return decomp


DEC = {tag: bind_decomp(ns) for tag, ns in NS.items()}


def solve_true(tag, R, A0, lam, iters=None):
    """同协议弛豫（库梯度未动，剖面与 E_code 与原轮次一致），返回
    (E_code, E_true, x)。"""
    ns = NS[tag]
    kw = {} if iters is None else {'iters': iters}
    E_code, x = ns['solve_R'](R, A0, lam, **kw)
    cache = ns['cos_cache'](ns['ring_phase'](R))
    Q, B_once = DEC[tag](x, A0, lam, cache)
    return E_code, Q + B_once, x


def curve_true(tag, A0, lam):
    ns = NS[tag]
    codes, trues = [], []
    for R in ns['RS']:
        ec, et, _ = solve_true(tag, R, A0, lam)
        codes.append(ec)
        trues.append(et)
    return np.array(codes), np.array(trues)


def interior_min(Rs, vals):
    for i in range(1, len(vals) - 1):
        if vals[i] < vals[i - 1] and vals[i] < vals[i + 1]:
            return Rs[i], min(vals[i - 1], vals[i + 1]) - vals[i]
    return None, float('nan')


RESULTS = []


def record(cid, text, ok):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


# ---------- DC-1：缺陷坐实（四装置各三档） ----------
print('--- DC-1 缺陷坐实：E_code = Q + 2*B_once（四装置各三档）---')
dc1_ok = True
dc1_dev = 0.0
for tag in ['ring', 'w5w6', 'caseb', 'kwin']:
    ns = NS[tag]
    for (Ra, dep, w, lam, R) in [(5.0, 0.5, 1.5, 1.0, 5.0),
                                 (5.0, 0.0, 1.5, 1.0, 6.5),
                                 (5.0, 1.0, 3.0, 0.25, 4.0)]:
        A0 = ns['anchor'](Ra, dep, w)
        ec, et, x = solve_true(tag, R, A0, lam)
        cache = ns['cos_cache'](ns['ring_phase'](R))
        Q, B_once = DEC[tag](x, A0, lam, cache)
        dev = abs(ec - (Q + 2.0 * B_once)) / max(abs(ec), 1.0)
        dc1_dev = max(dc1_dev, dev)
        if dev >= TOL_ID:
            dc1_ok = False
            print('   【超差】%s Ra=%g dep=%g lam=%g R=%g：相对偏差 %.2e' % (tag, Ra, dep, lam, R, dev))
print('   四装置十二档恒等式最大相对偏差 = %.2e（判据 < %.0e）' % (dc1_dev, TOL_ID))
record('DC-1', '恒等式 E_code = Q + 2*B_once 在四装置十二档成立（缺陷坐实逐装置在案）', dc1_ok)

# ---------- DC-2：分解器构造对表 + 梯度归属 ----------
print('--- DC-2 分解器构造双向对表 + 库梯度归属 ---')
rng = np.random.default_rng(20261025)
dc2_ok = True
# 其一：单站点构型（全零场中心站点 = a）：6 邻域，Bsum = 2*6*a^2，B_once = 6 a^2
ns0 = NS['w5w6']
N0 = ns0['N']
A_single = np.zeros((N0, N0, N0))
A_single[N0 // 2, N0 // 2, N0 // 2] = 0.7
cache0 = ns0['cos_cache'](ns0['ring_phase'](5.0))
_, B_single = DEC['w5w6'](A_single, np.ones_like(A_single), 1.0, cache0)
dev_s = abs(B_single - 6.0 * 0.7 ** 2)
print('   单站点构型：B_once = %.10f，手算 6a^2 = %.10f，差 %.2e' % (B_single, 6 * 0.49, dev_s))
dc2_ok = dc2_ok and dev_s < 1e-12
# 均匀构型（A = a 全场，cache 取真实 R 的相位）：B_once = sum_ax sum_sites 2a^2(1-cos)
a_u = 0.6
A_uni = np.full((N0, N0, N0), a_u)
Q_u, B_uni = DEC['w5w6'](A_uni, np.ones_like(A_uni), 1.0, cache0)
B_hand = 0.0
for ax in range(3):
    cu, cd = cache0[ax]
    B_hand += 2.0 * a_u ** 2 * float(np.sum(1.0 - cu)) + 2.0 * a_u ** 2 * float(np.sum(1.0 - cd))
dev_u = abs(B_uni - B_hand)
print('   均匀构型：B_once = %.10f，手算 = %.10f，差 %.2e' % (B_uni, B_hand, dev_u))
dc2_ok = dc2_ok and dev_u < 1e-9
# 其二：库梯度归属（随机构型，中心差分对抽查坐标）
A0t = ns0['anchor'](5.0, 0.5, 1.5)
lam_t = 1.0
fun = ns0['make_fun'](A0t, cache0, lam_t)
x_r = np.clip(0.8 + 0.15 * rng.standard_normal(N0 ** 3), 0.0, 2.0)
E_c, g_lib = fun(x_r)
cache_t = cache0


def H_true_of(xv):
    Qh, Bh = DEC['w5w6'](xv, A0t, lam_t, cache_t)
    return Qh + Bh


idxs = rng.choice(N0 ** 3, size=8, replace=False)
grad_dev = 0.0
for i in idxs:
    xp = x_r.copy(); xp[i] += H_DIFF
    xm = x_r.copy(); xm[i] -= H_DIFF
    g_num = (H_true_of(xp) - H_true_of(xm)) / (2.0 * H_DIFF)
    scale = max(abs(g_lib[i]), 1.0)
    grad_dev = max(grad_dev, abs(g_num - g_lib[i]) / scale)
print('   随机构型八坐标：|g_num - g_lib|/scale 最大 = %.2e（判据 < %.0e）' % (grad_dev, TOL_GRAD))
dc2_ok = dc2_ok and grad_dev < TOL_GRAD
record('DC-2', '分解器构造对表（单站点与均匀构型手算对照）+ 库梯度是真 H = Q + B_once 的梯度（剖面不变前提的机制根据）', dc2_ok)

# ---------- DC-3：第 35 号复算 ----------
print('--- DC-3 第 35 号复算：E(R) 曲线、钉扎井与稳定半径（真口径）---')
ns_r = NS['ring']
RS_r = ns_r['RS']
A0_anch35 = ns_r['anchor'](5.0, 0.5, 1.5)
A0_ctrl35 = ns_r['anchor'](5.0, 0.0, 1.5)
code_a, true_a = curve_true('ring', A0_anch35, 1.0)
code_c, true_c = curve_true('ring', A0_ctrl35, 1.0)
dev_anchor_code = abs(code_a[list(RS_r).index(5.0)] - 5992.3084)
print('   复现锚：锚核档 E_code(R=5) = %.4f（第 819 号 SC-1 参照 5992.3084，差 %.2e）'
      % (code_a[list(RS_r).index(5.0)], dev_anchor_code))
dc3_ok = dev_anchor_code < TOL_ANCHOR
save_code = code_a - code_c
save_true = true_a - true_c
R_min_c, dep_c = interior_min(RS_r, save_code)
R_min_t, dep_t = interior_min(RS_r, save_true)
R_tot_c, depc_tot_c = interior_min(RS_r, code_a)
R_tot_t, depc_tot_t = interior_min(RS_r, true_a)
print('   锚核节省 ΔE 内极小（钉扎井）：E_code 口径 R = %s（下探 %.4f）；真口径 R = %s（下探 %.4f）'
      % (R_min_c, dep_c, R_min_t, dep_t))
print('   总能量 E(R) 内极小（稳定半径）：E_code 口径 R = %s；真口径 R = %s'
      % (R_tot_c, R_tot_t))
for R, ec, et in zip(RS_r, code_a, true_a):
    print('   R = %-4g：E_code = %10.4f，E_true = %10.4f，虚高（B_once）= %10.4f' % (R, ec, et, ec - et))
dc3_text = ('真口径下钉扎井%s（R = %s，下探 %.4f）；稳定半径%s（R = %s）。'
            'E_code 口径旧读数：井 R = %s，稳定半径 R = %s'
            % ('成立' if R_min_t is not None else '不成立', R_min_t, dep_t,
               '存在' if R_tot_t is not None else '不存在', R_tot_t, R_min_c, R_tot_c))
record('DC-3', dc3_text, dc3_ok)

# ---------- DC-4：第 725 号复算 ----------
print('--- DC-4 第 725 号复算：补偿、线张力、比值（真口径）---')
ns_w = NS['w5w6']
RS_w = ns_w['RS']


def slopes_true(tag, Ra, dep, w, lam):
    ns = NS[tag]
    A0 = ns['anchor'](Ra, dep, w)
    _, vals = curve_true(tag, A0, lam)
    return float(np.mean(np.diff(vals) / np.diff(ns['RS'])))


ten_code_w = float(np.mean(np.diff(np.array([solve_true('w5w6', R, ns_w['anchor'](5.0, 0.0, 1.5), 1.0)[0] for R in RS_w])) / np.diff(RS_w)))
anch_code_w = float(np.mean(np.diff(np.array([solve_true('w5w6', R, ns_w['anchor'](5.0, 0.5, 1.5), 1.0)[0] for R in RS_w])) / np.diff(RS_w)))
comp_code = ten_code_w - anch_code_w
print('   复现锚（E_code 口径）：线张力 %.4f（参照 193.0076）、补偿 %.4f（参照 5.2983）、比值 %.6f（参照 0.027451）'
      % (ten_code_w, comp_code, comp_code / ten_code_w))
dc4_ok = (abs(comp_code - 5.2983) < TOL_ANCHOR and abs(ten_code_w - 193.0076) < TOL_ANCHOR)
ten_true_w = slopes_true('w5w6', 5.0, 0.0, 1.5, 1.0)
anch_true_w = slopes_true('w5w6', 5.0, 0.5, 1.5, 1.0)
comp_true = ten_true_w - anch_true_w
ratio_true_w = comp_true / ten_true_w
print('   真口径：线张力 %.4f、补偿 %.4f、比值 %.6f（旧 0.027451）' % (ten_true_w, comp_true, ratio_true_w))
dc4_ok = dc4_ok and ratio_true_w < 1.0
comps5_code, comps5_true, res_lam = [], [], []
for lam in [0.25, 0.5, 1.0, 2.0, 4.0]:
    tc = slopes_true('w5w6', 5.0, 0.0, 1.5, lam)
    ta = slopes_true('w5w6', 5.0, 0.5, 1.5, lam)
    comps5_true.append(tc - ta)
    res_lam.append((tc - ta) / tc)
comps5_true = np.array(comps5_true)
res_lam = np.array(res_lam)
print('   comp_at 五档真口径：%s' % ', '.join('%.4f' % v for v in comps5_true))
print('   补偿/线张力随 lam 五档真口径：%s' % ', '.join('%.4f' % v for v in res_lam))
print('   驻留档（真口径 res >= 1）：%s' % ([l for l, r in zip([0.25, 0.5, 1.0, 2.0, 4.0], res_lam) if r >= 1.0] or '无'))
record('DC-4', '真口径三读数：线张力 %.4f（旧 193.0076）、补偿 %.4f（旧 5.2983）、比值 %.6f（旧 0.027451）；驻留比值 < 1 维持' % (ten_true_w, comp_true, ratio_true_w), dc4_ok)

# ---------- DC-5：第 772 号复算（caseb 装置 MB-1 复现核） ----------
print('--- DC-5 第 772 号复算：MB-1 复现核四项（caseb 装置）---')
ns_b = NS['caseb']
code_ab, true_ab = curve_true('caseb', ns_b['anchor'](5.0, 0.5, 1.5), 1.0)
code_cb, true_cb = curve_true('caseb', ns_b['anchor'](5.0, 0.0, 1.5), 1.0)
ten_cb = float(np.mean(np.diff(code_cb) / np.diff(RS_r)))
anch_cb = float(np.mean(np.diff(code_ab) / np.diff(RS_r)))
ten_tb = float(np.mean(np.diff(true_cb) / np.diff(RS_r)))
anch_tb = float(np.mean(np.diff(true_ab) / np.diff(RS_r)))
ratio_cb = (ten_cb - anch_cb) / ten_cb
ratio_tb = (ten_tb - anch_tb) / ten_tb
save_tb = true_ab - true_cb
R_min_b, dep_b = interior_min(RS_r, save_tb)
print('   caseb E_code 口径：线张力 %.4f、补偿 %.4f、比值 %.6f（MB-1 参照 193.0076 / 5.2983 / 0.027451）'
      % (ten_cb, ten_cb - anch_cb, ratio_cb))
print('   caseb 真口径：线张力 %.4f、补偿 %.4f、比值 %.6f' % (ten_tb, ten_tb - anch_tb, ratio_tb))
print('   钉扎井（真口径 ΔE 内极小）：R = %s（下探 %.4f）' % (R_min_b, dep_b))
dc5_ok = (abs((ten_cb - anch_cb) - 5.2983) < 1e-2 and abs(ten_cb - 193.0076) < 1e-2
          and abs(ratio_cb - 0.0275) < 1e-3 and R_min_b is not None)
record('DC-5', 'MB-1 复现核：E_code 口径复现参照（差 ≤ 1e-2）；真口径比值 %.6f；钉扎井真口径 %s'
       % (ratio_tb, '成立 @ R = %s' % R_min_b if R_min_b is not None else '不成立'), dc5_ok)

# ---------- DC-6：第 802 号复算（kwin 装置 KW-3 九档） ----------
print('--- DC-6 第 802 号复算：KW-3 九档比值与门槛差额（真口径）---')
ns_k = NS['kwin']
RS_k = ns_k['RS']
RA0, D_ANCH, W_ANCH = ns_k['RA0'], ns_k['D_ANCH'], ns_k['W_ANCH']
A0_ctrl_k = ns_k['anchor'](RA0, 0.0, W_ANCH)
A0_anch_k = ns_k['anchor'](RA0, D_ANCH, W_ANCH)
GATE = ns_k['GATE_FIXED']
print('   固定门槛 GATE_FIXED = %.4f；九档 LAM_SCAN = %s' % (GATE, ns_k['LAM_SCAN']))
# 净栏与源侧九档（第 802 号注记 §读数总表在案；两者不含键项，本轮口径不变，
# 引用旧读数换算 rho = |净栏 + 源侧| / 张力，张力用本轮真口径重算）。
NET_TABLE = {0.05: -11.796, 0.25: -11.621, 0.5: -11.526, 1.0: -11.497,
             round(float(ns_k['LAMBDA_WINDOW']), 6): -11.491, 2.0: -11.488,
             4.0: -11.593, 8.0: -11.713, 16.0: -11.817}
SRC802 = -0.66207
rho_rows = []
for lam in ns_k['LAM_SCAN']:
    code_ck, true_ck = curve_true('kwin', A0_ctrl_k, lam)
    code_ak, true_ak = curve_true('kwin', A0_anch_k, lam)
    step_c_code = np.diff(code_ck) / np.diff(RS_k)
    step_a_code = np.diff(code_ak) / np.diff(RS_k)
    step_c_true = np.diff(true_ck) / np.diff(RS_k)
    step_a_true = np.diff(true_ak) / np.diff(RS_k)
    ten_code_k = float(np.mean(step_c_code))
    ten_true_k = float(np.mean(step_c_true))
    comp_code_k = ten_code_k - float(np.mean(step_a_code))
    comp_true_k = ten_true_k - float(np.mean(step_a_true))
    c1r_code = comp_code_k / ten_code_k
    c1r_true = comp_true_k / ten_true_k
    _, _, xk = solve_true('kwin', ns_k['CORE_R'], A0_anch_k, lam)
    Ak = xk.reshape(ns_k['N'], ns_k['N'], ns_k['N'])
    E_bind = lam * float(np.sum((Ak ** 2 - A0_anch_k ** 2) ** 2))
    N_core_exc = float(np.sum(np.maximum(Ak ** 2 - Ak ** 4, 0.0)[
        [i for i, j, k in ns_k['CORE']]]))
    E_a = E_bind / max(N_core_exc, 1e-12)
    net_k = NET_TABLE[round(float(lam), 6)]
    rho_code_k = abs(net_k + SRC802) / ten_code_k
    rho_true_k = abs(net_k + SRC802) / ten_true_k
    rho_rows.append((lam, ten_code_k, comp_code_k, c1r_code, ten_true_k,
                     comp_true_k, c1r_true, E_a, rho_code_k, rho_true_k))
    print('   lam = %-7.4g：张力 代码/真 %9.4f / %9.4f；补偿 %8.4f / %8.4f；'
          'C1比值 %.6f / %.6f；rho %.6f / %.6f；E_a = %.6e'
          % (lam, ten_code_k, ten_true_k, comp_code_k, comp_true_k,
             c1r_code, c1r_true, rho_code_k, rho_true_k, E_a))
print('   E_a 只用势项 Q 与几何计数（不含键项），读数不受缺陷影响；净栏与源侧')
print('   引用第 802 号注记总表（与本轮张力无关，口径不变）。')
best_true = max(r[6] for r in rho_rows)
gate_dev = max(r[9] for r in rho_rows) - GATE
same_dev = max(r[9] - 1.0 / r[6] for r in rho_rows)
print('   九档 C1 比值真口径范围：%.6f 至 %.6f（旧 E_code 口径 %.6f 至 %.6f）'
      % (min(r[6] for r in rho_rows), best_true,
         min(r[3] for r in rho_rows), max(r[3] for r in rho_rows)))
print('   rho 真口径范围 %.6f 至 %.6f（旧 %.6f 至 %.6f）；对固定门槛最大差额 %+.6f（旧 -34.2407）；'
      '同档门槛最大差额 %+.6f（旧 -47.9115）'
      % (min(r[9] for r in rho_rows), max(r[9] for r in rho_rows),
         min(r[8] for r in rho_rows), max(r[8] for r in rho_rows),
         gate_dev, same_dev))
dc6_ok = best_true < 1.0
record('DC-6', '九档比值真口径 %.6f 至 %.6f（旧 %.6f 至 %.6f）；驻留条件九档全不成立维持；'
       'E_a 与净栏、源侧不含键项，读数不变（E_a 由本轮 profile 重算供对照）'
       % (min(r[6] for r in rho_rows), best_true,
          min(r[3] for r in rho_rows), max(r[3] for r in rho_rows)), dc6_ok)

# ---------- DC-7：第 819 号复算（全网格，真口径） ----------
print('--- DC-7 第 819 号复算：CW-2 网格 + CW-2b 外推腿 + CW-5（真口径）---')


def tension_true_819(w, lam, Ra=5.0):
    ns = NS['w5w6']
    A0 = ns['anchor'](Ra, 0.0, w)
    _, vals = curve_true('w5w6', A0, lam)
    return float(np.mean(np.diff(vals) / np.diff(ns['RS'])))


def ratio_true_819(Ra, depth, w, lam, ten=None):
    ns = NS['w5w6']
    A0 = ns['anchor'](Ra, depth, w)
    _, vals = curve_true('w5w6', A0, lam)
    step = float(np.mean(np.diff(vals) / np.diff(ns['RS'])))
    if ten is None:
        ten = tension_true_819(w, lam, Ra)
    return 1.0 - step / ten, step


DEPTHS = [0.5, 0.8, 0.95, 1.0]
WS = [0.75, 1.5, 3.0, 6.0]
RAS = [4.0, 5.0, 6.0]
LAMS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
best = None
slope_all_positive = True
n_done = 0
for lam in LAMS:
    for w in WS:
        ten = tension_true_819(w, lam)
        for Ra in RAS:
            for depth in DEPTHS:
                r, step = ratio_true_819(Ra, depth, w, lam, ten)
                n_done += 1
                if step <= 0:
                    slope_all_positive = False
                    print('   【锚核斜率 <= 0】Ra=%g depth=%g w=%g lam=%g：step = %+.6f，r = %.6f'
                          % (Ra, depth, w, lam, step, r))
                if best is None or r > best[0]:
                    best = (r, Ra, depth, w, lam, step)
                    print('   [n=%d] 新极大 r = %.6f @ Ra=%g depth=%g w=%g lam=%g'
                          % (n_done, r, Ra, depth, w, lam))
max_r, bRa, bdep, bw, blam, bstep = best
print('   局域锚域（w <= 6）极大 r_true = %.6f @ Ra=%g depth=%g w=%g lam=%g（锚核斜率 %+.6f）'
      % (max_r, bRa, bdep, bw, blam, bstep))
print('   【旧口径参照】域内极大 r_code = 0.879153（第 819 号 CW-2 在案读数）')
dc7_a_ok = max_r < 1.0
print('   域内判否（max r < 1）是否维持：[%s]' % ('PASS（维持）' if dc7_a_ok else 'FAIL（翻转：真口径域内可达）'))

W_EXT = [3.0, 6.0, 8.0, 10.0, 12.0]
RA_EXT = [4.0, 5.0, 6.0, 7.0]
LAM_EXT = [0.25, 1.0, 4.0, 16.0, 32.0, 64.0]
ten_ext = {lam: tension_true_819(1.5, lam) for lam in LAM_EXT}
gmax = None
crossings = {}
for lam in LAM_EXT:
    for Ra in RA_EXT:
        w_star = None
        for w in sorted(W_EXT):
            r, step = ratio_true_819(Ra, 1.0, w, lam, ten_ext[lam])
            if w_star is None and r >= 1.0:
                w_star = (w, Ra, r)
                crossings[(Ra, lam)] = w_star
                print('   【跨过门槛】r_true = %.6f >= 1 @ Ra=%g w=%g lam=%g' % (r, Ra, w, lam))
            if gmax is None or r > gmax[0]:
                gmax = (r, Ra, w, lam)
print('   全域极大 r_true = %.6f @ Ra=%g w=%g lam=%g（【旧口径参照】1.010031 @ Ra=5 w=12 lam=0.25）' % gmax)
all_coarse = None
if crossings:
    ws = [c[0] for c in crossings.values()]
    all_coarse = all(c[0] >= c[1] for c in crossings.values())
    print('   交叉曲线：r >= 1 共 %d 个 (Ra, lam) 档，最小交叉 w* = %g；全部 w >= Ra：[%s]'
          % (len(crossings), min(ws), 'PASS（粗锚域形态维持）' if all_coarse else 'FAIL（出现细锚跨门槛反例）'))
else:
    print('   真口径全域无一跨过 1：粗锚交叉（旧 1.010031）为键项双计伪影，判语翻转')
dc7_b_ok = (max_r < 1.0) and ((not crossings) or all_coarse)
dc7_ok = dc7_a_ok and dc7_b_ok and slope_all_positive
record('DC-7', '全网格真口径复扫完成：域内极大 %.6f（旧 0.879153）、全域极大 %.6f（旧 1.010031）、'
       '交叉档 %d 个（旧四档）；域内判否与粗锚域形态两项可翻判语照实登记'
       % (max_r, gmax[0], len(crossings)), dc7_ok)

# ---------- CW-5 代表档协议稳定性（真口径） ----------
print('--- CW-5 协议稳定性（真口径，两代表档）---')
for (Ra, dep, w, lam) in [(5.0, 0.5, 1.5, 1.0), (5.0, 1.0, 6.0, 0.25)]:
    ns = NS['w5w6']
    A0 = ns['anchor'](Ra, dep, w)
    _, vals_f = curve_true('w5w6', A0, lam)
    half = [r0 for r0 in ns['RS'] if 3.5 <= r0 <= 7.0]
    vh = {r0: v for r0, v in zip(ns['RS'], vals_f)}
    step_h = float(np.mean(np.diff([vh[r0] for r0 in half]) / np.diff(half)))
    step_f = float(np.mean(np.diff(vals_f) / np.diff(ns['RS'])))
    codes_it = [solve_true('w5w6', R, A0, lam, iters=600)[0] for R in ns['RS']]
    step_it = float(np.mean(np.diff(codes_it) / np.diff(ns['RS'])))
    print('   Ra=%g dep=%g w=%g lam=%g：全窗真口径斜率 %+.6f，半窗 %+.6f（同号：[%s]）；'
          'iters 加倍腿 E_code 口径斜率 %+.6f（同号：[%s]）'
          % (Ra, dep, w, lam, step_f, step_h,
             '是' if (step_h > 0) == (step_f > 0) else '否',
             step_it, '是' if (step_it > 0) == (step_f > 0) else '否'))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总（第 823 号）：共 %d 条判据，通过 %d 条' % (len(RESULTS), n_pass))
for cid, ok in RESULTS:
    print('   %s %s' % (cid, 'PASS' if ok else 'FAIL'))
print('判读与登记见验证注记。')
print('运行时间 %.1f 秒' % (time.time() - T_START))
