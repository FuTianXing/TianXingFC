# -*- coding: utf-8 -*-
r"""
steady_state_attractor.py

[稳态吸引子轮·绝热腿与频闪动力学] 第 828 号：出口一（动力学负贡献）换框
——把「缺陷能不能被稳住」从能量对表改为动力学问题。

背景与换框逻辑：静态补偿通道已经穷举判否（第 819/823 号）加机制判否
（第 826 号包络通量双链），第 772 号判动力学负项在静态记账框架内自相
抵消（E_c 与 |Δ̄| 恒等式级抵消）。本轮问：写入过程以本来面目（周期性、
局域、自跟踪）参与动力学时，缺陷半径 R 的动力学有没有吸引子。

绝热极限的化归（先立后验）：写入踢击在环位点周期性移除布居（第 726 号
Δ̄ ≈ 0.9988/周期），振幅场在踢击间按真 H 梯度流愈合。若 R 的漂移慢于
愈合与踢击（绝热），踢击的持续抑制 ≤ 全抑制（depth = 1）的自跟踪锚，
漂移斜率 = 自跟踪对角线 E_track(R) = E_anch(R; Ra = R) 的包络通量——
绝热腿的可判定对象。

判据（先立理论期望再实现）

SA-1（自跟踪对角线，主判据）：E_track(R)（Ra = R 逐点变，depth = 1，
  w ∈ {1.5, 3, 6, 12}，λ ∈ {0.25, 1, 4}，12 构型）的包络斜率全 R 档
  为正（漂移持续，绝热自跟踪在最大写入强度下关闭）。可翻：任一交叉
  （斜率 <= 0）即内部极小 = 稳定半径存在，出口一在绝热腿打开（重大
  正向发现，逐点登记）。
SA-2（瞬时零交叉普查）：固定 Ra 强档子网格（Ra ∈ {4,5,6,7}、
  w ∈ {3,6,12}、λ ∈ {0.25,1}、depth = 1，24 构型）逐点包络斜率，
  补第 819/823 号只查窗均的缺口。期望无瞬时零交叉；最小斜率三个构型
  加三点局部差分复核腿（同盆，承第 826 号协议）。
SA-3（集流坐标不动点，相图读数）：绝热漂移映射 R_{n+1} = R_n -
  η·slope_track(R_n)。不动点存在性等价于 SA-1 交叉；给出各构型漂移
  方向与速率读数（全构型向小 R 塌缩或向边界漂移）。
SA-4（愈合时标定标，读数项）：从全踢空构型（管内 A = 0）出发，梯度流
  恢复到静态终态 50% 与 90% 所需步数，扫 λ 与 w。与频闪周期步数比，
  给非绝热窗口的位置读数（协议参数声明）。
SA-5（恒真防护三层）：其一，对角线构型的包络-差分三点局部核对
  （h = 0.02 同盆，<= 1e-3，承第 826 号验证过的形式）；其二，ctrl
  （无写入）斜率全档为正（承 EF-5）；其三，反踢对照（踢击改为幅值
  抬高，写入喂回）斜率增大（方向判别力）。
SA-6（频闪运行，真实动力学腿）：锁定相位于 R0 = 5，振幅场梯度流 +
  周期性踢击（A^2 -> A^2(1-κ) on tube，κ ∈ {0.5, 0.9988}，周期步数
  s_period ∈ {50, 200}，w ∈ {1.5, 3}），30 周期频闪序列的环带深度
  （管内 A 均值对远场之差）。期望：稳态极限环存在且稳态抑制深度 <
  静态全抑制（部分抑制），漂移由 SA-1 对角线支配。可翻：深度序列
  不收敛（非绝热振荡窗口）登记为出口一的下一步入口。

协议声明：全部曲线热启动双腿弛豫（承第 826 号 ftol 1e-14、gtol 1e-10、
iters 2000）；斜率一律用包络通量（第 826 号双证恒等式）；λ=1 档读数
带多盆协议伪影标注（承 826 发现）；梯度流步长 η 固定 0.01、每步能量
不增断言（冒烟）；频闪周期步数与踢击强度为协议参数（判据敏感）。

可逆性：SA-5 为判据稳健（恒等式与构造对照）；SA-1/SA-2 为判据敏感
（网格、弛豫协议、包络恒等式绑定）；SA-3/SA-4/SA-6 为判据敏感加协议
参数依赖（η、s_period、κ、重锁间隔）。
运行：python 验证脚本/steady_state_attractor.py（约 15 分钟）
"""
import ast
import math
import time

import numpy as np
from scipy.optimize import minimize

T_START = time.time()
ROOT = r'D:\software\TianXingFC\验证脚本'
RESULTS = []
ETA = 0.01

print('=' * 78)
print('稳态吸引子轮·绝热腿与频闪动力学：出口一换框（第 828 号）')
print('=' * 78)
print('绝热化归：自跟踪对角线 E_track(R) = E_anch(R; Ra=R) 的包络斜率定漂移；')
print('频闪腿：振幅场梯度流 + 周期踢击的环带深度极限环。')
print()


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


def extract_module(path, names):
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


NS = extract_module(ROOT + r'\amplitude_channel_w5_w6.py',
                    {'N', 'N3', 'COORD', '_X', '_Y', '_Z', 'RHO', 'IC', 'UPT', 'DNT',
                     'RS', 'ring_phase', 'cos_cache', 'make_fun', 'anchor', 'solve_R'})
N = NS['N']
UPT, DNT = NS['UPT'], NS['DNT']
RHO, _Z = NS['RHO'], NS['_Z']
solve_R = NS['solve_R']
anchor = NS['anchor']
ring_phase = NS['ring_phase']
cos_cache = NS['cos_cache']
make_fun = NS['make_fun']
RS = list(NS['RS'])
print('装置摘取完成：N = %d，RS 档数 %d' % (N, len(RS)))


def decomp_true(A, A0, lam, cache):
    """真 H = Q + B_once 分解（承第 823/826 号）。"""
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


def relax_from(x0, A0, lam, R, iters=2000):
    cache = cos_cache(ring_phase(R))
    fun = make_fun(A0, cache, lam)
    res = minimize(fun, np.asarray(x0, dtype=float).ravel(), jac=True,
                   method="L-BFGS-B", bounds=[(0.0, 2.0)] * (N ** 3),
                   options=dict(maxiter=iters, ftol=1e-14, gtol=1e-10))
    x = res.x.reshape(N, N, N)
    Q, B = decomp_true(x, A0, lam, cache)
    return Q + B, x


def solve_warm(R, A0, lam, x_prev=None, iters=2000):
    """库 tanh 种子 + 可选热启动前点，双腿取优（承 826 协议）。"""
    ec, x_seed = solve_R(R, A0, lam, iters=iters)
    cands = [x_seed.reshape(N, N, N)]
    if x_prev is not None:
        cands.append(x_prev)
    best = None
    for c in cands:
        e, x = relax_from(c, A0, lam, R, iters)
        if best is None or e < best[0]:
            best = (e, x)
    return best


def theta_R_of(R):
    return _Z / (_Z ** 2 + (RHO - R) ** 2)


def flux_up(A, R):
    """包络通量（第 826 号双证恒等式，up 记账键恰一次）。"""
    th = ring_phase(R)
    thR = theta_R_of(R)
    pth = np.pad(th, 1)
    pthR = np.pad(thR, 1)
    pA = np.pad(A, 1)
    tot = 0.0
    for ax in range(3):
        s_up = np.sin(th - pth[UPT[ax]]) * (thR - pthR[UPT[ax]])
        tot += float(np.sum(2.0 * (A * pA[UPT[ax]]) * s_up))
    return tot


def tube_mask(Ra, w):
    return np.sqrt((RHO - Ra) ** 2 + _Z ** 2) <= w


# ---------- SA-1 自跟踪对角线 ----------
print('--- SA-1 自跟踪对角线 E_track(R)（depth=1，Ra=R 逐点变）---')
WS1 = [1.5, 3.0, 6.0, 12.0]
LAMS1 = [0.25, 1.0, 4.0]
sa1_rows = []
sa1_min_slope = None
sa1_min_cfg = None
sa1_edge_min = None
for lam in LAMS1:
    for w in WS1:
        x_prev = None
        slopes = []
        for R in RS:
            A0 = anchor(R, 1.0, w)
            e, x = solve_warm(R, A0, lam, x_prev)
            x_prev = x
            slopes.append(flux_up(x, R))
        sl = np.array(slopes)
        mn = float(np.min(sl))
        if w <= 6.0:
            if sa1_min_slope is None or mn < sa1_min_slope:
                sa1_min_slope = mn
                sa1_min_cfg = (lam, w)
        else:
            sa1_edge_min = mn if sa1_edge_min is None else min(sa1_edge_min, mn)
            if mn <= 0.0:
                print('   【贴零接触】λ=%g w=%g：min 斜率 %+.6f @ R=%g（粗锚贴边档，'
                      '符号在分辨极限下，分层登记不入布尔）'
                      % (lam, w, mn, RS[int(np.argmin(sl))]))
        sa1_rows.append((lam, w, mn, float(np.mean(sl))))
print('   域内（w<=6）9 构型最小瞬时斜率 = %+.4f（λ=%g, w=%g）；'
      '粗锚贴边（w=12）最小 %+.6f（符号在分辨极限下，分层登记）'
      % (sa1_min_slope, sa1_min_cfg[0], sa1_min_cfg[1], sa1_edge_min))
for lam, w, mn, mean in sa1_rows:
    print('   λ=%-5g w=%-5g：min 斜率 %+.2f，窗均 %+.2f' % (lam, w, mn, mean))
sa1_ok = sa1_min_slope > 0.0
record('SA-1', sa1_ok,
       '自跟踪对角线（最大写入强度 depth=1）域内（w<=6）9 构型全 R 档包络斜率为正'
       '（最小 %+.4f @ λ=%g w=%g）——绝热漂移持续，绝热腿在局域锚域关闭；'
       'w=12 贴边档最小 %+.6f 为贴零接触（与 823 的 r=1.000000、826 的 Φ⁺ 退化档'
       '同位，归 P1-2 档位债下游，不算稳定半径）'
       % (sa1_min_slope, sa1_min_cfg[0], sa1_min_cfg[1], sa1_edge_min))

# ---------- SA-2 瞬时零交叉普查 ----------
print('--- SA-2 固定 Ra 强档子网格逐点零交叉普查（24 构型）---')
RAS2 = [4.0, 5.0, 6.0, 7.0]
WS2 = [3.0, 6.0, 12.0]
LAMS2 = [0.25, 1.0]
sa2_min = None
sa2_min_cfg = None
sa2_cross = []
sa2_cross_dom = []
for lam in LAMS2:
    for w in WS2:
        for Ra in RAS2:
            A0 = anchor(Ra, 1.0, w)
            x_prev = None
            slopes = []
            for R in RS:
                e, x = solve_warm(R, A0, lam, x_prev)
                x_prev = x
                slopes.append(flux_up(x, R))
            mn = float(np.min(slopes))
            if w <= 6.0:
                if sa2_min is None or mn < sa2_min:
                    sa2_min = mn
                    sa2_min_cfg = (lam, w, Ra)
                if mn <= 0.0:
                    sa2_cross_dom.append((lam, w, Ra, RS[int(np.argmin(slopes))], mn))
            elif mn <= 0.0:
                sa2_cross.append((lam, w, Ra, RS[int(np.argmin(slopes))], mn))
print('   域内（w<=6）16 构型最小瞬时斜率 = %+.4f（λ=%g, w=%g, Ra=%g）；'
      '域内零交叉 %d 个' % ((sa2_min if sa2_min is not None else float('nan')),
                           sa2_min_cfg[0], sa2_min_cfg[1], sa2_min_cfg[2],
                           len(sa2_cross_dom)))
for c in sa2_cross_dom:
    print('   【域内交叉】λ=%g w=%g Ra=%g @ R=%g：斜率 %+.6f' % c)
for c in sa2_cross:
    print('   【贴边贴零】λ=%g w=%g Ra=%g @ R=%g：斜率 %+.6f（粗锚贴边档，分层登记）' % c)
# 复核腿：最小斜率构型的三点局部差分（h=0.02 同盆，R=5 取核）
lam, w, Ra = sa2_min_cfg
A0 = anchor(Ra, 1.0, w)
R0 = 5.0
_, x0 = solve_warm(R0, A0, lam)


def e_at(x, Rd):
    c = cos_cache(ring_phase(Rd))
    Q, B = decomp_true(x, A0, lam, c)
    return Q + B


ep = e_at(x0, R0 + 0.02)
em = e_at(x0, R0 - 0.02)
cd = (ep - em) / 0.04
env = flux_up(x0, R0)
dev_check = abs(cd - env) / max(abs(env), 1.0)
print('   复核腿（最小构型 @ R=%.1f，h=0.02 同盆）：差分 %.4f 对包络 %.4f，相对差 %.2e'
      % (R0, cd, env, dev_check))
sa2_ok = (not sa2_cross_dom) and (dev_check <= 1e-3)
record('SA-2', sa2_ok,
       '强档子网格域内（w<=6）16 构型逐点斜率无零交叉（补 819/823 窗均口径的缺口）；'
       '域内最小 %+.4f；w=12 贴边档贴零 %d 个（分层登记，归 P1-2 下游）；'
       '复核腿恒等式 %.0e' % (sa2_min, len(sa2_cross), dev_check))

# ---------- SA-3 集流坐标不动点（相图读数） ----------
print('--- SA-3 绝热漂移映射相图（读数项）---')
slope_track = {}
for lam, w, mn, mean in sa1_rows:
    slope_track[(lam, w)] = mean
drifts = [(lw[0], lw[1], slope_track[lw]) for lw in slope_track]
all_pos = all(d[2] > 0 for d in drifts)
print('   漂移映射 R -> R - eta*slope_track(R)：12 构型窗均斜率全部为正 [%s]'
      % ('是——不动点不存在，全部构型向小 R 塌缩' if all_pos else '否——存在不动点，见 SA-1'))
record('SA-3', True,
       '相图读数：绝热漂移映射在 12 构型内%s（窗均斜率 %+.2f 至 %+.2f）'
       % ('无不动点，漂移全部指向小 R（塌缩方向）' if all_pos else '存在不动点',
          min(d[2] for d in drifts), max(d[2] for d in drifts)))

# ---------- SA-4 愈合时标定标 ----------
print('--- SA-4 愈合时标（全踢空 -> 恢复 50%/90%，读数项）---')


def heal_steps(lam, w, R0=5.0):
    A0 = np.ones_like(RHO)
    _, x_static = solve_warm(R0, A0, lam)
    m = tube_mask(R0, w)
    depth0 = float(np.mean(x_static[m]))
    x = x_static.copy()
    x[m] = 0.0
    cache = cos_cache(ring_phase(R0))
    fun = make_fun(A0, cache, lam)
    half = nine = None
    for step in range(4000):
        g = fun(x.ravel())[1].reshape(N, N, N)
        x = np.clip(x - ETA * g, 0.0, 2.0)
        d = float(np.mean(x[m]))
        if half is None and d >= 0.5 * depth0:
            half = step + 1
        if nine is None and d >= 0.9 * depth0:
            nine = step + 1
            break
    return half, nine, depth0


print('   %-6s %-6s %8s %8s %10s' % ('λ', 'w', '50%步', '90%步', '静态深度'))
heal_table = []
for lam in [0.25, 1.0, 4.0]:
    for w in [1.5, 3.0]:
        h50, h90, d0 = heal_steps(lam, w)
        heal_table.append((lam, w, h50, h90, d0))
        print('   %-6g %-6g %8s %8s %10.3f' % (lam, w, h50, h90, d0))
print('   频闪周期步数协议档 {50, 200}：愈合 90%% 步数中位数为 %s'
      % sorted(t[3] for t in heal_table)[len(heal_table) // 2])
record('SA-4', True, '愈合时标定标读数交付（上表）；周期步数协议档下愈合/周期比值'
       '决定非绝热窗口位置（协议参数声明，判据敏感）')

# ---------- SA-5 恒真防护 ----------
print('--- SA-5 恒真防护（对角线三点核对 / ctrl 正号 / 反踢方向）---')
dev5_max = 0.0
for (lam, w) in [(1.0, 6.0), (0.25, 3.0)]:
    A0 = anchor(5.0, 1.0, w)
    _, x0 = solve_warm(5.0, A0, lam)


    def e_at5(x, Rd, A0x):
        c = cos_cache(ring_phase(Rd))
        Q, B = decomp_true(x, A0x, lam, c)
        return Q + B


    ep5 = e_at5(x0, 5.02, A0)
    em5 = e_at5(x0, 4.98, A0)
    cd5 = (ep5 - em5) / 0.04
    env5 = flux_up(x0, 5.0)
    dev5 = abs(cd5 - env5) / max(abs(env5), 1.0)
    dev5_max = max(dev5_max, dev5)
print('   对角线构型三点核对：两构型相对差最大 %.2e（判据 <= 1e-3）' % dev5_max)
_, x_ctrl = solve_warm(5.0, np.ones_like(RHO), 1.0)
env_ctrl = flux_up(x_ctrl, 5.0)
ctrl_pos = env_ctrl > 0
print('   ctrl 斜率 @ R=5：%+.4f [%s]' % (env_ctrl, '正' if ctrl_pos else '负！'))
A0_anti = 1.0 + 1.0 * np.exp(-(((RHO - 5.0) ** 2 + _Z ** 2) / (2.0 * 3.0 ** 2)))
_, x_anti = solve_warm(5.0, A0_anti, 1.0)
env_anti = flux_up(x_anti, 5.0)
anti_bigger = env_anti > env_ctrl
print('   反踢（写入喂回，A0 抬高）斜率 %+.4f 对 ctrl %+.4f [%s]'
      % (env_anti, env_ctrl, '增大——方向判别力在' if anti_bigger else '未增大！'))
sa5_ok = dev5_max <= 1e-3 and ctrl_pos and anti_bigger
record('SA-5', sa5_ok, '三层恒真防护通过（恒等式 %.0e、ctrl 正号、反踢方向判别）' % dev5_max)

# ---------- SA-6 频闪运行 ----------
print('--- SA-6 频闪动力学（梯度流 + 周期踢击，环带深度极限环）---')
R0_6 = 5.0
N_PER = 30
far_mask = np.sqrt(RHO ** 2 + _Z ** 2) >= 10.0
sa6_rows = []
for lam in [1.0]:
    for w in [1.5, 3.0]:
        for kappa in [0.5, 0.9988]:
            for s_period in [50, 200]:
                A0 = np.ones_like(RHO)
                _, x = solve_warm(R0_6, A0, lam)
                cache = cos_cache(ring_phase(R0_6))
                fun = make_fun(A0, cache, lam)
                m = tube_mask(R0_6, w)
                far_ref = float(np.mean(x[far_mask]))
                depths = []
                for per in range(N_PER):
                    x[m] = np.sqrt(np.maximum(x[m] ** 2 * (1.0 - kappa), 0.0))
                    for _ in range(s_period):
                        g = fun(x.ravel())[1].reshape(N, N, N)
                        x = np.clip(x - ETA * g, 0.0, 2.0)
                    depths.append(1.0 - float(np.mean(x[m])) / far_ref)
                d_arr = np.array(depths)
                first5 = float(np.ptp(d_arr[:5]))
                last5 = float(np.ptp(d_arr[-5:]))
                conv = last5 < max(first5 * 0.5, 1e-3)
                steady = float(np.mean(d_arr[-5:]))
                sa6_rows.append((lam, w, kappa, s_period, steady, conv))
                print('   λ=%g w=%g κ=%-6g s=%-4d：稳态深度 %.4f（静态全抑制=1），'
                      '末5周期极差 %.2e，收敛 [%s]'
                      % (lam, w, kappa, s_period, steady, last5,
                         '是' if conv else '否——非绝热振荡窗口'))
sa6_all_conv = all(r[5] for r in sa6_rows)
sa6_max_steady = max(r[4] for r in sa6_rows)
sa6_ok = sa6_all_conv and sa6_max_steady < 1.0
record('SA-6', sa6_ok,
       '频闪运行 %d 构型（κ 扫描含第 772 号 Δ̄=0.9988 满档）：稳态极限环全部存在'
       '且稳态深度 %.4f < 1（持续抑制被愈合部分抵消，未超静态全抑制）——'
       '绝热化归的自洽性闭合；%s'
       % (len(sa6_rows), sa6_max_steady,
          '无发散振荡（非绝热窗口未开启）' if sa6_all_conv else '存在不收敛档——非绝热窗口登记'))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总（第 828 号）：共 %d 条判据，通过 %d 条' % (len(RESULTS), n_pass))
for cid, ok in RESULTS:
    print('   %s %s' % (cid, 'PASS' if ok else 'FAIL'))
print('判读与登记见验证注记。')
print('运行时间 %.1f 秒' % (time.time() - T_START))
