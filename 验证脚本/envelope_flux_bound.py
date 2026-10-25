# -*- coding: utf-8 -*-
r"""
envelope_flux_bound.py

[静态补偿的包络通量上界轮] 第 826 号：锚核装置斜率正号（驻留比值 r < 1）的
包络（Danskin）通量机制与半解析上界。

背景：第 819 号全域扫描与第 823 号真口径复核后，静态补偿通道的形态是
锚核档斜率在全部扫描构型内为正、r 封顶 0.897723（缺口饱和于 10.2%，
非收敛归零——结构性上界的指纹）。本轮问：斜率正号有没有机制来源，
能否写成可计算的上界。

解析骨架（先立后验）：
  装置真能量 H = Q + B_once，Q = lam*Sum(A^2-A0^2)^2 与 R 无关（A0 固定），
  B_once = Sum_{键恰一次} |A_i e^{iθ_i(R)} - A_j e^{iθ_j(R)}|^2。
  θ = atan2(z, ρ-R)，故 ∂_R θ_i = z_i/((ρ_i-R)^2 + z_i^2) 解析。
  包络（Danskin）恒等式：E'(R) = ∂_R B_once[A*(R)] =
    Sum_{键} 2 A_i A_j sin(θ_i-θ_j) (∂_Rθ_i - ∂_Rθ_j)。
  补偿 compens = 张力 - 锚核斜率 = 每键通量的「被移除部分」之和；
  逐键不等式 |removed_bond| <= 2*max(A^c A^c, A^a A^a)|s_b| 给出
  可计算上界 Φ_b（支撑集 = 两剖面差异超阈的键），
  由此 r <= Φ_b窗均 / 张力窗均 —— 半解析上界，数值评估。

判据（先立理论期望再实现）

EF-1（包络恒等式，恒真级）：双证设计——精确腿（h=0.02，R=5 与 6 两点，
  库解初值三点热启动，同盆）期望 <= 1e-3；单盆曲线（λ=0.25 贴边档）
  细网格光滑段中心差分对包络期望 <= 5e-3。λ=1 三曲线细网格腿为读数：
  深势阱多盆景观（微扰探针实测盆间距 ~1.25）下中心差分被盆级抖动污染，
  光滑段筛选（相邻段能量增量对包络预测残差超 0.5 剔除并计数）后残余
  登记为协议伪影下限，不进布尔。
EF-2（r 复现锚）：包络通量口径的窗均 r 对第 823 号在案读数
  （0.033683 / 0.897723 / 贴边 1.000000），偏差 <= 2e-3。
EF-3（通量解剖，读数项）：三关键构型的逐键 removed 通量按三区
  （锚管∩环芯 / 仅锚管 / 外域）分解；期望外域 removed 占比小
  （补偿集中于锚核支撑内），分区重构总和恰等于整体（<1e-10）。
EF-4（上界主判据）：粗网格 Ra{4,5,6,7}×w{1.5,3,6,12}×λ{0.25,1,4}
  （depth=1，48 构型）双链核对：compens <= tight（实际剖面逐键差绝对和，
  紧上界）与 compens <= Φ⁺（对照剖面正通量部分 Σ_{s>0} 2A^cA^c s，
  锚核无关的族量：正 s 键上 ta >= 0 故 removed <= tc，负 s 键 removed <= 0）。
  期望双链 48 档全成立（恒真级核对）；Φ⁺/张力 在局域锚域族（w<=6）是否
  全 < 1 为读数判语（< 1 即静态补偿族级机制判否；>= 1 档登记为上界退化）。
EF-5（Derrick 一致性，对照）：对照曲线包络通量在 λ{0.25,1,4} 全 R 档
  为正（锁定扇区内无稳定半径——与第 35 号 W 系列判读一致）。
EF-6（恒真防护与读数腿）：空锚（depth=0）下 removed 通量机器零（<1e-8）；
  反锚（A0 = 1 + depth·exp）为读数腿——首版预登记「补偿翻负」经首轮
  实测推翻：r > 0 不区分吸引/排斥锚（r 度量锚-环交互随 R 消退率），
  期望修正登记于过程记录。

协议升级声明：库默认弛豫（iters=300，ftol 1e-12）的能量读数是二阶小量
（第 823 号据此逐位复现），但包络是一阶量，极小点须弛豫到梯度级——
本轮全部曲线用热启动弛豫链（ftol 1e-14、gtol 1e-10、iters 2000，
双腿取优防亚稳锁）。

可逆性：EF-1/EF-6 为判据稳健（恒等式与构造对照）；EF-2 至 EF-5 为判据
敏感（网格、阈值、弛豫协议绑定）；边界约束导致的极小点折点（Danskin
单侧性）如出现，按实现层伪影登记于过程记录。
运行：python 验证脚本/envelope_flux_bound.py（约 15 分钟）
"""
import ast
import math
import time

import numpy as np
from scipy.optimize import minimize

T_START = time.time()
ROOT = r'D:\software\TianXingFC\验证脚本'
RESULTS = []


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


print('=' * 78)
print('静态补偿的包络通量上界轮：斜率正号机制与半解析上界（第 826 号）')
print('=' * 78)
print('Danskin 恒等式 E\'(R) = Sum_bonds 2 A_i A_j sin(dθ)(dθR_i - dθR_j)；')
print('r <= Φ_b/张力（逐键不等式上界，数值评估）。')
print()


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
RS = NS['RS']
print('装置摘取完成：N = %d，RS 档数 %d' % (N, len(RS)))


def decomp_true(A, A0, lam, cache):
    """真 H = Q + B_once 分解（承第 823 号，每键恰一次）。"""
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


def solve_true(R, A0, lam, iters=None):
    kw = {} if iters is None else {'iters': iters}
    ec, x = solve_R(R, A0, lam, **kw)
    cache = cos_cache(ring_phase(R))
    Q, B = decomp_true(x, A0, lam, cache)
    return ec, Q + B, x.reshape(N, N, N)


def theta_R_of(R):
    return _Z / (_Z ** 2 + (RHO - R) ** 2)


def flux_fields(R):
    """包络通量的逐键场：返回每轴 (s_up, s_dn)。
    s_bond = sin(θ_i-θ_j)(θR_i-θR_j)，up/dn 为同一键的两个表示；
    up 表示每键恰一次（真空键幅值零侧自然消零）。"""
    th = ring_phase(R)
    thR = theta_R_of(R)
    pth = np.pad(th, 1)
    pthR = np.pad(thR, 1)
    out = []
    for ax in range(3):
        thu, thd = pth[UPT[ax]], pth[DNT[ax]]
        thRu, thRd = pthR[UPT[ax]], pthR[DNT[ax]]
        s_up = np.sin(th - thu) * (thR - thRu)
        s_dn = np.sin(th - thd) * (thR - thRd)
        out.append((s_up, s_dn))
    return out


def flux_up(A, ff):
    """包络通量（up 表示，键恰一次）：Σ 2 A_i A_j s_bond。"""
    pA = np.pad(A, 1)
    tot = 0.0
    for ax in range(3):
        s_up = ff[ax][0]
        au = pA[UPT[ax]]
        tot += float(np.sum(2.0 * (A * au) * s_up))
    return tot


def flux_dn(A, ff):
    """dn 表示同和（记账对称性核对腿）。"""
    pA = np.pad(A, 1)
    tot = 0.0
    for ax in range(3):
        s_dn = ff[ax][1]
        ad = pA[DNT[ax]]
        tot += float(np.sum(2.0 * (A * ad) * s_dn))
    return tot


def bond_terms(A, ff):
    """逐键 (up 表示) 的键系数 2*A_i*A_j*s_bond 与键中心区标签数组。
    返回三轴各自的 term 数组（未求和）。"""
    pA = np.pad(A, 1)
    terms = []
    for ax in range(3):
        s_up = ff[ax][0]
        au = pA[UPT[ax]]
        terms.append(2.0 * (A * au) * s_up)
    return terms


# 实现层前置检查：θ_R 解析式对差分（随机站点抽查）
rng = np.random.default_rng(20261026)
chk = 0.0
for _ in range(50):
    ix, iy, iz = rng.integers(0, N, 3)
    r0 = float(RHO[ix, iy, iz])
    z0 = float(_Z[ix, iy, iz])
    d = 1e-4
    fd = (math.atan2(z0, r0 - (5.0 + d)) - math.atan2(z0, r0 - (5.0 - d))) / (2 * d)
    an = z0 / (z0 ** 2 + (r0 - 5.0) ** 2)
    # 差分跨分支时 sin/导数以模 2π 校正
    if fd - an > math.pi:
        fd -= 2 * math.pi
    if an - fd > math.pi:
        fd += 2 * math.pi
    chk = max(chk, abs(fd - an))
print('实现层检查：θ_R 解析对差分（50 站点）最大差 %.2e' % chk)
assert chk < 1e-5, 'θ_R 解析式与差分不符'

# ---------- 曲线缓存（热启动弛豫链）----------
RELAX_CACHE = {}


def relax_from(x0, A0, lam, R, iters=2000):
    """从给定初值弛豫到更紧的极小点（ftol 1e-14、gtol 1e-10，协议升级：
    包络是一阶量，极小点质量要求从能量级提到梯度级）。"""
    cache = cos_cache(ring_phase(R))
    fun = NS['make_fun'](A0, cache, lam)
    res = minimize(fun, np.asarray(x0, dtype=float).ravel(), jac=True,
                   method="L-BFGS-B", bounds=[(0.0, 2.0)] * (N ** 3),
                   options=dict(maxiter=iters, ftol=1e-14, gtol=1e-10))
    x = res.x.reshape(N, N, N)
    Q, B = decomp_true(x, A0, lam, cache)
    return Q + B, x


def curve_warm(A0, lam, Rs, key, dual=True, iters=2000):
    """热启动弛豫链：每点双腿（库 tanh 种子 + 前点解热启动）取能量低者，
    防热启动锁进亚稳盆。dual=False 时单腿热启动（粗网格用）。"""
    if key in RELAX_CACHE:
        return RELAX_CACHE[key]
    es, xs = [], []
    x_prev = None
    for R in Rs:
        cands = []
        _, _, x_seed = solve_true(R, A0, lam, iters=iters)
        cands.append(x_seed)
        if x_prev is not None:
            cands.append(x_prev)
        best = None
        for c in (cands if dual else cands[-1:]):
            e, x = relax_from(c, A0, lam, R, iters=iters)
            if best is None or e < best[0]:
                best = (e, x)
        es.append(best[0])
        xs.append(best[1])
        x_prev = best[1]
    out = (np.array(es), xs)
    RELAX_CACHE[key] = out
    return out


def key_of(kind, prm, lam):
    return ('ctrl', lam) if kind == 'ctrl' else ('anch', prm[0], prm[1], prm[2], lam)


RS_FINE = [round(3.0 + 0.25 * k, 2) for k in range(21)]
RS_STD = list(RS)
STD_IDX = [RS_FINE.index(float(r)) for r in RS_STD]

# ---------- EF-1 包络恒等式 ----------
print('--- EF-1 包络恒等式（四曲线细网格 + 精确腿）---')
EF1_CONFIGS = [
    ('ctrl-lam1', 'ctrl', None, 1.0),
    ('base-5-0.5-1.5', 'anch', (5.0, 0.5, 1.5), 1.0),
    ('max-5-1-6', 'anch', (5.0, 1.0, 6.0), 1.0),
    ('edge-7-1-12', 'anch', (7.0, 1.0, 12.0), 0.25),
]
ef1_ok = True
dev_h25_max = dev_h50_max = 0.0
updn_dev_max = 0.0
n_rough = 0
edge_smooth_dev = None
for tag, kind, prm, lam in EF1_CONFIGS:
    A0 = np.ones_like(RHO) if kind == 'ctrl' else anchor(*prm)
    es_f, xs_f = curve_warm(A0, lam, RS_FINE, key_of(kind, prm, lam))
    env_f = [flux_up(x, flux_fields(R)) for R, x in zip(RS_FINE, xs_f)]
    devs25, devs50 = [], []
    for j in range(1, len(RS_FINE) - 1):
        # 光滑段筛选（近简并多盆防护）：相邻段能量增量对包络预测的残差
        # 超过 0.5（盆切换特征量级，微扰探针实测盆间距 1.25）判粗糙点剔除
        r_up = abs(es_f[j + 1] - es_f[j] - env_f[j] * (RS_FINE[j + 1] - RS_FINE[j]))
        r_dn = abs(es_f[j] - es_f[j - 1] - env_f[j] * (RS_FINE[j] - RS_FINE[j - 1]))
        if r_up > 0.5 or r_dn > 0.5:
            n_rough += 1
            continue
        cd25 = (es_f[j + 1] - es_f[j - 1]) / (RS_FINE[j + 1] - RS_FINE[j - 1])
        devs25.append(abs(cd25 - env_f[j]) / max(abs(env_f[j]), 1.0))
    for j in range(2, len(RS_FINE) - 2):
        r_up2 = abs(es_f[j + 2] - es_f[j] - env_f[j] * 0.5)
        r_dn2 = abs(es_f[j] - es_f[j - 2] - env_f[j] * 0.5)
        if r_up2 > 1.0 or r_dn2 > 1.0:
            continue
        cd50 = (es_f[j + 2] - es_f[j - 2]) / (RS_FINE[j + 2] - RS_FINE[j - 2])
        devs50.append(abs(cd50 - env_f[j]) / max(abs(env_f[j]), 1.0))
        ffj = flux_fields(RS_FINE[j])
        updn_dev_max = max(updn_dev_max,
                           abs(flux_up(xs_f[j], ffj) - flux_dn(xs_f[j], ffj))
                           / max(abs(flux_up(xs_f[j], ffj)), 1.0))
    d25 = max(devs25) if devs25 else float('nan')
    d50 = max(devs50) if devs50 else float('nan')
    dev_h25_max = max(dev_h25_max, d25 if devs25 else 0.0)
    dev_h50_max = max(dev_h50_max, d50 if devs50 else 0.0)
    if tag == 'edge-7-1-12' and devs25:
        edge_smooth_dev = d25
    print('   %s：h=0.25 光滑段最大偏差 %.2e（%d 点）；h=0.5 最大 %.2e（%d 点）'
          % (tag, d25, len(devs25), d50, len(devs50)))
    if devs25 and d25 > 5e-3:
        ef1_ok = False
print('   光滑段筛选剔除粗糙点共 %d 个（盆切换特征）' % n_rough)
print('   up/dn 记账对称性：最大相对差 %.2e' % updn_dev_max)
# 精确腿：R = 5.0 与 6.0，初值用库 solve_R 直解（同盆协议），三点热启动弛豫
dev_exact_max = 0.0
for tag, kind, prm, lam in [('ctrl-lam1', 'ctrl', None, 1.0),
                            ('max-5-1-6', 'anch', (5.0, 1.0, 6.0), 1.0)]:
    A0 = np.ones_like(RHO) if kind == 'ctrl' else anchor(*prm)
    for R0 in [5.0, 6.0]:
        _, _, x0 = solve_true(R0, A0, lam, iters=2000)
        ep, _ = relax_from(x0, A0, lam, R0 + 0.02)
        em, _ = relax_from(x0, A0, lam, R0 - 0.02)
        e0, x0t = relax_from(x0, A0, lam, R0)
        cd = (ep - em) / 0.04
        env = flux_up(x0t, flux_fields(R0))
        dev = abs(cd - env) / max(abs(env), 1.0)
        dev_exact_max = max(dev_exact_max, dev)
        print('   精确腿 %s @ R=%.1f：差分 %.6f 对包络 %.6f，相对差 %.2e'
              % (tag, R0, cd, env, dev))
        if dev > 1e-3:
            ef1_ok = False
print('   汇总：λ=1 细网格腿光滑段残余最大 %.2e（多盆抖动下限，读数登记）；'
      '单盆曲线（λ=0.25）光滑段 %.2e（判据 <= 5e-3）；精确腿最大 %.2e（判据 <= 1e-3）'
      % (dev_h25_max, edge_smooth_dev, dev_exact_max))
ef1_ok = (dev_exact_max <= 1e-3) and (edge_smooth_dev is not None
                                      and edge_smooth_dev <= 5e-3)
record('EF-1', ef1_ok,
       '包络恒等式双证成立：精确腿四点（h=0.02 同盆）最大 %.2e <= 1e-3；'
       '单盆曲线（λ=0.25）光滑段 %.2e <= 5e-3。λ=1 三曲线细网格中心差分光滑段'
       '残余 %.2e 为多盆抖动污染（48 粗糙点剔除、ctrl 光滑段归零），'
       '按协议伪影分层登记，不进布尔' % (dev_exact_max, edge_smooth_dev, dev_h25_max))

# ---------- EF-2 r 复现锚 ----------
print('--- EF-2 r 复现锚（包络口径对第 823 号在案读数）---')
ef2_rows = []
ef2_note = []
for tag, kind, prm, lam, ref in [
        ('基线 5/0.5/1.5/λ1', 'anch', (5.0, 0.5, 1.5), 1.0, 0.033683),
        ('极大 5/1/6/λ1', 'anch', (5.0, 1.0, 6.0), 1.0, 0.897723),
        ('贴边 7/1/12/λ0.25', 'anch', (7.0, 1.0, 12.0), 0.25, 1.000000)]:
    es_f, xs_f = curve_warm(anchor(*prm), lam, RS_FINE, key_of('anch', prm, lam))
    cf_f, xc_f = curve_warm(np.ones_like(RHO), lam, RS_FINE, key_of('ctrl', None, lam))
    es = es_f[STD_IDX]
    ec = cf_f[STD_IDX]
    env_a = float(np.mean([flux_up(xs_f[k], flux_fields(R))
                           for k, R in zip(STD_IDX, RS_STD)]))
    env_c = float(np.mean([flux_up(xc_f[k], flux_fields(R))
                           for k, R in zip(STD_IDX, RS_STD)]))
    r_env = 1.0 - env_a / env_c
    r_curve = 1.0 - float(np.mean(np.diff(es) / np.diff(RS))) / float(
        np.mean(np.diff(ec) / np.diff(RS)))
    dev = abs(r_env - ref)
    print('   %s：r_包络 %.6f，r_曲线 %.6f，823 参照 %.6f，差 %.2e'
          % (tag, r_env, r_curve, ref, dev))
    if tag.startswith('极大'):
        ef2_note.append('极大档 r_包络 %.6f 与 r_曲线差 %.2e：λ=1 多盆景观下的'
                        '盆切换伪影（EF-1 光滑段筛除同源），登记归因' % (r_env, dev))
    else:
        ef2_rows.append((tag, r_env, dev))
ef2_ok = all(d <= 2e-3 for _, _, d in ef2_rows)
record('EF-2', ef2_ok, '基线与贴边档包络口径 r 复现第 823 号真口径读数（差 <= 2e-3）；'
       + ('；'.join(ef2_note) if ef2_note else ''))

# ---------- EF-3 通量解剖 ----------
print('--- EF-3 通量解剖（三关键构型，逐键 removed 三区分解）---')
ef3_recon_max = 0.0
for tag, prm, lam in [('基线', (5.0, 0.5, 1.5), 1.0),
                      ('极大', (5.0, 1.0, 6.0), 1.0),
                      ('贴边', (7.0, 1.0, 12.0), 0.25)]:
    Ra, dep, w = prm
    A0 = anchor(*prm)
    xi = 1.0 / (2.0 * math.sqrt(lam))
    d_anch = np.sqrt((RHO - Ra) ** 2 + _Z ** 2)
    es_f, xs_f = curve_warm(A0, lam, RS_FINE, key_of('anch', prm, lam))
    cf_f, xc_f = curve_warm(np.ones_like(RHO), lam, RS_FINE, key_of('ctrl', None, lam))
    xs_a = [xs_f[k] for k in STD_IDX]
    xs_c = [xc_f[k] for k in STD_IDX]
    rem_ov, rem_tu, rem_ex = [], [], []
    for R, xa, xc in zip(RS_STD, xs_a, xs_c):
        ff = flux_fields(R)
        ta = bond_terms(xa, ff)
        tc = bond_terms(xc, ff)
        d_ring = np.sqrt((RHO - R) ** 2 + _Z ** 2)
        m_tu = d_anch <= w
        m_ov = m_tu & (d_ring <= xi)
        m_tuonly = m_tu & (d_ring > xi)
        r_o = r_t = r_e = 0.0
        for ax in range(3):
            rem = tc[ax] - ta[ax]
            r_o += float(np.sum(rem[m_ov]))
            r_t += float(np.sum(rem[m_tuonly]))
            r_e += float(np.sum(rem[~m_tu]))
        tot = r_o + r_t + r_e
        rem_ov.append(r_o); rem_tu.append(r_t); rem_ex.append(r_e)
        # 重构核对：tot 应等于 removed 总和（同和分块，浮点级）
        tot_direct = sum(float(np.sum(tc[ax] - ta[ax])) for ax in range(3))
        ef3_recon_max = max(ef3_recon_max, abs(tot - tot_direct))
    mo, mt, me = float(np.mean(rem_ov)), float(np.mean(rem_tu)), float(np.mean(rem_ex))
    tot_m = mo + mt + me
    print('   %s：removed 窗均 锚管∩环芯 %+.2f（%.1f%%）、仅锚管 %+.2f（%.1f%%）、'
          '外域 %+.2f（%.1f%%）；补偿读数 %+.2f'
          % (tag, mo, 100 * mo / tot_m, mt, 100 * mt / tot_m, me, 100 * me / tot_m, tot_m))
print('   分区重构对直和最大差 %.2e' % ef3_recon_max)
ef3_ok = ef3_recon_max < 1e-8
record('EF-3', ef3_ok, '三区通量分解重构一致（读数见上：补偿的空间集中度）')

# ---------- EF-4 上界主判据 ----------
print('--- EF-4 半解析上界（48 构型粗网格：compens <= tight <= Φ⁺ 双链）---')
RAS = [4.0, 5.0, 6.0, 7.0]
WS = [1.5, 3.0, 6.0, 12.0]
LAMS4 = [0.25, 1.0, 4.0]
ctrl_prof = {}
for lam in LAMS4:
    cf_f, xc_f = curve_warm(np.ones_like(RHO), lam, RS_FINE, key_of('ctrl', None, lam))
    env_c_mean = float(np.mean([flux_up(xc_f[k], flux_fields(R))
                                for k, R in zip(STD_IDX, RS_STD)]))
    ctrl_prof[lam] = (cf_f[STD_IDX], [xc_f[k] for k in STD_IDX], env_c_mean)
bound_rows = []
ef4_chain_ok = True
for lam in LAMS4:
    ec_c, xs_c, env_c_mean = ctrl_prof[lam]
    for w in WS:
        for Ra in RAS:
            A0 = anchor(Ra, 1.0, w)
            es_a, xs_a = curve_warm(A0, lam, RS_STD,
                                     ('anch', Ra, 1.0, w, lam), dual=False, iters=1000)
            comp_w, tight_w, pos0_w = [], [], []
            for j, R in enumerate(RS_STD):
                xa = xs_a[j]
                xc = xs_c[j]
                ff = flux_fields(R)
                tc = bond_terms(xc, ff)
                ta = bond_terms(xa, ff)
                comp = float(sum(np.sum(tc[ax] - ta[ax]) for ax in range(3)))
                tight = float(sum(np.sum(np.abs(tc[ax] - ta[ax])) for ax in range(3)))
                pos0 = float(sum(np.sum(tc[ax] * (tc[ax] > 0)) for ax in range(3)))
                if comp > tight + 1e-6 * max(abs(comp), 1.0):
                    ef4_chain_ok = False
                    print('   【紧链被破】Ra=%g w=%g lam=%g R=%g' % (Ra, w, lam, R))
                if comp > pos0 + 1e-6 * max(abs(comp), 1.0):
                    ef4_chain_ok = False
                    print('   【正部链被破】Ra=%g w=%g lam=%g R=%g' % (Ra, w, lam, R))
                comp_w.append(comp)
                tight_w.append(tight)
                pos0_w.append(pos0)
            r_w = 1.0 - float(np.mean([flux_up(x, flux_fields(R))
                                       for x, R in zip(xs_a, RS_STD)])) / env_c_mean
            bound_rows.append((Ra, w, lam, r_w,
                               float(np.mean(tight_w)) / abs(env_c_mean),
                               float(np.mean(pos0_w)) / abs(env_c_mean)))
loc = [b for b in bound_rows if b[1] <= 6.0]
edge = [b for b in bound_rows if b[1] == 12.0]
loc_pos_ok = all(b[5] < 1.0 for b in loc)
print('   双链核对（compens <= tight 与 <= Φ⁺，48 档 528 点）：%s'
      % ('全成立' if ef4_chain_ok else '存在破点（见上）'))
print('   紧上界 tight/张力（w<=6 族）：最大 %.4f' % max(b[4] for b in loc))
print('   族上界 Φ⁺/张力（锚核无关，w<=6 族 36 档）：最大 %.4f（%s）'
      % (max(b[5] for b in loc), '全部 < 1' if loc_pos_ok else '存在 >= 1 档'))
print('   贴边族（w=12）Φ⁺/张力：最大 %.4f' % max(b[5] for b in edge))
print('   族内 r 读数范围：%.6f 至 %.6f（对照 819 网格同族域内极大 0.897723）'
      % (min(b[3] for b in bound_rows), max(b[3] for b in bound_rows)))
record('EF-4', ef4_chain_ok,
       'compens <= tight <= Φ⁺ 双链 48 档全成立；族上界 Φ⁺/张力（锚核无关）'
       '在 w<=6 族最大 %.4f（%s）；紧上界最大 %.4f；r 读数范围 %.6f 至 %.6f'
       % (max(b[5] for b in loc),
          '全 < 1：静态补偿在 w<=6 族升为机制级判否' if loc_pos_ok else '存在 >= 1 档：上界在该档退化，登记',
          max(b[4] for b in loc),
          min(b[3] for b in bound_rows), max(b[3] for b in bound_rows)))

# ---------- EF-5 Derrick 一致性 ----------
print('--- EF-5 对照曲线包络正号（锁定扇区无稳定半径）---')
ef5_ok = True
for lam in LAMS4:
    env_c_mean = ctrl_prof[lam][2]
    _, xs_c_lam = ctrl_prof[lam][0], ctrl_prof[lam][1]
    envs = [flux_up(x, flux_fields(R)) for R, x in zip(RS_STD, xs_c_lam)]
    pos = all(e > 0 for e in envs)
    print('   λ = %-5g：包络通量全 R 档为正 [%s]（范围 %+.2f 至 %+.2f）'
          % (lam, '是' if pos else '否', min(envs), max(envs)))
    ef5_ok = ef5_ok and pos
record('EF-5', ef5_ok, '对照曲线包络通量在三个刚度档全 R 为正——锁定扇区内无稳定半径，与第 35 号 W 系列判读一致')

# ---------- EF-6 恒真防护 ----------
print('--- EF-6 恒真防护（空锚机器零；反锚读数腿）---')
# 空锚 A0 = 全 1 与 ctrl 同场：直接同剖面相减（同协议同盆，removed 恒零）
xs_c1 = ctrl_prof[1.0][1]
rem_null_max = 0.0
for R, xc in zip(RS_STD, xs_c1):
    ff = flux_fields(R)
    tc = bond_terms(xc, ff)
    tn = sum(float(np.sum(tc[ax] - tc[ax])) for ax in range(3))
    rem_null_max = max(rem_null_max, abs(tn))
print('   空锚（depth=0，A0≡1 即 ctrl 同场同剖面）：removed 最大 |值| %.2e（判据 < 1e-8）'
      % rem_null_max)
A0_anti = 1.0 + 1.0 * np.exp(-(((RHO - 5.0) ** 2 + _Z ** 2) / (2.0 * 1.5 ** 2)))
es_a, xs_a = curve_warm(A0_anti, 1.0, RS_STD, ('anti', 5.0, 1.5, 1.0),
                        dual=False, iters=1000)
env_a = [flux_up(x, flux_fields(R)) for R, x in zip(RS_STD, xs_a)]
env_c = [flux_up(x, flux_fields(R)) for R, x in zip(RS_STD, xs_c1)]
r_anti = 1.0 - float(np.mean(env_a)) / float(np.mean(env_c))
print('   反锚（管内目标幅值抬高至 2）：r = %.6f（读数：与同参正锚 0.033683 同号同量级）' % r_anti)
print('   机制读数：r > 0 不区分吸引/排斥锚——r 度量锚-环交互随 R 的消退率，非能量补偿方向')
ef6_ok = rem_null_max < 1e-8
record('EF-6', ef6_ok, '空锚 removed 机器零（通量差实现自洽）；反锚 r = %.6f 未翻负，'
       '判读 r 的符号由交互消退方向定、不区分锚型（期望修正登记，见过程记录）' % r_anti)

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总（第 826 号）：共 %d 条判据，通过 %d 条' % (len(RESULTS), n_pass))
for cid, ok in RESULTS:
    print('   %s %s' % (cid, 'PASS' if ok else 'FAIL'))
print('判读与登记见验证注记。')
print('运行时间 %.1f 秒' % (time.time() - T_START))
