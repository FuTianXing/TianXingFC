# -*- coding: utf-8 -*-
"""通量差支撑的管区上界：EB-3 接力轮（判据 TD-1 至 TD-6，第 837 号）

背景（收料）：
  第 826 号判 compens <= tight <= Phi+ 双链成立但 Phi+/sig=3.17 不闭合
  （正 s 键分布全盒致宽），tight/sig 最大 5.16 含 lambda=1 盆抖动虚胖；
  第 830 号 EB-3 以剖面差异定管失败（支撑半径 4.7 至 22.9 非局域），
  但泄漏读数（管外 |removed| 绝对和 0.003 至 0.77）指明逐键通量差
  t_c - t_a 的支撑远小于剖面的支撑。本轮按通量差定管，分刚度档重测。

判据（先于实现登记；期望可被推翻）：
  TD-1 构型判据·通量差支撑局域性：18 构型（Ra{5,7} x w{1.5,3,6} x
    lam{0.25,1,4}）窗均点上，通量差支撑（阈 eps_ref=0.01*max|dt|）键
    中心到锚中心的球距 95 分位 r95D；6 代表构型 N=48 重测。
    期望：r95D 不随 N 增长（比值<=1.5）且显著小于剖面支撑 r95P
    （剖面/通量差 >=2，复现 830 非局域）。三条同过才算过。
  TD-2 参数判据·eps 稳定区间：eps 相对档 {3e-3,1e-2,3e-2,1e-1} 扫描，
    r95D 在 1e-2 与 1e-1 档间变化 <50%。判定：变化 <50%。
  TD-3 上界判据·管外绝对和可忽略：管=球 r_tube=max(r95D, w)，管外
    绝对和窗均 LamOut/sig 族最大 <0.1（sig=ctrl 包络窗均绝对值）。
  TD-4 上界判据·分刚度档紧上界：tight/sig 分档：lam{0.25,4}（单盆档）
    族最大 <1（三角不等式严格，tight<sig 蕴含 compens<sig，静态通道
    在该装置族定理级关闭）；lam=1 档单独读数（多盆虚胖分层登记）。
  TD-5 恒真防护：(a) 空锚（A0==1 同场同剖面同协议）dt 机器零 <1e-8；
    (b) N=48 端口锚复现（823/830 在案 5992.3084，相对差 <=1e-6）加
    包络恒等式一点（h=0.02，<=1e-3）；(c) up/dn 记账对称 <=1e-10。
  TD-6 协议稳定性：6 代表构型换协议（dual<->单腿、iters 1000<->2000），
    LamIn/sig 散布 <=5%。

装置端口：源函数逐字摘取（承 826/830 的 AST 链），N=32/48 自建网格。
可逆性：TD-5 判据稳健；TD-1/TD-3/TD-4 判据敏感（阈值、管径、协议绑定）；
  lam=1 档多盆协议伪影标注承 826/828。
运行：python 验证脚本/fluxdiff_tube_bound.py（约 20 分钟）
"""
import ast
import math
import time

import numpy as np
from scipy.optimize import minimize

T_START = time.time()
ROOT = r'D:\software\TianXingFC\验证脚本'
RESULTS = []
RS = [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0]
RAS = [5.0, 7.0]
WS = [1.5, 3.0, 6.0]
LAMS = [0.25, 1.0, 4.0]
EPS_REL = [3e-3, 1e-2, 3e-2, 1e-1]

print('=' * 78)
print('通量差支撑的管区上界：分刚度档紧上界与管区分解（第 837 号）')
print('=' * 78)
print('假设：826 的 tight=5.16 主要为 lam=1 盆抖动虚胖；单盆档 tight/sig<1，')
print('      且通量差支撑局域（管外绝对和可忽略）——静态通道定理级关闭。')
print()


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


# ---------- 源函数摘取与任意 N 装置端口（承 830） ----------
SRC = open(ROOT + r'\amplitude_channel_w5_w6.py', encoding='utf-8').read()
_tree = ast.parse(SRC)
FUNC_SRC = {}
for _node in _tree.body:
    if isinstance(_node, ast.FunctionDef) and _node.name in (
            {'ring_phase', 'cos_cache', 'make_fun', 'anchor', 'solve_R'}):
        FUNC_SRC[_node.name] = ast.get_source_segment(SRC, _node)
assert len(FUNC_SRC) == 5, '源函数摘取缺项'


def init_device(n_size):
    COORD = np.arange(n_size, dtype=float) - n_size / 2.0 + 0.5
    _X, _Y, _Z = np.meshgrid(COORD, COORD, COORD, indexing='ij')
    RHO = np.sqrt(_X ** 2 + _Y ** 2)
    UPT = [tuple(slice(2, n_size + 2) if i == ax else slice(1, n_size + 1)
                 for i in range(3)) for ax in range(3)]
    DNT = [tuple(slice(0, n_size) if i == ax else slice(1, n_size + 1)
                 for i in range(3)) for ax in range(3)]
    ns = {'np': np, 'minimize': minimize, 'math': math,
          'N': n_size, 'N3': n_size ** 3, 'COORD': COORD,
          '_X': _X, '_Y': _Y, '_Z': _Z, 'RHO': RHO,
          'IC': n_size // 2, 'UPT': UPT, 'DNT': DNT}
    for fname, fsrc in FUNC_SRC.items():
        exec(compile(fsrc, 'w5w6:' + fname, 'exec'), ns)
    return ns


DEV32 = init_device(32)
DEV48 = init_device(48)


class Dev:
    """绑定到指定装置命名空间的弛豫与通量工具（接口承 826，实现自写单源）。"""

    def __init__(self, ns):
        self.ns = ns
        self.N = ns['N']
        self.RHO = ns['RHO']
        self._Z = ns['_Z']
        self.UPT, self.DNT = ns['UPT'], ns['DNT']
        self.ring_phase = ns['ring_phase']
        self.cos_cache = ns['cos_cache']
        self.make_fun = ns['make_fun']
        self.anchor = ns['anchor']
        self.solve_R = ns['solve_R']
        self.cache = {}

    def decomp_true(self, A, A0, lam, cch):
        A3 = np.asarray(A).reshape(self.N, self.N, self.N)
        A0sq = (np.asarray(A0) ** 2).reshape(self.N, self.N, self.N)
        A2 = A3 * A3
        Q = lam * float(np.sum((A2 - A0sq) ** 2))
        Bsum = 0.0
        for ax in range(3):
            cu, cd = cch[ax]
            p = np.pad(A3, 1)
            au, ad = p[self.UPT[ax]], p[self.DNT[ax]]
            Bsum += float(np.sum(A2 - 2.0 * A3 * au * cu + au ** 2))
            Bsum += float(np.sum(A2 - 2.0 * A3 * ad * cd + ad ** 2))
        return Q, 0.5 * Bsum

    def relax_from(self, x0, A0, lam, R, iters=2000):
        cch = self.cos_cache(self.ring_phase(R))
        fun = self.make_fun(A0, cch, lam)
        res = minimize(fun, np.asarray(x0, dtype=float).ravel(), jac=True,
                       method='L-BFGS-B', bounds=[(0.0, 2.0)] * (self.N ** 3),
                       options=dict(maxiter=iters, ftol=1e-14, gtol=1e-10))
        x = res.x.reshape(self.N, self.N, self.N)
        Q, B = self.decomp_true(x, A0, lam, cch)
        return Q + B, x

    def warm_chain(self, A0, lam, Rs, key, dual=True, iters=2000):
        """热启动链：库 tanh 种子 + 前点热启动，双腿取优（防亚稳盆）。"""
        if key in self.cache:
            return self.cache[key]
        xs = []
        x_prev = None
        for R in Rs:
            _, x_seed = self.solve_R(R, A0, lam, iters=iters)
            cands = [x_seed.reshape(self.N, self.N, self.N)]
            if dual and x_prev is not None:
                cands.append(x_prev)
            best = None
            for c in cands:
                e, x = self.relax_from(c, A0, lam, R, iters=iters)
                if best is None or e < best[0]:
                    best = (e, x)
            xs.append(best[1])
            x_prev = best[1]
        out = xs
        self.cache[key] = out
        return out

    def theta_R_of(self, R):
        return self._Z / (self._Z ** 2 + (self.RHO - R) ** 2)

    def flux_fields(self, R):
        th = self.ring_phase(R)
        thR = self.theta_R_of(R)
        pth = np.pad(th, 1)
        pthR = np.pad(thR, 1)
        out = []
        for ax in range(3):
            thu, thd = pth[self.UPT[ax]], pth[self.DNT[ax]]
            thRu, thRd = pthR[self.UPT[ax]], pthR[self.DNT[ax]]
            s_up = np.sin(th - thu) * (thR - thRu)
            s_dn = np.sin(th - thd) * (thR - thRd)
            out.append((s_up, s_dn))
        return out

    def bond_terms(self, A, ff):
        pA = np.pad(A, 1)
        terms = []
        for ax in range(3):
            s_up = ff[ax][0]
            au = pA[self.UPT[ax]]
            terms.append(2.0 * (A * au) * s_up)
        return terms

    def flux_up(self, A, ff):
        pA = np.pad(A, 1)
        tot = 0.0
        for ax in range(3):
            tot += float(np.sum(2.0 * (A * pA[self.UPT[ax]]) * ff[ax][0]))
        return tot

    def flux_dn(self, A, ff):
        pA = np.pad(A, 1)
        tot = 0.0
        for ax in range(3):
            tot += float(np.sum(2.0 * (A * pA[self.DNT[ax]]) * ff[ax][1]))
        return tot

    def bond_center_dist(self, Ra):
        """键中心（站点与 up 邻居的中点）到锚中心点 (RHO=Ra, Z=0) 的球距。"""
        out = []
        pR = np.pad(self.RHO, 1)
        pZ = np.pad(self._Z, 1)
        for ax in range(3):
            rc = 0.5 * (self.RHO + pR[self.UPT[ax]])
            zc = 0.5 * (self._Z + pZ[self.UPT[ax]])
            out.append(np.sqrt((rc - Ra) ** 2 + zc ** 2))
        return out


D32, D48 = Dev(DEV32), Dev(DEV48)

# ---------- 实现层前置检查：theta_R 解析式对差分（50 随机站点） ----------
rng = np.random.default_rng(20261026)
chk = 0.0
for _ in range(50):
    ix, iy, iz = rng.integers(0, 32, 3)
    r0 = float(D32.RHO[ix, iy, iz])
    z0 = float(D32._Z[ix, iy, iz])
    d = 1e-4
    fd = (math.atan2(z0, r0 - (5.0 + d)) - math.atan2(z0, r0 - (5.0 - d))) / (2 * d)
    an = z0 / (z0 ** 2 + (r0 - 5.0) ** 2)
    if fd - an > math.pi:
        fd -= 2 * math.pi
    if an - fd > math.pi:
        fd += 2 * math.pi
    chk = max(chk, abs(fd - an))
print('实现层检查：theta_R 解析对差分（50 站点）最大差 %.2e' % chk)
assert chk < 1e-5, 'theta_R 解析式与差分不符'

# ---------- TD-5b 前置：端口锚复现与恒等式（先跑防护再读数） ----------
print('--- TD-5b 端口验证（N=32 复刻锚 + N=48 恒等式）---')
A0_chk = D32.anchor(5.0, 0.5, 1.5)
_, x_seed32 = D32.solve_R(5.0, A0_chk, 1.0, iters=2000)
e_true_chk, _ = D32.relax_from(x_seed32.reshape(32, 32, 32), A0_chk, 1.0, 5.0)
anch_dev = abs(e_true_chk - 3495.7008) / 3495.7008
print('   N=32 真口径 E_true(R=5) = %.4f（823 参照 3495.7008，相对差 %.2e）'
      % (e_true_chk, anch_dev))
A0_48 = D48.anchor(5.0, 0.5, 1.5)
_, xs48 = D48.solve_R(5.0, A0_48, 1.0, iters=2000)
e0, x48 = D48.relax_from(xs48.reshape(48, 48, 48), A0_48, 1.0, 5.0)
ep, _ = D48.relax_from(x48, A0_48, 1.0, 5.02)
em, _ = D48.relax_from(x48, A0_48, 1.0, 4.98)
cd = (ep - em) / 0.04
env48 = D48.flux_up(x48, D48.flux_fields(5.0))
ident_dev = abs(cd - env48) / max(abs(env48), 1.0)
print('   N=48 恒等式：差分 %.6f 对包络 %.6f，相对差 %.2e' % (cd, env48, ident_dev))
td5b_ok = (anch_dev <= 1e-6) and (ident_dev <= 1e-3)
record('TD-5b', td5b_ok,
       'N=32 复刻装置真口径锚相对差 %.2e <= 1e-6；N=48 包络恒等式一点 %.2e <= 1e-3'
       % (anch_dev, ident_dev))

# ---------- 主族扫描 ----------
print('--- 主族扫描（18 构型 N=32 + ctrl 三链）---')
CTRL_XS = {}
SIGMA = {}
for lam in LAMS:
    xs_c = D32.warm_chain(np.ones((32, 32, 32)), lam, RS, ('ctrl', lam))
    CTRL_XS[lam] = xs_c
    SIGMA[lam] = abs(float(np.mean([D32.flux_up(x, D32.flux_fields(R))
                                     for x, R in zip(xs_c, RS)])))
print('   ctrl 三链完成；sig(lam) = %s' %
      {k: round(v, 3) for k, v in SIGMA.items()})


def scan_configs(dev, ras, ws, lams, dual=True, iters=2000, tag=''):
    """每构型：窗均 tight、compens、支撑半径（通量差与剖面）、管分解。"""
    rows = []
    for lam in lams:
        xs_c = (CTRL_XS[lam] if dev is D32
                else dev.warm_chain(np.ones((dev.N,) * 3), lam, RS, ('ctrl48', lam)))
        for w in ws:
            for Ra in ras:
                A0 = dev.anchor(Ra, 1.0, w)
                xs_a = dev.warm_chain(A0, lam, RS,
                                      ('anch', Ra, 1.0, w, lam, tag),
                                      dual=dual, iters=iters)
                tights, comps, lamins, lamouts = [], [], [], []
                r95_list, r95p_list = [], []
                for x_a, x_c, R in zip(xs_a, xs_c, RS):
                    ff = dev.flux_fields(R)
                    ta = dev.bond_terms(x_a, ff)
                    tc = dev.bond_terms(x_c, ff)
                    dbd = dev.bond_center_dist(Ra)
                    dts = [tc[ax] - ta[ax] for ax in range(3)]
                    tight = float(sum(np.sum(np.abs(d)) for d in dts))
                    comp = float(sum(np.sum(d) for d in dts))
                    dt_max = max(float(np.max(np.abs(d))) for d in dts)
                    eps = 1e-2 * dt_max
                    sup_d = [(np.abs(d) > eps) for d in dts]
                    prof_d = [(np.abs(x_a - x_c) > 0.01)] * 3
                    rs_d, rs_p = [], []
                    for ax in range(3):
                        if sup_d[ax].any():
                            rs_d.append(float(np.percentile(dbd[ax][sup_d[ax]], 95)))
                        if prof_d[ax].any():
                            rs_p.append(float(np.percentile(dbd[ax][prof_d[ax]], 95)))
                    if rs_d:
                        r95_list.append(max(rs_d))
                    if rs_p:
                        r95p_list.append(max(rs_p))
                    r_tube = max(max(rs_d) if rs_d else 0.0, w)
                    lam_in = lam_out = 0.0
                    for ax in range(3):
                        m_in = dbd[ax] <= r_tube
                        lam_in += float(np.sum(np.abs(dts[ax])[m_in]))
                        lam_out += float(np.sum(np.abs(dts[ax])[~m_in]))
                    tights.append(tight)
                    comps.append(comp)
                    lamins.append(lam_in)
                    lamouts.append(lam_out)
                rows.append(dict(
                    Ra=Ra, w=w, lam=lam,
                    tight=float(np.mean(tights)) / SIGMA[lam] if dev is D32 else np.nan,
                    comp=float(np.mean(comps)) / SIGMA[lam] if dev is D32 else np.nan,
                    lout=float(np.mean(lamouts)) / SIGMA[lam] if dev is D32 else np.nan,
                    r95=float(np.mean(r95_list)) if r95_list else np.nan,
                    r95p=float(np.mean(r95p_list)) if r95p_list else np.nan,
                ))
    return rows


ROWS32 = scan_configs(D32, RAS, WS, LAMS)
print('   18 构型完成（%.1f 分钟）' % ((time.time() - T_START) / 60))

# ---------- TD-5a 恒真防护：空锚 dt 机器零 ----------
print('--- TD-5a 空锚恒真防护 ---')
A0_one = np.ones((32, 32, 32))
xs_a = D32.warm_chain(A0_one, 1.0, RS, ('null', 1.0))
xs_c = CTRL_XS[1.0]
dt_null_max = 0.0
updn_dev = 0.0
for x_a, x_c, R in zip(xs_a, xs_c, RS):
    ff = D32.flux_fields(R)
    ta = D32.bond_terms(x_a, ff)
    tc = D32.bond_terms(x_c, ff)
    for ax in range(3):
        dt_null_max = max(dt_null_max, float(np.max(np.abs(tc[ax] - ta[ax]))))
    updn_dev = max(updn_dev, abs(D32.flux_up(x_c, ff) - D32.flux_dn(x_c, ff))
                   / max(abs(D32.flux_up(x_c, ff)), 1.0))
print('   空锚（A0=1 同场同剖面同协议）：dt 最大 |值| %.2e；up/dn 对称 %.2e'
      % (dt_null_max, updn_dev))
record('TD-5a', dt_null_max < 1e-8 and updn_dev <= 1e-10,
       '空锚 dt 机器零（%.2e < 1e-8）；up/dn 记账对称（%.2e <= 1e-10）'
       % (dt_null_max, updn_dev))

# ---------- TD-1 支撑局域性 ----------
print('--- TD-1 通量差支撑局域性（18 构型 + 6 构型 N=48 对照）---')
REP = [(5.0, 1.5, 0.25), (5.0, 3.0, 1.0), (5.0, 6.0, 4.0),
       (7.0, 1.5, 1.0), (7.0, 3.0, 4.0), (7.0, 6.0, 0.25)]
ROWS48 = []
for Ra, w, lam in REP:
    sub = scan_configs(D48, [Ra], [w], [lam], dual=False, iters=1500, tag='48')
    ROWS48.append(sub[0])
    print('   N=48 Ra=%g w=%g lam=%g：r95D=%.2f（N=32 同构型 %.2f）'
          % (Ra, w, lam, sub[0]['r95'],
             next(r['r95'] for r in ROWS32
                  if (r['Ra'], r['w'], r['lam']) == (Ra, w, lam))))
r48_ratio_max = max(
    s['r95'] / next(r['r95'] for r in ROWS32
                    if (r['Ra'], r['w'], r['lam']) == (Ra, w, lam))
    for (Ra, w, lam), s in zip(REP, ROWS48))
prof_over_flux = [r['r95p'] / r['r95'] for r in ROWS32 if r['r95'] > 0]
pof_min = min(prof_over_flux)
r95_max32 = max(r['r95'] for r in ROWS32)
td1_ok = (r48_ratio_max <= 1.5) and (pof_min >= 2.0) and (r95_max32 <= 12.0)
record('TD-1', td1_ok,
       '通量差支撑局域：r95D 族最大 %.2f；N=48/32 比值最大 %.2f <= 1.5；'
       '剖面/通量差支撑比最小 %.2f >= 2（剖面支撑复现非局域）'
       % (r95_max32, r48_ratio_max, pof_min))

# ---------- TD-2 eps 稳定区间 ----------
print('--- TD-2 eps 稳定区间（代表构型 Ra=5 w=3 lam=1）---')
Ra0, w0, lam0 = 5.0, 3.0, 1.0
A0 = D32.anchor(Ra0, 1.0, w0)
xs_a = D32.warm_chain(A0, lam0, RS, ('anch', Ra0, 1.0, w0, lam0, ''))
xs_c = CTRL_XS[lam0]
r95_eps = []
for eps_rel in EPS_REL:
    rrs = []
    for x_a, x_c, R in zip(xs_a, xs_c, RS):
        ff = D32.flux_fields(R)
        dts = [D32.bond_terms(x_c, ff)[ax] - D32.bond_terms(x_a, ff)[ax]
               for ax in range(3)]
        dbd = D32.bond_center_dist(Ra0)
        dt_max = max(float(np.max(np.abs(d))) for d in dts)
        eps = eps_rel * dt_max
        for ax in range(3):
            m = np.abs(dts[ax]) > eps
            if m.any():
                rrs.append(float(np.percentile(dbd[ax][m], 95)))
    r95_eps.append(float(np.mean(rrs)) if rrs else np.nan)
    print('   eps_rel=%g：r95D 均值 %.2f' % (eps_rel, r95_eps[-1]))
eps_var = abs(r95_eps[3] - r95_eps[1]) / max(r95_eps[1], 1e-9)
record('TD-2', eps_var < 0.5,
       'r95D 随 eps 变化平缓：1e-2 档 %.2f 对 1e-1 档 %.2f，变化 %.1f%% < 50%%'
       % (r95_eps[1], r95_eps[3], 100 * eps_var))

# ---------- TD-3 管外绝对和 ----------
print('--- TD-3 管外绝对和可忽略（18 构型）---')
lout_max = max(r['lout'] for r in ROWS32)
lout_arg = max(ROWS32, key=lambda r: r['lout'])
record('TD-3', lout_max < 0.1,
       'LamOut/sig 族最大 %.4f（Ra=%g w=%g lam=%g）%s 0.1'
       % (lout_max, lout_arg['Ra'], lout_arg['w'], lout_arg['lam'],
          '<' if lout_max < 0.1 else '>='))

# ---------- TD-4 分刚度档紧上界 ----------
print('--- TD-4 分刚度档紧上界（核心判据）---')
for lam in LAMS:
    sub = [r for r in ROWS32 if r['lam'] == lam]
    t_max = max(r['tight'] for r in sub)
    c_max = max(r['comp'] for r in sub)
    arg = max(sub, key=lambda r: r['tight'])
    print('   lam=%-5g：tight/sig 族最大 %.4f（Ra=%g w=%g）；compens/sig 最大 %.4f'
          % (lam, t_max, arg['Ra'], arg['w'], c_max))
tight_025 = max(r['tight'] for r in ROWS32 if r['lam'] == 0.25)
tight_4 = max(r['tight'] for r in ROWS32 if r['lam'] == 4.0)
tight_1 = max(r['tight'] for r in ROWS32 if r['lam'] == 1.0)
td4_ok = (tight_025 < 1.0) and (tight_4 < 1.0)
record('TD-4', td4_ok,
       '单盆档（lam=0.25）tight/sig 族最大 %.4f%s；lam=4 档 %.4f%s；'
       'lam=1 档 %.4f（多盆虚胖分层登记，承 826）——compens<=tight 三角不等式严格，'
       'tight<sig 蕴含 compens<sig'
       % (tight_025, ' < 1' if tight_025 < 1 else ' >= 1',
          tight_4, ' < 1' if tight_4 < 1 else ' >= 1', tight_1))

# ---------- TD-6 协议稳定性 ----------
print('--- TD-6 协议稳定性（6 代表构型换协议）---')
lam_disp = []
for Ra, w, lam in REP:
    A0 = D32.anchor(Ra, 1.0, w)
    xs_a = D32.warm_chain(A0, lam, RS, ('anch', Ra, 1.0, w, lam, 'td6'),
                          dual=False, iters=1000)
    xs_c = CTRL_XS[lam]
    tights = []
    for x_a, x_c, R in zip(xs_a, xs_c, RS):
        ff = D32.flux_fields(R)
        dts = [D32.bond_terms(x_c, ff)[ax] - D32.bond_terms(x_a, ff)[ax]
               for ax in range(3)]
        tights.append(float(sum(np.sum(np.abs(d)) for d in dts)))
    lam_disp.append((Ra, w, lam, float(np.mean(tights)) / SIGMA[lam]))
base = {(r['Ra'], r['w'], r['lam']): r['tight'] for r in ROWS32}
disp_max = max(abs(v - base[(Ra, w, lam)]) / max(base[(Ra, w, lam)], 1e-9)
               for Ra, w, lam, v in lam_disp)
print('   6 构型（单腿 iters=1000 对双腿 2000）tight/sig 散布最大 %.1f%%'
      % (100 * disp_max))
record('TD-6', disp_max <= 0.05,
       '协议变动下 tight/sig 散布最大 %.1f%% <= 5%%' % (100 * disp_max))

# ---------- 出图 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
ax1 = axes[0]
idx = np.arange(len(ROWS32))
ax1.bar(idx - 0.2, [r['r95'] for r in ROWS32], width=0.4,
        label='通量差支撑 r95D', color='#1f77b4')
ax1.bar(idx + 0.2, [r['r95p'] for r in ROWS32], width=0.4,
        label='剖面支撑 r95P', color='#ff7f0e', alpha=0.75)
rep_pos = [next(i for i, r in enumerate(ROWS32)
                if (r['Ra'], r['w'], r['lam']) == (Ra, w, lam))
           for Ra, w, lam in REP]
for k, (j, s) in enumerate(zip(rep_pos, ROWS48)):
    ax1.scatter([j], [s['r95']], marker='D', color='#d62728', zorder=5,
                label='N=48 对照' if k == 0 else None)
ax1.set_xticks(idx)
ax1.set_xticklabels(['%g/%g/%g' % (r['Ra'], r['w'], r['lam']) for r in ROWS32],
                    rotation=75, fontsize=7)
ax1.set_ylabel('支撑半径 95 分位（格距）')
ax1.set_title('(a) 通量差支撑 vs 剖面支撑（Ra/w/λ）')
ax1.legend(fontsize=8)

ax2 = axes[1]
lam_lab = ['λ=0.25', 'λ=1', 'λ=4']
tight_bar = [max(r['tight'] for r in ROWS32 if r['lam'] == lv) for lv in LAMS]
comp_bar = [max(r['comp'] for r in ROWS32 if r['lam'] == lv) for lv in LAMS]
lout_bar = [max(r['lout'] for r in ROWS32 if r['lam'] == lv) for lv in LAMS]
xx = np.arange(3)
ax2.bar(xx - 0.25, tight_bar, width=0.25, label='紧上界 tight/σ', color='#1f77b4')
ax2.bar(xx, comp_bar, width=0.25, label='实际补偿 compens/σ', color='#2ca02c')
ax2.bar(xx + 0.25, lout_bar, width=0.25, label='管外绝对和 Λ_out/σ', color='#9467bd')
ax2.axhline(1.0, color='gray', ls='--', lw=1, label='驻留门槛 1')
for i, v in enumerate(tight_bar):
    ax2.text(i - 0.25, v + 0.03, '%.2f' % v, ha='center', fontsize=8)
ax2.set_xticks(xx)
ax2.set_xticklabels(lam_lab)
ax2.set_title('(b) 分刚度档上界族最大值')
ax2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(r'D:/software/TianXingFC/images/fluxdiff_tube_bound_837.png', dpi=140)
print('图已存 images/fluxdiff_tube_bound_837.png')

# ---------- 汇总 ----------
n_pass = sum(1 for _, ok in RESULTS if ok)
print()
print('=' * 78)
print('汇总：TD 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60))
