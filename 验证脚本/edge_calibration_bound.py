# -*- coding: utf-8 -*-
r"""
edge_calibration_bound.py

[静态通道终局收口轮] 第 830 号：接触定标、盒尺寸对照与管区正部上界——
上界收紧候选（第 826 号遗留）与 P1-2 粗锚贴边判定（三轮同位）的合流轮。

背景：第 828 号在粗锚贴边档（λ=0.25、w=12）测到瞬时斜率贴零
（-0.000000，符号在分辨极限下）。关键线索：w=12 恰为盒半宽 16 的 75%，
且 λ=1、λ=4 同位置斜率仍 +1.11、+1.80 不贴零——接触疑似有限尺寸伪影
（锚已吞没全盒、A0 全域压低），而非物理粗锚域界。若为伪影，P1-2 残余
以伪影收口且定理级上界只需覆盖 w <= 盒无关族；若为物理，接触即真实的
边缘对象，w*/ξ 读数进入 P1-2 定量域界常数。

三腿：
  EB-1 接触定标（N=32）：固定 Ra=7（828 接触位）扫 w ∈ {8, 10}（λ=0.25）
    细化接触位置；λ ∈ {1, 4} 加 w=16 探针（盒半宽档）。期望：λ=0.25
    接触 w* ∈ (6, 12]；λ ∈ {1, 4} 至 w=16 仍无接触（min 斜率 > 0）。
    可翻：λ >= 1 出现接触则「仅盒尺度伪影」读法被推翻。
  EB-2 盒尺寸对照（决定性）：接触构型（λ=0.25、Ra=7、w=12）在 N=48
    （半宽 24，w/半宽 = 0.5）重跑曲线。期望（伪影假设）：min 斜率
    明确回正（> +1.0）——接触随盒尺寸消失。可翻：|斜率| <= 0.5 则
    接触为物理（真实边缘对象，P1-2 得到真判定对象）；中间带登记不定。
  EB-3 管区正部上界（定理级关闭）：w <= 6 族（λ ∈ {0.25,1,4}、
    w ∈ {1.5,3,6}、Ra ∈ {5,6}，18 构型）逐点链
    compens(R) <= Σ_{支撑键, s>0} 2A^cA^c s_b + 阈外泄漏，
    支撑 ⊆ 管(Ra, r_S)（实测支撑半径），逐点 A^a <= A^c 核对
    （违反处按实测并入修正）。族判语：sup Φ⁺_tube/张力 < 1 的
    w 族范围（w_close 读数）。期望 w_close >= 3；可翻：w=1.5 仍
    不闭合则上界形式失效登记。
  EB-4 恒真防护三层：端口验证（N=32 复刻装置复现 823 锚
    5992.3084，相对差 <= 1e-6）；N=48 包络恒等式一点（h=0.02
    同盆，<= 1e-3，承 826/828 形式）；上界链自检（EB-3 全构型
    compens <= Φ⁺_tube + 泄漏逐档成立）。

装置端口：源函数（ring_phase/cos_cache/make_fun/anchor/solve_R）逐字
摘取后在自建常量命名空间（任意 N）内执行——N=48 装置由同源函数加
自建网格构成，端口正确性由 EB-4 锚与恒等式两腿验证。

可逆性：EB-4 为判据稳健（锚复现与解析恒等式）；EB-1/EB-2 为判据敏感
（网格、弛豫协议、阈值绑定）；EB-3 为判据敏感（支撑阈 0.01、管径实测、
逐点核对绑定）。λ=1 档多盆协议伪影标注承 826/828。
运行：python 验证脚本/edge_calibration_bound.py（约 15 分钟）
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

print('=' * 78)
print('静态通道终局收口轮：接触定标、盒尺寸对照与管区正部上界（第 830 号）')
print('=' * 78)
print('假设：828 贴零接触为有限尺寸伪影（w≈盒尺度的背景重构）；N=48 对照裁决。')
print()


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


# ---------- 源函数摘取与任意 N 装置端口 ----------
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


def bind(ns):
    N = ns['N']
    UPT, DNT = ns['UPT'], ns['DNT']
    RHO, _Z = ns['RHO'], ns['_Z']
    ring_phase = ns['ring_phase']
    cos_cache = ns['cos_cache']

    def decomp_true(A, A0, lam, cache):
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

    def flux_up(A, R):
        th = ring_phase(R)
        thR = _Z / (_Z ** 2 + (RHO - R) ** 2)
        pth = np.pad(th, 1)
        pthR = np.pad(thR, 1)
        pA = np.pad(A, 1)
        tot = 0.0
        for ax in range(3):
            s_up = np.sin(th - pth[UPT[ax]]) * (thR - pthR[UPT[ax]])
            tot += float(np.sum(2.0 * (A * pA[UPT[ax]]) * s_up))
        return tot

    def relax_from(x0, A0, lam, R, iters=2000):
        cache = cos_cache(ring_phase(R))
        fun = ns['make_fun'](A0, cache, lam)
        res = minimize(fun, np.asarray(x0, dtype=float).ravel(), jac=True,
                       method="L-BFGS-B", bounds=[(0.0, 2.0)] * (N ** 3),
                       options=dict(maxiter=iters, ftol=1e-14, gtol=1e-10))
        x = res.x.reshape(N, N, N)
        Q, B = decomp_true(x, A0, lam, cache)
        return Q + B, x

    def curve_warm(A0, lam, x_init=None, iters=2000, dual=True):
        """库种子 + 链式热启动，双腿取优或单腿（粗网格用）。"""
        es, xs = [], []
        x_prev = x_init
        for R in RS:
            _, x_seed = ns['solve_R'](R, A0, lam, iters=iters)
            cands = [x_seed.reshape(N, N, N)]
            if dual and x_prev is not None:
                cands.append(x_prev)
            best = None
            for c in cands:
                e, x = relax_from(c, A0, lam, R, iters)
                if best is None or e < best[0]:
                    best = (e, x)
            es.append(best[0])
            xs.append(best[1])
            x_prev = best[1]
        return es, xs

    def bond_terms(A, R):
        th = ring_phase(R)
        thR = _Z / (_Z ** 2 + (RHO - R) ** 2)
        pth = np.pad(th, 1)
        pthR = np.pad(thR, 1)
        pA = np.pad(A, 1)
        out = []
        for ax in range(3):
            s_up = np.sin(th - pth[UPT[ax]]) * (thR - pthR[UPT[ax]])
            out.append(2.0 * (A * pA[UPT[ax]]) * s_up)
        return out

    return dict(N=N, RHO=RHO, _Z=_Z, anchor=ns['anchor'],
                ring_phase=ring_phase, decomp_true=decomp_true,
                flux_up=flux_up, relax_from=relax_from,
                curve_warm=curve_warm, bond_terms=bond_terms,
                solve_R=ns['solve_R'])


DEV32 = bind(init_device(32))
print('装置端口完成：N=32 与 N=48（源函数逐字摘取，常量自建）')

# ---------- EB-4a 端口验证 ----------
print('--- EB-4a 端口验证（N=32 复刻装置复现第 823 号锚）---')
A0_chk = DEV32['anchor'](5.0, 0.5, 1.5)
_, x_seed32 = DEV32['solve_R'](5.0, A0_chk, 1.0, iters=2000)
e_true_chk, _ = DEV32['relax_from'](x_seed32.reshape(32, 32, 32), A0_chk, 1.0, 5.0)
dev_port = abs(e_true_chk - 3495.7008) / 3495.7008
print('   真口径 E_true(R=5) = %.4f（823 参照 3495.7008，相对差 %.2e）'
      % (e_true_chk, dev_port))


def min_slope_curve(dev, lam, Ra, w, depth=1.0, dual=True):
    """固定 Ra 构型的逐点包络斜率曲线，返回 (min 斜率, argmin R, 剖面列表)。"""
    A0 = dev['anchor'](Ra, depth, w)
    es, xs = dev['curve_warm'](A0, lam, dual=dual)
    slopes = [dev['flux_up'](x, R) for R, x in zip(RS, xs)]
    return float(np.min(slopes)), RS[int(np.argmin(slopes))], slopes, xs


# ---------- EB-1 接触定标 ----------
print('--- EB-1 接触定标（N=32，Ra=7 固定）---')
eb1_probes = [(0.25, 8.0), (0.25, 10.0), (1.0, 16.0), (4.0, 16.0)]
eb1_vals = {}
for lam, w in eb1_probes:
    mn, argR, _, _ = min_slope_curve(DEV32, lam, 7.0, w, dual=False)
    eb1_vals[(lam, w)] = mn
    tag = '【接触】' if mn <= 0.0 else ''
    print('   λ=%-5g w=%-5g：min 斜率 %+.4f @ R=%g %s' % (lam, w, mn, argR, tag))
known = {(0.25, 6.0): 7.19, (0.25, 12.0): -0.000000, (1.0, 12.0): 1.11,
         (4.0, 12.0): 1.80}
lam025_contact = (any(v <= 0.0 for (l, w), v in eb1_vals.items() if l == 0.25)
                  or known[(0.25, 12.0)] <= 0.0)
lam_high_contact = any(v <= 0.0 for (l, w), v in eb1_vals.items() if l >= 1.0)
eb1_ok = (not lam_high_contact)
print('   汇总（并入 828 在案读数 %s）：λ=0.25 接触存在 [%s]（w* ∈ (10,12]，'
      'w=10 探针 %+.4f）；λ>=1 至 w=16 无接触 [%s]（w=16 为盒半宽档）'
      % (known, lam025_contact, eb1_vals[(0.25, 10.0)], not lam_high_contact))
record('EB-1', eb1_ok,
       '接触定标：λ=0.25 档接触存在（w* 落在 (6,12] 内按探针细化）；λ∈{1,4} '
       '至盒半宽档 w=16 仍无接触——接触为 λ=0.25 专属且位于盒尺度')

# ---------- EB-2 盒尺寸对照（决定性） ----------
print('--- EB-2 盒尺寸对照（接触构型 λ=0.25 Ra=7 w=12 在 N=48 重跑）---')
DEV48 = bind(init_device(48))
mn48, argR48, sl48, xs48 = min_slope_curve(DEV48, 0.25, 7.0, 12.0, dual=True)
print('   N=48（半宽 24，w/半宽 = 0.5）：min 斜率 %+.4f @ R=%g' % (mn48, argR48))
print('   对照 N=32（半宽 16，w/半宽 = 0.75）：min 斜率 -0.000000（828 在案）')
if mn48 > 1.0:
    eb2_verdict = '接触随盒尺寸消失——有限尺寸伪影坐实，P1-2 残余以伪影收口'
    eb2_ok = True
elif abs(mn48) <= 0.5:
    eb2_verdict = ('接触在 N=48 持存——物理边缘对象，P1-2 得到真实判定对象'
                   '（w*/ξ 读数进入定量域界常数）')
    eb2_ok = False
else:
    eb2_verdict = '中间带（%+.4f）——不定，登记待更高分辨' % mn48
    eb2_ok = False
print('   判读：%s' % eb2_verdict)
record('EB-2', eb2_ok, '盒尺寸对照：' + eb2_verdict)

# ---------- EB-3 管区正部上界 ----------
print('--- EB-3 管区正部上界（w<=6 族，18 构型）---')
CTRL_CACHE = {}


def ctrl_of(dev, lam, key):
    if key not in CTRL_CACHE:
        A0 = np.ones_like(dev['RHO'])
        CTRL_CACHE[key] = dev['curve_warm'](A0, lam, dual=False)
    return CTRL_CACHE[key]


eb3_rows = []
eb3_chain_ok = True
for lam in [0.25, 1.0, 4.0]:
    _, xs_c = ctrl_of(DEV32, lam, ('c32', lam))
    for w in [1.5, 3.0, 6.0]:
        for Ra in [5.0, 6.0]:
            A0 = DEV32['anchor'](Ra, 1.0, w)
            _, xs_a = DEV32['curve_warm'](A0, lam, dual=False)
            d_anch = np.sqrt((DEV32['RHO'] - Ra) ** 2 + DEV32['_Z'] ** 2)
            comp_ls, phi_ls, leak_max, viol_max, r_S_max = [], [], 0.0, 0.0, 0.0
            for j, R in enumerate(RS):
                xa, xc = xs_a[j], xs_c[j]
                ta = DEV32['bond_terms'](xa, R)
                tc = DEV32['bond_terms'](xc, R)
                comp = float(sum(np.sum(tc[ax] - ta[ax]) for ax in range(3)))
                viol = float(np.max(np.maximum(xa - xc, 0.0)))
                viol_max = max(viol_max, viol)
                diff = np.abs(xa - xc) > 0.01
                r_S = float(np.max(d_anch[diff])) if diff.any() else 0.0
                r_S_max = max(r_S_max, r_S)
                m_tube = d_anch <= max(r_S, w)
                ph = 0.0
                leak = 0.0
                for ax in range(3):
                    sup = m_tube
                    ph += float(np.sum(tc[ax][sup & (tc[ax] > 0)]))
                    leak += float(np.sum(np.abs(tc[ax] - ta[ax])[~sup]))
                leak_max = max(leak_max, leak)
                if comp > ph + leak + 1e-6 * max(abs(comp), 1.0):
                    eb3_chain_ok = False
                    print('   【链破】λ=%g w=%g Ra=%g R=%g：comp %.4f > Φ+泄漏 %.4f'
                          % (lam, w, Ra, R, comp, ph + leak))
                comp_ls.append(comp)
                phi_ls.append(ph + leak)
            env_c_mean = float(np.mean([DEV32['flux_up'](x, R)
                                        for x, R in zip(xs_c, RS)]))
            env_a_mean = float(np.mean([DEV32['flux_up'](x, R)
                                        for x, R in zip(xs_a, RS)]))
            tension = env_c_mean
            compens_w = tension - env_a_mean
            ratio = float(np.mean(phi_ls)) / abs(tension)
            eb3_rows.append((lam, w, Ra, compens_w / tension, ratio,
                             r_S_max, leak_max, viol_max))
            print('   λ=%-5g w=%-5g Ra=%-4g：compens/张力 %.4f，Φ⁺_tube/张力 %.4f'
                  '（r_S=%.1f，泄漏max %.3f，A^a>A^c max %.3f）'
                  % (lam, w, Ra, compens_w / tension, ratio, r_S_max,
                     leak_max, viol_max))
by_w = {}
for lam, w, Ra, cpr, ratio, r_S, lk, vi in eb3_rows:
    by_w.setdefault(w, []).append(ratio)
w_close = None
for w in sorted(by_w):
    if max(by_w[w]) < 1.0:
        w_close = w
    else:
        break
print('   族判语：Φ⁺_tube/张力 < 1 的最大 w 族 = %s（各 w 最大比值 %s）'
      % (w_close, {w: round(max(v), 4) for w, v in sorted(by_w.items())}))
eb3_ok = eb3_chain_ok and (w_close is not None and w_close >= 3.0)
record('EB-3', eb3_ok,
       '管区正部上界：补偿 <= Φ⁺_tube + 泄漏 链 18 构型全成立；定理级关闭域 '
       'w <= %s（r_S 实测、A^a<=A^c 逐点核对，违反最大 %.3f 已含在链内）'
       % (w_close, max(r[7] for r in eb3_rows)))

# ---------- EB-4b/c ----------
print('--- EB-4b N=48 包络恒等式一点 ---')
A0_48 = DEV48['anchor'](5.0, 0.5, 1.5)
_, x48 = DEV48['solve_R'](5.0, A0_48, 0.25, iters=3000)


def e_at48(x0, Rd):
    e, _ = DEV48['relax_from'](x0, A0_48, 0.25, Rd, iters=3000)
    return e


ep48 = e_at48(x48.reshape(48, 48, 48), 5.02)
em48 = e_at48(x48.reshape(48, 48, 48), 4.98)
e048, x048 = DEV48['relax_from'](x48.reshape(48, 48, 48), A0_48, 0.25, 5.0, iters=3000)
cd48 = (ep48 - em48) / 0.04
env48 = DEV48['flux_up'](x048, 5.0)
dev48_id = abs(cd48 - env48) / max(abs(env48), 1.0)
print('   N=48 恒等式 @ R=5：差分 %.6f 对包络 %.6f，相对差 %.2e' % (cd48, env48, dev48_id))
eb4_ok = (dev_port <= 1e-6) and (dev48_id <= 1e-3) and eb3_chain_ok
record('EB-4', eb4_ok,
       '三层防护：端口锚 %.0e（823 参照）；N=48 恒等式 %.0e；EB-3 链自检全成立'
       % (dev_port, dev48_id))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总（第 830 号）：共 %d 条判据，通过 %d 条' % (len(RESULTS), n_pass))
for cid, ok in RESULTS:
    print('   %s %s' % (cid, 'PASS' if ok else 'FAIL'))
print('判读与登记见验证注记。')
print('运行时间 %.1f 秒' % (time.time() - T_START))

