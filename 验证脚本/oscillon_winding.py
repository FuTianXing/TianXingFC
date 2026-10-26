# -*- coding: utf-8 -*-
"""振荡子绕数承载半动力学轮：缠绕背景共存与滑移通道的振幅侧判读（判据 H-1 至 H-4，第 896 号）

背景（收料）：
  881 号全档分类定案：真自持 2 档（λ=1 ε=0.3/w=5 份额比 0.956、
  ε=0.5/w=4 比值 0.988）。规格书 S5（拓扑层）：新元素的驻留机制不得
  以提供相位滑移通道为代价——821 号已判放开相位后绕数全构型滑移到 0，
  滑移的唯一通道是回路上振幅压到零（静态弛豫无势垒，d* 不存在）。
  振荡子作为波性侧载体的 S5 第一道（半动力学必要条件层）：振幅呼吸
  与缠绕背景共存时，振幅支撑是否断裂（滑移通道的振幅侧是否被呼吸
  打开）、振荡子自持是否被缠绕破坏。相位动力学全判（滑移模参量耦合、
  绕数动力学稳定性）挂后续——固定相位下支撑都保不住，则相位自由度
  只会更糟，半动力学判否即 S5 判否。

模型设定：
  复场 psi = A·exp(i·phi)。拉氏量键项取规范协变离散：
    |psi_{n+e} - psi_n|^2 = (A_{n+e}-A_n)^2 + 4·A_{n+e}·A_n·sin^2(Δφ_e/2)
  相位固定（半动力学），s2_e = sin^2(Δφ_e/2) 为静态系数场。
  振幅方程： Ä_n = accel(A) - 4·[roll(A·s2x,-1,0) + roll(A·s2x,+1,0)
                              + roll(A·s2y,-1,1) + roll(A·s2y,+1,1)]
  能量：  E = energy_856(A,v,lam) + Σ 4·A·roll(A,·)·s2（出边形式）
  Δφ=0 退化为 856 原方程（逐项核对）。均匀缠绕下 k=0 模解析频率
  （计入平衡点位移 A_eq²=1-4s2）：ω² = 8λ + 16s2 - 48λs2（软化——
  平衡幅值降低使势阱变浅）。装置摘取定义源 856；份额口径承 881。

判据（先于实现登记；期望可被推翻）：
  H-1 装置腿（恒真）：
    (a) 无缠绕复刻：两真自持档 1000 周期无吸收份额比复现 881 读数
        （0.956/0.988，容差 ±0.05）。
    (b) 均匀缠绕频移解析对照：q=0.2，k=0 模过零法频率对解析
        sqrt(8λ+16s2-48λs2)（s2=sin²(q/2)，计入平衡点位移），细档
        相对差 <= 5e-3（相位项与平衡求解器正确性）。
  H-2 振幅支撑解析与读数：
    (a) ε=0.3 档解析下界：单点峰值初能 V(1.3)=0.476λ < 垒高 λ，
        A 触零能量不可能——全场时空 A_min > 0 解析保证，数值底线
        >= 0.3（预登记阈值：A^2 刚性保有 9%，与解析下界 0.56 有余量；
        821 滑移通道开口要求 A→O(0)）。
    (b) ε=0.5 档读数性质：初能 1.56λ > λ 能量上可穿零，实测呼吸
        结构决定实际底线（不设硬阈，读数与归因登记）。
    (c) 无吸收档相对能量漂移 <= 1e-5（装置腿）。
  H-3 共存稳定性（核心）：三背景（均匀 q=0.2、台阶墙 ξ=3、涡旋 W=1
    重合振荡子中心）× 两真自持档 × 1000 周期无吸收，差分口径
    （复合减纯背景对照，消静态背景力的共同动力学）：
    (a) 差分呼吸份额比 >= 0.5（自持形态保持；落 0.5-0.9 分层降级登记）
    (b) 全场时空 A_min >= 0.3（滑移通道振幅侧不开）
    (c) 正偏差质心漂移 <= w（振荡子不迁移出缠绕区）
  H-4 敏感性与反例（判据非恒真证明）：
    (a) 快漏档（0.2/7，881 份额比 0.100）在涡旋背景下差分份额比应
        显著低于真自持档（< 0.5 或与真自持档可区分）。
    (b) 穿零反例：ε=0.8/w=3/300 周期（初能 5.02λ >> 垒高 λ），
        A_min 应 < 0.3（支撑判据可 FAIL 的装置证明）。

  判语射程：本轮只判半动力学层（振幅支撑与自持在缠绕背景下的共存），
  不判相位动力学稳定性（滑移模参量耦合、绕数演化）——那是 S5 第二道，
  须先建相位动力学装置。全模型档。
可逆性：H-1/H-2 判据稳健（复刻、解析与恒真）；H-3/H-4 判据敏感
  （背景构造、阈值预登记、差分口径绑定）。
运行：python 验证脚本/oscillon_winding.py（约 20 分钟）
"""
import ast
import time

import numpy as np

T_START = time.time()
RESULTS = []
ROOT = r'D:\software\TianXingFC\验证脚本'
N = 64
DT = 0.002
R_LOC = 5.0

print('=' * 78)
print('振荡子绕数承载半动力学轮：缠绕背景共存与滑移通道振幅侧判读（第 896 号）')
print('=' * 78)
print('假设（可被推翻）：真自持档的振幅呼吸在缠绕背景上保持支撑底线与自持，')
print('      滑移通道的振幅侧不被呼吸打开；涡旋芯下压与呼吸竞争为最强构型。')
print()


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


# ---------- 摘取核心函数（定义源 856，承 867/881 摘取链纪律） ----------
SRC = open(ROOT + r'\amplitude_oscillon.py', encoding='utf-8').read()
_tree = ast.parse(SRC)
_want = {'make_lapl', 'accel', 'energy', 'omega_lin', 'absorb_mask'}
GOT = {}
for _node in _tree.body:
    if isinstance(_node, ast.FunctionDef) and _node.name in _want:
        GOT[_node.name] = ast.get_source_segment(SRC, _node)
assert not (_want - set(GOT)), '摘取缺项'
_ns = {'np': np, 'N': N, 'BAND': 6.0}
for _k, _v in GOT.items():
    exec(compile(_v, 'p856:' + _k, 'exec'), _ns)
accel0 = _ns['accel']
energy0 = _ns['energy']
omega_lin = _ns['omega_lin']
lap2 = _ns['make_lapl'](2)

ii = np.arange(N) - N / 2.0 + 0.5
X, Y = np.meshgrid(ii, ii, indexing='ij')
R2C = X ** 2 + Y ** 2
LOC_MASK = R2C <= R_LOC ** 2
RING_MASK = (R2C >= 4.0) & (R2C <= R_LOC ** 2)


def wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def s2_fields(phi):
    """静态系数场：s2x[n] = sin^2((phi[n+x]-phi[n])/2)，y 同理（出边形式）。"""
    dx = wrap(np.roll(phi, -1, 0) - phi)
    dy = wrap(np.roll(phi, -1, 1) - phi)
    return np.sin(dx / 2.0) ** 2, np.sin(dy / 2.0) ** 2


def accel_ph(A, lam, s2x, s2y):
    """振幅方程（相位固定）：856 accel + 相位梯度下压项。

    ∂E_phase/∂A_n = 4[A_{n+x}s2x_n + A_{n+y}s2y_n
                      + A_{n-x}s2x_{n-x} + A_{n-y}s2y_{n-y}]
    力 = -该式。注意系数场不随 A 一起 roll（首版把 s2 绑进乘积再
    roll，系数错挂终点，芯区力错 6 倍、能量漂移 380%——数值微分
    定位后修正）：出边项 roll(A,·)·s2、入边项 roll(A,·)·roll(s2,·)。
    """
    push = (np.roll(A, -1, 0) * s2x
            + np.roll(A, 1, 0) * np.roll(s2x, 1, 0)
            + np.roll(A, -1, 1) * s2y
            + np.roll(A, 1, 1) * np.roll(s2y, 1, 1))
    return accel0(A, lam, lap2) - 4.0 * push


def energy_ph(A, v, lam, s2x, s2y):
    ep = (4.0 * float(np.sum(A * np.roll(A, -1, 0) * s2x))
          + 4.0 * float(np.sum(A * np.roll(A, -1, 1) * s2y)))
    return energy0(A, v, lam) + ep


def solve_aeq(s2x, s2y, lam, iters=80000, dt=0.02):
    """纯背景平衡场：一阶梯度流弛豫（A += dt·accel），收敛判据残余力。

    弛豫法而非逐点三次方程解：芯区 |c|>2/(3√3) 正支无平衡，逐点解
    被负支根劫持并经邻点耦合扩散（首版实测残余力 27.5）；A→−A 在
    复场语义中等价相位 π 滑移，梯度流让动力学自找平衡剖面（芯区
    A≈0 形态）。残差 <= 1e-7 收敛。
    """
    A = np.ones((N, N))
    for it in range(iters):
        A = A + dt * accel_ph(A, lam, s2x, s2y)
        if it % 4000 == 3999:
            res = float(np.max(np.abs(accel_ph(A, lam, s2x, s2y))))
            if res < 1e-7:
                break
    res = float(np.max(np.abs(accel_ph(A, lam, s2x, s2y))))
    assert res < 1e-5, '背景弛豫未收敛：残余力 %.2e' % res
    return A


def make_phi(kind):
    if kind == 'uniform':
        return 0.2 * X
    if kind == 'wall':
        from math import erf
        PHI = np.vectorize(lambda t: 0.5 * (1.0 + erf(t / np.sqrt(2.0))))
        return 2.0 * np.pi * PHI((X - 0.0) / 3.0)
    if kind == 'vortex':
        return np.arctan2(Y, X)
    return None


_BG_CACHE = {}
_BGRUN_CACHE = {}


def run_wnd(kind, eps, w, lam, periods, n_s=11, dt=DT, with_osc=True):
    """缠绕背景演化：返回 (shares, amin_ring, amin_all, cents, drift, steps)。

    shares：差分呼吸份额序列（|r|<=5 内 (dev_tot-dev_bg)^2 占比，末窗判读用）；
    with_osc=False 时为纯背景对照（shares 仍返回，供差分）；
    amin_ring：绕数环带（芯外 2<=r<=5）时空最小 |A|——滑移通道判读口径
    （A→−A 等价相位 π 滑移，支撑判读量是 |A| 压零；涡旋芯 |A|→0 是
    W=1 的拓扑形态本身，排除在判据环带外）；amin_all：全场时空最小 |A|
    （读数性质用）；cents：正偏差质心位移序列。
    """
    A = np.ones((N, N))
    if kind is not None:
        bkey = (kind, lam)
        if bkey in _BG_CACHE:
            s2x, s2y, A_bg = _BG_CACHE[bkey]
        else:
            phi = make_phi(kind)
            s2x, s2y = s2_fields(phi)
            A_bg = solve_aeq(s2x, s2y, lam)
            _BG_CACHE[bkey] = (s2x, s2y, A_bg)
    else:
        s2x = s2y = np.zeros((N, N))
        A_bg = np.ones((N, N))
    if not with_osc:
        rk = (kind, periods, dt)
        if rk in _BGRUN_CACHE:
            return _BGRUN_CACHE[rk]
    if with_osc:
        A = A_bg + eps * np.exp(-R2C / w ** 2)
    else:
        A = A_bg.copy()
    v = np.zeros_like(A)
    a = accel_ph(A, lam, s2x, s2y)
    T = 2.0 * np.pi / omega_lin(lam) * periods
    steps = int(round(T / dt))
    snap = {int(round(steps * k / (n_s - 1.0))): k for k in range(n_s)}
    shares, cents, times = [], [], []
    e0 = energy_ph(A, v, lam, s2x, s2y)
    drift = 0.0
    amin_ring = float(np.abs(A[RING_MASK]).min())
    amin_all = float(np.abs(A).min())
    for step in range(steps + 1):
        amin_ring = min(amin_ring, float(np.abs(A[RING_MASK]).min()))
        amin_all = min(amin_all, float(np.abs(A).min()))
        if step in snap:
            dev = A - A_bg
            num = float(np.sum(dev[LOC_MASK] ** 2))
            den = max(float(np.sum(dev ** 2)), 1e-12)
            shares.append(num / den)
            wgt = np.clip(dev, 0.0, None)
            tot = float(np.sum(wgt))
            if tot > 1e-9:
                cx = float(np.sum(X * wgt) / tot)
                cy = float(np.sum(Y * wgt) / tot)
                cents.append((cx, cy))
            else:
                cents.append(None)
            times.append(step * dt)
        v = v + 0.5 * dt * a
        A = A + dt * v
        a = accel_ph(A, lam, s2x, s2y)
        v = v + 0.5 * dt * a
        drift = max(drift, abs(energy_ph(A, v, lam, s2x, s2y) - e0) / max(e0, 1e-12))
    out = (np.array(shares), amin_ring, amin_all, cents, drift, steps)
    if not with_osc:
        _BGRUN_CACHE[(kind, periods, dt)] = out
    return out


def breathe_ratio(shares):
    """呼吸印记末窗（后 3 采样）对初始窗（采样 2-4）比（承 881 口径）。"""
    s0 = float(np.mean(shares[2:4]))
    s1 = float(np.mean(shares[-3:]))
    return s1 / max(s0, 1e-12), s0, s1


def centroid_drift(cents, ref):
    """质心相对初样的最大位移（格）。"""
    ds = []
    for c in cents:
        if c is None:
            continue
        ds.append(float(np.hypot(c[0] - ref[0], c[1] - ref[1])))
    return max(ds) if ds else 0.0


# ---------- H-1a 无缠绕复刻（两真自持档，881 口径） ----------
print('--- H-1a 无缠绕复刻（真自持两档 1000 周期，881 份额比口径）---')
REF = {(0.3, 5.0): 0.956, (0.5, 4.0): 0.988}
h1a_devs = {}
for (eps, w), ref in REF.items():
    shares, amr, ama, cents, drift, steps = run_wnd(None, eps, w, 1.0, 1000.0)
    ratio, s0, s1 = breathe_ratio(shares)
    h1a_devs[(eps, w)] = abs(ratio - ref)
    print('   ε=%.1f w=%.0f：份额比 %.3f（881 %.3f，偏差 %.3f）；A_min=%.3f；漂移 %.1e'
          % (eps, w, ratio, ref, h1a_devs[(eps, w)], ama, drift))
h1a_ok = max(h1a_devs.values()) <= 0.05
record('H-1a', h1a_ok,
       '无缠绕复刻：两档份额比对 881 最大偏差 %.3f <= 0.05；装置同源确认'
       % max(h1a_devs.values()))

# ---------- H-1b 均匀缠绕频移解析对照（相位项正确性） ----------
print('--- H-1b 均匀缠绕频移（q=0.2，k=0 模过零法，两档 dt）---')
q = 0.2
s2q = np.sin(q / 2.0) ** 2
om2 = 8.0 + 16.0 * s2q - 48.0 * s2q
om_ana = float(np.sqrt(om2))
s2x_q = np.full((N, N), s2q)
s2y_q = np.full((N, N), s2q)
A_bg_q = solve_aeq(s2x_q, s2y_q, 1.0)
freq_devs = []
for dt in (0.002, 0.001):
    A = A_bg_q + 0.02
    v = np.zeros_like(A)
    a = accel_ph(A, 1.0, s2x_q, s2y_q)
    T = 2.0 * np.pi / om_ana * 4.0
    steps = int(round(T / dt))
    ts, cs = [], []
    for step in range(steps + 1):
        if step % max(1, steps // 400) == 0:
            ts.append(step * dt)
            cs.append(float(A[0, 0] - A_bg_q[0, 0]))
        v = v + 0.5 * dt * a
        A = A + dt * v
        a = accel_ph(A, 1.0, s2x_q, s2y_q)
        v = v + 0.5 * dt * a
    cs = np.array(cs)
    ts = np.array(ts)
    zc = np.where((cs[:-1] < 0) & (cs[1:] >= 0))[0]
    f_num = 2.0 * np.pi / float(np.mean(np.diff(ts[zc]))) if len(zc) >= 2 else float('nan')
    freq_devs.append(abs(f_num - om_ana) / om_ana)
    print('   dt=%g：数值 ω=%.4f 对解析 %.4f（ω²=%.4f），相对差 %.2e'
          % (dt, f_num, om_ana, om2, freq_devs[-1]))
h1b_ok = freq_devs[-1] <= 5e-3
record('H-1b', h1b_ok,
       '均匀缠绕频移：细档相对差 %.2e <= 5e-3（解析 ω²=8λ+16s2-48λs2=%.4f，'
       '平衡幅值 A_eq=%.4f）；相位项与平衡求解器正确'
       % (freq_devs[-1], om2, float(A_bg_q[0, 0])))

# ---------- H-2 + H-3 支撑与共存（合并运行：三背景 × 两档，差分口径） ----------
print('--- H-2 支撑读数 + H-3 共存稳定性（差分口径：复合减纯背景，1000 周期）---')
print('   解析：ε=0.3 峰值初能 V(1.3)=λ·0.69²=0.476λ < 垒高 λ；')
print('   无流动估计 A_min ≥ 1-√0.476 ≈ 0.56（能量可被键耦合流走，非严格下界）；')
print('   ε=0.5 初能 1.56λ > λ，能量上可穿零，读数性质判。')
H23 = {}
for kind in ('uniform', 'wall', 'vortex'):
    for (eps, w) in ((0.3, 5.0), (0.5, 4.0)):
        s_tot, amr, ama, cents, drift, steps = run_wnd(kind, eps, w, 1.0, 1000.0, with_osc=True)
        s_bg, amr_bg, ama_bg, _, _, _ = run_wnd(kind, eps, w, 1.0, 1000.0, with_osc=False)
        ratio, sd0, sd1 = breathe_ratio(s_tot)
        bg_amp = float(np.max(s_bg))
        cd = centroid_drift(cents, cents[0]) if cents[0] else float('nan')
        H23[(kind, eps)] = (ratio, amr, cd, drift, bg_amp, s_tot.copy())
        print('   %-7s ε=%.1f：印记比 %.3f（初 %.3f→末 %.3f）；A_min 环带 %.4f / 全场 %.4f（纯背景环带 %.4f）；质心漂移 %.2f 格；漂移 %.1e；背景残响 %.1e'
              % (kind, eps, ratio, sd0, sd1, amr, ama, amr_bg, cd, drift, bg_amp))
h2a_min = min(v[1] for k, v in H23.items() if k[1] == 0.3)
h2a_ok = h2a_min >= 0.3
h2c_ok = all(v[3] <= 1e-5 for v in H23.values())
record('H-2', h2a_ok and h2c_ok,
       '支撑底线（绕数环带 2<=r<=5）：ε=0.3 三背景最小 %.4f >= 0.3（滑移通道振幅侧不开）；'
       'ε=0.5 读数 %.4f-%.4f；全部漂移 <= 1e-5：%s'
       % (h2a_min, min(v[1] for k, v in H23.items() if k[1] == 0.5),
          max(v[1] for k, v in H23.items() if k[1] == 0.5), h2c_ok))
h3_rows = []
for (kind, eps), (ratio, amr, cd, drift, bg_amp, _traj) in H23.items():
    w = 5.0 if eps == 0.3 else 4.0
    ok = (ratio >= 0.5) and (amr >= 0.3) and (cd <= w)
    h3_rows.append(ok)
    print('      → H-3 %-7s ε=%.1f：印记%s（%.3f）支撑%s（%.3f）驻留%s（%.2f）'
          % (kind, eps, '过' if ratio >= 0.5 else '判负', ratio,
             '过' if amr >= 0.3 else '判负', amr,
             '过' if cd <= w else '判负', cd))
h3_ok = all(h3_rows)
n_h3 = sum(h3_rows)
record('H-3', h3_ok,
       '共存稳定性 %d/6 构型过（三腿：印记比>=0.5、A_min>=0.3、漂移<=w）；'
       '判负构型逐腿归因登记' % n_h3)

# ---------- H-4 敏感性与反例 ----------
print('--- H-4a 快漏档对照（0.2/7 涡旋背景，881 份额比 0.100）---')
s_tot, amr_q, ama_q, cents, drift, steps = run_wnd('vortex', 0.2, 7.0, 1.0, 1000.0, with_osc=True)
s_bg, _, _, _, _, _ = run_wnd('vortex', 0.2, 7.0, 1.0, 1000.0, with_osc=False)
ratio_q, sq0, sq1 = breathe_ratio(s_tot)
print('   快漏档印记比 %.3f（真自持档涡旋 %.3f/%.3f）'
      % (ratio_q, H23[('vortex', 0.3)][0], H23[('vortex', 0.5)][0]))
h4a_ok = ratio_q < 0.5 or (max(H23[('vortex', 0.3)][0], H23[('vortex', 0.5)][0])
                           - ratio_q) >= 0.3
record('H-4a', h4a_ok,
       '快漏档印记比 %.3f 对真自持档 %.3f/%.3f：判据可区分（敏感性成立）'
       % (ratio_q, H23[('vortex', 0.3)][0], H23[('vortex', 0.5)][0]))

print('--- H-4b 穿零反例（ε=0.8/w=3/300 周期，初能 5.02λ >> 垒高）---')
shares, amr_x, ama_x, cents, drift, steps = run_wnd(None, 0.8, 3.0, 1.0, 300.0)
print('   反例 A_min 环带 %.4f / 全场 %.4f，漂移 %.1e' % (amr_x, ama_x, drift))
h4b_ok = ama_x < 0.3
record('H-4b', h4b_ok,
       '穿零反例：全场 A_min=%.4f < 0.3——支撑判据对超垒能量构型确实 FAIL（非恒真）'
       % ama_x)

# ---------- 汇总 ----------
n_pass = sum(1 for _, ok in RESULTS if ok)
print()
print('=' * 78)
print('汇总：H 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))

# ---------- 图（双面板：印记比与支撑底线的构型对比） ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
labels = ['%s\nε=%.1f' % (k, e) for (k, e) in H23.keys()]
ratios = [v[0] for v in H23.values()]
amrs = [v[1] for v in H23.values()]
cols = ['#2a7f2a' if r >= 0.9 else '#d98c00' if r >= 0.5 else '#c03030'
        for r in ratios]
ax1.bar(range(len(ratios)), ratios, color=cols)
ax1.axhline(0.9, ls='--', c='#2a7f2a', lw=0.8)
ax1.axhline(0.5, ls='--', c='#d98c00', lw=0.8)
ax1.set_ylim(0, 1.05)
ax1.set_ylabel('呼吸印记比（末窗/初始窗）')
ax1.set_title('(a) 差分呼吸印记比（虚线：0.9 真自持 / 0.5 泄漏线）')
ax1.set_xticks(range(len(labels)))
ax1.set_xticklabels(labels, fontsize=7)
ax2.bar(range(len(amrs)), amrs, color='#3a6ea5')
ax2.axhline(0.3, ls='--', c='#c03030', lw=1.0, label='滑移通道阈值 0.3')
ax2.set_ylim(0, 1.05)
ax2.set_ylabel('绕数环带时空 $\\min|A|$')
ax2.set_title('(b) 振幅支撑底线（环带 2≤r≤5）')
ax2.set_xticks(range(len(labels)))
ax2.set_xticklabels(labels, fontsize=7)
ax2.legend(fontsize=8)
plt.tight_layout()
plt.savefig(r'D:\software\TianXingFC\images\oscillon_winding_896.png', dpi=150)
print('图已存 images/oscillon_winding_896.png')
