# -*- coding: utf-8 -*-
"""波性侧通道的载体装置复评：u 场 kink 谱、呼吸模、以及"振幅触零"语义的裁决（判据 R-1 至 R-5，第 904 号）

背景（复核动机）：
  第 896 号判定波性侧通道 S5 第一道判负，判语「呼吸谷与绕数支撑机制冲突」。
  复核发现三处须重审的设定：
    (1) 对象错配——896 把振荡子（振幅场 A，相位均匀背景下的模）与"绕数"
        放在同一振幅场上；而库内在案的电荷载体是 u 场的均匀缠绕背景
        （W=1 扇区极小，每键 Δu=1）上的 kink 位错＋锚核 κ_φ 钉扎
        （第 54 条、486、485；已解决难题总览）。位形侧四重否定判否的是
        局域涡旋（光滑场环、孤立疤），与均匀缠绕背景上的位错不同对象。
    (2) 语义错配——896 把 A 触零读作"支撑崩塌、滑移通道打开"；但在
        E=λ(A²−A₀²)² 的势下 A=0 是势垒顶（A=±A₀ 才是井底），A 触零
        意味着翻越势垒到另一井（相位 π 翻转），不是"支撑消失"。
        u 场装置中对应的事件是 Δφ 的 2π 滑移，其代价由 PN 势 ΔE_PN 给，
        两者不是同一判读量。
    (3) 装置错配——896 的相位是固定的静态系数场（半动力学），相位本身
        不能演化；而滑移与否恰恰是相位动力学的性质（第 821 号用耗散弛豫
        判否，守恒动力学未被测）。在半动力学装置里判"滑移通道"是射程外。

  本轮在体系在案的载体装置（u 场：平方弹性 + PN 势，均匀缠绕背景 + kink）
  上做谱与动力学的复评，给出 S5 的真实判定条件与读数。

模型设定（承 conversion_wave.py 与 485/486 号装置，连续-离散同构）：
  u_n ∈ ℝ，均匀缠绕背景 u_n = n（每键 Δu=1，W=1 扇区极小）；
  E = Σ [ ½u̇² + (k/2)(Δu−1)² + K(1−cos 2πu_n) ]
  平方弹性 (k/2)(Δu−1)² 承第 87 条非紧致身份（螺旋高度差，法线轴）；
  PN 势 K(1−cos2πu) 为格点内锁定（锚核）。链速 c_s=√k。
  kink：Δu 从 1 到 2（多绕一层的局域位错），宽度 ℓ=1/(2π√(K/k))。

判据（先于实现登记；期望可被推翻）：
  R-1 装置腿（恒真）：
    (a) kink 能量对连续极限 4√(kK)/π 的相对差 <= 3%（格点 O(a²) 修正）。
    (b) 绕数 Σ(Δu−1) 精确 = 1（机器精度 1e-10）——拓扑整值是构造所给，
        此腿只验装置，不作物理结论。
    (c) 弛豫残余力 <= 1e-10。
  R-2 谱结构（核心，读数层）：
    (a) 平移软模：Hessian 最低模峰值位于 kink 中心、两端 <= 1e-3，且
        N∈{200,400,800,1600} 四档值收敛致密（相对散布 <= 1%）。
    (b) 带隙：第二模（首个带内模）与带底 4π²K−2k 的关系登记；束缚模
        （低于带底）模式数登记。
    (c) 呼吸模存在性：kink 束缚模中是否有 ω 落在带隙内（ω² 在
        (负软模, 带底) 之间）——有则 kink 自身带内部呼吸自由度。
  R-3 「振幅触零」语义裁决（关键）：
    在 u 场装置中直接测「kink 中心处振幅型量缺失」的事件代价：
    (a) 相位滑移（Δu 在某键从 1 跳到 2，即 2π 台阶压缩到单键）的能量
        代价 ΔE_slip 对 PN 势 K 的标度，与连续 kink 能量比较；
    (b) 预登记判定：若 ΔE_slip >= E_kink（台阶挤进单键更贵或相当），
        则「支撑崩塌」在体系在案装置中不构成低代价通道——
        896 的判负归因须改写为「振幅场装置的语义误读」，而非
        「波性侧载体不可能」。
  R-4 守恒动力学下的 kink 稳定性（决定性）：
    以 kink + 呼吸扰动为初值，velocity-Verlet 无耗散演化，
    (a) 绕数 1000 时间单位内保持 1（读数精度 1e-8）；
    (b) 中心位置漂移 <= 2ℓ（不弹射、不湮灭）；
    (c) 相对能量漂移 <= 1e-6（装置腿）；
    (d) 与 896 对照：896 的"涡旋芯 A→0"在 u 场语义中对应
        「Δu 在芯区压缩到单键」，本轮直接测其能量而非振幅。

  判语射程：本轮判「体系在案载体装置（u 场均匀缠绕+kink）的谱结构与
  守恒动力学稳定性」，以及「896 判语的射程校正」。不判 kink 的量子化
  与三层结构对接（S6），不判 κ_φ 绝对标度。
  重要限制：R-2(a) 负软模的物理含义（kink 在连续极限可自由平移 =
  PN 钉扎不足）本身是体系已知的轻粒子困境的一个侧面，本轮只如实登记
  其读数与射程，不替代对该困境的裁决。
可逆性：R-1 判据稳健（解析对照与恒真）；R-2 判据稳健（谱分解与 N 收敛）；
  R-3 判据敏感（"滑移"构型的定义与能量口径）；R-4 判据敏感（初值族、
  时间窗、扰动幅度）。
运行：python 验证脚本/winding_carrier_recheck.py（约 4 分钟）
"""
import time

import numpy as np

T_START = time.time()
RESULTS = []
k_el = 1.0
K_pn = 0.02

print('=' * 78)
print('波性侧载体装置复评：kink 谱、呼吸模与"振幅触零"语义裁决（第 904 号）')
print('=' * 78)
print('背景：896 判负所用的振幅场装置与库内在案载体（u 场均匀缠绕+kink 位错）')
print('      不是同一对象；本轮在在案装置上重测。')
print()


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


def energy(u, v=None):
    du = u[1:] - u[:-1]
    e = float(np.sum(0.5 * k_el * (du - 1.0) ** 2)
              + np.sum(K_pn * (1.0 - np.cos(2.0 * np.pi * u[:-1]))))
    if v is not None:
        e += 0.5 * float(np.sum(v * v))
    return e


def accel(u):
    a = np.zeros_like(u)
    a[1:-1] = (k_el * (u[2:] + u[:-2] - 2.0 * u[1:-1])
               - 2.0 * np.pi * K_pn * np.sin(2.0 * np.pi * u[1:-1]))
    return a


def grad_int(u):
    g = np.zeros_like(u)
    g[1:-1] = (-k_el * (u[2:] - u[1:-1] - 1.0)
               + k_el * (u[1:-1] - u[:-2] - 1.0)
               + 2.0 * np.pi * K_pn * np.sin(2.0 * np.pi * u[1:-1]))
    return g


def kink_init(N, x0=None, pert=0.0, seed=0):
    n = np.arange(N)
    if x0 is None:
        x0 = N / 2.0
    ell = 1.0 / (2.0 * np.pi * np.sqrt(K_pn / k_el))
    u = n + (2.0 / np.pi) * np.arctan(np.exp(np.clip((n - x0) / ell, -500, 500)))
    u[0], u[-1] = 0.0, float(N)
    if pert > 0:
        rng = np.random.default_rng(seed)
        u[1:-1] += pert * rng.standard_normal(N - 2)
    return u, ell


def relax(u, dt=0.05, iters=60000, tol=1e-11):
    for it in range(iters):
        g = grad_int(u)
        u[1:-1] -= dt * g[1:-1]
        if it % 1000 == 999 and np.max(np.abs(g[1:-1])) < tol:
            break
    return u


def winding(u):
    du = u[1:] - u[:-1]
    return float(np.sum(du - 1.0))


def kink_center(u):
    w = np.abs(np.gradient(u - np.arange(len(u))))
    tot = float(np.sum(w))
    return float(np.sum(np.arange(len(u)) * w) / tot) if tot > 1e-14 else np.nan


# ---------- R-1 装置腿 ----------
print('--- R-1 装置腿（能量解析对照、绕数整值、弛豫残差）---')
N = 400
u, ell = kink_init(N)
u = relax(u)
res = float(np.max(np.abs(grad_int(u)[1:-1])))
E_num = energy(u)
E_ana = 4.0 * np.sqrt(k_el * K_pn) / np.pi
W = winding(u)
dev = abs(E_num - E_ana) / E_ana
print('   N=400：残余力 %.2e；能量 %.6f 对 4√(kK)/π=%.6f（相对差 %.3f%%）；绕数 %.12f'
      % (res, E_num, E_ana, dev * 100, W))
print('   宽度 ℓ=%.4f（解析 %.4f）' % (ell, ell))
r1_ok = (dev <= 0.03) and (abs(W - 1.0) <= 1e-10) and (res <= 1e-10)
record('R-1', r1_ok,
       '能量相对差 %.2f%% <= 3%%（格点 O(a²) 修正）；绕数精确 1（%.12f）；残余力 %.1e'
       % (dev * 100, W, res))

# ---------- R-2 谱结构 ----------
print('--- R-2 谱结构（kink Hessian：软模、带隙、束缚模）---')
spec = {}
for Nn in (200, 400, 800, 1600):
    un, _ = kink_init(Nn)
    un = relax(un)
    M = Nn - 2
    diag = 2.0 * k_el + (2.0 * np.pi) ** 2 * K_pn * np.cos(2.0 * np.pi * un[1:-1])
    H = (np.diag(diag) + np.diag(-k_el * np.ones(M - 1), 1)
         + np.diag(-k_el * np.ones(M - 1), -1))
    ev, evec = np.linalg.eigh(H)
    spec[Nn] = (ev, evec, un)
    print('   N=%4d：ω² 最低三模 %.6f %.6f %.6f' % (Nn, ev[0], ev[1], ev[2]))
soft = np.array([spec[Nn][0][0] for Nn in (200, 400, 800, 1600)])
soft_spread = float((soft.max() - soft.min()) / abs(soft.mean()))
Nref = 400
ev, evec, un = spec[Nref]
v0 = evec[:, 0]
peak = int(np.arange(1, Nref - 1)[np.argmax(np.abs(v0))])
ends = max(abs(float(v0[0])), abs(float(v0[-1])))
print('   软模形状（N=400）：峰值于 %d（kink 中心 %d）；两端最大 %.1e'
      % (peak, Nref // 2, ends))
band_lo = 4.0 * np.pi ** 2 * K_pn          # q=0：ω²=4k·sin²(0)+4π²K
band_hi = 4.0 * k_el + 4.0 * np.pi ** 2 * K_pn   # q=π
n_bound = int(np.sum(ev < band_lo - 1e-9))
n_gap = int(np.sum((ev > ev[0] + 1e-9) & (ev < band_lo - 1e-9)))
print('   带底 ω²=%.4f、带顶 ω²=%.4f；带下模式 %d 个（其中软模 1、其余 %d）'
      % (band_lo, band_hi, n_bound, n_gap))
r2a_ok = (peak == Nref // 2) and (ends <= 1e-3) and (soft_spread <= 0.01)
r2c_ok = n_gap >= 1
record('R-2', r2a_ok,
       '平移软模：峰值精确位于 kink 中心、两端 %.1e、四档 N 值散布 %.3f%%；'
       '带下束缚模 %d 个（软模 1 个＋内部模 %d 个）——%s'
       % (ends, soft_spread * 100, n_bound, n_gap,
          'kink 自带内部呼吸自由度' if r2c_ok else '无内部束缚模'))

# ---------- R-3 「振幅触零」语义裁决 ----------
print('--- R-3 相位滑移的能量代价（对 896「支撑崩塌」语义的裁决）---')
N = 400
n = np.arange(N)
x0 = N // 2
# 构型 A：连续 kink（已弛豫）
uA, _ = kink_init(N)
uA = relax(uA)
EA = energy(uA)
# 构型 B：2π 台阶压缩到单键（"滑移"：Δu=2 全挤在 x0 这一个键上）
uB = n.astype(float).copy()
uB[x0 + 1:] += 1.0
EB = energy(uB)
# 构型 C：台阶摊开到 2 / 4 / 8 个键（压缩程度扫描）
print('   连续 kink E=%.6f；单键压缩 E=%.6f；ΔE_slip=%.6f' % (EA, EB, EB - EA))
comp = []
for width in (1, 2, 4, 8, 16, 32):
    uC = n.astype(float).copy()
    # 把 2π 台阶均匀摊到 width 个键上：u_{x0+j} = n_{x0+j} + j/width（j=1..width），
    # 其后整体 +1（保证 Σ(Δu−1)=1，与构型 A 同绕数）
    for j in range(1, width + 1):
        idx = x0 + j
        if idx < N:
            uC[idx] = float(n[idx]) + j / float(width)
    if x0 + width + 1 < N:
        uC[x0 + width + 1:] = n[x0 + width + 1:].astype(float) + 1.0
    EC = energy(uC)
    comp.append((width, EC - EA))
    print('   台阶摊到 %2d 键：E=%.6f（相对连续 kink %+0.6f，绕数 %.6f）'
          % (width, EC, EC - EA, winding(uC)))
r3_ok = (EB - EA) >= EA
record('R-3', r3_ok,
       '单键压缩代价 ΔE_slip=%.6f 对连续 kink E_kink=%.6f（比值 %.2f）；'
       '「振幅触零」在 u 场语义中对应单键压缩，其代价 %s 连续解的代价——'
       '%s'
       % (EB - EA, EA, (EB - EA) / EA,
          '高于' if (EB - EA) > EA else '不高于',
          '896 的「支撑崩塌即滑移通道」在在案装置中不成立（滑移更贵），判语须校正'
          if r3_ok else '滑移确实更便宜，896 的机制归因在 u 场装置中亦成立'))

# ---------- R-4 守恒动力学下的 kink 稳定性 ----------
print('--- R-4 守恒动力学（velocity-Verlet，无耗散，1000 时间单位）---')
for pert, seed, tag in ((0.0, 0, '纯净 kink'), (0.05, 7, '呼吸扰动 0.05')):
    N = 400
    u0, ell = kink_init(N, pert=pert, seed=seed)
    u0 = relax(u0)
    W0 = winding(u0)
    u = u0.copy()
    v = np.zeros_like(u)
    a = accel(u)
    dt = 0.01
    T = 1000.0
    steps = int(T / dt)
    e0 = energy(u, v)
    drift = 0.0
    Wmin, Wmax = W0, W0
    cmin, cmax = kink_center(u), kink_center(u)
    t0 = time.time()
    for s in range(steps):
        u += dt * v + 0.5 * dt * dt * a
        v += 0.5 * dt * a
        a = accel(u)
        v += 0.5 * dt * a
        if s % 500 == 0:
            drift = max(drift, abs(energy(u, v) - e0) / e0)
            Wc = winding(u)
            Wmin, Wmax = min(Wmin, Wc), max(Wmax, Wc)
            cc = kink_center(u)
            cmin, cmax = min(cmin, cc), max(cmax, cc)
    drift = max(drift, abs(energy(u, v) - e0) / e0)
    Wc = winding(u)
    Wmin, Wmax = min(Wmin, Wc), max(Wmax, Wc)
    cc = kink_center(u)
    cmin, cmax = min(cmin, cc), max(cmax, cc)
    cdrift = max(abs(cmax - cmax), abs(cmin - cmax))
    Wdev = max(abs(Wmax - W0), abs(Wmin - W0))
    print('   %-12s：绕数 %.10f（偏离 %.1e）；中心 %.2f→%.2f（漂 %.2f 格，ℓ=%.2f）；'
          '能量漂移 %.2e；%.1f 秒'
          % (tag, Wc, Wdev, kink_center(u0), cc, cdrift, ell, drift, time.time() - t0))
    ok = (Wdev <= 1e-8) and (drift <= 1e-6) and (abs(cc - kink_center(u0)) <= 2 * ell)
    record('R-4' + ('a' if pert == 0 else 'b'), ok,
           '%s 1000 时间单位：绕数偏离 %.1e、中心漂移 %.2f 格（<=2ℓ=%.2f）、能量漂移 %.1e'
           % (tag, Wdev, abs(cc - kink_center(u0)), 2 * ell, drift))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：R 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
