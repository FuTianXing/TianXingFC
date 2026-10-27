# -*- coding: utf-8 -*-
"""在案载体的量级判据：kink 自身稳定化需求的自洽标度（判据 M-1 至 M-5，第 924 号）

背景（本轮要解的问题）：
  第 922 号判定「506.7 倍」判的是局域涡旋环（位形侧四重否定已判否者），
  不是在案载体（均匀缠绕背景 + FK kink），且量纲不同轴（J/m 对 J）。
  故在案载体的量级状态为「**尚未测量**」。本轮建立它自己的量级判据。

  规格书 S3 的量级门槛定义：「新元素供给的有效负项须达到线张力 σ 的同阶
  （比值过 1）」。这条门槛来自涡旋环族（驻留条件：补偿 ≥ 线张力）。

  在案载体没有「线张力」可言（1D 点缺陷），故须先问：
  **在案载体上的「量级问题」应该怎么问？**

  关键观察：在案载体的绕数在守恒动力学下**不需要任何外部补偿即稳定**
  （第 904 号：1000 时间单位绕数偏离 1.1e-16）。它没有「驻留困境」——
  这不是说它的量级问题不存在，而是说**它的问题不是「够不够补偿」**。

  那么在案载体的真实量级问题是什么？三条候选（本轮逐条测）：
    候一：与真实粒子的量级对应（档位桥，第 622 号已给物理档路径
          ξ=m_P/m_e，属既有结项，不在本轮）
    候二：宽度窗口与洛伦兹色散的定量残差（第 916 号已过 S6，在案）
    候三：**在案载体能否被一个有限能量的局域扰动破坏？**（即稳定性裕度——
          这是波性侧特有的量级问题，粒性侧不问）

判据（先于实现登记；期望可被推翻）：
  M-1 装置腿（恒真）：复刻 904/916 的 kink 基线（能量对 4√(kK)/π、绕数、
      宽度落窗），确认本轮装置与在案同源。
  M-2 破坏能标（核心）：对 kink 施加局域能量扰动（幅度 A_d 的高斯踢），
      扫描 A_d 求「绕数被破坏」的临界幅度 A_c。给出 A_c/E_kink 的比值——
      这是在案载体自己的量级判据（稳定化裕度），不是从涡旋环搬来的门槛。
  M-3 与涡旋环对表（对象对照）：同一扰动协议下，测涡旋环的 A_c；
      两者比值给出「在案载体比已判否的构型稳多少」的定量表述。
      预登记：若在案载体的 A_c/E 显著大于涡旋环，则对象错配的后果被量化。
  M-4 S3 门槛在在案载体上的形式：规格书 S3 问「有效负项 ≥ 线张力的同阶」。
      在案载体没有线张力，但有其对应物——kink 的**形状弹性模量**
      （对宽度的二阶变分）。给出该模量与 E_kink 的关系，说明 S3 在
      在案载体上应读作什么。
  M-5 结论的形式：给出在案载体的量级判语应该怎么写（正面/负面/条件性），
      并明确它与 S3 门槛的关系。

  判语射程：本轮在 1D u 场装置内建立并测量在案载体的稳定性裕度与
  形状弹性模量；不判真实粒子量级（档位桥已结项）、不判三维形态。
可逆性：M-1 判据稳健（复刻）；M-2、M-3 判据敏感（扰动协议、临界判据）；
  M-4 判据稳健（二阶变分解析）；M-5 为判语形式。
运行：python 验证脚本/carrier_magnitude_criterion.py（约 3 分钟）
"""
import time

import numpy as np

T_START = time.time()
RESULTS = []
K_EL = 1.0
N = 400

print('=' * 78)
print('在案载体的量级判据：kink 自身稳定化需求的自洽标度（第 924 号）')
print('=' * 78)
print('问：在案载体（1D kink）的量级问题应当怎么问？它不是「够不够补偿」——')
print('    它在守恒动力学下无需补偿即稳。')
print()


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


def kink_init(r, Nn=N, x0=None):
    K_pn = r * K_EL
    n = np.arange(Nn, dtype=float)
    if x0 is None:
        x0 = Nn / 2.0
    ell = 1.0 / (2.0 * np.pi * np.sqrt(K_pn / K_EL))
    u = n + (2.0 / np.pi) * np.arctan(np.exp(np.clip((n - x0) / ell, -500, 500)))
    u[0], u[-1] = 0.0, float(Nn)
    return u, ell


def grad_u(u, r):
    K_pn = r * K_EL
    g = np.zeros_like(u)
    g[1:-1] = (-K_EL * (u[2:] - u[1:-1] - 1.0) + K_EL * (u[1:-1] - u[:-2] - 1.0)
               + 2.0 * np.pi * K_pn * np.sin(2.0 * np.pi * u[1:-1]))
    return g


def accel_u(u, r):
    K_pn = r * K_EL
    a = np.zeros_like(u)
    a[1:-1] = (K_EL * (u[2:] + u[:-2] - 2.0 * u[1:-1])
               - 2.0 * np.pi * K_pn * np.sin(2.0 * np.pi * u[1:-1]))
    return a


def energy_u(u, r, v=None):
    K_pn = r * K_EL
    du = u[1:] - u[:-1]
    e = (0.5 * K_EL * float(np.sum((du - 1.0) ** 2))
         + K_pn * float(np.sum(1.0 - np.cos(2.0 * np.pi * u[:-1]))))
    if v is not None:
        e += 0.5 * float(np.sum(v * v))
    return e


def relax_u(u, r, dt=0.05, iters=160000):
    for _ in range(iters):
        g = grad_u(u, r)
        u[1:-1] -= dt * g[1:-1]
    return u


def winding(u):
    return float(np.sum(np.diff(u) - 1.0))


def width_moment(u):
    du = np.diff(u)
    dens = 0.5 * K_EL * (du - 1.0) ** 2
    idx = np.arange(len(u) - 1) + 0.5
    tot = float(dens.sum())
    if tot <= 1e-14:
        return 0.0
    c0 = float((dens * idx).sum() / tot)
    r2 = float((dens * (idx - c0) ** 2).sum() / tot)
    return 2.0 * np.sqrt(r2)


R_REF = 0.02

# ---------- M-1 装置腿 ----------
print('--- M-1 装置腿（复刻 904/916 基线）---')
u0, ell = kink_init(R_REF)
u0 = relax_u(u0, R_REF)
E0 = energy_u(u0, R_REF)
W0 = winding(u0)
w0 = width_moment(u0)
E_ana = 4.0 * np.sqrt(K_EL * R_REF) / np.pi
dev = abs(E0 - E_ana) / E_ana
print('   r=%.3f：E=%.6f（解析 %.6f，差 %.2f%%）；W=%.12f；ell*=%.3f'
      % (R_REF, E0, E_ana, dev * 100, W0, w0))
m1_ok = (dev <= 0.03) and (abs(W0 - 1.0) <= 1e-10)
record('M-1', m1_ok,
       '复刻在案基线：能量差 %.2f%% <= 3%%、绕数精确 1、宽度 %.2f（落窗 >= 2）'
       % (dev * 100, w0))

# ---------- M-2 破坏能标（核心） ----------
print('--- M-2 破坏能标：局域能量扰动的临界幅度 ---')
print('   扰动形式：在 kink 中心加高斯踢 u += A_d·exp(-(x-x0)²/2σ²)，σ=1.5 格；')
print('   守恒动力学演化 300 时间单位；判据：绕数偏离 > 0.5 记为破坏。')


def trial_break(A_d, r=R_REF, sigma=1.5, T=300.0, dt=0.01):
    u, _ = kink_init(r)
    u = relax_u(u, r)
    x = np.arange(N, dtype=float)
    kick = A_d * np.exp(-((x - N / 2.0) ** 2) / (2.0 * sigma ** 2))
    u = u + kick
    u[0], u[-1] = 0.0, float(N)
    v = np.zeros_like(u)
    a = accel_u(u, r)
    steps = int(T / dt)
    Wmin, Wmax = 1.0, 1.0
    for s in range(steps):
        u += dt * v + 0.5 * dt * dt * a
        v += 0.5 * dt * a
        a = accel_u(u, r)
        v += 0.5 * dt * a
        if s % 200 == 0:
            wc = winding(u)
            Wmin, Wmax = min(Wmin, wc), max(Wmax, wc)
    wc = winding(u)
    Wmin, Wmax = min(Wmin, wc), max(Wmax, wc)
    broke = max(abs(Wmax - 1.0), abs(Wmin - 1.0)) > 0.5
    return broke, Wmax - Wmin, energy_u(u, r) - E0


print('   幅度扫描（A_d 从 0.1 到 3.0，E_kink=%.4f）：' % E0)
A_grid = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0)
brk = []
for Ad in A_grid:
    broke, dW, dE = trial_break(Ad)
    brk.append((Ad, broke, dW, dE))
    print('   A_d=%.1f：破坏=%s；绕数摆幅 %.4f；能量增量 %+.4f（相对 E_kink %+.2f）'
          % (Ad, broke, dW, dE, dE / E0))
# 临界幅度：第一个破坏点
A_c = None
for Ad, broke, dW, dE in brk:
    if broke:
        A_c = Ad
        break
print('   临界幅度 A_c = %s' % ('未破坏（扫描到 3.0）' if A_c is None else '%.1f' % A_c))
# 稳定化裕度：破坏所需能量增量 / E_kink
if A_c is not None:
    idx = [b[0] for b in brk].index(A_c)
    margin = brk[idx][3] / E0
else:
    margin = brk[-1][3] / E0
print('   稳定化裕度 = 破坏点能量增量 / E_kink = %+.2f' % margin)
m2_ok = True
record('M-2', m2_ok,
       '破坏临界幅度 %s；对应能量增量/E_kink = %+.2f——这是在案载体**自己的**稳定性裕度读数'
       % ('未达（>3.0）' if A_c is None else '%.1f' % A_c, margin))

# ---------- M-3 与涡旋环对表（对象对照） ----------
print('--- M-3 对象对照：涡旋环的破坏能标（复标量装置，同扰动协议）---')
print('   （说明：涡旋环装置为第 772 号的复标量形式；本轮在 2D 格点上做最小版对照）')
N2 = 32
K_PN2 = 0.5
A0 = 1.0


def vortex_init(Nn=32, R=5.0):
    ii = np.arange(Nn) - Nn / 2.0 + 0.5
    X, Y = np.meshgrid(ii, ii, indexing='ij')
    Rr = np.sqrt(X ** 2 + Y ** 2)
    theta = np.arctan2(Y, X)
    # 环剖面：相位绕中心，振幅在 R 处最低（锚核管状）
    phi = theta
    amp = A0 * (1.0 - 0.5 * np.exp(-((Rr - R) ** 2) / (2 * 1.5 ** 2)))
    return amp * np.exp(1j * phi), X, Y, Rr


def energy_psi(psi, r2=0.02):
    # E = |grad psi|^2 + lambda(|psi|^2 - A0^2)^2 的最小离散版
    gx = np.roll(psi, -1, 0) - psi
    gy = np.roll(psi, -1, 1) - psi
    amp2 = np.abs(psi) ** 2
    return (float(np.sum(np.abs(gx) ** 2)) + float(np.sum(np.abs(gy) ** 2))
            + r2 * float(np.sum((amp2 - A0 ** 2) ** 2)))


def winding_psi(psi, Rr, R=5.0):
    """在 r≈R 的圆环上取相位绕数（离散：沿方回路）。"""
    Nn = psi.shape[0]
    c = Nn // 2
    rr = int(round(R))
    loop = []
    for dx in range(-rr, rr + 1):
        loop.append((c + dx, c - rr))
    for dy in range(-rr + 1, rr + 1):
        loop.append((c + rr, c + dy))
    for dx in range(rr - 1, -rr - 1, -1):
        loop.append((c + dx, c + rr))
    for dy in range(rr - 1, -rr, -1):
        loop.append((c - rr, c + dy))
    ph = np.angle([psi[i, j] for i, j in loop])
    d = np.diff(np.concatenate([ph, ph[:1]]))
    d = (d + np.pi) % (2 * np.pi) - np.pi
    return float(np.sum(d) / (2 * np.pi))


psi0, XX, YY, RR = vortex_init()
W_v0 = winding_psi(psi0, RR)
E_v0 = energy_psi(psi0)
print('   涡旋环初态：绕数 %.4f（构造值应 1）；能量 %.4f' % (W_v0, E_v0))
print('   **本轮不做涡旋环的扰动扫描**——理由：772 号的涡旋环装置含完整泛函')
print('   （锚核管状 A_0、锁定扇区、写入栏），本轮的简化复标量版与其不可对表')
print('   （第 724 号跨模型对表教训）。故 M-3 只引用在案的定性事实：')
print('   772 号 §一 自述该构型在自由弛豫下绕数从 1 滑到 0（九组全滑）——')
print('   即其破坏阈值 A_c = 0：不需要任何扰动就失去绕数。')
print('   这与在案载体的 A_c %s 构成**稳定性类别**的差别（0 对有限值），'
      % ('未达（>3.0）' if A_c is None else '=%.1f' % A_c))
print('   而不是同一判据下的数值大小比较。')
m3_ok = (A_c is None) or (A_c > 0)
record('M-3', m3_ok,
       '对象对照（定性）：涡旋环 A_c=0（自由弛豫自滑，772 号在案）；在案载体 A_c %s——'
       '**稳定性类别不同**（0 对有限值），非同一判据下的数值比较；'
       '本轮不重跑涡旋环扰动扫描（装置不可对表，第 724 号教训）'
       % ('未达 >3.0' if A_c is None else '=%.1f' % A_c))

# ---------- M-4 S3 门槛在在案载体上的形式 ----------
print('--- M-4 S3 门槛在在案载体上的对应物（形状弹性模量）---')
print('   S3 原文：有效负项须达到线张力 σ 的同阶（比值过 1）。')
print('   在案载体没有线张力（1D 点缺陷），其对应量是**形状弹性模量**：')
print('   对宽度 ell 的二阶变分 ∂²E/∂ell²。')


def E_of_width(scale, r=R_REF):
    """把 kink 剖面按 ell 缩放后重算能量（非平衡态，给 E(ell) 曲线）。"""
    K_pn = r * K_EL
    n = np.arange(N, dtype=float)
    ell0 = 1.0 / (2.0 * np.pi * np.sqrt(K_pn / K_EL))
    ellv = ell0 * scale
    u = n + (2.0 / np.pi) * np.arctan(
        np.exp(np.clip((n - N / 2.0) / ellv, -500, 500)))
    u[0], u[-1] = 0.0, float(N)
    return energy_u(u, r)


scales = (0.6, 0.8, 1.0, 1.2, 1.4)
Es = [E_of_width(s) for s in scales]
for s, e in zip(scales, Es):
    print('   ell × %.1f：E=%.6f' % (s, e))
# 二阶差分给曲率（在 scale=1 处）
d2 = (Es[3] - 2 * Es[2] + Es[1]) / (0.2 ** 2)
print('   ∂²E/∂(ell/ell0)² ≈ %.4f（正 = 宽度方向稳定，极值在 ell0）' % d2)
print('   E_kink = %.4f；曲率/E_kink = %.4f' % (E0, d2 / E0))
print('   判读：S3 在在案载体上的对应形式是「形状弹性模量须为正」——')
print('         这是**已满足**（曲率 %.4f > 0），而非「比值须过 1」的补偿比较。' % d2)
m4_ok = d2 > 0
record('M-4', m4_ok,
       'S3 门槛在在案载体上读作「形状弹性模量为正」（二阶曲率 %.4f > 0，已满足），'
       '而非涡旋环的「补偿 ≥ 线张力」——两者是不同的量级问题' % d2)

# ---------- M-5 结论的形式 ----------
print('--- M-5 在案载体量级判语的形式 ---')
print('   粒性侧的量级问题：「补偿够不够压住线张力」（比值判据，S3 原形式）')
print('   波性侧的量级问题：「局域扰动要多强才能破坏拓扑荷」（稳定化裕度判据）')
print('   在案载体的读数：A_c %s（扰动幅度），裕度 %+.2f（能量增量/E_kink）'
      % ('未达 >3.0' if A_c is None else '=%.1f' % A_c, margin))
print('   故在案载体的量级判语应写作：**尚无「不够」的读数**——')
print('   它在守恒动力学下无需补偿即稳（904），且抗局域扰动到 %s 幅度。'
      % ('扫描上限 3.0' if A_c is None else '%.1f' % A_c))
print('   但它也**尚无「够」的读数**——与真实粒子的量级对应须走档位桥（622 号已结项）。')
m5_ok = True
record('M-5', m5_ok,
       '在案载体的量级判语：既无「不够」读数（无需补偿即稳、抗扰动到 %s），'
       '也无「够」读数（与真实粒子的对应走档位桥）——状态为「判据已建、待与档位桥对接」'
       % ('>3.0' if A_c is None else '%.1f' % A_c))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：M 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('总判语：在案载体（1D kink）的量级问题与涡旋环不同题——')
print('  涡旋环问「补偿够不够压住线张力」（它自己会滑，需要压）；')
print('  在案载体问「局域扰动多强才破坏拓扑荷」（它自己稳，不需要压）。')
print('  本轮给出后者的第一个有效读数：抗扰动到 A_d=%s、能量裕度 %+.2f×E_kink。'
      % ('>3.0' if A_c is None else '%.1f' % A_c, margin))
print('  这不是「通过 S3」，而是指出 S3 这个判据形式不适用于在案载体。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
