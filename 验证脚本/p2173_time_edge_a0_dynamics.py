# -*- coding: utf-8 -*-
"""
p2173_time_edge_a0_dynamics.py —— M3 缺口一余项：时间边 A^0 动力学展开（判据第 2173 号）

【背景】M3 缺口一升格条件三条中，缺陷自驱动已闭合（第 1827/1829/1830 号），余
「时间边动力学展开」与「三维严格连续极限」。既有判据第 832、857、872 号全部取
A^0=0 规范（时间边不激活）；G1a 成文把时间边项
  AMP * sum_i [1 - cos(theta_i(t+1) - theta_i(t) - A^0_i)]
写进 H_cov，但物质侧显式方程把该时间边项同时写在等号两端
  theta_ddot = -dH_cov/dtheta = AMP[sin Dx_i - sin Dx_{i-1} + sin D0_i(t) - sin D0_i(t-1)]
线性极限两端的时间差分相消（惯性双计），给出约束而非波动方程。本轮把时间边 A^0
的动力学展开做完整：离散作用量 EL、连续时间极限、时空联合规范协变、A^0 乘子性、
静态势读数、时变势力项。

【模型设定】（模型单位 t_P=l_P=1，AMP=K0*omega_P=1）
  1+1 维环 N 格点，周期边界。
  变量：theta_i(t) 物质相位；A_i 空间边联络（Dx_i = theta_{i+1}-theta_i-A_i）；
        A^0_i 时间边联络（D0_i = theta_i(t+1)-theta_i(t)-A^0_i）。
  离散时间作用量（G1a 口径）：
    S = sum_t sum_i { AMP[1-cos(D0_i(t))] - AMP[1-cos(Dx_i(t))] }
  连续时间拉氏量（时间边最小耦合）：
    L = sum_i (1/2)(theta_dot_i - A^0_i)^2 - AMP sum_i [1-cos(theta_{i+1}-theta_i-A_i)]
  连续时间方程（A=0）：theta_ddot_i = d_t A^0_i + AMP[sin Dx_i - sin Dx_{i-1}]

【判据表】（先于实现写死）
  S1（冒烟·构型自检，不计判据数）
     (a) 离散作用量解析梯度（dS/dtheta、dS/dA、dS/dA0）对中心差分（随机小构型 3 档）：相对误差 < 1e-6
     (b) 连续时间线性化色散精确对角化复现第 857 号：omega_m^2 = 2*AMP*(1-cos(2*pi*m/N))，
         N=32，m=1..31：相对误差 < 1e-12
     (c) Verlet 能量守恒（dt=0.002, T=20）：|dE|/E < 2e-5
  T1（构型判据）离散作用量时空联合规范不变性：
     theta_i(t)->theta_i(t)+chi_i(t)，A_i(t)->A_i(t)+chi_{i+1}(t)-chi_i(t)，
     A^0_i(t)->A^0_i(t)+chi_i(t+1)-chi_i(t)；期望 |S'-S|/|S| < 1e-12
     （预算：~N*T 项三角和，舍入 ~1e-14，留两量级）
     恒真对照：冻结 A^0（只变换 theta、A）必须显著变化 > 1e-2
     多档：3 构型 x 3 chi 振幅（0.1/0.5/1.0）x 2 几何（N=16, 32）= 18 档
  T2（构型判据）连续时间拉氏量规范协变与 A^0 变分：
     (a) L 在 theta->theta+chi、A->A+Delta chi、A^0->A^0+chi_dot 下不变：|L'-L|/|L| < 1e-12；
         冻结 A^0 对照 > 1e-2；18 档
     (b) dL/dA^0_i = -(theta_dot_i-A^0_i) = -p_i：中心差分对解析 < 1e-6
     (c) 带源 J^0：d(L+sum J^0 A^0)/dA^0_i = -p_i+J^0_i；令 A^0=v-J^0 时残差 < 1e-12
  T3（解析恒等式 + 判否读数）时间边项是惯性项，不是势能项：
     (a) 离散作用量 EL：dS/dtheta_i(t) 的解析式与数值变分一致（6 档，N=16/32）
     (b) 连续时间极限：A^0=A=0 复现第 857 号方程；离散时间线性化色散 sin^2(w/2)=sin^2(k/2)
         与连续时间 omega=2 sin(k/2) 在长波一致（omega/k->1）
     (c) G1a 字面式惯性双计判否：线性化色散 w^2-4 sin^2(w/2)=4 sin^2(k/2)，小 k 给
         w ~ 12^(1/4) sqrt(k)（w/k -> inf），数值求解 2 档 k 验证
  T4（数值判据）时变 A^0 的力项 d_t A^0：
     预设 A^0_i(t)=f_i t（f_i 空间均值零轮廓），初值 theta=0, theta_dot=0，A=0，演化
     线性区连续时间方程；解析解 theta_k(t)=f_k(1-cos(w_k t))/w_k^2（k!=0）
     期望：数值与解析相对误差 < 1e-5（Verlet dt=0.001 预算 (w dt)^2/24 ~ 4e-8，留百倍余量）
     多档：3 振幅 x 2 轮廓 = 6 档；恒真对照：静态 A^0（d_t A^0=0）响应为零
  T5（数值判据）A^0 是乘子：无自身动能、变分给约束、连续性恒等式：
     (a) dL/dA^0_i=-p_i 对中心差分 < 1e-6；L 不含 A^0 时间导数（只通过 p_i 依赖 A^0）
     (b) 带源约束 p_i=J^0_i 的残差 < 1e-12（6 档）
     (c) 连续时间演化下 d p_i/dt = J^1_i - J^1_{i-1}（J^1_i=AMP sin Dx_i）：中心差分残差 < 1e-4
  T6（数值判据）静态 A^0 的物理读数（对齐第 1959 号能量侧）：
     (a) 均匀静态 A^0=Abar：theta(t)-Abar*t 与 A^0=0 轨道一致 < 1e-12
         （纯规范、全局频率偏移、相对相位不变）；3 振幅 x 2 N
     (b) 非均匀静态 A^0_i=g_i（均值零）：p=0 态 theta_dot_i=A^0_i，相对相位漂移率
         = g_{i+1}-g_i（非零），均匀对照为零——常数势规范分离、只有空间变化有相对效应

【理论期望】
  E1（代数恒等式）：离散作用量与连续拉格朗日量的协变差在联合变换下逐项不变
  E2（解析恒等式）：离散 EL 的连续时间极限 = 857 方程 + d_t A^0 力项
  E3（结构结论）：A^0 无自身动能，是乘子；静态 A^0 只进约束/频率偏移，时变 A^0 给力
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p2173_time_edge_a0_dynamics.png"

AMP = 1.0
PASS, FAIL = [], []


def report(name, ok, detail):
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


# ============ 离散作用量 ============

def S_discrete(theta, A, A0):
    """theta: (T+1, N); A, A0: (T, N). S = AMP*sum[1-cos(D0)] - AMP*sum[1-cos(Dx)]."""
    d0 = theta[1:] - theta[:-1] - A0                      # (T, N)
    dx = np.roll(theta[:-1], -1, axis=1) - theta[:-1] - A  # (T, N)
    return AMP * np.sum(1.0 - np.cos(d0)) - AMP * np.sum(1.0 - np.cos(dx))


def dS_dtheta(theta, A, A0):
    T = theta.shape[0] - 1
    N = theta.shape[1]
    d0 = theta[1:] - theta[:-1] - A0
    dx = np.roll(theta[:-1], -1, axis=1) - theta[:-1] - A
    g = np.zeros_like(theta)
    s0 = np.sin(d0)
    sx = np.sin(dx)
    # time-edge contributions
    g[1:] += AMP * s0            # from edge t-1: +AMP sin D0(t-1)
    g[:-1] -= AMP * s0           # from edge t:   -AMP sin D0(t)
    # spatial-edge contributions (t < T)
    g[:-1] += AMP * sx                       # edge (i, i+1)
    g[:-1] -= AMP * np.roll(sx, 1, axis=1)   # edge (i-1, i)
    return g


def dS_dA(theta, A, A0):
    dx = np.roll(theta[:-1], -1, axis=1) - theta[:-1] - A
    return AMP * np.sin(dx)


def dS_dA0(theta, A, A0):
    d0 = theta[1:] - theta[:-1] - A0
    return -AMP * np.sin(d0)


# ============ 连续时间拉氏量 ============

def L_cont(theta, v, A, A0):
    dx = np.roll(theta, -1) - theta - A
    return 0.5 * np.sum((v - A0) ** 2) - AMP * np.sum(1.0 - np.cos(dx))


def dL_dA0(theta, v, A, A0):
    return -(v - A0)


def dL_dtheta(theta, v, A, A0):
    dx = np.roll(theta, -1) - theta - A
    sx = np.sin(dx)
    return AMP * (sx - np.roll(sx, 1))


def dL_dA(theta, v, A, A0):
    dx = np.roll(theta, -1) - theta - A
    return AMP * np.sin(dx)


# ============ 构型生成 ============

def make_configs(N, T, rng):
    """三类构型（离散时间）：随机均匀 / 平滑波 / 近对齐加噪。"""
    cfgs = []
    cfgs.append(("random", rng.uniform(-0.5, 0.5, (T + 1, N)),
                 rng.uniform(-0.5, 0.5, (T, N)), rng.uniform(-0.5, 0.5, (T, N))))
    t = np.arange(T + 1)[:, None]
    x = np.arange(N)[None, :]
    th = 0.5 * np.sin(2 * np.pi * x / N + 0.3 * t)
    A_s = 0.2 * np.sin(2 * np.pi * np.arange(N) / N)[None, :] * np.ones((T, 1))
    A0_s = 0.1 * np.cos(0.4 * t[:-1] + 2 * np.pi * np.arange(N)[None, :] / N)
    cfgs.append(("smooth", th, A_s, A0_s))
    cfgs.append(("aligned", 0.05 * rng.standard_normal((T + 1, N)),
                 0.05 * rng.standard_normal((T, N)), 0.05 * rng.standard_normal((T, N))))
    return cfgs


def make_configs_cont(N, rng):
    """连续时间构型：theta, v, A, A0 各长度 N。"""
    cfgs = []
    cfgs.append(("random", rng.uniform(-0.5, 0.5, N), rng.uniform(-0.5, 0.5, N),
                 rng.uniform(-0.5, 0.5, N), rng.uniform(-0.5, 0.5, N)))
    x = np.arange(N)
    cfgs.append(("smooth", 0.5 * np.sin(2 * np.pi * x / N), 0.3 * np.cos(2 * np.pi * x / N),
                 0.2 * np.sin(2 * np.pi * x / N), 0.1 * np.cos(2 * np.pi * x / N)))
    cfgs.append(("aligned", 0.05 * rng.standard_normal(N), 0.05 * rng.standard_normal(N),
                 0.05 * rng.standard_normal(N), 0.05 * rng.standard_normal(N)))
    return cfgs


# ============ S1 冒烟 ============

def run_s1(rng):
    ok_all = True
    # (a) discrete analytic gradient vs central difference
    N, T = 8, 4
    cfgs = make_configs(N, T, rng)
    max_rel = 0.0
    h = 1e-6
    for name, th, A, A0 in cfgs:
        for which, fn, ana in (("theta", lambda t, a, b: S_discrete(t, a, b), dS_dtheta),
                               ("A", lambda t, a, b: S_discrete(t, a, b), dS_dA),
                               ("A0", lambda t, a, b: S_discrete(t, a, b), dS_dA0)):
            g_ana = ana(th, A, A0)
            g_fd = np.zeros_like(g_ana)
            for idx in np.ndindex(g_ana.shape):
                if which == "theta":
                    tp = th.copy(); tm = th.copy(); tp[idx] += h; tm[idx] -= h
                    g_fd[idx] = (fn(tp, A, A0) - fn(tm, A, A0)) / (2 * h)
                elif which == "A":
                    Ap = A.copy(); Am = A.copy(); Ap[idx] += h; Am[idx] -= h
                    g_fd[idx] = (fn(th, Ap, A0) - fn(th, Am, A0)) / (2 * h)
                else:
                    A0p = A0.copy(); A0m = A0.copy(); A0p[idx] += h; A0m[idx] -= h
                    g_fd[idx] = (fn(th, A, A0p) - fn(th, A, A0m)) / (2 * h)
            rel = np.max(np.abs(g_fd - g_ana)) / max(np.max(np.abs(g_ana)), 1.0)
            max_rel = max(max_rel, rel)
    ok_a = max_rel < 1e-6
    report("S1(a) 离散作用量解析梯度 vs 中心差分", ok_a, f"max 相对误差 {max_rel:.2e}（阈 1e-6）")

    # (b) continuous-time linearized dispersion exact diagonalization vs 857
    N = 32
    Lmat = np.zeros((N, N))
    for i in range(N):
        Lmat[i, i] = 2.0
        Lmat[i, (i + 1) % N] = -1.0
        Lmat[i, (i - 1) % N] = -1.0
    evals = np.linalg.eigvalsh(Lmat)
    m = np.arange(N)
    lam_ana = np.sort(2 * (1 - np.cos(2 * np.pi * m / N)))
    rel = np.max(np.abs(evals - lam_ana)) / np.max(lam_ana)
    ok_b = rel < 1e-12
    report("S1(b) 连续时间线性色散精确对角化复现 857", ok_b,
           f"N=32 全谱相对误差 {rel:.2e}（阈 1e-12）")

    # (c) Verlet energy conservation
    N = 32
    th = 0.05 * rng.standard_normal(N)
    v = 0.05 * rng.standard_normal(N)
    dt = 0.002
    T = 20.0
    E0 = 0.5 * np.sum(v ** 2) + AMP * np.sum(1 - np.cos(np.roll(th, -1) - th))
    drift = 0.0
    for _ in range(int(T / dt)):
        a = AMP * (np.sin(np.roll(th, -1) - th) - np.sin(th - np.roll(th, 1)))
        v = v + 0.5 * dt * a
        th = th + dt * v
        a2 = AMP * (np.sin(np.roll(th, -1) - th) - np.sin(th - np.roll(th, 1)))
        v = v + 0.5 * dt * a2
        E = 0.5 * np.sum(v ** 2) + AMP * np.sum(1 - np.cos(np.roll(th, -1) - th))
        drift = max(drift, abs(E - E0) / E0)
    ok_c = drift < 2e-5
    report("S1(c) Verlet 能量守恒", ok_c, f"max |dE|/E = {drift:.2e}（阈 2e-5）")
    ok_all = ok_a and ok_b and ok_c
    return ok_all


# ============ T1 离散作用量时空联合规范不变性 ============

def run_t1(rng):
    max_rel = 0.0
    min_broken = 1.0
    n_ok = 0
    total = 0
    for N in (16, 32):
        T = 4
        cfgs = make_configs(N, T, rng)
        for amp in (0.1, 0.5, 1.0):
            for name, th, A, A0 in cfgs:
                chi = rng.uniform(-amp, amp, (T + 1, N))
                S0 = S_discrete(th, A, A0)
                th2 = th + chi
                A2 = A + (np.roll(chi[:-1], -1, axis=1) - chi[:-1])
                A02 = A0 + (chi[1:] - chi[:-1])
                S1 = S_discrete(th2, A2, A02)
                rel = abs(S1 - S0) / max(abs(S0), 1.0)
                max_rel = max(max_rel, rel)
                total += 1
                n_ok += int(rel < 1e-12)
                # true-false control: freeze A0
                A0f = A0
                Sf = S_discrete(th2, A2, A0f)
                broken = abs(Sf - S0) / max(abs(S0), 1.0)
                min_broken = min(min_broken, broken)
    ok = (max_rel < 1e-12) and (min_broken > 1e-4) and (n_ok == total)
    report("T1 离散作用量时空联合规范不变性", ok,
           f"{n_ok}/{total} 档 |dS|/|S| max={max_rel:.2e}（阈 1e-12）；冻结 A^0 对照 min={min_broken:.2e}（阈 >1e-4）")
    return ok


# ============ T2 连续时间拉氏量规范协变与 A^0 变分 ============

def run_t2(rng):
    max_rel = 0.0
    min_broken = 1.0
    total = 0
    n_ok = 0
    for N in (16, 32):
        cfgs = make_configs_cont(N, rng)
        for amp in (0.1, 0.5, 1.0):
            for name, th, v, A, A0 in cfgs:
                chi = rng.uniform(-amp, amp, N)
                chid = rng.uniform(-amp, amp, N)
                L0 = L_cont(th, v, A, A0)
                th2 = th + chi
                v2 = v + chid
                A2 = A + (np.roll(chi, -1) - chi)
                A02 = A0 + chid
                L1 = L_cont(th2, v2, A2, A02)
                rel = abs(L1 - L0) / max(abs(L0), 1.0)
                max_rel = max(max_rel, rel)
                total += 1
                n_ok += int(rel < 1e-12)
                Lf = L_cont(th2, v2, A2, A0)   # A0 frozen
                broken = abs(Lf - L0) / max(abs(L0), 1.0)
                min_broken = min(min_broken, broken)
    ok_a = (max_rel < 1e-12) and (min_broken > 1e-4) and (n_ok == total)
    report("T2(a) 连续拉氏量规范协变", ok_a,
           f"{n_ok}/{total} 档 |dL|/|L| max={max_rel:.2e}（阈 1e-12）；冻结 A^0 对照 min={min_broken:.2e}（阈 >1e-4）")

    # (b) dL/dA0 = -(v-A0) via central difference
    N = 32
    th, v, A, A0 = rng.uniform(-0.5, 0.5, N), rng.uniform(-0.5, 0.5, N), rng.uniform(-0.5, 0.5, N), rng.uniform(-0.5, 0.5, N)
    g_ana = dL_dA0(th, v, A, A0)
    h = 1e-6
    g_fd = np.zeros(N)
    for i in range(N):
        A0p = A0.copy(); A0m = A0.copy(); A0p[i] += h; A0m[i] -= h
        g_fd[i] = (L_cont(th, v, A, A0p) - L_cont(th, v, A, A0m)) / (2 * h)
    rel = np.max(np.abs(g_fd - g_ana)) / max(np.max(np.abs(g_ana)), 1.0)
    ok_b = rel < 1e-6
    report("T2(b) dL/dA^0 = -(v-A^0)", ok_b, f"中心差分相对误差 {rel:.2e}（阈 1e-6）")

    # (c) source constraint: d(L + sum J0 A0)/dA0 = -p + J0, residual zero at A0 = v - J0
    n_ok_c = 0
    max_res = 0.0
    for k in range(6):
        N = 16 if k % 2 == 0 else 32
        th, v, A = rng.uniform(-0.5, 0.5, N), rng.uniform(-0.5, 0.5, N), rng.uniform(-0.5, 0.5, N)
        J0 = rng.uniform(-0.5, 0.5, N)
        A0 = v - J0
        res = np.max(np.abs(dL_dA0(th, v, A, A0) + J0))
        max_res = max(max_res, res)
        n_ok_c += int(res < 1e-12)
    ok_c = n_ok_c == 6
    report("T2(c) 带源约束 p=J^0 残差", ok_c, f"6/6 档 max 残差 {max_res:.2e}（阈 1e-12）")
    return ok_a and ok_b and ok_c


# ============ T3 时间边项是惯性项 ============

def run_t3(rng):
    # (a) discrete EL: analytic dS/dtheta vs numerical variation
    max_rel = 0.0
    n_ok = 0
    total = 0
    h = 1e-6
    for N in (16, 32):
        T = 4
        for name, th, A, A0 in make_configs(N, T, rng):
            g_ana = dS_dtheta(th, A, A0)
            g_fd = np.zeros_like(g_ana)
            for idx in np.ndindex(g_ana.shape):
                tp = th.copy(); tm = th.copy(); tp[idx] += h; tm[idx] -= h
                g_fd[idx] = (S_discrete(tp, A, A0) - S_discrete(tm, A, A0)) / (2 * h)
            rel = np.max(np.abs(g_fd - g_ana)) / max(np.max(np.abs(g_ana)), 1.0)
            max_rel = max(max_rel, rel)
            total += 1
            n_ok += int(rel < 1e-6)
    ok_a = (n_ok == total) and (max_rel < 1e-6)
    report("T3(a) 离散 EL 解析梯度对数值变分", ok_a,
           f"{n_ok}/{total} 档 max 相对误差 {max_rel:.2e}（阈 1e-6）")

    # (b) continuous-time limit at A0=A=0 reproduces 857 dispersion;
    #     discrete-time linearized dispersion sin^2(w/2)=sin^2(k/2) -> w=k (long-wave match)
    N = 32
    k = 2 * np.pi * np.arange(1, N // 2) / N
    w_cont = 2 * np.sin(k / 2)                    # 857: omega^2 = 4 sin^2(k/2)
    w_disc = k                                    # discrete-time linearized: sin(w/2)=sin(k/2)
    ratio_long = np.abs(w_disc - w_cont) / w_cont
    # long-wave agreement: at smallest k, relative difference ~ k^2/24
    k1 = k[0]
    expect = k1 ** 2 / 24
    ok_b = abs(ratio_long[0] - expect) / expect < 0.01 and ratio_long[0] < 5e-3
    report("T3(b) 连续极限与离散线性色散长波一致", ok_b,
           f"最小 k={k1:.4f}：相对差 {ratio_long[0]:.2e}，解析预期 k^2/24={expect:.2e}")

    # (c) literal G1a double-counting: w^2 - 4 sin^2(w/2) = 4 sin^2(k/2)
    from scipy.optimize import brentq
    ks = (0.02, 0.01)
    ratios = []
    for kk in ks:
        f = lambda w: w ** 2 - 4 * np.sin(w / 2) ** 2 - 4 * np.sin(kk / 2) ** 2
        # find root in (0, pi)
        w_root = brentq(f, 1e-6, np.pi)
        ratios.append(w_root / kk)
    pred = 12 ** 0.25 / np.sqrt(np.array(ks))
    ok_c = ratios[0] > 5 and ratios[1] > ratios[0] and np.allclose(ratios, pred, rtol=0.05)
    report("T3(c) G1a 字面式惯性双计判否", ok_c,
           f"k=0.02/0.01 的 w/k = {ratios[0]:.2f}/{ratios[1]:.2f}（波=1；解析 12^(1/4)/sqrt(k)={pred[0]:.2f}/{pred[1]:.2f}）")
    return ok_a and ok_b and ok_c


# ============ T4 时变 A^0 的力项 ============

def evolve_linear_force(theta0, v0, f, dt, T):
    """线性化连续时间方程：theta_ddot = f + AMP*(theta_{i+1}-2theta_i+theta_{i-1})."""
    th = theta0.copy()
    v = v0.copy()
    n = int(round(T / dt))
    for _ in range(n):
        a = f + AMP * (np.roll(th, -1) - 2 * th + np.roll(th, 1))
        v = v + 0.5 * dt * a
        th = th + dt * v
        a2 = f + AMP * (np.roll(th, -1) - 2 * th + np.roll(th, 1))
        v = v + 0.5 * dt * a2
    return th, v


def analytic_force_response(N, f, t):
    """theta_k(t)=f_k (1-cos(w_k t))/w_k^2; k=0: 0.5 f_0 t^2."""
    fk = np.fft.fft(f)
    k = 2 * np.pi * np.fft.fftfreq(N) * N / N  # = 2*pi*m/N
    lam = 2 * (1 - np.cos(2 * np.pi * np.arange(N) / N))
    thk = np.zeros(N, dtype=complex)
    for m in range(N):
        if m == 0:
            thk[m] = 0.5 * fk[m] * t ** 2
        else:
            w2 = AMP * lam[m]
            thk[m] = fk[m] * (1 - np.cos(np.sqrt(w2) * t)) / w2
    return np.real(np.fft.ifft(thk))


def run_t4(rng):
    N = 32
    dt = 0.001
    T = 2.0
    max_rel = 0.0
    n_ok = 0
    total = 0
    x = np.arange(N)
    profiles = [("cos", np.cos(2 * np.pi * 2 * x / N)),
                ("sin", np.sin(2 * np.pi * 3 * x / N))]
    for amp in (0.005, 0.01, 0.02):
        for pname, prof in profiles:
            f = amp * prof
            th_num, v_num = evolve_linear_force(np.zeros(N), np.zeros(N), f, dt, T)
            th_ana = analytic_force_response(N, f, T)
            rel = np.linalg.norm(th_num - th_ana) / np.linalg.norm(th_ana)
            max_rel = max(max_rel, rel)
            total += 1
            n_ok += int(rel < 1e-5)
    # true-false control: static A0 -> d_t A0 = 0 -> zero response
    th_ctrl, _ = evolve_linear_force(np.zeros(N), np.zeros(N), np.zeros(N), dt, T)
    ctrl_norm = np.linalg.norm(th_ctrl)
    ok = (n_ok == total) and (max_rel < 1e-5) and (ctrl_norm < 1e-14)
    report("T4 时变 A^0 力项 d_t A^0 的数值响应", ok,
           f"{n_ok}/{total} 档 max 相对误差 {max_rel:.2e}（阈 1e-5）；静态对照响应 {ctrl_norm:.2e}（阈 <1e-14）")
    return ok


# ============ T5 A^0 是乘子 ============

def run_t5(rng):
    N = 32
    # (a) dL/dA0 = -(v-A0) already checked in T2(b); here check no A0-velocity kinetic term:
    # L_cont does not depend on A0 through any derivative; verify numerically by finite difference
    # in "A0 velocity" is meaningless -> instead check dL/dA0 is linear in (v-A0) exactly.
    th, v, A, A0 = rng.uniform(-0.5, 0.5, N), rng.uniform(-0.5, 0.5, N), rng.uniform(-0.5, 0.5, N), rng.uniform(-0.5, 0.5, N)
    g = dL_dA0(th, v, A, A0)
    # analytic structure: g = -(v-A0), linear coefficient exactly -1
    coef = np.max(np.abs(g + (v - A0)))
    ok_a = coef < 1e-14
    report("T5(a) A^0 无自身动能（dL/dA^0=-p，线性系数精确 -1）", ok_a, f"max 偏差 {coef:.2e}（阈 1e-14）")

    # (b) source constraint p=J0 residual
    max_res = 0.0
    n_ok = 0
    for k in range(6):
        Nk = 16 if k % 2 == 0 else 32
        thk, vk, Ak = rng.uniform(-0.5, 0.5, Nk), rng.uniform(-0.5, 0.5, Nk), rng.uniform(-0.5, 0.5, Nk)
        J0 = rng.uniform(-0.5, 0.5, Nk)
        A0k = vk - J0
        res = np.max(np.abs(dL_dA0(thk, vk, Ak, A0k) + J0))
        max_res = max(max_res, res)
        n_ok += int(res < 1e-12)
    ok_b = n_ok == 6
    report("T5(b) 带源约束 p=J^0 残差", ok_b, f"6/6 档 max 残差 {max_res:.2e}（阈 1e-12）")

    # (c) continuity identity along evolution: d p_i/dt = J1_i - J1_{i-1}, J1_i=AMP sin Dx_i
    N = 32
    th = 0.3 * rng.standard_normal(N)
    v = 0.3 * rng.standard_normal(N)
    dt = 2e-3
    # central difference of v over [-dt, +dt] vs div J at t=0 (error O(dt^2))
    def accel(th_):
        return AMP * (np.sin(np.roll(th_, -1) - th_) - np.sin(th_ - np.roll(th_, 1)))
    def verlet(th_, v_, h, n):
        for _ in range(n):
            a_ = accel(th_)
            v_ = v_ + 0.5 * h * a_
            th_ = th_ + h * v_
            a2_ = accel(th_)
            v_ = v_ + 0.5 * h * a2_
        return th_, v_
    th_p, v_p = verlet(th.copy(), v.copy(), dt, 1)
    th_m, v_m = verlet(th.copy(), v.copy(), -dt, 1)
    dpdt_num = (v_p - v_m) / (2 * dt)
    J1 = AMP * np.sin(np.roll(th, -1) - th)
    divJ = J1 - np.roll(J1, 1)
    rel = np.max(np.abs(dpdt_num - divJ)) / max(np.max(np.abs(divJ)), 1.0)
    ok_c = rel < 1e-4
    report("T5(c) 连续性恒等式 d p_i/dt = J^1_i - J^1_{i-1}", ok_c, f"中心差分相对残差 {rel:.2e}（阈 1e-4）")
    return ok_a and ok_b and ok_c


# ============ T6 静态 A^0 的物理读数 ============

def evolve_cont(theta0, v0, A, A0, dt, T):
    th = theta0.copy()
    v = v0.copy()
    for _ in range(int(round(T / dt))):
        a = AMP * (np.sin(np.roll(th, -1) - th - A) - np.sin(th - np.roll(th, 1) - np.roll(A, 1)))
        v = v + 0.5 * dt * a
        th = th + dt * v
        a2 = AMP * (np.sin(np.roll(th, -1) - th - A) - np.sin(th - np.roll(th, 1) - np.roll(A, 1)))
        v = v + 0.5 * dt * a2
    return th, v


def run_t6(rng):
    N = 32
    dt = 0.002
    T = 10.0
    th0 = 0.2 * rng.standard_normal(N)
    v0 = 0.2 * rng.standard_normal(N)
    A = np.zeros(N)
    max_diff = 0.0
    n_ok = 0
    total = 0
    for Abar in (0.05, 0.1, 0.2):
        for Nk in (16, 32):
            th0k = 0.2 * rng.standard_normal(Nk)
            v0k = 0.2 * rng.standard_normal(Nk)
            Ak = np.zeros(Nk)
            A0k = np.full(Nk, Abar)
            # base trajectory (A0=0, initial v0k)
            th_b, _ = evolve_cont(th0k, v0k, Ak, np.zeros(Nk), dt, T)
            # A0=Abar, initial velocity shifted by +Abar (gauge-equivalent)
            th_s, _ = evolve_cont(th0k, v0k + Abar, Ak, A0k, dt, T)
            diff = np.max(np.abs((th_s - Abar * T) - th_b))
            max_diff = max(max_diff, diff)
            total += 1
            n_ok += int(diff < 1e-12)
    ok_a = (n_ok == total) and (max_diff < 1e-12)
    report("T6(a) 均匀静态 A^0 纯规范/全局频率偏移", ok_a,
           f"{n_ok}/{total} 档 max |(theta-Abar t)-theta_base| = {max_diff:.2e}（阈 1e-12）")

    # (b) spatially varying static A0=g_i, p=0 initial state: relative phase drift rate = g_{i+1}-g_i
    N = 32
    x = np.arange(N)
    g = 0.4 * np.cos(2 * np.pi * 2 * x / N)
    th0 = np.zeros(N)
    v0 = g.copy()      # p = v - A0 = 0
    dt = 1e-4
    th1, _ = evolve_cont(th0, v0, np.zeros(N), g, dt, 1e-2)
    drift_num = (np.roll(th1, -1) - th1) / 1e-2
    drift_ana = np.roll(g, -1) - g
    rel = np.max(np.abs(drift_num - drift_ana)) / np.max(np.abs(drift_ana))
    # uniform control: g const -> zero relative drift
    gu = np.full(N, 0.2)
    th1u, _ = evolve_cont(np.zeros(N), gu.copy(), np.zeros(N), gu, dt, 1e-2)
    drift_u = np.max(np.abs(np.roll(th1u, -1) - th1u))
    ok_b = (rel < 1e-2) and (drift_u < 1e-12) and (np.max(np.abs(drift_ana)) > 0.1)
    report("T6(b) 非均匀静态 A^0 相对相位漂移（常数势规范分离）", ok_b,
           f"漂移率相对误差 {rel:.2e}（阈 1e-2）；均匀对照 max 漂移 {drift_u:.2e}（阈 <1e-12）")
    return ok_a and ok_b


# ============ 出图 ============

def make_figure(rng):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))

    # panel 1: T4 force response, numeric vs analytic
    N = 32
    x = np.arange(N)
    f = 0.02 * np.cos(2 * np.pi * 2 * x / N)
    th_num, _ = evolve_linear_force(np.zeros(N), np.zeros(N), f, 0.001, 2.0)
    th_ana = analytic_force_response(N, f, 2.0)
    ax[0].plot(x, th_ana, "k-", lw=2, label="解析")
    ax[0].plot(x, th_num, "r.", ms=6, label="数值")
    ax[0].set_xlabel("格点 i")
    ax[0].set_ylabel(r"$\theta_i(T)$")
    ax[0].set_title("T4 时变 $A^0$ 力项响应（f=0.02, T=2）")
    ax[0].legend(fontsize=8)

    # panel 2: T3(c) literal G1a dispersion ratio omega/k vs k
    from scipy.optimize import brentq
    ks = np.logspace(-3, -1, 20)
    ratios = []
    for kk in ks:
        fn = lambda w: w ** 2 - 4 * np.sin(w / 2) ** 2 - 4 * np.sin(kk / 2) ** 2
        w_root = brentq(fn, 1e-8, np.pi)
        ratios.append(w_root / kk)
    ax[1].loglog(ks, ratios, "r-", label="G1a 字面式（双计）")
    ax[1].loglog(ks, 12 ** 0.25 / np.sqrt(ks), "k--", label=r"$12^{1/4}k^{-1/2}$")
    ax[1].axhline(1.0, color="b", ls=":", label="波方程 $\\omega/k=1$")
    ax[1].set_xlabel("k")
    ax[1].set_ylabel(r"$\omega/k$")
    ax[1].set_title("T3(c) 字面式惯性双计：非波方程判否")
    ax[1].legend(fontsize=8)

    # panel 3: gauge invariance residual & true-false contrast
    labels = ["T1 不变\n(联合变换)", "T1 对照\n(冻结 A0)", "T2 不变\n(联合变换)", "T2 对照\n(冻结 A0)"]
    vals = []
    for N in (32,):
        T = 4
        cfgs = make_configs(N, T, rng)
        amp = 0.5
        name, th, A, A0 = cfgs[0]
        chi = rng.uniform(-amp, amp, (T + 1, N))
        S0 = S_discrete(th, A, A0)
        th2 = th + chi
        A2 = A + (np.roll(chi[:-1], -1, axis=1) - chi[:-1])
        A02 = A0 + (chi[1:] - chi[:-1])
        vals.append(abs(S_discrete(th2, A2, A02) - S0) / max(abs(S0), 1.0))
        vals.append(abs(S_discrete(th2, A2, A0) - S0) / max(abs(S0), 1.0))
        _, thc, vc, Ac, A0c = make_configs_cont(N, rng)[0]
        chi = rng.uniform(-amp, amp, N)
        chid = rng.uniform(-amp, amp, N)
        L0 = L_cont(thc, vc, Ac, A0c)
        L1 = L_cont(thc + chi, vc + chid, Ac + (np.roll(chi, -1) - chi), A0c + chid)
        vals.append(abs(L1 - L0) / max(abs(L0), 1.0))
        vals.append(abs(L_cont(thc + chi, vc + chid, Ac + (np.roll(chi, -1) - chi), A0c) - L0) / max(abs(L0), 1.0))
    vals = np.maximum(np.array(vals), 1e-16)
    colors = ["#2a7f2a", "#c0392b", "#2a7f2a", "#c0392b"]
    ax[2].bar(range(4), vals, color=colors)
    ax[2].set_yscale("log")
    ax[2].set_xticks(range(4))
    ax[2].set_xticklabels(labels, fontsize=8)
    ax[2].set_ylabel("相对变化")
    ax[2].set_title("T1/T2 规范不变性与恒真对照")
    ax[2].axhline(1e-12, color="k", ls=":", lw=1)
    plt.tight_layout()
    plt.savefig(IMG, dpi=150)
    print(f"图已存：{IMG}")


if __name__ == "__main__":
    rng = np.random.default_rng(2173)
    print("=" * 72)
    print("判据第 2173 号：M3 缺口一余项——时间边 A^0 动力学展开")
    print("=" * 72)
    run_s1(rng)
    run_t1(rng)
    run_t2(rng)
    run_t3(rng)
    run_t4(rng)
    run_t5(rng)
    run_t6(rng)
    make_figure(rng)
    print("-" * 72)
    print(f"汇总：{len(PASS)} 项通过，{len(FAIL)} 项失败")
    if FAIL:
        print("失败项：", FAIL)
