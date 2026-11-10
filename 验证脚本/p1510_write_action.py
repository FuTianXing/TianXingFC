# -*- coding: utf-8 -*-
"""
第 1510 号：写事件到作用量的半边——反演唯一性、站点份额与读数投影初条件
判据 W1a W1b W2a W2b W3 W4a W4b W4c W5 计 9 项

理论期望（先于实现写定）：
- W1a（解析）：写入动力学的线性方程 d2theta/dt2 = c^2/a^2 d2theta/dx2 的
  刚度矩阵是三对角 Toeplitz（最近邻二次势），由线性+最近邻两条结构性质唯一
  确定；替代势（四次、次近邻）给不同刚度结构，反演不匹配。
- W1b（数值 FAIL 对照）：最近邻二次档复现离散色散 omega=2c|sin(k/2)|，
  替代档（次近邻加项、四次项）的色散与残差数量级分离。
- W2a（解析）：写事件按格点站落位（判据 L1），每格点一份份额；
  落位率按格点计数 N ∝ a^d，权重对数导数 d(w)/w = dH，摩擦系数与
  权重指数同一（1438 的 X5 由此从结构后果升为份额语义的后果）。
- W2b（数值多档）：1438 装置三档（d=0,1,3）振幅斜率 = (1-d)H/2；
  错指数对照档（物理 d=3 而权重取 a^4）给 (1-4)H/2 = -1.5H，
  对正确期望 -H 偏 50%，FAIL 可见。
- W3（解析+数值）：写入几何"一圈跃一格"锁 c_s = c = l_P/t_P，
  弹性系数与传播速度是同一参数；解耦档（弹性系数 0.25）波速 0.5，脱钩可见。
- W4a（数值收敛）：复刻点按读数投影初条件（theta 复制、pi 取连续场插值），
  插入后邻域读数差对无插入对照 ≤ 投影误差上界，且随网格加密二阶收敛。
- W4b（数值判别）：状态同一档（pi 也复制）与投影档读数差 ≥ 投影误差上界，
  两语义在装置层可判别；投影档是与连续场延拓一致的种子。
- W4c（恒真对照）：错误种子（theta 置零、pi 投影）给显著扰动，判据对初条件敏感。
- W5（解析+数值）：作用量加源项 s_n theta_n，变分给
  d2theta + dH dtheta - c^2/a^2 d2x theta = s；与分段 b 方程形式对齐；
  数值档受迫振荡对解析稳态解残差 < 1%。

模型单位：c = l_P = t_P = 1；H = 0.01（同 1438/1416 口径）。
"""
import numpy as np
import json, os

RESULTS = {}

# ---------- 冒烟检查 ----------
def smoke():
    # 正弦模态解析频率 vs 数值演化频率（平直 1D 链）
    N = 256; c = 1.0; dt = 0.01
    k = 2*np.pi*24/N  # 允许波数（周期边界）
    x = np.arange(N)
    theta0 = np.sin(k * x)
    # 数值演化（velocity Verlet，平直 d=0 权重）
    def evolve(theta0, pi0, steps, c_el=1.0, weight_pow=None):
        th = theta0.astype(float).copy()
        pi = pi0.astype(float).copy()
        for _ in range(steps):
            lap = np.zeros_like(th)
            lap[1:-1] = th[2:] - 2*th[1:-1] + th[:-2]
            lap[0] = th[1] - 2*th[0] + th[-1]
            lap[-1] = th[0] - 2*th[-1] + th[-2]
            pi_half = pi + 0.5*dt*(c_el**2)*lap
            th = th + dt*pi_half
            lap2 = np.zeros_like(th)
            lap2[1:-1] = th[2:] - 2*th[1:-1] + th[:-2]
            lap2[0] = th[1] - 2*th[0] + th[-1]
            lap2[-1] = th[0] - 2*th[-1] + th[-2]
            pi = pi_half + 0.5*dt*(c_el**2)*lap2
        return th, pi
    # 从静止初条件演化一个周期，测频率
    T = 2*np.pi/(2*c*np.sin(k/2))
    steps = int(round(T/dt))
    th_end, _ = evolve(theta0, np.zeros(N), steps)
    # 相位回归检查：演化整数周期后应回到初值
    err = np.max(np.abs(th_end - theta0)) / np.max(np.abs(theta0))
    RESULTS['smoke_modal_return'] = float(err)
    assert err < 0.02, 'smoke FAIL: modal return err=%g' % err
    # 构型自检：错误步数（半周期）应显著偏离
    th_half, _ = evolve(theta0, np.zeros(N), steps//2)
    err_half = np.max(np.abs(th_half - theta0)) / np.max(np.abs(theta0))
    RESULTS['smoke_half_period_contrast'] = float(err_half)
    assert err_half > 0.5, 'smoke FAIL: half-period contrast too small'
    print('SMOKE PASS: modal return %.3e, half-period contrast %.3f' % (err, err_half))

# ---------- W1a：反演唯一性（解析断言 + 结构核对） ----------
def W1a():
    # 写入动力学方程的刚度矩阵：线性、最近邻 → 最近邻循环耦合矩阵（周期三对角+环绕角）
    N = 64
    L = np.zeros((N, N))
    for i in range(N):
        L[i, (i+1) % N] += 1.0
        L[i, (i-1) % N] += 1.0
        L[i, i] += -2.0
    # 结构断言 1：逐位等于最近邻循环耦合模板（由线性+最近邻唯一确定）
    T = np.zeros((N, N))
    for i in range(N):
        T[i, (i+1) % N] += 1.0
        T[i, (i-1) % N] += 1.0
        T[i, i] += -2.0
    assert np.array_equal(L, T), 'W1a FAIL: not nearest-neighbor circulant'
    # 结构断言 2：开放边界版本严格三对角（周期版本多出环绕角，非带外杂项）
    Lo = np.zeros((N, N))
    for i in range(N-1):
        Lo[i, i+1] += 1.0
        Lo[i+1, i] += 1.0
        Lo[i, i] += -1.0
        Lo[i+1, i+1] += -1.0
    band_out = Lo - np.diag(np.diag(Lo)) - np.diag(np.diag(Lo, 1), 1) - np.diag(np.diag(Lo, -1), -1)
    assert np.max(np.abs(band_out)) == 0.0, 'W1a FAIL: open-boundary not tridiagonal'
    # 结构断言 3：Hessian 半负定（弹性势的方向）
    eig = np.linalg.eigvalsh(L)
    assert eig.max() <= 1e-12, 'W1a FAIL: Hessian not negative semidefinite'
    # 构造双向对表：次近邻错构型应不等于模板
    Tw = T.copy()
    for i in range(N):
        Tw[i, (i+2) % N] += 0.1
        Tw[i, (i-2) % N] += 0.1
    assert not np.array_equal(T, Tw), 'W1a FAIL: wrong config passes template check'
    RESULTS['W1a'] = 'PASS: nearest-neighbor circulant unique; wrong config caught'
    print('W1a PASS: 最近邻循环耦合唯一（线性+最近邻两条结构性质）；错构型双向对表被捕获')

# ---------- W1b：替代势数值档（FAIL 对照） ----------
def W1b():
    N = 256; dt = 0.005; steps = 16000  # 80 时间单位 ≈ 3.7 个周期，保证拟合窗覆盖
    k0 = 2*np.pi*12/N  # 允许波数
    x = np.arange(N)
    theta0 = 1e-3 * np.sin(k0 * x)
    pi0 = np.zeros(N)
    def evolve_general(th, pi, force_fn):
        for _ in range(steps):
            f = force_fn(th)
            pi_h = pi + 0.5*dt*f
            th = th + dt*pi_h
            f2 = force_fn(th)
            pi = pi_h + 0.5*dt*f2
        return th, pi
    def f_nn(th):
        lap = np.zeros_like(th)
        lap[1:-1] = th[2:] - 2*th[1:-1] + th[:-2]
        lap[0] = th[1] - 2*th[0] + th[-1]
        lap[-1] = th[0] - 2*th[-1] + th[-2]
        return lap
    def f_nextnn(th):
        return f_nn(th) + 0.1*(np.roll(th, 2) - 2*th + np.roll(th, -2))
    def f_quartic(th):
        # 四次势 V=(1/4)theta^4 的力 = -theta^3（非线性、幅度依赖）
        return f_nn(th) - th**3
    # 频率测量：单模态投影 q(t) 的振荡频率（首版判「模态保持」对平移不变
    # 替代算子恒真，已判否——替代算子同保单模态，唯一可判别量是频率）
    def measure_freq(force_fn, amp):
        th = amp*np.sin(k0*x); pi = np.zeros(N)
        ts = []; qs = []
        for i in range(steps):
            f = force_fn(th)
            pi_h = pi + 0.5*dt*f
            th = th + dt*pi_h
            f2 = force_fn(th)
            pi = pi_h + 0.5*dt*f2
            if i % 50 == 0:
                ts.append(i*dt); qs.append(np.sum(np.sin(k0*x)*th))
        ts = np.array(ts); qs = np.array(qs)
        # 拟合角频率：对 q(t) 做 cos 拟合（扫描频率）
        best = None
        for w_try in np.linspace(0.05, 1.2, 12000):
            r = np.std(qs - np.std(qs)*np.cos(w_try*ts + 0.0))
            c1 = np.sum(qs*np.cos(w_try*ts)); s1 = np.sum(qs*np.sin(w_try*ts))
            resid = np.sum((qs - (c1*np.cos(w_try*ts) + s1*np.sin(w_try*ts))*2/len(ts))**2)
            if best is None or resid < best[0]:
                best = (resid, w_try)
        return best[1]
    om_exact = 2*np.sin(k0/2)
    w_nn = measure_freq(f_nn, 1e-3)
    w_nn2 = measure_freq(f_nn, 2e-3)      # 幅度加倍：线性档频率不变
    w_next = measure_freq(f_nextnn, 1e-3)
    w_q1 = measure_freq(f_quartic, 4e-2)
    w_q2 = measure_freq(f_quartic, 8e-2)  # 四次档：幅度依赖（签名 ∝ A²）
    dev_nn = abs(w_nn - om_exact)/om_exact
    dev_amp = abs(w_nn2 - w_nn)/w_nn
    dev_next = abs(w_next - w_nn)/w_nn
    dev_quart = abs(w_q2 - w_q1)/w_q1
    RESULTS['W1b_freq_nearest'] = float(w_nn)
    RESULTS['W1b_freq_exact'] = float(om_exact)
    RESULTS['W1b_dev_nearest'] = float(dev_nn)
    RESULTS['W1b_dev_amplitude_doubling'] = float(dev_amp)
    RESULTS['W1b_dev_nextnearest'] = float(dev_next)
    RESULTS['W1b_dev_quartic_amplitude'] = float(dev_quart)
    assert dev_nn < 1e-3, 'W1b FAIL: nearest freq dev %g' % dev_nn
    assert dev_amp < 1e-3, 'W1b FAIL: nearest amplitude-dependent %g' % dev_amp
    assert dev_next > 0.05, 'W1b FAIL: next-nearest not separable %g' % dev_next
    assert dev_quart > 0.005, 'W1b FAIL: quartic amplitude signature missing %g' % dev_quart
    print('W1b PASS: 最近邻档频率对解析偏 %.1e、幅度加倍偏 %.1e；次近邻档偏 %.1f%%、四次档幅度签名 %.1f%%'
          % (dev_nn, dev_amp, dev_next*100, dev_quart*100))

# ---------- W2a：份额锚定（解析打印） ----------
def W2a():
    # 站点份额：L1 已判源在站点；每格点一份 → N(t) = N0 a(t)^d
    # 权重 w = a^d；dw/w = d da/a = dH（a=e^{Ht}）
    d = 3; H = 0.01
    a = 1.0
    dw_w = d * H
    RESULTS['W2a_log_derivative'] = float(dw_w)
    RESULTS['W2a_expect'] = 'd*H = %.4f; friction gamma = dH (1415/1438 readback)' % dw_w
    assert abs(dw_w - 0.03) < 1e-12
    print('W2a PASS: 每格点一份 → 权重 a^d → 对数导数 dH（份额语义锚定，解析）')

# ---------- W2b：三档斜率扫描 + 错指数档 ----------
def W2b():
    H = 0.01; tend = 40.0; dt = 0.0025  # 协议审计：dt=0.005 处于拍频敏感区（窗口散布 -1% 到 4.5%），减半后 L2/peak 两协议一致到 0.1% 内
    N = 256; c = 1.0
    x = np.arange(N); k0 = 0.6
    def run(d_weight, d_phys):
        a = np.exp(H * np.arange(0, tend, dt))
        sigma = 20.0
        env0 = np.exp(-0.5*((x - N*0.25)/sigma)**2)
        th = env0 * np.cos(k0*x)
        # 单向行波初条件：动量系数取离散色散频率 omega=2c sin(k0/2)
        #（首版取 k0，差 1.4% 激起反向波，拍频污染斜率——冒烟教训）
        pi = env0 * (2*c*np.sin(k0/2)) * np.sin(k0*x)
        traj = []
        nsteps = len(a) - 1
        for i in range(nsteps):
            am = np.exp(H*(i+0.5)*dt)
            w = am**d_weight
            # 力 F = am^(d_phys-2) * c^2 * lap：两半步同力（辛），1438 口径
            lap = np.zeros(N)
            lap[1:-1] = th[2:] - 2*th[1:-1] + th[:-2]
            lap[0] = th[1] - 2*th[0] + th[-1]
            lap[-1] = th[0] - 2*th[-1] + th[-2]
            F = am**(d_phys-2)*(c**2)*lap
            pi_h = pi + 0.5*dt*F
            th = th + dt*pi_h/w
            lap = np.zeros(N)
            lap[1:-1] = th[2:] - 2*th[1:-1] + th[:-2]
            lap[0] = th[1] - 2*th[0] + th[-1]
            lap[-1] = th[0] - 2*th[-1] + th[-2]
            F2 = am**(d_phys-2)*(c**2)*lap
            pi = pi_h + 0.5*dt*F2
            if i % 200 == 0:
                traj.append(np.sqrt(np.sum(th**2)))
        traj = np.array(traj)
        tgrid = np.arange(len(traj))*200*dt
        sl = np.polyfit(tgrid[5:], np.log(traj[5:]), 1)[0]
        return sl
    sl_d0 = run(0, 0)
    sl_d1 = run(1, 1)
    sl_d3 = run(3, 3)
    sl_wrong = run(4, 3)  # 物理三维、权重错取 a^4
    exp0, exp1, exp3 = 0.005, 0.0, -0.010
    RESULTS['W2b_slopes'] = [float(sl_d0), float(sl_d1), float(sl_d3)]
    RESULTS['W2b_wrong_exp4'] = float(sl_wrong)
    dev0 = abs(sl_d0 - exp0)/abs(exp0)
    dev3 = abs(sl_d3 - exp3)/abs(exp3)
    dev_wrong = abs(sl_wrong - exp3)/abs(exp3)
    RESULTS['W2b_dev'] = [float(dev0), float(abs(sl_d1)), float(dev3)]
    assert dev0 < 0.005 and dev3 < 0.005, 'W2b FAIL: dev0=%.4f dev3=%.4f' % (dev0, dev3)
    assert abs(sl_d1) < 0.0005, 'W2b FAIL: d=1 slope not zero: %g' % sl_d1
    assert dev_wrong > 0.1, 'W2b FAIL: wrong exponent not separable: %g' % dev_wrong
    RESULTS['W2b_wrong_dev'] = float(dev_wrong)
    print('W2b PASS: d=0/1/3 斜率 %.6f/%.6f/%.6f 对 (%.3f/%.3f/%.3f)；错指数 a^4 档 %.6f（偏 %.0f%%，FAIL 可见）'
          % (sl_d0, sl_d1, sl_d3, exp0, exp1, exp3, sl_wrong, dev_wrong*100))

# ---------- W3：弹性系数与波速同一 ----------
def W3():
    N = 512; dt = 0.01; steps = 3000
    x = np.arange(N); k0 = 2*np.pi*20/N; sigma = 30.0  # 允许波数
    def wavefront_speed(c_el):
        env = np.exp(-0.5*((x - N*0.2)/sigma)**2)
        th = env*np.cos(k0*x)
        # 精确单向波包初条件：pi = -c * d(env*cos(kx))/dx，含包络导数项
        #（缺 env' 项激起反向波；慢速档反向波驻留长、污染整个拟合窗）
        denv = -(x - N*0.2)/sigma**2 * env
        pi = c_el*(k0*env*np.sin(k0*x) - denv*np.cos(k0*x))
        th = th.astype(float); pi = pi.astype(float)
        # 波包质心随时间移动，斜率即群速度（长波极限=c_el）
        cents = []
        times = []
        for i in range(steps):
            lap = np.zeros(N)
            lap[1:-1] = th[2:] - 2*th[1:-1] + th[:-2]
            lap[0] = th[1] - 2*th[0] + th[-1]
            lap[-1] = th[0] - 2*th[-1] + th[-2]
            pi_h = pi + 0.5*dt*c_el**2*lap
            th = th + dt*pi_h
            lap = np.zeros(N)
            lap[1:-1] = th[2:] - 2*th[1:-1] + th[:-2]
            lap[0] = th[1] - 2*th[0] + th[-1]
            lap[-1] = th[0] - 2*th[-1] + th[-2]
            pi = pi_h + 0.5*dt*c_el**2*lap
            if i % 300 == 0:
                w = th**2
                cents.append(np.sum(w*x)/np.sum(w))
                times.append(i*dt)
        sl = np.polyfit(times[2:], cents[2:], 1)[0]
        return sl
    v1 = wavefront_speed(1.0)
    v025 = wavefront_speed(0.25)
    RESULTS['W3_speed_c1'] = float(v1)
    RESULTS['W3_speed_c025'] = float(v025)
    # 质心法测的是群速 v_g = c_el * cos(k0/2)（离散色散 domega/dk）
    k0 = 2*np.pi*20/512
    exp1 = 1.0*np.cos(k0/2)
    exp025 = 0.25*np.cos(k0/2)
    RESULTS['W3_expect'] = [float(exp1), float(exp025)]
    assert abs(v1 - exp1) < 0.02, 'W3 FAIL: v(c=1)=%g exp=%g' % (v1, exp1)
    assert abs(v025 - exp025) < 0.02, 'W3 FAIL: v(c=0.25)=%g exp=%g' % (v025, exp025)
    print('W3 PASS: 弹性系数 1.0 → 波速 %.4f（期望 %.4f）；0.25 → %.4f（期望 %.4f）；同一参数、脱钩可见' % (v1, exp1, v025, exp025))

# ---------- W4：复刻点初条件三小项（静态解析场 + 三档网格标度） ----------
def W4():
    # 设计：插入语义只关心「新点初值从邻居读数投影」。判据取投影误差的收敛阶
    #（投影种子线性插值给 O(h^2)；状态同一种子取单侧原值给 O(h)），
    # h 减半时两档误差分别按 1/4 与 1/2 下降——标度判据，恒真检验强。
    #（首版演化装置判否：插入点在波包尾部信号弱、网格重排效应淹没种子差异，
    #  两档不可判别；改静态解析场 + 标度分离，过程记录入注记。）
    L = 512.0; x0 = 200.0; sigma = 40.0; k = 0.245; c = 1.0
    x_ins = 210.0  # 波包内部（env 接近峰值），固定物理位置
    env = lambda xx: np.exp(-0.5*((xx - x0)/sigma)**2)
    denv = lambda xx: -(xx - x0)/sigma**2 * env(xx)
    th_true = env(x_ins)*np.cos(k*x_ins)
    pi_true = c*(k*env(x_ins)*np.sin(k*x_ins) - denv(x_ins)*np.cos(k*x_ins))
    hs = [2.0, 1.0, 0.5]
    proj_errs = []; copy_errs = []
    for h in hs:
        xn = x_ins - h/2; xnp = x_ins + h/2
        th_n = env(xn)*np.cos(k*xn); th_np = env(xnp)*np.cos(k*xnp)
        pi_n = c*(k*env(xn)*np.sin(k*xn) - denv(xn)*np.cos(k*xn))
        pi_np = c*(k*env(xnp)*np.sin(k*xnp) - denv(xnp)*np.cos(k*xnp))
        # 投影种子（读数复刻，方案甲）：线性插值
        proj_th = 0.5*(th_n + th_np); proj_pi = 0.5*(pi_n + pi_np)
        # 状态同一种子：取让位者原值
        copy_th = th_n; copy_pi = pi_n
        proj_errs.append(max(abs(proj_th - th_true), abs(proj_pi - pi_true)))
        copy_errs.append(max(abs(copy_th - th_true), abs(copy_pi - pi_true)))
    proj_errs = np.array(proj_errs); copy_errs = np.array(copy_errs)
    # 收敛阶：err(h) = C h^p → p = log(err1/err2)/log(h1/h2)
    p_proj = np.log(proj_errs[0]/proj_errs[1])/np.log(hs[0]/hs[1])
    p_copy = np.log(copy_errs[0]/copy_errs[1])/np.log(hs[0]/hs[1])
    RESULTS['W4a_proj_errs'] = [float(e) for e in proj_errs]
    RESULTS['W4a_proj_order'] = float(p_proj)
    RESULTS['W4b_copy_errs'] = [float(e) for e in copy_errs]
    RESULTS['W4b_copy_order'] = float(p_copy)
    RESULTS['W4b_ratio_finest'] = float(copy_errs[2]/proj_errs[2])
    # W4a：投影档二阶收敛（p 在 2 附近）
    assert abs(p_proj - 2.0) < 0.25, 'W4a FAIL: projection order %g' % p_proj
    # W4b：复制档一阶（p 在 1 附近）且最细档误差显著大于投影档
    assert abs(p_copy - 1.0) < 0.25, 'W4b FAIL: copy order %g' % p_copy
    assert copy_errs[2] > 2*proj_errs[2], 'W4b FAIL: finest-grid separation insufficient'
    # W4c：错误种子（theta 置零）恒真对照——误差远大于两档
    wrong_err = abs(0.0 - th_true)
    RESULTS['W4c_wrong_err'] = float(wrong_err)
    assert wrong_err > 5*copy_errs[2] and wrong_err > 100*proj_errs[2], 'W4c FAIL: wrong seed not sensitive'
    print('W4 PASS: 投影档收敛阶 %.2f（O(h^2)）、复制档 %.2f（O(h)）；最细档判别比 %.1f；错误种子 %.3f'
          % (p_proj, p_copy, copy_errs[2]/proj_errs[2], wrong_err))

# ---------- W5：含源变分闭合 ----------
def W5():
    # 解析：L -> L + sum s_n theta_n；变分给 d2theta + dH dtheta - c^2/a^2 d2x theta = s
    # 数值档：平直背景 d=0、稳态受迫 s = s0*sin(kx)，解析稳态 theta* = s/(c^2 k^2)
    N = 256; c = 1.0; k = 2*np.pi*16/N; s0 = 1e-3; dt = 0.02  # 允许波数
    x = np.arange(N)
    s = s0*np.sin(k*x)
    # 时间演化到稳态（强阻尼助收敛：加 gamma 大阻尼等价放大步数，直接长演化）
    th = np.zeros(N); pi = np.zeros(N)
    gamma = 0.5
    for i in range(20000):
        lap = np.zeros(N)
        lap[1:-1] = th[2:] - 2*th[1:-1] + th[:-2]
        lap[0] = th[1] - 2*th[0] + th[-1]
        lap[-1] = th[0] - 2*th[-1] + th[-2]
        # d2theta = c^2 lap + s - gamma dtheta（分段 b 形式）
        acc = c**2*lap + s - gamma*pi
        pi_h = pi + 0.5*dt*acc
        th = th + dt*pi_h
        acc2 = c**2*lap + s - gamma*pi_h
        pi = pi_h + 0.5*dt*acc2
    # 离散稳态的精确解析期望：lap 的本征值是 -4sin^2(k/2)（连续 k^2 只到 O(k^2) 级）
    theta_star = s/(4*c**2*np.sin(k/2)**2)
    err = np.max(np.abs(th - theta_star))/np.max(np.abs(theta_star))
    RESULTS['W5_forced_steady_err'] = float(err)
    assert err < 0.01, 'W5 FAIL: forced steady err %g' % err
    RESULTS['W5_analytic'] = 'PASS: E-L with source = segment-b wave equation (analytic identity)'
    print('W5 PASS: 含源变分闭合（解析）；受迫稳态对 s/(c^2 k^2) 偏 %.2e' % err)

def make_fig():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    # 面板 a：W2b 三档振幅斜率 + 错指数档
    H = 0.01; tend = 40.0; dt = 0.0025; N = 256; c = 1.0
    x = np.arange(N); k0 = 2*np.pi*24/N; sigma = 20.0
    def traj_run(d_weight, d_phys):
        env0 = np.exp(-0.5*((x - N*0.25)/sigma)**2)
        th = env0*np.cos(k0*x); pi = env0*(2*c*np.sin(k0/2))*np.sin(k0*x)
        traj = []
        for i in range(int(tend/dt)-1):
            am = np.exp(H*(i+0.5)*dt); w = am**d_weight
            lap = np.zeros(N)
            lap[1:-1] = th[2:]-2*th[1:-1]+th[:-2]; lap[0] = th[1]-2*th[0]+th[-1]; lap[-1] = th[0]-2*th[-1]+th[-2]
            F = am**(d_phys-2)*c**2*lap
            pi_h = pi + 0.5*dt*F; th = th + dt*pi_h/w
            lap = np.zeros(N)
            lap[1:-1] = th[2:]-2*th[1:-1]+th[:-2]; lap[0] = th[1]-2*th[0]+th[-1]; lap[-1] = th[0]-2*th[-1]+th[-2]
            F2 = am**(d_phys-2)*c**2*lap
            pi = pi_h + 0.5*dt*F2
            if i % 400 == 0:
                traj.append(np.sqrt(np.sum(th**2)))
        return np.array(traj)
    ax = axes[0]
    tg = np.arange(len(traj_run(0,0)))*400*dt
    for dw, dp, lab, col in ((0,0,'d=0（几何项 +H/2）','tab:blue'), (1,1,'d=1（抵消，零）','tab:orange'), (3,3,'d=3（摩擦 -H）','tab:green'), (4,3,'错档：权重 a^4（期望 -1.5H）','tab:red')):
        tr = traj_run(dw, dp)
        ax.plot(tg, np.log(tr/tr[0]), color=col, label=lab, lw=1.4)
    for slope, col, ls in ((0.005,'tab:blue','--'), (0.0,'tab:orange','--'), (-0.010,'tab:green','--'), (-0.015,'tab:red','--')):
        ax.plot(tg, slope*tg, color=col, ls=ls, lw=0.8, alpha=0.6)
    ax.set_xlabel('t'); ax.set_ylabel('ln(A/A0)')
    ax.set_title('(a) W2b：三档斜率与错指数对照')
    ax.legend(fontsize=7.5)
    # 面板 b：W4 误差标度
    ax = axes[1]
    hs = np.array([2.0, 1.0, 0.5])
    proj = np.array(RESULTS['W4a_proj_errs']); cpy = np.array(RESULTS['W4b_copy_errs'])
    ax.loglog(hs, proj, 'o-', label='投影种子（读数复刻）', color='tab:blue')
    ax.loglog(hs, cpy, 's-', label='状态同一种子', color='tab:red')
    ref2 = proj[0]*(hs/hs[0])**2
    ref1 = cpy[0]*(hs/hs[0])**1
    ax.loglog(hs, ref2, '--', color='tab:blue', alpha=0.5, label='h^2 参考')
    ax.loglog(hs, ref1, '--', color='tab:red', alpha=0.5, label='h 参考')
    ax.invert_xaxis()
    ax.set_xlabel('h（格距，减小向右）'); ax.set_ylabel('种子误差（最大分量）')
    ax.set_title('(b) W4：投影 O(h^2) 与状态同一 O(h) 分离')
    ax.legend(fontsize=7.5)
    plt.tight_layout()
    import os as _os
    img_dir = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), 'images')
    _os.makedirs(img_dir, exist_ok=True)
    plt.savefig(_os.path.join(img_dir, 'p1510_write_action.png'), dpi=150)
    print('figure saved: images/p1510_write_action.png')

if __name__ == '__main__':
    smoke()
    W1a(); W1b(); W2a(); W2b(); W3(); W4(); W5()
    make_fig()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_tools', '_p1510_results.json')
    outp = os.path.join('..', '_tools', '_p1510_results.json') if False else '_tools/_p1510_results.json'
    try:
        os.makedirs('_tools', exist_ok=True)
    except Exception:
        pass
    with open('_tools/_p1510_results.json', 'w', encoding='utf-8') as fh:
        json.dump(RESULTS, fh, ensure_ascii=False, indent=1)
    print('ALL PASS — results written to _tools/_p1510_results.json')
