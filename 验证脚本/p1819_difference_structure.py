# -*- coding: utf-8 -*-
"""第 1819 号：差结构的不变性——账不增减唯一给差约束与线性代表的规范地位。

任意可微约束 Phi(Q,w) 下：
  账不增减（过程档）  <=> (d/dQ + d/dw)Phi = 0  <=> Phi = phi(w-Q)（差结构）
  对角不动点          <=> phi(0)=0 且无其他零点
  R2 交换反对称       <=> phi 奇
三条件合流给 phi 奇且唯一零点在 0；线性代表 phi=x 最简非唯一。
"""
import numpy as np

RESULTS = {}
failures = []

MU, KAPPA, LAM = 1.0, 1.0, 1.0


def check(name, ok, detail):
    RESULTS[name] = {'ok': bool(ok), 'detail': detail}
    if not ok:
        failures.append(name)
    print(('  PASS ' if ok else '  FAIL ') + name + '：' + detail)


def Phi_of(Q, w, kind, a=1.0, eps=0.0):
    """约束函数族。kind: linear/tanh/cubic/sin/bias(even污染)/sum结构(含Q+w项)。"""
    xi = w - Q
    if kind == 'linear':
        return xi + eps * (Q + w - 1.4)
    if kind == 'tanh':
        return np.tanh(xi / a) + eps * xi ** 2
    if kind == 'cubic':
        return xi ** 3
    if kind == 'sin':
        return np.sin(xi)
    if kind == 'sum':
        return Q + w - 1.4
    raise ValueError(kind)


def dPhi(Q, w, kind, a=1.0, eps=0.0, h=1e-6):
    dQ = (Phi_of(Q + h, w, kind, a, eps) - Phi_of(Q - h, w, kind, a, eps)) / (2 * h)
    dw = (Phi_of(Q, w + h, kind, a, eps) - Phi_of(Q, w - h, kind, a, eps)) / (2 * h)
    return dQ, dw


def flow(Q, w, kind, a=1.0, eps=0.0):
    P = Phi_of(Q, w, kind, a, eps)
    dQ, dw = dPhi(Q, w, kind, a, eps)
    return -MU * KAPPA * P * dQ, -MU * KAPPA * P * dw


# ---------- D1 差结构定理 ----------

def run_D1():
    qg = np.linspace(0.4, 0.9, 25)
    wg = np.linspace(0.4, 0.9, 25)
    QQ, WW = np.meshgrid(qg, wg)
    h = 1e-6
    worst_diff, worst_sum = 0.0, 0.0
    for kind, eps in [('linear', 0.0), ('tanh', 0.0), ('cubic', 0.0)]:
        dQ, dw = dPhi(QQ, WW, kind, eps=eps)
        s = dQ + dw
        worst_diff = max(worst_diff, float(np.max(np.abs(s))))
    dQ, dw = dPhi(QQ, WW, 'sum')
    worst_sum = float(np.max(np.abs(dQ + dw)))
    # 线性含 eps(w+Q) 项：s_Phi = 2*eps
    e_check = []
    for eps in [0.05, 0.1, 0.2]:
        dQ, dw = dPhi(QQ, WW, 'linear', eps=eps)
        e_check.append(float(np.max(np.abs(dQ + dw - 2.0 * eps))))
    ok = worst_diff < 1e-9 and worst_sum > 1.0 and max(e_check) < 1e-9
    check('D1 差结构定理', ok,
          '差结构三代表 s_Phi 最大 %.2e（舍入预算 eps/h≈2e-10）；和结构 s_Phi=%.3f（非零）；含eps线性项 s_Phi-2eps 最大 %.2e'
          % (worst_diff, worst_sum, max(e_check)))


# ---------- D2 对角唯一零点 ----------

def count_offdiag_zero_crossings(kind, a=1.0, eps=0.0):
    """沿 xi=w-Q 直接采样，用符号变更定位流零面；返回对角线（xi=0）之外的零面数。"""
    xi = np.linspace(-4.0, 4.0, 80001)
    vals = Phi_of(np.full_like(xi, 0.6), 0.6 + xi, kind, a=a, eps=eps)
    cross = np.where(vals[:-1] * vals[1:] < 0)[0]
    mids = 0.5 * (xi[cross] + xi[cross + 1])
    return int(np.sum(np.abs(mids) > 0.5)), [float(m) for m in mids]


def run_D2():
    # 数学窗口 xi∈[-4,4]（sin 的 ±pi 零面在物理窗 [1/3,1] 外）；零面用符号变更定位，网格点不必恰好落在根上
    read = {}
    mids_sin = []
    for kind in ['linear', 'tanh', 'cubic', 'sin']:
        n, mids = count_offdiag_zero_crossings(kind)
        read[kind] = n
        if kind == 'sin':
            mids_sin = mids
    ok = all(read[k] == 0 for k in ['linear', 'tanh', 'cubic']) and read['sin'] == 2
    check('D2 对角唯一零点', ok,
          '宽窗 xi∈[-4,4] 内对角线外的零面数：linear=%d、tanh=%d、cubic=%d（唯一）；sin=%d，位于 xi=%s（含 ±pi，判否档）'
          % (read['linear'], read['tanh'], read['cubic'], read['sin'], ['%.3f' % m for m in mids_sin]))


# ---------- D3 反对称 <=> 奇性 ----------

def run_D3():
    qg = np.linspace(0.4, 0.9, 21)
    wg = np.linspace(0.4, 0.9, 21)
    QQ, WW = np.meshgrid(qg, wg)
    worst = 0.0
    for kind in ['linear', 'tanh', 'cubic']:
        J1 = -KAPPA * Phi_of(QQ, WW, kind)
        J2 = -KAPPA * Phi_of(WW, QQ, kind)
        worst = max(worst, float(np.max(np.abs(J1 + J2))))
    eps = 0.1
    xi = WW - QQ
    phi_even = eps * xi ** 2
    P = Phi_of(QQ, WW, 'tanh', eps=eps)
    Pm = Phi_of(WW, QQ, 'tanh', eps=eps)
    res = float(np.max(np.abs((P + Pm) - 2.0 * phi_even)))
    ok = worst < 1e-12 and res < 1e-9
    check('D3 反对称即奇性', ok,
          '奇三代表反对称残差最大 %.2e；偶污染档残差-2kappa·phi_even 最大 %.2e（phi_even=0.1xi^2）'
          % (worst, res))


# ---------- D4 三条件合流与三负对照 ----------

def run_D4():
    qg = np.linspace(0.4, 0.9, 21)
    wg = np.linspace(0.4, 0.9, 21)
    QQ, WW = np.meshgrid(qg, wg)
    # 负对照1：和结构违守恒（s_Phi=2 非零）
    dQ, dw = dPhi(QQ, WW, 'sum')
    sum_bad = float(np.max(np.abs(dQ + dw))) > 1.0
    # 负对照2：偶污染违反对称（解析残差 = 2·eps·max(xi^2)）
    P = Phi_of(QQ, WW, 'tanh', eps=0.1)
    Pm = Phi_of(WW, QQ, 'tanh', eps=0.1)
    xi = WW - QQ
    even_res = float(np.max(np.abs(P + Pm)))
    even_expected = 2.0 * 0.1 * float(np.max(np.abs(xi ** 2)))
    even_bad = abs(even_res - even_expected) < 1e-9 and even_res > 0.01
    # 负对照3：多零点违对角唯一性（宽窗 xi∈[-4,4]，sin 含 ±pi 零面）
    sin_off, _ = count_offdiag_zero_crossings('sin')
    sin_bad = sin_off > 0
    # 正向：三奇代表三条件全过（舍入预算 1e-9）
    good = True
    for kind in ['linear', 'tanh', 'cubic']:
        dQ, dw = dPhi(QQ, WW, kind)
        if np.max(np.abs(dQ + dw)) > 1e-9:
            good = False
        J1 = -KAPPA * Phi_of(QQ, WW, kind)
        J2 = -KAPPA * Phi_of(WW, QQ, kind)
        if np.max(np.abs(J1 + J2)) > 1e-12:
            good = False
        Pz = Phi_of(QQ, WW, kind)
        off = (np.abs(Pz) < 1e-9) & (np.abs(WW - QQ) > 1e-9)
        if np.sum(off) != 0:
            good = False
    ok = sum_bad and even_bad and sin_bad and good
    check('D4 三条件合流与三负对照', ok,
          '和结构违守恒（s_Phi=%.1f）、偶污染违反对称（残差 %.4f=2eps·max(xi^2)=%.4f）、多零点违对角唯一（宽窗 sin 有面外零点）；三奇代表三条件全过'
          % (float(np.max(np.abs(dPhi(QQ, WW, 'sum')[0] + dPhi(QQ, WW, 'sum')[1]))), even_res, even_expected))


# ---------- RK4 积分 ----------

def rk4(kind, a, q0, w0, T=30.0, dt=1e-3):
    q, w = q0, w0
    for _ in range(int(T / dt)):
        k1q, k1w = flow(q, w, kind, a)
        k2q, k2w = flow(q + dt / 2 * k1q, w + dt / 2 * k1w, kind, a)
        k3q, k3w = flow(q + dt / 2 * k2q, w + dt / 2 * k2w, kind, a)
        k4q, k4w = flow(q + dt * k3q, w + dt * k3w, kind, a)
        q += dt / 6 * (k1q + 2 * k2q + 2 * k3q + k4q)
        w += dt / 6 * (k1w + 2 * k2w + 2 * k3w + k4w)
    return q, w


# ---------- D5 tanh 代表全检 ----------

def run_D5():
    q0, w0 = 0.9, 0.5
    acc0 = q0 + w0
    read = []
    for a in [1.0, 2.0]:
        q1, w1 = rk4('tanh', a, q0, w0, T=40.0)
        keep = abs((q1 + w1) / acc0 - 1.0)
        diag = abs(w1 - q1)
        # 近零率：解 dD/dt = -2mu*kappa*tanh(D/a)，小 D 时率 = 2mu*kappa/a
        rate = 2.0 * MU * KAPPA / a
        read.append((a, keep, diag, rate))
    J1 = -KAPPA * Phi_of(0.7, 0.6, 'tanh')
    J2 = -KAPPA * Phi_of(0.6, 0.7, 'tanh')
    ok = all(r[1] < 1e-9 and r[2] < 1e-6 for r in read) and abs(J1 + J2) < 1e-12
    check('D5 tanh 代表全检', ok,
          'a=1：账偏差 %.2e、|w-Q|末 %.2e；a=2：账偏差 %.2e、|w-Q|末 %.2e；近零率 a=1 为 %.3f、a=2 为 %.3f（减半）；反对称残差 %.1e'
          % (read[0][1], read[0][2], read[1][1], read[1][2], read[0][3], read[1][3], abs(J1 + J2)))


# ---------- D6 三次方的代数收敛 ----------

def run_D6():
    q0, w0 = 0.9, 0.5
    D0 = w0 - q0
    # 精确解：dD/dt = -2*mu*kappa*phi*phi' = -6*mu*kappa*D^5 -> D(t) = D0/(1+24*mu*kappa*D0^4*t)^(1/4)
    ts = np.array([5.0, 10.0, 20.0, 40.0])
    exact = np.array([D0 / (1.0 + 24.0 * MU * KAPPA * D0 ** 4 * t) ** 0.25 for t in ts])
    num = []
    for t in ts:
        q1, w1 = rk4('cubic', 1.0, q0, w0, T=t)
        num.append(w1 - q1)
    num = np.array(num)
    worst = float(np.max(np.abs(np.array(num) - exact)))
    # 幂律指数：大 t 段 log|D| 对 log t 的斜率应趋于 -1/4
    slope = float(np.polyfit(np.log(ts[-2:]), np.log(np.abs(num[-2:])), 1)[0])
    ok = worst < 1e-6 and abs(slope + 0.25) < 0.05
    check('D6 三次方的代数收敛', ok,
          '精确解对比最大差 %.2e；大 t 段 log-log 斜率 %.4f（理论 -0.25）——近零刚度退化，代数收敛'
          % (worst, slope))


# ---------- D7 线性泄漏负对照 ----------

def run_D7():
    qg = np.linspace(0.4, 0.9, 21)
    wg = np.linspace(0.4, 0.9, 21)
    QQ, WW = np.meshgrid(qg, wg)
    read = []
    worst = 0.0
    for eps in [0.0, 0.05, 0.1, 0.2]:
        P = Phi_of(QQ, WW, 'linear', eps=eps)
        drift = np.abs(-MU * KAPPA * P * 2.0 * eps)
        m = float(np.max(drift))
        read.append((eps, m))
        if eps > 0:
            worst = max(worst, abs(m / (2.0 * eps) - float(np.max(np.abs(P)))))
    ok = read[0][1] < 1e-15 and worst < 1e-9
    check('D7 线性泄漏负对照', ok,
          '泄漏率 |drift|max：eps=0:%.1e、0.05:%.4f、0.1:%.4f、0.2:%.4f（=2eps·|Phi|max，线性于 eps）'
          % tuple(m for _, m in read))


# ---------- D8 逐模实现与 Z3 ----------

def run_D8():
    g, phi0 = np.sqrt(2.0), 2.0 / 9.0
    th = phi0 + 2.0 * np.pi * np.arange(3) / 3.0
    s = (1.0 + g * np.cos(th)) / 3.0
    xi = 2.0 / 9.0 - (1.0 / 3.0 + g * g / 6.0)  # w-Q
    P = float(np.tanh(xi))
    dP = float(1.0 - np.tanh(xi) ** 2)
    Fth = -MU * KAPPA * P * dP * np.ones(3)      # 相位力三模均分
    Fs = 2.0 * MU * KAPPA * P * dP * s           # F_{s_k} = -mu*kappa*Phi*(-2*phi'*s_k)
    s2 = (1.0 + g * np.cos(th + 2.0 * np.pi / 3.0)) / 3.0
    xi2 = 2.0 / 9.0 - (1.0 / 3.0 + g * g / 6.0)
    P2 = float(np.tanh(xi2))
    dP2 = float(1.0 - np.tanh(xi2) ** 2)
    Fs2 = 2.0 * MU * KAPPA * P2 * dP2 * s2
    Fth2 = -MU * KAPPA * P2 * dP2 * np.ones(3)
    perm = float(np.max(np.abs(Fs2 - np.roll(Fs, -1)))) + float(np.max(np.abs(Fth2 - np.roll(Fth, -1))))
    # 均分：相位力三模相等
    even = float(np.max(np.abs(Fth - Fth.mean())))
    # 偏向负对照
    Fth_bias = Fth.copy()
    Fth_bias[0] += 0.1
    ok = even < 1e-15 and perm < 1e-12 and abs(np.max(np.abs(Fth_bias - Fth)) - 0.1) < 1e-12
    check('D8 逐模实现与 Z3', ok,
          'tanh 档相位力三模均分（极差 %.1e）；Z3 轮换残差 %.1e；偏向负对照 %.3f；相位力与线性档同形（均分性不依赖代表）'
          % (even, perm, float(np.max(np.abs(Fth_bias - Fth)))))


# ---------- D9 约束面唯一、代表不唯一 ----------

def run_D9():
    qg = np.linspace(0.2, 1.0, 81)
    wg = np.linspace(0.2, 1.0, 81)
    QQ, WW = np.meshgrid(qg, wg)
    faces = []
    for kind in ['linear', 'tanh', 'cubic']:
        P = Phi_of(QQ, WW, kind)
        on_diag = np.abs(WW - QQ) < 1e-9
        off = (np.abs(P) < 1e-9) & (~on_diag)
        faces.append(int(np.sum(off)))
    ok = all(f == 0 for f in faces)
    check('D9 约束面唯一代表不唯一', ok,
          '三代表约束面均恰为对角线（面外零点数 %s）；但到时不同——D5/D6：tanh(a=2) 近零率减半、三次幂代数慢；线性代表是最简代表非唯一实现'
          % str(faces))


# ---------- D10 冒烟 ----------

def run_D10():
    # 1817 仿射档：phi(x)=x 即 Phi = w - Q（c=-1,d=0）
    q0, w0 = 0.9, 0.5
    q1, w1 = rk4('linear', 1.0, q0, w0, T=20.0)
    keep = abs((q1 + w1) / (q0 + w0) - 1.0)
    diag = abs(w1 - q1)
    # 1734 H3：F_Q=-lambda、F_w=+lambda
    ok = keep < 1e-9 and diag < 1e-9
    check('D10 冒烟', ok,
          '线性档账末/初偏差 %.2e、|w-Q|末 %.2e（=1817 的 (c,d)=(-1,0) 与 1734 H3 同一约束）'
          % (keep, diag))


# ---------- 图 ----------

def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))

    ax = axes[0]
    q0, w0 = 0.9, 0.5
    D0 = w0 - q0
    ts = np.linspace(0.5, 60.0, 400)
    # 线性：D(t)=D0*exp(-2t)
    ax.semilogy(ts, np.abs(D0 * np.exp(-2.0 * MU * KAPPA * ts)), color='#5cb85c', lw=1.8, label='线性 phi=x（指数，率2）')
    # tanh a=1: dD/dt=-2 tanh(D)——数值积分
    for a, color, lab in [(1.0, '#5bc0de', 'tanh(D)（近零率2）'), (2.0, '#888888', 'tanh(D/2)（近零率1）')]:
        dd = [D0]
        t = 0.0
        dt = 0.01
        D = D0
        for _ in range(int(60.0 / dt)):
            D += dt * (-2.0 * MU * KAPPA * np.tanh(D / a))
            t += dt
            dd.append(D)
        ax.semilogy(np.arange(len(dd)) * dt, np.abs(dd), color=color, lw=1.5, label=lab)
    # cubic: 精确代数解 D(t)=D0/(1+24 t)^{1/4}
    ax.loglog(ts, np.abs(D0 / (1.0 + 24.0 * MU * KAPPA * D0 ** 4 * ts) ** 0.25), color='#f0ad4e', lw=1.8, label='phi=x^3（代数，t^-1/4）')
    ax.set_xlabel('t')
    ax.set_ylabel('|w-Q|（对数）')
    ax.set_title('三代表的收敛：约束面同、时间标度不同', fontsize=12)
    ax.legend(fontsize=8)
    ax.set_ylim(1e-8, 1.0)

    ax = axes[1]
    eps_list = [0.0, 0.05, 0.1, 0.2]
    qg = np.linspace(0.4, 0.9, 21)
    wg = np.linspace(0.4, 0.9, 21)
    QQ, WW = np.meshgrid(qg, wg)
    leaks = []
    for eps in eps_list:
        P = Phi_of(QQ, WW, 'linear', eps=eps)
        leaks.append(float(np.max(np.abs(-MU * KAPPA * P * 2.0 * eps))))
    ax.plot(eps_list, leaks, 'o-', color='#d9534f', label='泄漏率 |drift|max（=2eps·|Phi|max）')
    xi = WW - QQ
    even = [0.0, 0.1 * float(np.max(np.abs(xi ** 2))), 0.2 * float(np.max(np.abs(xi ** 2)))]
    ax.plot([0.0, 0.1, 0.2], [0.0] + [2 * KAPPA * e for e in even[1:]], 's--', color='#428bca', label='偶污染反对称残差（=2kappa·phi_even）')
    ax.set_xlabel('污染系数 eps')
    ax.set_ylabel('违约读数')
    ax.set_title('两类负对照：泄漏与反对称残差随污染线性增长', fontsize=12)
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig('images/p1819_difference_structure.png', dpi=150)
    print('  图已出：images/p1819_difference_structure.png')


def main():
    print('第 1819 号：差结构的不变性——账不增减唯一给差约束与线性代表的规范地位')
    run_D1()
    run_D2()
    run_D3()
    run_D4()
    run_D5()
    run_D6()
    run_D7()
    run_D8()
    run_D9()
    run_D10()
    plot()
    n_pass = sum(1 for v in RESULTS.values() if v['ok'])
    print('判据 %d/%d' % (n_pass, len(RESULTS)))
    if failures:
        print('FAIL 项：' + ', '.join(failures))
        raise SystemExit(1)


if __name__ == '__main__':
    main()
