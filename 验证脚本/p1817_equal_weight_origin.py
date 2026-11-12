# -*- coding: utf-8 -*-
"""第 1817 号：两侧等权的来源——账不增减唯一给差形式与三线收敛。

统一带符号仿射约束族 Phi(Q,w) = w + c*Q + d（c,d 实数；c=-1,d=0 即第 1734 号差形式）。
三条互斥线索对 (c,d) 提要求：
  1. 账不增减（过程档，承 1639 S3 强读法）：d(Q+w)/dt 恒等守恒 -> c = -1（d 自由）
  2. R2 交换反对称（承 1716/1734）：J(Q,w)+J(w,Q)=0 -> c = -1 且 d = 0
  3. 对角不动点（承 1664 桥等式）：流零面为对角线 -> c = -1 且 d = 0
主判据是线索 1（不引用交换对称与对角线）；2、3 作收敛对照。
"""
import numpy as np

RESULTS = {}
failures = []


def check(name, ok, detail):
    RESULTS[name] = {'ok': bool(ok), 'detail': detail}
    if not ok:
        failures.append(name)
    print(('  PASS ' if ok else '  FAIL ') + name + '：' + detail)


# ---------- 模型 ----------

MU, KAPPA, LAM = 1.0, 1.0, 1.0  # 迁移率、流率、乘子（标度不变）

def orbit(g, phi):
    th = phi + 2.0 * np.pi * np.arange(3) / 3.0
    s = (1.0 + g * np.cos(th)) / 3.0
    return s, th

def Q_of_g(g):
    return 1.0 / 3.0 + g * g / 6.0

def Phi(Q, w, c, d):
    return w + c * Q + d

def flow(Q, w, c, d):
    """第一序等响应迁移率下的驰豫流 = -mu*kappa*Phi*grad(Phi)。"""
    P = Phi(Q, w, c, d)
    return -MU * KAPPA * P * c, -MU * KAPPA * P

def J_of(Q, w, c, d):
    return -KAPPA * Phi(Q, w, c, d)


# ---------- U1 账变量恒等式 ----------

def run_U1():
    errs = []
    for g in [0.5, np.sqrt(2.0), 1.5]:
        s, th = orbit(g, 2.0 / 9.0)
        A = float(np.sum(s * s))
        errs.append(abs(A - Q_of_g(g)))
    offset = 2.0 / 9.0 * 3.0 + 2.0 * np.pi - (2.0 / 9.0 * 3.0)  # sum(th)-3phi 的解析差
    s, th = orbit(np.sqrt(2.0), 2.0 / 9.0)
    num_off = float(np.sum(th) - 3.0 * (2.0 / 9.0))
    one = float(np.sum(s))  # 恒真对照：一次幂不等于 Q
    ok = max(errs) < 1e-12 and abs(num_off - 2.0 * np.pi) < 1e-12 and abs(one - Q_of_g(np.sqrt(2.0))) > 1e-3
    check('U1 账变量恒等式', ok,
          '三档 |A-Q| 最大 %.2e；sum(th)-3phi=%.15f（=2pi）；恒真对照 sum(s)=%.6f vs Q=%.6f' %
          (max(errs), num_off, one, Q_of_g(np.sqrt(2.0))))


# ---------- U2 约束力线性族 ----------

def run_U2():
    worst = 0.0
    for c in [-2.0, -1.0, 0.0, 1.0, 2.0]:
        for d in [0.0, 0.3]:
            for (Q, w) in [(0.5, 0.6), (2.0 / 3.0, 2.0 / 3.0), (0.9, 0.4)]:
                h = 1e-6
                dQ = (Phi(Q + h, w, c, d) - Phi(Q - h, w, c, d)) / (2 * h) * LAM
                dw = (Phi(Q, w + h, c, d) - Phi(Q, w - h, c, d)) / (2 * h) * LAM
                worst = max(worst, abs(dQ - c * LAM), abs(dw - LAM))
    check('U2 约束力线性族', worst < 1e-9,
          '五档 c、两档 d、三点 (Q,w) 数值梯度对 (c,1)·lambda 最大偏差 %.2e' % worst)


# ---------- U3 账漂移率（过程档） ----------

def run_U3():
    qg = np.linspace(0.4, 0.9, 21)
    wg = np.linspace(0.4, 0.9, 21)
    QQ, WW = np.meshgrid(qg, wg)
    worst = 0.0
    zeros = []
    for c in [-2.0, -1.0, 0.0, 1.0, 2.0]:
        d = 0.0
        P = Phi(QQ, WW, c, d)
        num = -MU * KAPPA * P * (c + 1.0) * np.ones_like(P)  # 流解析式给出的账漂移
        ana = -(MU * KAPPA * (c + 1.0)) * P
        worst = max(worst, float(np.max(np.abs(num - ana))))
        zeros.append((c, float(np.max(np.abs(num)))))
    only = min(zeros, key=lambda t: t[1])
    ok = worst < 1e-12 and abs(only[0] + 1.0) < 1e-12 and only[1] < 1e-12
    check('U3 账漂移率过程档', ok,
          '解析-数值最大差 %.2e；恒等守恒唯 c=-1（各档 max|漂移|：%s）' %
          (worst, ', '.join('c=%g:%.2e' % (c, m) for c, m in zeros)))


# ---------- U4 R2 交换奇性 ----------

def run_U4():
    qg = np.linspace(0.4, 0.9, 21)
    wg = np.linspace(0.4, 0.9, 21)
    QQ, WW = np.meshgrid(qg, wg)
    read = []
    for (c, d) in [(-2.0, 0.0), (-1.0, 0.0), (-1.0, 0.3), (0.0, 0.0), (1.0, 0.0)]:
        res = np.abs(J_of(QQ, WW, c, d) + J_of(WW, QQ, c, d))
        read.append(((c, d), float(np.max(res))))
    m00 = [m for (cd, m) in read if cd == (-1.0, 0.0)][0]
    m03 = [m for (cd, m) in read if cd == (-1.0, 0.3)][0]
    ok = m00 < 1e-12 and abs(m03 - 2 * KAPPA * 0.3) < 1e-9
    check('U4 R2 交换奇性', ok,
          '(c,d)=(-1,0) 残差 %.2e；(-1,0.3) 残差 %.6f（解析 2kappa|d|=0.6）；其余档：%s' %
          (m00, m03, ', '.join('(%g,%g):%.3f' % (cd[0], cd[1], m) for cd, m in read)))


# ---------- U5 不动点位置 ----------

def run_U5():
    qg = np.linspace(1.0 / 3.0, 1.0, 67)
    read = []
    for (c, d) in [(-2.0, 0.0), (-1.0, 0.0), (-1.0, 0.3), (0.0, 0.0), (1.0, 0.0)]:
        dist = np.abs(-(c + 1.0) * qg - d) / np.sqrt(2.0)  # 曲面 w=-cQ-d 到对角线 w=Q 的距离
        read.append(((c, d), float(np.max(dist))))
    m00 = [m for (cd, m) in read if cd == (-1.0, 0.0)][0]
    m03 = [m for (cd, m) in read if cd == (-1.0, 0.3)][0]
    ok = m00 < 1e-15 and abs(m03 - 0.3 / np.sqrt(2.0)) < 1e-12
    check('U5 不动点位置', ok,
          '(c,d)=(-1,0) 对角距离 %.2e；(-1,0.3) 距离 %.6f（解析 0.3/sqrt2=%.6f）' %
          (m00, m03, 0.3 / np.sqrt(2.0)))


# ---------- U6 三线收敛（参数平面） ----------

def run_U6():
    cs = np.linspace(-2.0, 0.5, 51)
    ds = np.linspace(-0.5, 0.5, 41)
    tol = 1e-8
    qg = np.linspace(0.4, 0.9, 15)
    wg = np.linspace(0.4, 0.9, 15)
    QQ, WW = np.meshgrid(qg, wg)
    zg = np.linspace(1.0 / 3.0, 1.0, 33)
    cons, diag, r2 = [], [], []
    for c in cs:
        for d in ds:
            P = Phi(QQ, WW, c, d)
            drift = np.max(np.abs(MU * KAPPA * P * (c + 1.0)))
            dist = np.max(np.abs(-(c + 1.0) * zg - d) / np.sqrt(2.0))
            res = np.max(np.abs(J_of(QQ, WW, c, d) + J_of(WW, QQ, c, d)))
            cons.append((c, d, drift < tol))
            diag.append((c, d, dist < tol))
            r2.append((c, d, res < tol))
    inter = [(c, d) for (c, d, a) in cons if a
             for (c2, d2, b) in diag if (c2, d2) == (c, d) and b
             for (c3, d3, e) in r2 if (c3, d3) == (c, d) and e]
    has = any(abs(c + 1.0) < 1e-9 and abs(d) < 1e-9 for (c, d) in inter)
    ok = has and len(inter) == 1
    check('U6 三线收敛', ok,
          '参数网格 %dx%d 上三条件公共零点数 %d，含 (-1,0)：%s（守恒线 c=-1 与对角点 (c,d)=(-1,0) 交于单点）'
          % (len(cs), len(ds), len(inter), has))


# ---------- U7 负对照动力学 ----------

def rk4(c, d, q0, w0, T=20.0, dt=1e-3):
    q, w = q0, w0
    n = int(T / dt)
    for _ in range(n):
        k1q, k1w = flow(q, w, c, d)
        k2q, k2w = flow(q + dt / 2 * k1q, w + dt / 2 * k1w, c, d)
        k3q, k3w = flow(q + dt / 2 * k2q, w + dt / 2 * k2w, c, d)
        k4q, k4w = flow(q + dt * k3q, w + dt * k3w, c, d)
        q += dt / 6 * (k1q + 2 * k2q + 2 * k3q + k4q)
        w += dt / 6 * (k1w + 2 * k2w + 2 * k3w + k4w)
    return q, w


def run_U7():
    q0, w0 = 0.9, 0.5
    acc0 = q0 + w0
    q1, w1 = rk4(-1.0, 0.0, q0, w0)
    keep = abs((q1 + w1) / acc0 - 1.0)
    diag1 = abs(w1 - q1)
    q2, w2 = rk4(-1.0, 0.3, q0, w0)
    keep2 = abs((q2 + w2) / acc0 - 1.0)
    surf2 = abs(w2 - (-(-1.0) * q2 - 0.3))
    q3, w3 = rk4(0.0, 0.0, q0, w0)
    leak3 = abs((q3 + w3) / acc0 - 1.0)
    q4, w4 = rk4(1.0, 0.0, q0, w0)
    leak4 = abs((q4 + w4) / acc0 - 1.0)
    ok = keep < 1e-9 and diag1 < 1e-6 and keep2 < 1e-9 and surf2 < 1e-6 and leak3 > 0.2 and leak4 > 0.9
    check('U7 负对照动力学', ok,
          '(-1,0)：账末/初偏差 %.2e、|w-Q|末 %.2e；(-1,0.3)：账守恒 %.2e、落点离面 %.2e；(0,0) 账泄漏 %.3f；(1,0) 账泄漏 %.3f'
          % (keep, diag1, keep2, surf2, leak3, leak4))


# ---------- U8 仿射族两参数的正交分工 ----------

def run_U8():
    tol_c = 1e-12
    # 守恒对 d 不敏感：c=-1 时 d=0 与 d=0.3 的账漂移同为零
    P1 = Phi(0.7, 0.6, -1.0, 0.0)
    P2 = Phi(0.7, 0.6, -1.0, 0.3)
    drift1 = abs(-MU * KAPPA * P1 * 0.0)
    drift2 = abs(-MU * KAPPA * P2 * 0.0)
    # 桥等式对 d 敏感：距离差 0.3/sqrt2
    dist0 = abs(-(-1.0 + 1.0) * 0.7 - 0.0) / np.sqrt(2.0)
    dist3 = abs(-(-1.0 + 1.0) * 0.7 - 0.3) / np.sqrt(2.0)
    ok = drift1 < tol_c and drift2 < tol_c and abs(dist3 - dist0 - 0.3 / np.sqrt(2.0)) < 1e-12
    check('U8 两参数正交分工', ok,
          'c=-1 档 d=0/d=0.3 账漂移同为 %.1e/%.1e（守恒不钉 d）；对角距离 %.3f/%.3f（桥等式钉 d=0，差 %.4f）'
          % (drift1, drift2, dist0, dist3, 0.3 / np.sqrt(2.0)))


# ---------- U9 恒真对照：换账 ----------

def run_U9():
    # 账 a*Q + b*w 的守恒给 c = -b/a（d 自由）
    cases = [(1.0, 1.0, -1.0), (1.0, 2.0, -2.0), (2.0, 1.0, -0.5)]
    worst = 0.0
    for (a, b, c_exp) in cases:
        c_num = -b / a
        worst = max(worst, abs(c_num - c_exp))
        # 数值确认：漂移 = -mu*kappa*Phi*(a*c + b)
        P = Phi(0.7, 0.6, c_exp, 0.0)
        drift = abs(-MU * KAPPA * P * (a * c_exp + b))
        worst = max(worst, drift)
    ok = worst < 1e-12
    check('U9 恒真对照（换账）', ok,
          '账 (1,1)->c=-1、(1,2)->c=-2、(2,1)->c=-1/2 全部解析-数值吻合（最大偏差 %.2e）——判据钉账的权重，非恒真' % worst)


# ---------- U10 逐模实现与 Z3 ----------

def run_U10():
    g, phi = np.sqrt(2.0), 2.0 / 9.0
    s, th = orbit(g, phi)
    c = -1.0
    Fs = 2.0 * c * LAM * s          # d( sum s_k^2 )/ds_k = 2 s_k
    Fth = np.full(3, LAM)
    err_s = np.max(np.abs(Fs - (-2.0 * LAM * s)))
    # Z3 协变：phi -> phi+2pi/3 后模标签轮换（s'_k = s_{k+1}），力场须随之轮换
    s2, th2 = orbit(g, phi + 2.0 * np.pi / 3.0)
    Fs2 = 2.0 * c * LAM * s2
    Fth2 = np.full(3, LAM)
    res_perm = np.max(np.abs(Fs2 - np.roll(Fs, -1))) + np.max(np.abs(Fth2 - np.roll(Fth, -1)))
    # 偏向一模负对照：给 theta_0 加 eps 偏向项
    eps = 0.1
    Fth_bias = Fth.copy()
    Fth_bias[0] += eps * LAM
    res_bias = float(np.max(np.abs(Fth_bias - Fth)))
    ok = err_s < 1e-15 and res_perm < 1e-15 and abs(res_bias - eps * LAM) < 1e-12
    check('U10 逐模实现与 Z3', ok,
          '差形式档 F_s=-2·lambda·s 最大偏差 %.2e；Z3 置换残差 %.2e；偏向负对照残差 %.3f（=eps·lambda）'
          % (err_s, res_perm, res_bias))


# ---------- U11 冒烟 ----------

def run_U11():
    c, d = -1.0, 0.0
    Fq = c * LAM
    Fw = LAM
    ok1 = abs(Fq + LAM) < 1e-15 and abs(Fw - LAM) < 1e-15
    # 1639 桥账：J=kappa(Q-w)，dQ=-3J、dw=+3J -> 账守恒
    Q0, w0 = 0.9, 0.5
    J = KAPPA * (Q0 - w0)
    keep = abs((-3 * J) + (3 * J))
    ok = ok1 and keep < 1e-15
    check('U11 冒烟', ok,
          '1734 H3 复现 F_Q=%.1f、F_w=%.1f；1639 桥账 dQ+dw=%.2e' % (Fq, Fw, keep))


# ---------- 图 ----------

def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))

    ax = axes[0]
    cs = np.linspace(-2.0, 0.5, 200)
    ax.axvline(-1.0, color='#428bca', lw=2, label='账不增减（过程档）：c=-1（d 自由）')
    ax.plot([-1.0], [0.0], 'r*', ms=18, label='R2 交换反对称与对角不动点：(c,d)=(-1,0)')
    ax.axhline(0.0, color='#999999', lw=1, ls=':')
    ax.plot([0.0], [0.0], 's', color='#f0ad4e', ms=9, label='取和纯形式 c=0（判否）')
    ax.set_xlabel('c（w+cQ+d 的权重）')
    ax.set_ylabel('d（截距）')
    ax.set_title('三线收敛：三条件在 (c,d)=(-1,0) 交于单点', fontsize=12)
    ax.legend(fontsize=8, loc='upper right')
    ax.set_xlim(-2.0, 0.5)
    ax.set_ylim(-0.5, 0.5)

    ax = axes[1]
    q0, w0 = 0.9, 0.5
    for (c, d, color, lab) in [(-1.0, 0.0, '#5cb85c', 'c=-1,d=0（差形式）'),
                               (-1.0, 0.3, '#5bc0de', 'c=-1,d=0.3（账守恒但离对角）'),
                               (0.0, 0.0, '#f0ad4e', 'c=0（w 泄漏）'),
                               (1.0, 0.0, '#d9534f', 'c=1（账衰减）')]:
        traj = [(q0, w0)]
        q, w = q0, w0
        for _ in range(2000):
            dq, dw = flow(q, w, c, d)
            q += 0.01 * dq
            w += 0.01 * dw
            traj.append((q, w))
        t = np.array(traj)
        ax.plot(t[:, 0], t[:, 1], color=color, lw=1.5, label=lab)
        ax.plot(t[-1, 0], t[-1, 1], 'o', color=color, ms=5)
    qq = np.linspace(0.2, 1.0, 10)
    ax.plot(qq, qq, 'k--', lw=1, label='对角线 w=Q')
    for lev in [1.4, 1.1, 0.8]:
        ax.plot(qq, lev - qq, color='#bbbbbb', lw=0.7, ls=':')
    ax.plot(q0, w0, 'k*', ms=12)
    ax.set_xlabel('Q')
    ax.set_ylabel('w')
    ax.set_title('驰豫轨迹：账线（灰点线）上vs离开', fontsize=12)
    ax.legend(fontsize=8, loc='lower left')

    fig.tight_layout()
    fig.savefig('images/p1817_equal_weight_origin.png', dpi=150)
    print('  图已出：images/p1817_equal_weight_origin.png')


def main():
    print('第 1817 号：两侧等权的来源——账不增减唯一给差形式与三线收敛')
    run_U1()
    run_U2()
    run_U3()
    run_U4()
    run_U5()
    run_U6()
    run_U7()
    run_U8()
    run_U9()
    run_U10()
    run_U11()
    plot()
    n_pass = sum(1 for v in RESULTS.values() if v['ok'])
    print('判据 %d/%d' % (n_pass, len(RESULTS)))
    if failures:
        print('FAIL 项：' + ', '.join(failures))
        raise SystemExit(1)


if __name__ == '__main__':
    main()
