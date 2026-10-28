# -*- coding: utf-8 -*-
"""三体碰撞的速度集合守恒与双频可积性（第1033号）

## 为什么问这个

1028 号判定双频不破坏 kink-antikink 的弹性，但那只覆盖两体、且「弹性」
只是可积性的一项。可积系统对多体散射有一条更强的性质：因子化——多体
散射等价于两两散射的组合，其可观测面之一是**速度集合守恒**（碰后各
孤子的速度多重集与碰前相同，只发生相移与重排）。

本号测这一条。若双频的三体碰撞仍守恒速度集合，则双频在「因子化」这一
面上也不输；若速度被改变，则双频非可积，1025 号的岔路可直接裁定。

## 判据（先于实现写下）

F1 装置恒真档（SG）｜三体碰前后速度多重集的相对差
   期望：< 3%（可积性保证，速度只重排不改变）
F2 核心（EX）｜同款
   双向可判：< 3% → 因子化成立；≥ 3% → 双频非可积
F3 阴性对照（PERT）｜人为破坏可积性的扰动势
   期望：> 3%（证明判据能检出速度改变）

## 装置

三个同荷 kink，初速 (v₁, v₂, v₃) = (+0.4, 0.0, −0.4)，初位置 (−40, 0, +40)。
两侧向中心汇聚，先后各碰一次，最终三者散开。位置跟踪用能量密度局部极大
（每 kink 一个峰），速度取峰位置对时间的线性拟合斜率；速度多重集按升序
比较，绕开峰与 kink 的身份匹配问题。

演化器与势与 1028 号同：二阶 leapfrog，Δt=0.01、Δx=0.05，SG 用角折叠差分。
"""
import numpy as np

L = 400.0
N = 8001
DT = 0.01
V0S = (0.4, 0.0, -0.4)
X0S = (-40.0, 0.0, 40.0)
T_PRE = 60.0
T_POST_FROM = 150.0
T_END = 200.0
TOL = 0.03

S2 = np.sqrt(2.0)


def V_sg(p):
    return 1.0 - np.cos(p)


def V_ex(p):
    return 3.0 - np.cos(S2 * p) - 2.0 * np.cos(p / S2)


def V_pert(p):
    return V_ex(p) + 0.35 * (1.0 - np.cos(2.0 * p))


MODELS = {
    'SG': dict(V=V_sg, d0=2 * np.pi),
    'EX': dict(V=V_ex, d0=2 * np.pi * S2),
    'PERT': dict(V=V_pert, d0=2 * np.pi * S2),
}


def V_prime(phi, model):
    if model == 'SG':
        return np.sin(phi)
    if model == 'EX':
        return S2 * np.sin(S2 * phi) + S2 * np.sin(phi / S2)
    return S2 * np.sin(S2 * phi) + S2 * np.sin(phi / S2) + 0.7 * np.sin(2.0 * phi)


def build_kink(V, d0, n=4001):
    f = np.linspace(1e-6 * d0, (1 - 1e-6) * d0, n)
    integ = 1.0 / np.sqrt(2.0 * np.maximum(V(f), 1e-300))
    z = np.concatenate([[0.0], np.cumsum(0.5 * (integ[1:] + integ[:-1]) * np.diff(f))])
    z = z - np.interp(0.5 * d0, f, z)
    return z, f


def profile(model, x, c=0.0):
    """c 为整体平移：返回 f(x−c) 与 f'(x−c)。"""
    V, d0 = MODELS[model]['V'], MODELS[model]['d0']
    z, f = build_kink(V, d0)
    fx = np.interp(x - c, z, f, left=f[0], right=f[-1])
    return fx, np.sqrt(2.0 * V(fx))


def grads(phi, a, angular):
    if angular:
        d = (np.roll(phi, -1) - phi + np.pi) % (2 * np.pi) - np.pi
        return 0.5 * (d + np.roll(d, 1)) / a, (d - np.roll(d, 1)) / a ** 2
    return ((np.roll(phi, -1) - np.roll(phi, 1)) / (2 * a),
            (np.roll(phi, -1) - 2 * phi + np.roll(phi, 1)) / a ** 2)


def initial(model):
    x = (np.arange(N) - (N - 1) / 2.0) * (L / N)
    a = L / N
    phi = np.zeros_like(x)
    vel = np.zeros_like(x)
    for v, x0 in zip(V0S, X0S):
        g = 1.0 / np.sqrt(1.0 - v * v)
        f, fp = profile(model, g * x, g * x0)
        phi += f
        vel += -g * v * fp
    return phi, vel, x, a


def kink_centers(phi, x, d0, nk=3):
    """由拓扑穿越点定位每个 kink 的中心。

    第 j 个 kink 从 j*d0 跨到 (j+1)*d0，其中心对应 phi = base + (j+0.5)*d0。
    每个 kink 恰好一个穿越点，故本函数每帧稳定返回 nk 个中心。
    以左端场值为基准取 levels，避免 phi 整体漂移时穿越点丢失（1028 号实测过）。

    前两版用能量峰定位：双频势有两个内部极大、碰撞又激发辐射波包，
    每 kink 裂成两峰、碰后出现六峰，跟踪全乱。拓扑穿越不受这些影响。
    """
    base = phi[0]
    out = []
    for j in range(nk):
        lev = base + (j + 0.5) * d0
        sgn = phi - lev
        idx = np.where(sgn[:-1] * sgn[1:] <= 0)[0]
        if len(idx) == 0:
            return np.array([])
        i = idx[0]
        x0, x1 = x[i], x[i + 1]
        s0, s1 = sgn[i], sgn[i + 1]
        out.append(float(x0 - s0 * (x1 - x0) / (s1 - s0)))
    return np.array(out)


def run(model):
    V = MODELS[model]['V']
    d0 = MODELS[model]['d0']
    ang = (model == 'SG')
    phi, vel, x, a = initial(model)
    phi_l, phi_r = float(phi[0]), float(phi[-1])
    f_prev = phi - DT * vel
    f_cur = phi.copy()
    ts, centers = [], []
    nstep = int(round(T_END / DT))
    for n in range(nstep):
        _, lap = grads(f_cur, a, ang)
        f_next = 2 * f_cur - f_prev + DT ** 2 * (lap - V_prime(f_cur, model))
        # 拓扑场不是周期的（左端 0、右端 3*d0），周期边界会在接缝处制造
        # 一个永不消失的间断、持续把全场基准抬高（实测 t=10 时左端已从 0
        # 涨到 12.8，穿越层全部错位、跟踪失败）。改为固定端点。
        f_next[0] = phi_l
        f_next[-1] = phi_r
        if (n + 1) % 100 == 0:
            ts.append((n + 1) * DT)
            centers.append(kink_centers(f_cur, x, d0))
        f_prev, f_cur = f_cur, f_next
    return np.array(ts), centers


def speeds_from(ts, peaks, lo, hi):
    """窗内跟踪三个峰：每时刻按位置升序排成三列，各列做位置-时间线性拟合。

    find_peaks 已固定返回三个峰，故列数恒为三，不存在中途增减。"""
    sel = [(t, p) for t, p in zip(ts, peaks) if lo <= t <= hi and len(p) == 3]
    if len(sel) < 3:
        return np.array([])
    tt = np.array([t for t, _ in sel])
    pos = np.array([np.sort(p) for _, p in sel])       # (n_time, 3)
    vs = [np.polyfit(tt, pos[:, j], 1)[0] for j in range(3)]
    return np.sort(np.array(vs))


def main():
    res = {}
    print('=' * 70)
    got = {}
    for m in ('SG', 'EX', 'PERT'):
        ts, peaks = run(m)
        v_pre = speeds_from(ts, peaks, 0.0, T_PRE)
        v_post = speeds_from(ts, peaks, T_POST_FROM, T_END)
        got[m] = (v_pre, v_post)
        print('%-4s 碰前速度 %s' % (m, np.array2string(v_pre, precision=3)))
        print('     碰后速度 %s' % np.array2string(v_post, precision=3))
        if len(v_pre) and len(v_post) and len(v_pre) == len(v_post):
            dev = float(np.max(np.abs(v_post - v_pre)) / max(np.max(np.abs(v_pre)), 1e-9))
        else:
            dev = float('nan')
        got[m] = (v_pre, v_post, dev)
        print('     最大相对偏差 %.4f' % dev)

    ok1 = got['SG'][2] < TOL
    res['F1'] = (got['SG'][2], ok1)
    print('\nF1 装置恒真档（SG）：偏差 %.4f < %g -> %s'
          % (got['SG'][2], TOL, '通过' if ok1 else '判否'))
    ok2 = got['EX'][2] < TOL
    res['F2'] = (got['EX'][2], ok2)
    print('F2 核心（EX）：偏差 %.4f -> %s'
          % (got['EX'][2], '通过（因子化成立）' if ok2 else '判否（速度被改变）'))
    ok3 = not (got['PERT'][2] < TOL)
    res['F3'] = (got['PERT'][2], ok3)
    print('F3 阴性对照（PERT）：偏差 %.4f（应 ≥%g）-> %s'
          % (got['PERT'][2], TOL, '通过' if ok3 else '判否'))

    n_pass = sum(1 for v in res.values() if v[-1])
    print('\n' + '=' * 70)
    print('判据汇总：%d/%d' % (n_pass, len(res)))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 3.9))
    labels = ('initial', 'SG', 'EX', 'PERT')
    vals = [[v for v in V0S], list(got['SG'][0]), list(got['EX'][0]), list(got['PERT'][0])]
    for i, (lab, vs) in enumerate(zip(labels, vals)):
        if len(vs):
            ax[0].plot([i] * len(vs), vs, 'o', label=lab)
    ax[0].axhline(0, color='0.7', lw=0.6)
    ax[0].set_xticks(range(4))
    ax[0].set_xticklabels(labels)
    ax[0].set_ylabel('speed (pre-collision)')
    ax[0].legend(fontsize=8)
    ax[0].set_title('(a) pre-collision speed multiset')
    names = ('SG', 'EX', 'PERT')
    ax[1].bar(names, [got[m][2] for m in names], color=['tab:green', 'tab:blue', 'tab:red'])
    ax[1].axhline(TOL, color='k', ls=':', label='threshold 3%')
    ax[1].set_ylabel('max relative speed deviation')
    ax[1].legend(fontsize=8)
    ax[1].set_title('(b) speed-set conservation')
    fig.tight_layout()
    out = '验证脚本/图-第1033号-三体速度集合守恒.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('图已出：' + out)
    return res, got


if __name__ == '__main__':
    main()
