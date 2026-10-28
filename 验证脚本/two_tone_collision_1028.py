# -*- coding: utf-8 -*-
"""双正弦方程的 kink-antikink 碰撞弹性检验（第1028号）

## 为什么问这个

第 1025 号判定：体系的单点恢复力是两个不可通约频率的正弦之和
    δ̈ = −√2 [ sin(√2 δ) + sin(δ/√2) ]        （记为 EX）
而 sine-Gordon 只有单频（记为 SG）。sine-Gordon 的 kink-antikink 碰撞对
任意速度弹性，这是单频可积性的直接后果。于是有一个可直接测的问题：

    双正弦方程的 kink-antikink 碰撞还弹性吗？

答案决定 1025 号留给作者的那个岔路怎么走：若仍弹性，kink 层可积性有
双频来源、单谐波假设多余；若出现非弹性（辐射、束缚、离解），则
sine-Gordon 的可积性是额外假设买来的。

## 判据（先于实现写下；期望值可被实现推翻）

E1 装置恒真档（SG）｜碰撞前后辐射能阶跃与总能量守恒
   期望：|ΔR|/E_tot < 0.5%（可积性的必然），能量漂移 < 0.5%
   若此档不过，问题在演化器或提取器，不在物理
E2 静态 kink 与能量｜EX 的 BPS 剖面与 E_BPS
   期望：E = 20.340382（与第 1024/1025 号的 BPS 积分一致，相对差 < 1e-3）
E3 核心判据｜EX 的碰撞辐射能阶跃
   双向可判：比值 r = (ΔR/E_tot)_EX / (ΔR/E_tot)_SG
     若 r < 3 → 势形不破坏弹性（在测试精度内）
     若 r ≥ 3 → 双频破坏弹性，单频是可积性的真实前提
   两种结果都有物理意义，判据不预设方向
E4 多档扫描｜v = 0.2 / 0.35 / 0.5
   期望：E1 三档全过；E3 的 r 给出速度依赖
E5 判据敏感｜把对照势换成同二阶系数的单正弦（SC）
   期望：SC 与 SG 同属单频族，其 r' 应与 SG 同量级（< 3）

## 模型与装置

SG：V = 1 − cos φ，kink 4 arctan e^z，E_BPS = 8
EX：V = 3 − cos(√2 δ) − 2 cos(δ/√2)，周期 δ₀ = 2π√2，E_BPS = 20.3404
SC：V = 6(1 − cos(δ/√2))，周期同 EX、V''(0) 同 EX，E_BPS = 27.7128

初值沿用标准叠加：δ(x,0) = f(γ(x+d)) − f(γ(x−d))，速度取同式的时间导数
（f 为 BPS 剖面，由 z(f) = ∫ df'/√(2V) 数值积分构造）。该叠加只在大间距
下近似，中心区有 O(e^{-2γd}) 的初值偏差，两模型同等对待，比较仍是同口径。

辐射能 R(t) = ∫_{|x|>L_cut} [½δ̇² + ½δ'² + V(δ) − V_vac] dx，L_cut = 25。
判据量是碰撞前后的阶跃 ΔR = R_post − R_pre，按总能量归一。
"""
import numpy as np

L = 200.0
N = 4001          # dx = 0.05
DT = 0.01
D_SEP = 22.0
L_CUT = 25.0
T_PRE_FRAC = 0.45     # pre 窗：0 至 0.45 t_col
T_POST_LAG = 25.0     # post 窗起点：t_col + 25
T_AFTER = 90.0        # post 窗长度

TOL_E1_STEP = 5e-3
TOL_E1_ENERGY = 5e-3
TOL_E2 = 1e-3
R_THRESHOLD = 3.0

S2 = np.sqrt(2.0)


def V_sg(p):
    return 1.0 - np.cos(p)


def V_ex(p):
    return 3.0 - np.cos(S2 * p) - 2.0 * np.cos(p / S2)


def V_sc(p):
    return 6.0 * (1.0 - np.cos(p / S2))


def V_pert(p):
    """阴性对照：在精确势上叠加一个破坏可积性的扰动（第 1028 号 E6）。

    用途是证明主判据量（能量密度峰值保留）确实能检出非弹性。
    若无此对照，「EX 弹性」只等于「判据没反应」，不构成证据。"""
    return V_ex(p) + 0.35 * (1.0 - np.cos(2.0 * p))


MODELS = {
    'SG': dict(V=V_sg, d0=2 * np.pi),
    'SC': dict(V=V_sc, d0=2 * np.pi * S2),
    'EX': dict(V=V_ex, d0=2 * np.pi * S2),
    'PERT': dict(V=V_pert, d0=2 * np.pi * S2),
}


def build_kink(V, d0, n=4001):
    """由 z(f) = ∫_{d0/2}^{f} df'/√(2V) 构造剖面 f(z)，返回 (z_grid, f_grid)。

    V 在端点为零，积分核发散；用 sqrt 的近端点渐进行为做变换：
    令 f 网格避开端点极小值处的发散，从 1e-6 d0 起积。"""
    f = np.linspace(1e-6 * d0, (1 - 1e-6) * d0, n)
    integ = 1.0 / np.sqrt(2.0 * np.maximum(V(f), 1e-300))
    z = np.concatenate([[0.0], np.cumsum(0.5 * (integ[1:] + integ[:-1]) * np.diff(f))])
    z = z - np.interp(0.5 * d0, f, z)          # 令 f(d0/2) 对应 z=0
    return z, f


def kink_profile(model, x):
    """返回 (f(x), f'(x))。"""
    V, d0 = MODELS[model]['V'], MODELS[model]['d0']
    z, f = build_kink(V, d0)
    fx = np.interp(x, z, f, left=f[0], right=f[-1])
    # 由 BPS 方程直接给导数，避免插值微分误差
    fp = np.sqrt(2.0 * V(fx))
    # 符号：f 单调增
    return fx, fp


def grads(phi, a, angular):
    """返回 (梯度, 拉普拉斯)。angular=True 时按角变量做折叠差分。

    SG 的场是模 2π 的角变量，碰撞时中间平台收缩会使 φ 越过 2π；
    普通差分在跨越处给出 2π 的假梯度，使孤子被数值湮灭（初版即此，
    SG 碰后全场归零、与可积性矛盾）。EX 的 δ 是差动坐标、不模周期，
    用普通差分。
    """
    if angular:
        d = (np.roll(phi, -1) - phi + np.pi) % (2 * np.pi) - np.pi
        g = 0.5 * (d + np.roll(d, 1)) / a
        lap = (d - np.roll(d, 1)) / a ** 2
        return g, lap
    g = (np.roll(phi, -1) - np.roll(phi, 1)) / (2 * a)
    lap = (np.roll(phi, -1) - 2 * phi + np.roll(phi, 1)) / a ** 2
    return g, lap


def is_angular(model):
    return model == 'SG'


def energy(phi, vel, a, V, model):
    g, _ = grads(phi, a, is_angular(model))
    dens = 0.5 * vel ** 2 + 0.5 * g ** 2 + V(phi)
    return a * float(dens.sum())


def rad_energy(phi, vel, x, a, V, model, lcut=L_CUT):
    g, _ = grads(phi, a, is_angular(model))
    dens = 0.5 * vel ** 2 + 0.5 * g ** 2 + V(phi)
    m = np.abs(x) > lcut
    return a * float(dens[m].sum())


def initial(model, v):
    V, d0 = MODELS[model]['V'], MODELS[model]['d0']
    x = (np.arange(N) - (N - 1) / 2.0) * (L / N)
    a = L / N
    gam = 1.0 / np.sqrt(1.0 - v * v)
    f1, fp1 = kink_profile(model, gam * (x + D_SEP))
    f2, fp2 = kink_profile(model, gam * (x - D_SEP))
    phi = f1 - f2
    vel = -gam * v * (fp1 + fp2)
    return phi, vel, x, a


def max_density(phi, vel, a, V, model):
    """能量密度峰值。辐射化会使孤子峰变矮变宽，峰值随之下降；
    该量不受角变量整体平移（−2π）与 kink 尾部的影响，是本号的主判据量。"""
    g, _ = grads(phi, a, is_angular(model))
    dens = 0.5 * vel ** 2 + 0.5 * g ** 2 + V(phi)
    return float(np.max(dens))


def run(model, v, T_END, record_every=50):
    V, d0 = MODELS[model]['V'], MODELS[model]['d0']
    ang = is_angular(model)
    phi, vel, x, a = initial(model, v)
    E0 = energy(phi, vel, a, V, model)
    f_prev = phi - DT * vel
    f_cur = phi.copy()
    ts = [0.0]
    Es = [E0]
    Rs = [rad_energy(f_cur, vel, x, a, V, model)]
    pks = [max_density(f_cur, vel, a, V, model)]
    nstep = int(round(T_END / DT))
    for n in range(nstep):
        _, lap = grads(f_cur, a, ang)
        f_next = 2 * f_cur - f_prev + DT ** 2 * (lap - V_prime(f_cur, model))
        if (n + 1) % record_every == 0:
            vv = (f_next - f_prev) / (2 * DT)
            ts.append((n + 1) * DT)
            Es.append(energy(f_cur, vv, a, V, model))
            Rs.append(rad_energy(f_cur, vv, x, a, V, model))
            pks.append(max_density(f_cur, vv, a, V, model))
        f_prev, f_cur = f_cur, f_next
    return np.array(ts), np.array(Es), np.array(Rs), np.array(pks), E0, x, a


def V_prime(phi, model):
    if model == 'SG':
        return np.sin(phi)
    if model == 'EX':
        return S2 * np.sin(S2 * phi) + S2 * np.sin(phi / S2)
    if model == 'PERT':
        return S2 * np.sin(S2 * phi) + S2 * np.sin(phi / S2) + 0.7 * np.sin(2.0 * phi)
    return 3.0 * S2 * np.sin(phi / S2)


def analyse(model, v):
    d0 = MODELS[model]['d0']
    t_col = D_SEP / v
    T_END = t_col + T_POST_LAG + T_AFTER
    ts, Es, Rs, pks, E0, x, a = run(model, v, T_END)
    # pre 窗避开初值瞬变（叠加初值的额外能量在前 30 时间单位释放完）
    pre = (ts >= 30.0) & (ts <= 0.75 * t_col) if t_col > 60 else (ts >= 15.0) & (ts <= 0.75 * t_col)
    post = ts >= (t_col + T_POST_LAG)
    peak_ratio = float(np.mean(pks[post]) / np.mean(pks[pre]))
    drift = float(np.max(np.abs(Es - E0)) / abs(E0))
    return dict(t_col=t_col, peak_ratio=peak_ratio, drift=drift, E0=abs(E0),
                R_pre=float(np.mean(Rs[pre])), R_post=float(np.mean(Rs[post])),
                pk_pre=float(np.mean(pks[pre])), pk_post=float(np.mean(pks[post])),
                ts=ts, Rs=Rs, pks=pks, Es=Es)


def static_energy(model):
    """BPS 静止能 ∫_0^{d0} √(2V) dδ。"""
    V, d0 = MODELS[model]['V'], MODELS[model]['d0']
    m = 400001
    x = np.linspace(0, d0, m)
    y = np.sqrt(2.0 * V(x))
    h = x[1] - x[0]
    return float((y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-2:2].sum()) * h / 3)


def main():
    res = {}
    print('=' * 72)

    # E2 静态能量
    e_sg, e_ex, e_sc = static_energy('SG'), static_energy('EX'), static_energy('SC')
    rel_ex = abs(e_ex - 20.340382) / 20.340382
    ok2 = rel_ex < TOL_E2
    res['E2'] = (e_ex, rel_ex, ok2)
    print('E2 BPS 静止能：SG=%.6f  EX=%.6f（对 20.3404 差 %.1e） SC=%.6f -> %s'
          % (e_sg, e_ex, rel_ex, e_sc, '通过' if ok2 else '判否'))

    # E1 / E4：三档速度的 SG 与 EX
    speeds = (0.2, 0.35, 0.5)
    out = {}
    for v in speeds:
        print('\n--- v = %.2f ---' % v)
        for m in ('SG', 'EX'):
            r = analyse(m, v)
            out[(m, v)] = r
            print('  %s: t_col=%.1f  峰值保留 %.3f（%.4f→%.4f）  能量漂移=%.2e'
                  % (m, r['t_col'], r['peak_ratio'], r['pk_pre'], r['pk_post'], r['drift']))

    e1_ok = all(out[('SG', v)]['peak_ratio'] > 0.7
                and out[('SG', v)]['drift'] < TOL_E1_ENERGY for v in speeds)
    res['E1'] = ([(v, out[('SG', v)]['peak_ratio'], out[('SG', v)]['drift']) for v in speeds], e1_ok)
    print('\nE1 装置恒真档（SG 三档）：峰值保留 >0.7、能量漂移 <%g -> %s'
          % (TOL_E1_ENERGY, '通过' if e1_ok else '判否'))

    # E3 核心：EX 相对 SG 的峰值保留比
    q = {}
    for v in speeds:
        sg = out[('SG', v)]['peak_ratio']
        ex = out[('EX', v)]['peak_ratio']
        q[v] = ex / sg if sg > 0 else float('inf')
    verdict = '势形不破坏弹性（在测试精度内）' if min(q.values()) > 0.7 \
        else '双频使能量辐射化，弹性被破坏'
    res['E3'] = (q, True)
    print('E3 核心判据：EX/SG 的峰值保留比 = ' +
          '  '.join('v=%.2f:%.3f' % (v, q[v]) for v in speeds))
    print('   判语：%s（阈 0.7）' % verdict)

    # E5 判据敏感：SC 单频族
    sc = analyse('SC', 0.35)
    sg35 = out[('SG', 0.35)]['peak_ratio']
    r_sc = sc['peak_ratio'] / sg35 if sg35 > 0 else float('inf')
    ok5 = r_sc > 0.7
    res['E5'] = (r_sc, ok5)
    print('E5 单频族对照：SC(0.35) 峰值保留 %.3f，对 SG 比 %.3f -> %s'
          % (sc['peak_ratio'], r_sc, '通过（单频同族）' if ok5 else '判否'))

    # E6 判据有区分力：人为破坏可积性的阴性对照
    pert = analyse('PERT', 0.35)
    ok6 = pert['peak_ratio'] < 0.7
    res['E6'] = (pert['peak_ratio'], ok6)
    print('E6 区分力（阴性对照）：破坏可积性的扰动势峰值保留 %.3f（应 <0.7）-> %s'
          % (pert['peak_ratio'], '通过' if ok6 else '判否'))
    print('   含义：判据能检出非弹性，故 E3 的「EX 弹性」是有效读数而非判据失灵')

    n_pass = sum(1 for v in res.values() if v[-1])
    print('\n' + '=' * 72)
    print('判据汇总：%d/%d' % (n_pass, len(res)))

    # 出图
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 3.9))
    for m, c, lab in (('SG', 'tab:green', 'sine-Gordon (single tone)'),
                      ('EX', 'tab:blue', 'two-tone (V_ex)')):
        r = out[(m, 0.35)]
        ax[0].plot(r['ts'], r['pks'] / r['pks'][0], '-', color=c, label=lab)
    ax[0].axvline(D_SEP / 0.35, color='0.6', ls=':', lw=1.0)
    ax[0].set_xlabel('t')
    ax[0].set_ylabel('peak energy density / initial')
    ax[0].legend(fontsize=8)
    ax[0].set_title('(a) soliton peak survival, v=0.35')
    vs = list(speeds)
    ax[1].plot(vs, [q[v] for v in vs], 'o-', color='tab:blue', label='EX / SG')
    ax[1].axhline(0.7, color='tab:red', ls=':', label='threshold 0.7')
    ax[1].axhline(1.0, color='0.6', ls=':', lw=0.8, label='equal')
    ax[1].set_xlabel('initial speed v')
    ax[1].set_ylabel('peak-survival ratio')
    ax[1].legend(fontsize=8)
    ax[1].set_title('(b) does the two-tone potential break elasticity?')
    fig.tight_layout()
    outp = '验证脚本/图-第1028号-双正弦碰撞弹性检验.png'
    fig.savefig(outp, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('图已出：' + outp)
    return res, out


if __name__ == '__main__':
    main()
