# -*- coding: utf-8 -*-
"""三体相移可加性与双频因子化定案（第1037号）

## 为什么问这个

1028 号（两体弹性）与 1033 号（三体速度集合）都显示双频与 sine-Gordon
无差别，但两者都是因子化的**必要非充分**条件。真正的判据是相移可加性：
多体散射中每个孤子的净位移，等于它与其余各孤子单独碰撞的相移之和。

本号用最干净的对称装置测它：

    静止的 kink 3 位于 x = 0；kink 1 从 x = −40 以 v = +0.6 撞它；
    kink 2 从 x = +40 以 v = −0.6 撞它（仅三体档）。

两体档只放 3 与 1，测 kink 3 的位移 Δ₃₁。三体档两侧同时撞，测 Δ₃⁽³⁾。
由左右对称，可加性预言 Δ₃⁽³⁾ = Δ₃₁ + Δ₃₂ = 2Δ₃₁。

## 判据（先于实现写下）

G1 装置恒真档（SG）｜r = Δ₃⁽³⁾ / (2Δ₃₁)，对 1 的相对差
   期望：< 5%（可积性保证因子化）
G2 核心（EX）｜同款
   双向可判：< 5% → 因子化成立，双频非可积不能成立；≥ 5% → 双频非可积
G3 阴性对照（PERT）｜人为破坏可积性的扰动势
   期望：≥ 5%（证明判据能检出非因子化）

## 装置

kink 中心由拓扑穿越点给出（1033 号的 kink_centers）；kink 3 取「|x| 最小的
那个中心」——碰后 1 与 2 走远，3 的位移仅数单位，故该识别在整个窗口内稳定。
相移取碰前/碰后位置-时间线性拟合的截距差。边界固定端点（拓扑场非周期）。
"""
import numpy as np

L = 300.0
N = 3000
DT = 0.02
T_PRE = (0.0, 50.0)
T_POST = (150.0, 200.0)
T_END = 200.0
V_FAST = 0.6
V_SLOW = 0.3
X_SEP = 40.0
TOL = 0.05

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
    return z - np.interp(0.5 * d0, f, z), f


def profile(model, x, c=0.0):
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


def kink_centers(phi, x, d0, nk):
    base = phi[0]
    out = []
    for j in range(nk):
        lev = base + (j + 0.5) * d0
        sgn = phi - lev
        idx = np.where(sgn[:-1] * sgn[1:] <= 0)[0]
        if len(idx) == 0:
            return np.array([])
        i = idx[0]
        out.append(float(x[i] - sgn[i] * (x[i + 1] - x[i]) / (sgn[i + 1] - sgn[i])))
    return np.array(out)


def run(model, mode):
    """mode: '31' 只放 1 与 3；'32' 只放 2 与 3；'3' 三者同时。

    对称装置的位移会相消（两侧同时撞 kink 3，一左一右），所以两体档与三体
    档必须用不对称速度：1 快（0.6）、2 慢（0.3）。可加性预言
    Δ₃⁽³⁾ = Δ₃₁ + Δ₃₂，其中两项符号相反、大小不同，和不为零。"""
    V, d0 = MODELS[model]['V'], MODELS[model]['d0']
    ang = (model == 'SG')
    x = (np.arange(N) - (N - 1) / 2.0) * (L / N)
    a = L / N
    phi = np.zeros_like(x)
    vel = np.zeros_like(x)
    starts = [(0.0, 0.0)]
    if mode in ('31', '3'):
        starts.append((-X_SEP, V_FAST))
    if mode in ('32', '3'):
        starts.append((X_SEP, -V_SLOW))
    nk = len(starts)
    for x0, v in starts:
        g = 1.0 / np.sqrt(1.0 - v * v)
        f, fp = profile(model, g * x, g * x0)
        phi += f
        vel += -g * v * fp
    phi_l, phi_r = float(phi[0]), float(phi[-1])
    f_prev = phi - DT * vel
    f_cur = phi.copy()
    ts, cen = [], []
    for n in range(int(round(T_END / DT))):
        _, lap = grads(f_cur, a, ang)
        f_next = 2 * f_cur - f_prev + DT ** 2 * (lap - V_prime(f_cur, model))
        f_next[0] = phi_l
        f_next[-1] = phi_r
        if (n + 1) % 50 == 0:
            c = kink_centers(f_cur, x, d0, nk)
            if len(c) == nk:
                ts.append((n + 1) * DT)
                cen.append(float(c[np.argmin(np.abs(c))]))   # kink 3：最靠近原点
        f_prev, f_cur = f_cur, f_next
    return np.array(ts), np.array(cen)


def shift(model, mode):
    ts, cen = run(model, mode)
    pre = (ts >= T_PRE[0]) & (ts <= T_PRE[1])
    post = (ts >= T_POST[0]) & (ts <= T_POST[1])
    if pre.sum() < 5 or post.sum() < 5:
        return float('nan')
    c_pre = np.polyfit(ts[pre], cen[pre], 1)
    c_post = np.polyfit(ts[post], cen[post], 1)
    return float(c_post[1] - c_pre[1])


def main():
    res = {}
    print('=' * 70)
    got = {}
    for m in ('SG', 'EX', 'PERT'):
        d31 = shift(m, '31')
        d32 = shift(m, '32')
        d3 = shift(m, '3')
        den = d31 + d32
        r = d3 / den if abs(den) > 1e-12 else float('nan')
        got[m] = (d31, d32, d3, r)
        print('%-4s Δ₃₁=%.5f  Δ₃₂=%.5f  和=%.5f  Δ₃⁽³⁾=%.5f  r=%.4f'
              % (m, d31, d32, den, d3, r))

    e1 = abs(got['SG'][3] - 1.0)
    ok1 = e1 < TOL
    res['G1'] = (got['SG'][3], ok1)
    print('\nG1 装置恒真档（SG）：|r−1|=%.4f < %g -> %s'
          % (e1, TOL, '通过' if ok1 else '判否'))
    e2 = abs(got['EX'][3] - 1.0)
    ok2 = e2 < TOL
    res['G2'] = (got['EX'][3], ok2)
    print('G2 核心（EX）：|r−1|=%.4f -> %s'
          % (e2, '通过（因子化成立）' if ok2 else '判否（双频非可积）'))
    e3 = abs(got['PERT'][3] - 1.0)
    ok3 = e3 >= TOL
    res['G3'] = (got['PERT'][3], ok3)
    print('G3 阴性对照（PERT）：|r−1|=%.4f（应 ≥%g）-> %s'
          % (e3, TOL, '通过' if ok3 else '判否'))

    n_pass = sum(1 for v in res.values() if v[-1])
    print('\n' + '=' * 70)
    print('判据汇总：%d/%d' % (n_pass, len(res)))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 3.9))
    names = ('SG', 'EX', 'PERT')
    ax[0].bar(names, [got[m][3] for m in names],
              color=['tab:green', 'tab:blue', 'tab:red'])
    ax[0].axhline(1.0, color='k', ls=':', label='additivity prediction')
    ax[0].axhline(1.0 + TOL, color='0.6', ls='--', lw=0.8)
    ax[0].axhline(1.0 - TOL, color='0.6', ls='--', lw=0.8, label='±5% band')
    ax[0].set_ylabel(r'$r = \Delta_3^{(3)} / (\Delta_{31}+\Delta_{32})$')
    ax[0].legend(fontsize=8)
    ax[0].set_title('(a) phase-shift additivity')
    ax[1].bar(names, [got[m][0] for m in names], alpha=0.6, label='two-body 31')
    ax[1].bar(names, [got[m][2] for m in names], alpha=0.4, label='three-body')
    ax[1].set_ylabel(r'kink-3 shift $\Delta$')
    ax[1].legend(fontsize=8)
    ax[1].set_title('(b) measured shifts')
    fig.tight_layout()
    out = '验证脚本/图-第1037号-三体相移可加性.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('图已出：' + out)
    return res, got


if __name__ == '__main__':
    main()
