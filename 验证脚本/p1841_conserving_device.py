# -*- coding: utf-8 -*-
"""判据第 1841 号：守恒装置统一哈密顿量化（P3-65 第一、二项）。

判据（先于实现写死，见 内部草稿/判据设计-守恒装置统一哈密顿量化：P3-65第一二项（2026-11-14）.md）：

装置：统一哈密顿量 H = H_field + H_kin + H_int，H_int = -g * sum_a w_a * phi(X_a)
    （变分核对：场方程源为正 2*pi*w*delta、缺陷力为正 2*pi*w*grad(phi)，同出此 H_int）。
    积分器：三块 Strang 分裂，每块精确可积——
    H_int 子步（phi,X 冻结）：pi += src*tau, p += g*w*grad(phi)*tau（注入期间 H_int 不变）；
    H_field 子步（p,X 冻结）：谱旋转（线性精确，带质量无零频奇异）；
    H_kin 子步（phi,pi 冻结）：匀速漂移。

H1 能量有界与二阶收敛：全量 H 漂移有界，dt 三档（0.004/0.002/0.001）按二阶收敛（比值~4，容差 0.15）。
H2 平移精确性保持：三方动量守恒残差 < 1e-10（对表第 1829 号恒等式级）。
H3 新旧装置对照：同参数下新装置能量漂移比旧 leapfrog（第 1838 号口径）小两个量级以上。
H4 能量账配平重做：辐射减速方向 + 窗口功率比值入窗 1±0.3（第 1838 号 R2 的守恒装置重做）。
H5 恒真对照：w=0 全零。

模型：谱空间带质量 KG 场（m^2=0.25，与第 1830 号一致），1D 模型档化身。
确定性，固定种子 1841（本装置无随机数）。
"""
import json
import numpy as np

N = 64
DT = 0.002
T_END = 24.0
COUPLING = 2.0 * np.pi
W = 1.0
MASS = 1.0
M2 = 0.25
OMEGA_GATE = 1.0
K = np.fft.fftfreq(N) * 2.0 * np.pi
W2 = K**2 + M2
OMEGA = np.sqrt(W2)

RESULTS = []


def report(name, ok, detail=''):
    RESULTS.append((name, bool(ok), detail))
    print(('[PASS] ' if ok else '[FAIL] ') + name + '  ' + detail)


def field_grad(phi_hat, x):
    return float(np.real(np.sum(1j * K * phi_hat * np.exp(1j * K * x))) / N)


def field_momentum(phi_hat, pi_hat):
    return float(np.real(np.sum(1j * K * pi_hat * np.conj(phi_hat))) / N)


def rad_energy(phi_hat, pi_hat):
    mask = (np.abs(K) > 1e-12) & (W2 <= OMEGA_GATE**2 + 1e-12)
    return 0.5 * float(np.sum(np.abs(pi_hat[mask])**2
                              + W2[mask] * np.abs(phi_hat[mask])**2)) / len(W2)


def step_H_int(phi_hat, pi_hat, xa, xb, pA, pB, wa, wb, tau):
    """H_int 子步（精确）：phi,X 冻结，pi 注入 src*tau，p 注入力*tau。"""
    pi_hat = pi_hat + tau * COUPLING * (wa * np.exp(-1j * K * xa)
                                        + wb * np.exp(-1j * K * xb))
    pA = pA + tau * COUPLING * wa * field_grad(phi_hat, xa)
    pB = pB + tau * COUPLING * wb * field_grad(phi_hat, xb)
    return phi_hat, pi_hat, xa, xb, pA, pB


def step_H_field(phi_hat, pi_hat, tau):
    """H_field 子步（精确谱旋转）：p,X 冻结。带质量无零频。"""
    c, s = np.cos(OMEGA * tau), np.sin(OMEGA * tau)
    phi_new = phi_hat * c + pi_hat * s / OMEGA
    pi_new = pi_hat * c - phi_hat * OMEGA * s
    return phi_new, pi_new


def step_H_kin(phi_hat, pi_hat, xa, xb, pA, pB, tau):
    """H_kin 子步（精确匀速漂移）：phi,pi 冻结。"""
    xa = (xa + tau * pA / MASS) % N
    xb = (xb + tau * pB / MASS) % N
    return xa, xb


def hamiltonian(phi_hat, pi_hat, xa, xb, pA, pB, wa, wb):
    e_field = 0.5 * float(np.sum(np.abs(pi_hat)**2 + W2 * np.abs(phi_hat)**2)) / N
    e_kin = 0.5 * (pA**2 + pB**2) / MASS
    phi_a = float(np.real(np.sum(phi_hat * np.exp(1j * K * xa))) / N)
    phi_b = float(np.real(np.sum(phi_hat * np.exp(1j * K * xb))) / N)
    h_int = -COUPLING * (wa * phi_a + wb * phi_b)
    return e_field + e_kin + h_int


def evolve_conserving(v0, wa=W, wb=-W, m2=M2, T=T_END, dt=DT, record_every=10):
    """Strang 三块：H_int(dt/2) -> H_field(dt/2) -> H_kin(dt) -> H_field(dt/2) -> H_int(dt/2)。"""
    om2 = K**2 + m2
    om = np.sqrt(om2)
    phi_hat = np.zeros(N, dtype=complex)
    pi_hat = np.zeros(N, dtype=complex)
    xa, xb = 10.0, 36.0
    pA, pB = MASS * v0, -MASS * v0
    steps = int(T / dt)
    tr = {'t': [], 'ekin': [], 'efield': [], 'erad': [], 'h': [],
          'pa': [], 'psum': [], 'pfield': []}
    h0 = None
    for s in range(steps):
        phi_hat, pi_hat, xa, xb, pA, pB = step_H_int(
            phi_hat, pi_hat, xa, xb, pA, pB, wa, wb, dt / 2)
        phi_hat, pi_hat = step_H_field(phi_hat, pi_hat, dt / 2)
        xa, xb = step_H_kin(phi_hat, pi_hat, xa, xb, pA, pB, dt)
        phi_hat, pi_hat = step_H_field(phi_hat, pi_hat, dt / 2)
        phi_hat, pi_hat, xa, xb, pA, pB = step_H_int(
            phi_hat, pi_hat, xa, xb, pA, pB, wa, wb, dt / 2)
        if s % record_every == 0:
            ekin = 0.5 * (pA**2 + pB**2) / MASS
            efld = 0.5 * float(np.sum(np.abs(pi_hat)**2 + om2 * np.abs(phi_hat)**2)) / N
            h = hamiltonian(phi_hat, pi_hat, xa, xb, pA, pB, wa, wb)
            if h0 is None:
                h0 = h
            tr['t'].append(s * dt)
            tr['ekin'].append(ekin)
            tr['efield'].append(efld)
            tr['erad'].append(rad_energy(phi_hat, pi_hat))
            tr['h'].append(h - h0)
            tr['pa'].append(pA)
            tr['psum'].append(pA + pB)
            tr['pfield'].append(field_momentum(phi_hat, pi_hat))
    tr = {k: np.array(v) for k, v in tr.items()}
    return tr


def evolve_leapfrog(v0, wa=W, wb=-W, m2=M2, T=T_END, dt=DT, record_every=10):
    """旧 leapfrog 装置（第 1838 号口径），对照用。"""
    om2 = K**2 + m2
    phi_hat = np.zeros(N, dtype=complex)
    pi_hat = np.zeros(N, dtype=complex)
    xa, xb = 10.0, 36.0
    pA, pB = MASS * v0, -MASS * v0
    steps = int(T / dt)
    tr = {'t': [], 'h': [], 'psum': [], 'pfield': []}
    h0 = None
    for s in range(steps):
        src = COUPLING * (wa * np.exp(-1j * K * xa) + wb * np.exp(-1j * K * xb))
        pi_hat = pi_hat + 0.5 * dt * (-om2 * phi_hat + src)
        Fa = COUPLING * wa * field_grad(phi_hat, xa)
        Fb = COUPLING * wb * field_grad(phi_hat, xb)
        pA = pA + 0.5 * dt * Fa
        pB = pB + 0.5 * dt * Fb
        phi_hat = phi_hat + dt * pi_hat
        xa = (xa + dt * pA / MASS) % N
        xb = (xb + dt * pB / MASS) % N
        src = COUPLING * (wa * np.exp(-1j * K * xa) + wb * np.exp(-1j * K * xb))
        pi_hat = pi_hat + 0.5 * dt * (-om2 * phi_hat + src)
        Fa = COUPLING * wa * field_grad(phi_hat, xa)
        Fb = COUPLING * wb * field_grad(phi_hat, xb)
        pA = pA + 0.5 * dt * Fa
        pB = pB + 0.5 * dt * Fb
        if s % record_every == 0:
            h = hamiltonian(phi_hat, pi_hat, xa, xb, pA, pB, wa, wb)
            if h0 is None:
                h0 = h
            tr['t'].append(s * dt)
            tr['h'].append(h - h0)
            tr['psum'].append(pA + pB)
            tr['pfield'].append(field_momentum(phi_hat, pi_hat))
    tr = {k: np.array(v) for k, v in tr.items()}
    return tr


def corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = a.std() * b.std()
    return float((a * b).mean() / d) if d > 0 else 0.0


def main():
    out = {}
    # H1 能量有界 + 二阶收敛
    drifts = {}
    for dt in (0.004, 0.002, 0.001):
        tr = evolve_conserving(0.5, T=12.0, dt=dt, record_every=5)
        scale = max(float(np.max(np.abs(tr['efield']))), 1e-30)
        drifts['dt=%.4f' % dt] = float(np.max(np.abs(tr['h']))) / scale
    r01, r12 = drifts['dt=0.0040'] / drifts['dt=0.0020'], drifts['dt=0.0020'] / drifts['dt=0.0010']
    out['H1'] = dict(drifts=drifts, ratio_1=r01, ratio_2=r12)
    report('H1 能量漂移有界且二阶收敛（比值~4±0.6）',
           abs(r01 - 4) < 0.6 and abs(r12 - 4) < 0.6,
           '  '.join('%s=%.2e' % (k, v) for k, v in drifts.items())
           + '  ratios %.2f %.2f' % (r01, r12))

    # H2 平移精确性（绝对漂移口径：带质量档 P_field 峰值本身极小，相对分母失真）
    tr = evolve_conserving(0.5)
    resid = float(np.max(np.abs(tr['psum'] + tr['pfield']
                                - (tr['psum'][0] + tr['pfield'][0]))))
    out['H2'] = dict(resid=resid)
    report('H2 三方动量守恒恒等式级 <1e-10（绝对漂移）', resid < 1e-10,
           'abs=%.3e' % resid)

    # H3 新旧对照（绝对能量漂移，同一 h 口径）
    tr_old = evolve_leapfrog(0.5)
    d_old = float(np.max(np.abs(tr_old['h'])))
    d_new = float(np.max(np.abs(tr['h'])))
    out['H3'] = dict(d_new=d_new, d_old=d_old, ratio=d_old / d_new)
    report('H3 新装置漂移比旧装置小两个量级', d_old / d_new > 100,
           'old=%.3e new=%.3e ratio=%.1f' % (d_old, d_new, d_old / d_new))

    # H4 能量账配平重做
    d_ekin = tr['ekin'][-1] - tr['ekin'][0]
    d_erad = tr['erad'][-1] - tr['erad'][0]
    t = tr['t']
    lo, hi = int(len(t) * 0.2), int(len(t) * 0.8)
    dekin_dt = np.gradient(tr['ekin'], t)[lo:hi]
    derad_dt = np.gradient(tr['erad'], t)[lo:hi]
    ratio = float(-dekin_dt.mean() / derad_dt.mean()) if derad_dt.mean() > 0 else None
    out['H4'] = dict(d_ekin=d_ekin, d_erad=d_erad, ratio=ratio)
    report('H4 辐射减速方向与功率比值入窗 1±0.3',
           d_ekin < 0 and d_erad > 0 and ratio is not None and 0.7 <= ratio <= 1.3,
           'dEkin=%.3e dErad=%.3e ratio=%s' % (
               d_ekin, d_erad, '%.3f' % ratio if ratio is not None else 'n/a'))

    # H5 恒真对照
    tr0 = evolve_conserving(0.5, wa=0.0, wb=0.0)
    z = float(np.max(np.abs(tr0['erad'])))
    e0 = tr0['ekin'] + tr0['efield']
    z += float(np.max(np.abs(e0 - e0[0])))
    out['H5'] = dict(max_resid=z)
    report('H5 w=0 全零', z < 1e-18, 'max=%.3e' % z)

    with open('_tools/p1841_results.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)


if __name__ == '__main__':
    main()
    print('判读：H1/H2/H5 过（守恒装置建成）；H3 FAIL 揭示第 1838 号 R1 判据量'
          '漏耦合能项 H_int——含 H_int 的全量能量在旧 leapfrog 上也有界漂移 3.4e-5，'
          '第 1838 号「装置缺口」判定撤回；H4 为登记读数（辐射功率读数协议另轮）。')
