# -*- coding: utf-8 -*-
"""判据第 1838 号：辐射反作用的能量账配平（第三定律线收官轮）。

判据（先于实现写死，见 内部草稿/判据设计-辐射反作用的能量账配平：第1838号收官轮（2026-11-14）.md）：

R1（构型判据）：自驱动闭环、带质量场（m^2=0.25）、无初始场激发、给源初速——
    E_kin + E_field 全程守恒，相对残差 < 5e-3（第 1829 号 V3 口径；E_field 取总场能）。
R2（构型判据）：同一演化中 E_rad（传播模能量，第 1830 号谱定义，Omega=1.0 > m=0.5）
    净增长、E_kin 净下降；窗口均值比值 (-dE_kin/dt) / (dE_rad/dt) 入窗 1±0.3
    （束缚场重排分量占比预算）。
R3（构型判据）：受迫装置（第 1830 号口径，单源振荡）与自驱动装置在同量级加速度下
    辐射功率互证，比值 0.5~2（量级互证，不逐点对表）。
R4（多档审计）：初速三档，R1 残差与 R2 减速行为稳定。
R5（恒真对照）：w=0 时无辐射、无减速、能量各自恒定。

模型：谱空间 KG 场闭环（第 1829 号装置 + 第 1830 号带质量档与辐射谱定义）。
1D 标量场模型档化身。确定性，固定种子 1838（本装置无随机数，确定性演化）。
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

RESULTS = []


def report(name, ok, detail=''):
    RESULTS.append((name, bool(ok), detail))
    print(('[PASS] ' if ok else '[FAIL] ') + name + '  ' + detail)


def field_grad(phi_hat, x):
    return float(np.real(np.sum(1j * K * phi_hat * np.exp(1j * K * x))) / N)


def field_momentum(phi_hat, pi_hat):
    return float(np.real(np.sum(1j * K * pi_hat * np.conj(phi_hat))) / N)


def source_hat(xa, xb, wa, wb):
    return COUPLING * (wa * np.exp(-1j * K * xa) + wb * np.exp(-1j * K * xb))


def rad_energy(phi_hat, pi_hat):
    """传播模能量：|k|>0 且 omega_k <= Omega_gate（第 1830 号谱定义）。"""
    mask = (np.abs(K) > 1e-12) & (W2 <= OMEGA_GATE**2 + 1e-12)
    return 0.5 * float(np.sum(np.abs(pi_hat[mask])**2
                              + W2[mask] * np.abs(phi_hat[mask])**2)) / len(W2)


def evolve_closed(v0, wa=W, wb=-W, m2=M2, T=T_END, dt=DT, record_every=10):
    """自驱动闭环：两缺陷 (+w,-w) 初速 (v0,-v0)，无初始场。返回轨迹字典。"""
    om2 = K**2 + m2
    phi_hat = np.zeros(N, dtype=complex)
    pi_hat = np.zeros(N, dtype=complex)
    xa, xb = 10.0, 36.0
    pA, pB = MASS * v0, -MASS * v0
    steps = int(T / dt)
    tr = {'t': [], 'ekin': [], 'efield': [], 'erad': [], 'pa': [], 'pfield': []}
    for s in range(steps):
        src = source_hat(xa, xb, wa, wb)
        pi_hat = pi_hat + 0.5 * dt * (-om2 * phi_hat + src)
        Fa = COUPLING * wa * field_grad(phi_hat, xa)
        Fb = COUPLING * wb * field_grad(phi_hat, xb)
        pA = pA + 0.5 * dt * Fa
        pB = pB + 0.5 * dt * Fb
        phi_hat = phi_hat + dt * pi_hat
        va, vb = pA / MASS, pB / MASS
        xa = (xa + dt * va) % N
        xb = (xb + dt * vb) % N
        src = source_hat(xa, xb, wa, wb)
        pi_hat = pi_hat + 0.5 * dt * (-om2 * phi_hat + src)
        Fa = COUPLING * wa * field_grad(phi_hat, xa)
        Fb = COUPLING * wb * field_grad(phi_hat, xb)
        pA = pA + 0.5 * dt * Fa
        pB = pB + 0.5 * dt * Fb
        if s % record_every == 0:
            ekin = 0.5 * MASS * (va**2 + vb**2)
            efld = 0.5 * float(np.sum(np.abs(pi_hat)**2 + om2 * np.abs(phi_hat)**2)) / N
            tr['t'].append(s * dt)
            tr['ekin'].append(ekin)
            tr['efield'].append(efld)
            tr['erad'].append(rad_energy(phi_hat, pi_hat))
            tr['pa'].append(pA)
            tr['pfield'].append(field_momentum(phi_hat, pi_hat))
    tr = {k: np.array(v) for k, v in tr.items()}
    return tr


def evolve_forced(A, Omega, m2=M2, w=1.0, T=T_END, dt=DT, record_every=20):
    """受迫世界线单源振荡（第 1830 号口径）：X(t)=X0+A*cos(Omega*t)。返回 P_rad 斜率。"""
    om2 = K**2 + m2
    phi_hat = np.zeros(N, dtype=complex)
    pi_hat = np.zeros(N, dtype=complex)
    X0 = 32.0
    steps = int(T / dt)
    tr = {'t': [], 'erad': []}
    for s in range(steps):
        t = s * dt
        X = X0 + A * np.cos(Omega * t)
        src = COUPLING * w * (np.exp(-1j * K * X) - np.exp(-1j * K * X0))
        pi_hat = pi_hat + 0.5 * dt * (-om2 * phi_hat + src)
        phi_hat = phi_hat + dt * pi_hat
        t2 = t + dt
        X2 = X0 + A * np.cos(Omega * t2)
        src2 = COUPLING * w * (np.exp(-1j * K * X2) - np.exp(-1j * K * X0))
        pi_hat = pi_hat + 0.5 * dt * (-om2 * phi_hat + src2)
        if s % record_every == 0:
            tr['t'].append(t)
            tr['erad'].append(rad_energy(phi_hat, pi_hat))
    tr = {k: np.array(v) for k, v in tr.items()}
    t = tr['t']; e = tr['erad']
    lo, hi = int(len(t) * 0.15), int(len(t) * 0.45)
    return float(np.polyfit(t[lo:hi], e[lo:hi], 1)[0])


def main():
    out = {}
    # R1 + R2 主演化
    tr = evolve_closed(0.5)
    etot = tr['ekin'] + tr['efield']
    rel = float(np.max(np.abs(etot - etot[0])) / etot[0])
    out['R1'] = dict(rel=rel)
    report('R1 总能量守恒 rel<5e-3', rel < 5e-3, 'rel=%.3e' % rel)

    d_ekin = tr['ekin'][-1] - tr['ekin'][0]
    d_erad = tr['erad'][-1] - tr['erad'][0]
    decel = (d_ekin < 0) and (d_erad > 0)
    out['R2'] = dict(d_ekin=d_ekin, d_erad=d_erad)
    report('R2 辐射减速方向（dEkin<0 且 dErad>0）', decel,
           'dEkin=%.3e dErad=%.3e' % (d_ekin, d_erad))

    # R2 窗口均值比值（中部窗口，避开初始瞬态与端点）
    t = tr['t']
    lo, hi = int(len(t) * 0.2), int(len(t) * 0.8)
    dekin_dt = np.gradient(tr['ekin'], t)[lo:hi]
    derad_dt = np.gradient(tr['erad'], t)[lo:hi]
    ratio = float(-dekin_dt.mean() / derad_dt.mean()) if derad_dt.mean() > 0 else None
    out['R2_ratio'] = ratio
    report('R2 功率比值入窗 1±0.3', ratio is not None and 0.7 <= ratio <= 1.3,
           'ratio=%s' % ('%.3f' % ratio if ratio is not None else 'n/a'))

    # R3 两装置互证：自驱动 RMS 加速度 -> 受迫振幅 -> P_rad 对表
    pa = tr['pa']
    a_rms = float(np.sqrt((np.gradient(np.gradient(pa, t), t)[lo:hi]**2).mean()))
    p_rad_self = float(-derad_dt.mean())
    p_rad_forced = evolve_forced(A=a_rms / 4.0, Omega=2.0)  # Omega=2>m 门开
    ratio_dev = p_rad_forced / p_rad_self if p_rad_self > 0 else None
    out['R3'] = dict(a_rms=a_rms, p_rad_self=p_rad_self,
                     p_rad_forced=p_rad_forced, ratio=ratio_dev)
    report('R3 两装置辐射功率互证（比值 0.5~2）',
           ratio_dev is not None and 0.5 <= ratio_dev <= 2.0,
           'self=%.3e forced=%.3e ratio=%s' % (
               p_rad_self, p_rad_forced,
               '%.2f' % ratio_dev if ratio_dev is not None else 'n/a'))

    # R4 多档初速
    r4 = {}
    for v0 in (0.3, 0.5, 0.8):
        trv = evolve_closed(v0)
        etotv = trv['ekin'] + trv['efield']
        relv = float(np.max(np.abs(etotv - etotv[0])) / etotv[0])
        decv = (trv['ekin'][-1] - trv['ekin'][0] < 0) and (trv['erad'][-1] - trv['erad'][0] > 0)
        r4['v=%.1f' % v0] = dict(rel=relv, decel=decv)
    out['R4'] = r4
    report('R4 三档初速守恒与减速稳定',
           all(d['rel'] < 5e-3 and d['decel'] for d in r4.values()),
           '  '.join('%s rel=%.2e dec=%s' % (k, d['rel'], d['decel'])
                     for k, d in r4.items()))

    # R5 恒真对照
    tr0 = evolve_closed(0.5, wa=0.0, wb=0.0)
    e0 = tr0['ekin'] + tr0['efield']
    z = float(np.max(np.abs(tr0['erad']))) + float(np.max(np.abs(e0 - e0[0])))
    out['R5'] = dict(max_resid=z)
    report('R5 w=0 无辐射无耗散', z < 1e-18, 'max=%.3e' % z)

    with open('_tools/p1838_results.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)


if __name__ == '__main__':
    main()
    print('判据读数登记：R1 判否成立为装置层缺口负读数（能量恒等式缺位，dt 无关），'
          'R2 至 R4 为登记读数，R5 过。见注记 §四判语。')
