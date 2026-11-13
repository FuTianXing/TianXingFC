# -*- coding: utf-8 -*-
"""判据第 1842 号：辐射功率读数协议诊断与收官登记。

判据（先于实现写死，见 内部草稿/判据设计-辐射功率读数协议诊断与收官登记（2026-11-14）.md；
实现修正：装置统一用第 1841 号守恒装置（三块 Strang），能量口径用含耦合能的全量 H
（第 1838/1841 号口径教训）：

P1（协议诊断）：守恒装置上闭环 E_rad 门控口径捕捉的是门控内模与源的共振交换——
    E_rad 振荡形态实证（峰值、回落、信噪比读数）。
P2（适用域边界）：非交叉档全量 H 守恒（rel<5e-3）；交叉档（v0>=0.8，对称聚拢越过彼此）
    守恒性如实登记——装置适用域的实证形态。
P3（对照臂）：受迫单频源线性段干净、尾段回落如实登记（第 1830 号读数口径的适用范围）。
P4（方向读数跨装置复核）：守恒装置上辐射减速方向判真。
P5（恒真对照）：w=0 全零。

模型：谱空间带质量 KG 场（第 1841 号守恒装置 + 第 1830 号受迫装置）。
1D 模型档化身。确定性。
"""
import json
import numpy as np

N = 64
DT = 0.002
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


def hamiltonian(phi_hat, pi_hat, xa, xb, pA, pB, wa, wb):
    e_field = 0.5 * float(np.sum(np.abs(pi_hat)**2 + W2 * np.abs(phi_hat)**2)) / N
    e_kin = 0.5 * (pA**2 + pB**2) / MASS
    phi_a = float(np.real(np.sum(phi_hat * np.exp(1j * K * xa))) / N)
    phi_b = float(np.real(np.sum(phi_hat * np.exp(1j * K * xb))) / N)
    return e_field + e_kin - COUPLING * (wa * phi_a + wb * phi_b)


def evolve_conserving(v0, wa=W, wb=-W, m2=M2, T=24.0, dt=0.002, record_every=10):
    """第 1841 号守恒装置（三块 Strang，每块精确可积）。"""
    om2 = K**2 + m2
    om = np.sqrt(om2)
    phi_hat = np.zeros(N, dtype=complex)
    pi_hat = np.zeros(N, dtype=complex)
    xa, xb = 10.0, 36.0
    pA, pB = MASS * v0, -MASS * v0
    steps = int(T / dt)
    tr = {'t': [], 'ekin': [], 'efield': [], 'erad': [], 'h': [],
          'xa': [], 'xb': [], 'psum': [], 'pfield': []}
    h0 = None
    for s in range(steps):
        # H_int(dt/2)
        pi_hat = pi_hat + (dt / 2) * COUPLING * (wa * np.exp(-1j * K * xa)
                                                 + wb * np.exp(-1j * K * xb))
        pA = pA + (dt / 2) * COUPLING * wa * field_grad(phi_hat, xa)
        pB = pB + (dt / 2) * COUPLING * wb * field_grad(phi_hat, xb)
        # H_field(dt/2)
        c, sn = np.cos(OMEGA * dt / 2), np.sin(OMEGA * dt / 2)
        phi_hat, pi_hat = phi_hat * c + pi_hat * sn / OMEGA, pi_hat * c - phi_hat * OMEGA * sn
        # H_kin(dt)
        xa = (xa + dt * pA / MASS) % N
        xb = (xb + dt * pB / MASS) % N
        # H_field(dt/2)
        phi_hat, pi_hat = phi_hat * c + pi_hat * sn / OMEGA, pi_hat * c - phi_hat * OMEGA * sn
        # H_int(dt/2)
        pi_hat = pi_hat + (dt / 2) * COUPLING * (wa * np.exp(-1j * K * xa)
                                                 + wb * np.exp(-1j * K * xb))
        pA = pA + (dt / 2) * COUPLING * wa * field_grad(phi_hat, xa)
        pB = pB + (dt / 2) * COUPLING * wb * field_grad(phi_hat, xb)
        if s % record_every == 0:
            h = hamiltonian(phi_hat, pi_hat, xa, xb, pA, pB, wa, wb)
            if h0 is None:
                h0 = h
            tr['t'].append(s * dt)
            tr['ekin'].append(0.5 * MASS * ((pA / MASS)**2 + (pB / MASS)**2))
            tr['efield'].append(0.5 * float(np.sum(
                np.abs(pi_hat)**2 + om2 * np.abs(phi_hat)**2)) / N)
            tr['erad'].append(rad_energy(phi_hat, pi_hat))
            tr['h'].append(h - h0)
            tr['xa'].append(xa)
            tr['xb'].append(xb)
            tr['psum'].append(pA + pB)
            tr['pfield'].append(field_momentum(phi_hat, pi_hat))
    tr = {k: np.array(v) for k, v in tr.items()}
    return tr


def evolve_forced(A, Omega, m2=M2, w=1.0, T=24.0, dt=0.002, record_every=20):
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
        X2 = X0 + A * np.cos((s + 1) * dt * Omega)
        src2 = COUPLING * w * (np.exp(-1j * K * X2) - np.exp(-1j * K * X0))
        pi_hat = pi_hat + 0.5 * dt * (-om2 * phi_hat + src2)
        if s % record_every == 0:
            tr['t'].append(t)
            tr['erad'].append(rad_energy(phi_hat, pi_hat))
    tr = {k: np.array(v) for k, v in tr.items()}
    return tr


def corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = a.std() * b.std()
    return float((a * b).mean() / d) if d > 0 else 0.0


def main():
    out = {}
    # P1 闭环 E_rad 门控口径的振荡形态（守恒装置，v0=0.5 非交叉档）
    tr = evolve_conserving(0.5)
    er, t, ek = tr['erad'], tr['t'], tr['ekin']
    pk = int(np.argmax(er))
    swap_snr = float(np.max(np.abs(np.gradient(er, t)))) / max(
        float(np.max(np.abs(np.gradient(ek, t)))), 1e-30)
    out['P1'] = dict(peak=float(er[pk]), peak_t=float(t[pk]), end=float(er[-1]),
                     d_ekin=float(ek[-1] - ek[0]), swap_snr=swap_snr)
    report('P1 门控口径振荡形态实证（峰值/回落/信噪比读数）',
           er[pk] > 50 and swap_snr > 10,
           'peak=%.1f@t=%.1f end=%.1f dEkin=%.3f snr=%.1e' % (
               er[pk], t[pk], er[-1], ek[-1] - ek[0], swap_snr))

    # P2 适用域边界：全量 H 口径
    p2 = {}
    for v0 in (0.5, 0.8, 0.95):
        trv = evolve_conserving(v0)
        h = trv['h']
        rel = float(np.max(np.abs(h)) / max(float(np.max(np.abs(trv['efield']))), 1e-30))
        crossed = bool(np.min(np.abs(trv['xa'] - trv['xb'])) < 1.0)
        p2['v=%.2f' % v0] = dict(rel=rel, crossed=crossed)
    ok_p2 = p2['v=0.50']['rel'] < 5e-3 and not p2['v=0.50']['crossed']
    out['P2'] = p2
    report('P2 非交叉档全量 H 守恒 <5e-3（交叉档如实登记）', ok_p2,
           '  '.join('%s rel=%.2e crossed=%s' % (k, d['rel'], d['crossed'])
                     for k, d in p2.items()))

    # P3 对照臂：受迫单频线性段干净、尾段回落如实登记
    trf = evolve_forced(A=0.5, Omega=2.0)
    erf, tf = trf['erad'], trf['t']
    lo, hi = int(len(tf) * 0.15), int(len(tf) * 0.45)
    slope = float(np.polyfit(tf[lo:hi], erf[lo:hi], 1)[0])
    tail_ratio = float(erf[-1] / max(erf[np.argmax(erf)], 1e-30))
    out['P3'] = dict(slope=slope, tail_ratio=tail_ratio, end=float(erf[-1]))
    report('P3 受迫单频线性段干净（斜率>0）+ 尾段回落如实登记',
           slope > 0, 'slope=%.3e tail/peak=%.3f' % (slope, tail_ratio))

    # P4 方向读数跨装置复核
    dek_win = float(np.gradient(ek, t)[:int(len(t) * 0.15)].mean())
    out['P4'] = dict(d_ekin_early=dek_win)
    report('P4 辐射减速方向判真（早期窗口 dEkin/dt<0）', dek_win < 0,
           'early dEkin/dt=%.4f' % dek_win)

    # P5 恒真对照
    tr0 = evolve_conserving(0.5, wa=0.0, wb=0.0)
    e0 = tr0['ekin'] + tr0['efield']
    z = float(np.max(np.abs(tr0['erad']))) + float(np.max(np.abs(e0 - e0[0])))
    out['P5'] = dict(max_resid=z)
    report('P5 w=0 全零', z < 1e-18, 'max=%.3e' % z)

    with open('_tools/p1842_results.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)


if __name__ == '__main__':
    main()
    print('all results:', all(r[1] for r in RESULTS))
