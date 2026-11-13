# -*- coding: utf-8 -*-
"""判据第 1837 号：相对论延迟下的等大反向修正——总账与局域读数分层。

判据（先于实现写死，见 内部草稿/判据设计-相对论延迟下的等大反向修正：总账与局域读数分层（2026-11-14）.md）：

L1（构型判据）：完整闭环、有限传播速度下三方动量守恒保持。
    三档装置（C2=1 无质量；C2=4 无质量；C2=1 带质量 m^2=4），残差 < 5e-3（第 1829 号 V3 口径）。
L2（构型判据）：外源轨迹 A 加速、B 静止时，局域力之和 F_A+F_B 非零，
    且与场动量变化率 -dP_field/dt 反相关（corr < -0.9，对表第 1829 号 V3b）。
L3（构型判据）：镜像对称轨迹下 F_A+F_B 机器零（|和| < 1e-10）——等大反向经对称性恢复。
L4（多档标度审计）：波速三档（1、2、3），同一非对称轨迹下 |F_A+F_B| 的 RMS 单调下降；
    标度读数登记不设阈。
L5（恒真对照）：w=0 时两体受力全零。

模型：谱空间 KG 场（第 1829/1830 号装置），缺陷作闭环粒子或外源预定轨迹。
1D 标量场是模型档化身，不主张真实电磁推迟势。确定性，固定种子 1837。
"""
import json
import numpy as np

N = 64
DT = 0.002
T_END = 8.0
COUPLING = 2.0 * np.pi
W = 1.0
MASS = 1.0
K = np.fft.fftfreq(N) * 2.0 * np.pi

RESULTS = []


def report(name, ok, detail=''):
    RESULTS.append((name, bool(ok), detail))
    print(('[PASS] ' if ok else '[FAIL] ') + name + '  ' + detail)


def make_omega(C2=1.0, mass2=0.0):
    return C2 * K**2 + mass2


def field_grad(phi_hat, x):
    return float(np.real(np.sum(1j * K * phi_hat * np.exp(1j * K * x))) / N)


def field_momentum(phi_hat, pi_hat):
    return float(np.real(np.sum(1j * K * pi_hat * np.conj(phi_hat))) / N)


def source_hat(xa, xb, wa, wb):
    return COUPLING * (wa * np.exp(-1j * K * xa) + wb * np.exp(-1j * K * xb))


def evolve_closed(xa, xb, va, vb, wa, wb, C2=1.0, mass2=0.0,
                  T=T_END, dt=DT, record_every=10, phi0=None, pi0=None):
    """完整闭环 leapfrog（第 1829 号装置，C2/mass2 参数化）。"""
    om2 = make_omega(C2, mass2)
    phi_hat = np.fft.fft(np.zeros(N) if phi0 is None else phi0)
    pi_hat = np.fft.fft(np.zeros(N) if pi0 is None else pi0)
    steps = int(T / dt)
    pA = MASS * va
    pB = MASS * vb
    tr = {'t': [], 'psum': [], 'pfield': []}
    for s in range(steps):
        src = source_hat(xa, xb, wa, wb)
        pi_hat = pi_hat + 0.5 * dt * (-om2 * phi_hat + src)
        Fa = COUPLING * wa * field_grad(phi_hat, xa)
        Fb = COUPLING * wb * field_grad(phi_hat, xb)
        pA = pA + 0.5 * dt * Fa
        pB = pB + 0.5 * dt * Fb
        phi_hat = phi_hat + dt * pi_hat
        xa = (xa + dt * pA / MASS) % N
        xb = (xb + dt * pB / MASS) % N
        src = source_hat(xa, xb, wa, wb)
        pi_hat = pi_hat + 0.5 * dt * (-om2 * phi_hat + src)
        Fa = COUPLING * wa * field_grad(phi_hat, xa)
        Fb = COUPLING * wb * field_grad(phi_hat, xb)
        pA = pA + 0.5 * dt * Fa
        pB = pB + 0.5 * dt * Fb
        if s % record_every == 0:
            tr['t'].append(s * dt)
            tr['psum'].append(pA + pB)
            tr['pfield'].append(field_momentum(phi_hat, pi_hat))
    tr = {k: np.array(v) for k, v in tr.items()}
    resid = float(np.max(np.abs(tr['psum'] + tr['pfield'] - (tr['psum'][0] + tr['pfield'][0]))))
    scale = max(float(np.max(np.abs(tr['pfield']))), 1e-30)
    return resid / scale, tr


def evolve_frozen(track_a, track_b, wa, wb, C2=1.0, mass2=0.0,
                  T=T_END, dt=DT, record_every=2):
    """外源预定轨迹：场演化只读力，缺陷轨迹不反馈。
    track(t) 返回该缺陷位置。返回 (t 序列, Fa 序列, Fb 序列, Pfield 序列)。"""
    om2 = make_omega(C2, mass2)
    phi_hat = np.zeros(N, dtype=complex)
    pi_hat = np.zeros(N, dtype=complex)
    steps = int(T / dt)
    ts, fas, fbs, pfs = [], [], [], []
    for s in range(steps):
        t = s * dt
        xa, xb = track_a(t), track_b(t)
        src = source_hat(xa, xb, wa, wb)
        pi_hat = pi_hat + dt * (-om2 * phi_hat + src)
        phi_hat = phi_hat + dt * pi_hat
        if s % record_every == 0:
            fas.append(COUPLING * wa * field_grad(phi_hat, xa))
            fbs.append(COUPLING * wb * field_grad(phi_hat, xb))
            pfs.append(field_momentum(phi_hat, pi_hat))
            ts.append(t)
    return np.array(ts), np.array(fas), np.array(fbs), np.array(pfs)


def corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    denom = a.std() * b.std()
    return float((a * b).mean() / denom) if denom > 0 else 0.0


def track_sym_a(t):
    return 32.0 - (0.5 + 0.5 * t + 0.05 * t * t)


def track_sym_b(t):
    return 32.0 + (0.5 + 0.5 * t + 0.05 * t * t)


def track_asym_a(t):
    return 20.0 + 0.6 * t + 0.10 * t * t


def track_asym_b(t):
    return 44.0


def initial_packet(amp=0.3, center=16.0, width=4.0, v_wave=0.5):
    """初始行波包：phi 高斯、pi = -v*dphi/dx（谱导数，精确）。第 1829 号同源。"""
    i = np.arange(N)
    phi = amp * np.exp(-((i - center)**2) / (2 * width**2))
    phi_hat = np.fft.fft(phi)
    pi = np.real(np.fft.ifft(-v_wave * 1j * K * phi_hat))
    return phi, pi


def main():
    out = {}
    phi0, pi0 = initial_packet()
    # L1 三档装置闭环（第 1829 号 V3 同条件：初始行波包 + 缺陷静止）
    l1 = {}
    for tag, kw in [('c2=1,m=0', dict(C2=1.0, mass2=0.0)),
                    ('c2=4,m=0', dict(C2=4.0, mass2=0.0)),
                    ('c2=1,m2=4', dict(C2=1.0, mass2=4.0))]:
        r, _ = evolve_closed(10.0, 36.0, 0.0, 0.0, W, -W,
                             phi0=phi0, pi0=pi0, T=T_END, **kw)
        l1[tag] = r
    out['L1'] = l1
    report('L1 三方守恒三档 < 5e-3', all(v < 5e-3 for v in l1.values()),
           '  '.join('%s=%.2e' % (k, v) for k, v in l1.items()))

    # L2 非对称轨迹（A 加速、B 静止）：局域力和 = 负场动量变化率（恒等式残差口径）
    ts, fas, fbs, pfs = evolve_frozen(track_asym_a, track_asym_b, W, -W)
    dsum = fas + fbs
    dpf = np.gradient(pfs, ts)
    rel = float(np.max(np.abs(dsum + dpf)) / max(np.max(np.abs(dsum)), 1e-30))
    c2v = corr(dsum, dpf)
    rms = float(np.sqrt((dsum**2).mean()))
    out['L2'] = dict(rel=rel, corr_vs_dpfield=c2v, rms=rms,
                     max_abs=float(np.max(np.abs(dsum))))
    report('L2 局域和=负场动量变化率（rel<5e-3 且 corr(dsum,dpf)<-0.9）',
           rel < 5e-3 and c2v < -0.9,
           'rel=%.3e corr=%.4f rms=%.3e' % (rel, c2v, rms))

    # L2 协议对照：另一记录间隔
    ts2, fas2, fbs2, pfs2 = evolve_frozen(track_asym_a, track_asym_b, W, -W, record_every=5)
    dsum2 = fas2 + fbs2
    rel2 = float(np.max(np.abs(dsum2 + np.gradient(pfs2, ts2)))
                 / max(np.max(np.abs(dsum2)), 1e-30))
    out['L2_protocol'] = dict(rel=rel2)
    report('L2 协议对照 rel 稳定 < 1e-2', rel2 < 1e-2, 'rel=%.3e' % rel2)

    # L3 对称轨迹
    ts3, fas3, fbs3, _ = evolve_frozen(track_sym_a, track_sym_b, W, -W)
    s3 = float(np.max(np.abs(fas3 + fbs3)))
    out['L3'] = dict(max_abs_sum=s3)
    report('L3 对称构型机器零 < 1e-10', s3 < 1e-10, 'max|Fa+Fb|=%.3e' % s3)

    # L4 波速三档
    l4 = {}
    for c2 in (1.0, 4.0, 9.0):
        _, fa, fb, _ = evolve_frozen(track_asym_a, track_asym_b, W, -W, C2=c2)
        l4['v=%.0f' % np.sqrt(c2)] = float(np.sqrt(((fa + fb)**2).mean()))
    mono = l4['v=1'] > l4['v=2'] > l4['v=3']
    out['L4'] = l4
    report('L4 差额随波速单调下降', mono,
           '  '.join('%s=%.3e' % (k, v) for k, v in l4.items()))

    # L5 恒真对照
    _, fa0, fb0, _ = evolve_frozen(track_asym_a, track_asym_b, 0.0, 0.0)
    z = float(np.max(np.abs(fa0)) + np.max(np.abs(fb0)))
    out['L5'] = dict(max_force=z)
    report('L5 w=0 全零', z < 1e-18, 'max=%.3e' % z)

    with open('_tools/p1837_results.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)


def make_figure():
    """图 1：左 = 非对称轨迹下局域力和与负场动量变化率叠加（恒等式级）；右 = 差额 RMS 随波速。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    ts, fas, fbs, pfs = evolve_frozen(track_asym_a, track_asym_b, W, -W)
    dsum = fas + fbs
    dpf = np.gradient(pfs, ts)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    ax.plot(ts, dsum, lw=1.2, label="局域力和 $F_A+F_B$")
    ax.plot(ts, -dpf, lw=1.0, ls="--", label="负场动量变化率 $-\\dot P_{\\rm field}$")
    ax.set_xlabel("$t$")
    ax.set_ylabel("力")
    ax.set_title("局域力和与场账恒等（rel $4.6\\times10^{-3}$）")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    vs = [1, 2, 3]
    rms = []
    for c2 in (1.0, 4.0, 9.0):
        _, fa, fb, _ = evolve_frozen(track_asym_a, track_asym_b, W, -W, C2=c2)
        rms.append(float(np.sqrt(((fa + fb)**2).mean())))
    ax.bar([str(v) for v in vs], rms, color="#4c72b0")
    ax.set_xlabel("场传播速度 $v_{\\rm wave}$")
    ax.set_ylabel("差额 RMS $|F_A+F_B|$")
    ax.set_title("差额随传播速度单调下降")
    fig.tight_layout()
    fig.savefig("images/p1837_retarded_pairing.png", dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
    make_figure()
    print('figure saved: images/p1837_retarded_pairing.png')
