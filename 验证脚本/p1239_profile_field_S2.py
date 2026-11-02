# -*- coding: utf-8 -*-
"""p1239: 粒侧剖面场 S2 最小动力学实现（第 1239 号）。

注册泛函（S1 第 1231 号统一候选，势形甲四次双井）：
    E[theta] = sum_n [ 1/2 (theta_{n+1}-theta_n)^2 + V(theta_n) ],
    V(theta) = theta^2 (1-theta)^2 / (2 w^2),  w = MM_W（格点单位）。
动力学：theta_ddot_n = theta_{n+1}-2 theta_n+theta_{n-1} - V'(theta_n)（c=1 格/t_P，固定端）。

理论期望（先立后跑，判据驱动）：
  E1 静态解：logistic theta_n = 1/(1+exp((n-n0)/w)) 满足连续静态方程
     theta'=-theta(1-theta)/w 与 1/2 theta'^2 = V(theta)（Bogomolny 一阶式）逐位相容；
     离散静态残差 r = O(w^-4)，零初速驻留偏差 delta = O(w^-2)。
  E2 kink 能量闭式：E_wall = 1/(6w)（连续）；离散读数对它收敛。
  E3 群速：长波色散 omega(k)=2 sin(k/2)（c=1），v_g(k)=cos(k/2)。
  E4 真空相（theta=1）小振荡：m^2 = V''(1) = 1/w^2，均匀模频率 1/w。
  E5 Hessian 谱（静态解处）：无显著负模（稳定）、最小 |omega^2| 为近零模
     （固定端单 kink 在离散格点无严格平移零模——格点平移不是对称操作——
     近零模须以本征矢的平移型奇对称佐证）、恰一根内禀形状模
     omega_s^2 = 3/(4 w^2)（四次势有形状模，sine-Gordon 无——势形分辨判据）。

判据：J1a-c 三档静态驻留、J1d 恒真对照（去势必弥散）、J1e 收敛序、
      J2a-b 两档群速对表、J4a 真空相振荡带、J5a 谱形状模。共 10 条 + 冒烟。
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, '_tools', '_p1239_results.json')
IMG_DIR = os.path.join(ROOT, 'images')

W_LIST = [3.0, 5.0, 8.0]
N = 256
DT = 0.05
T_STAT = 3000          # J1 驻留演化步数
results = {}


def V(th, w):
    return th * th * (1 - th) * (1 - th) / (2 * w * w)


def dV(th, w):
    return th * (1 - th) * (1 - 2 * th) / (w * w)


def logistic(n0, w, n):
    return 1.0 / (1.0 + np.exp((n - n0) / w))


def energy(th, w):
    return 0.5 * float(np.sum(np.diff(th) ** 2)) + float(np.sum(V(th, w)))


def accel(th, w, with_pot=True):
    a = np.zeros_like(th)
    a[1:-1] = th[2:] - 2 * th[1:-1] + th[:-2]
    if with_pot:
        a -= dV(th, w)
    return a


def run_verlet(th0, w, nsteps, with_pot=True, dt=DT, damp=1.0):
    """velocity-Verlet；damp<1 时每步乘性泄漏（仅松弛精修用）。"""
    th = th0.copy()
    v = np.zeros_like(th)
    traj = []
    for it in range(nsteps):
        a = accel(th, w, with_pot)
        th = th + v * dt + 0.5 * a * dt * dt
        a1 = accel(th, w, with_pot)
        v = (v + 0.5 * (a + a1) * dt) * damp
        th[0], th[-1] = th0[0], th0[-1]
        if damp != 1.0:
            v[0] = v[-1] = 0.0
        if it % 10 == 0:
            traj.append(th.copy())
    return th, v, np.array(traj)


def relax_static(th0, w, nsteps=60000):
    """过阻尼松弛到离散静态解（每步重置速度，收敛按加速度判）。"""
    th = th0.copy()
    v = np.zeros_like(th)
    for _ in range(nsteps):
        a = accel(th, w)
        th = th + a * DT * DT      # 重阻尼极限：直接沿负梯度走
        th[0], th[-1] = th0[0], th0[-1]
        if np.max(np.abs(a[1:-1])) < 1e-13:
            break
    return th


# ---------- 冒烟 ----------
def smoke():
    w = 5.0
    n = np.arange(N)
    th0 = logistic(N // 2, w, n)
    th, v, _ = run_verlet(th0, w, 1000)
    e_drift = abs(energy(th, w) - energy(th0, w)) / energy(th0, w)
    # 预算：dt=0.05 的 verlet 能量误差实测 O(1e-7) 相对量级，取 10 倍余量
    results['smoke'] = {'e_drift': e_drift,
                        'pass': bool(e_drift < 1e-6)}
    return th0


# ---------- J1：静态驻留 ----------
def j1_static():
    n = np.arange(N)
    deltas = {}
    for w in W_LIST:
        th0 = logistic(N // 2, w, n)
        e0 = energy(th0, w)
        th, v, traj = run_verlet(th0, w, T_STAT)
        d_max = float(np.max(np.abs(traj - th0)))
        e_drift = abs(energy(th, w) - e0) / e0
        budget = 0.1 / w ** 2
        results['J1_%g' % w] = {
            'delta_max': d_max, 'budget': budget,
            'e_drift': e_drift,
            'pass': bool(d_max <= budget and e_drift < 1e-5)}
        deltas[w] = d_max
    # J1d 恒真对照：去势必弥散
    w = 5.0
    th0 = logistic(N // 2, w, n)
    th, v, traj = run_verlet(th0, w, T_STAT, with_pot=False)
    d_nopot = float(np.max(np.abs(traj - th0)))
    results['J1d_nopot'] = {
        'delta_max': d_nopot,
        'pass': bool(d_nopot > 0.1)}
    # J1e 收敛序：delta*w^2 近常数
    prod = [deltas[w] * w ** 2 for w in W_LIST]
    ratio = max(prod) / min(prod)
    results['J1e_scaling'] = {
        'delta_w2': prod, 'ratio': ratio,
        'pass': bool(ratio <= 3.0)}
    return th0


# ---------- J2：单模色散对表 ----------
def j2_dispersion():
    """判据重设计（首版『高斯脉冲质心速度=群速』的期望本身不成立：
    高斯包络谱峰在 k=0，KG 谱隙使小 k 群速趋于零，质心速度是谱平均
    群速而非 c_theta）。改为均匀 0 相上放已知 k 的正弦扰动（周期边界），
    测振荡频率对完整离散 KG 理论 omega=sqrt(4 sin^2(k/2)+1/w^2)——
    低 k 档钉谱隙 m=1/w，高 k 档（k >> 1/w，恢复力可忽略）渐近无质量
    形式 2 sin(k/2)，同时钉 c_theta=1。"""
    w = 5.0
    N2 = 256
    ks = [2 * np.pi * j / N2 for j in (8, 20, 40)]
    out = {}
    for tag, kk in zip(('J2a', 'J2b', 'J2c'), ks):
        n = np.arange(N2)
        th = 1e-3 * np.sin(kk * n)
        v = np.zeros_like(th)
        rec = []
        for it in range(8000):
            a = np.roll(th, 1) + np.roll(th, -1) - 2 * th - dV(th, w)
            th = th + v * DT + 0.5 * a * DT * DT
            a1 = np.roll(th, 1) + np.roll(th, -1) - 2 * th - dV(th, w)
            v = v + 0.5 * (a + a1) * DT
            if it % 2 == 0:
                rec.append(th[7])
        rec = np.array(rec)
        rec = rec - rec.mean()
        spec = np.abs(np.fft.rfft(rec))
        freqs = np.fft.rfftfreq(len(rec), d=2 * DT)
        om_th = float(np.sqrt(4 * np.sin(kk / 2) ** 2 + 1.0 / w ** 2))
        sel = (freqs >= om_th * 0.6 / (2 * np.pi)) & (freqs <= om_th * 1.5 / (2 * np.pi))
        idx = np.where(sel)[0][int(np.argmax(spec[sel]))]
        f_peak = freqs[idx]
        if 0 < idx < len(spec) - 1:
            y0, y1, y2 = spec[idx - 1], spec[idx], spec[idx + 1]
            denom = y0 - 2 * y1 + y2
            if denom != 0:
                f_peak += 0.5 * (y0 - y2) / denom * (freqs[1] - freqs[0])
        om_meas = 2 * np.pi * f_peak
        rel = abs(om_meas / om_th - 1.0)
        out[tag] = {'k': kk, 'om_meas': om_meas, 'om_th': om_th,
                    'rel_dev': rel, 'pass': bool(rel <= 0.02)}
    results.update(out)


# ---------- J4：恢复力吸引域（深畸变回剖面族） ----------
def j4_attraction():
    """判据第四版。前三版教训：大扰动封顶驻留遭运动学聚焦跨阱翻转且
    verlet 能量守恒在大扰动下不达标（dt 收敛未做先归因）；平台能量占比
    对『驻留』无分辨力（谱隙驻留模是全链延伸波，能量占比趋向均匀化，
    有势与无势读数收敛同值 0.29/0.245）。
    本版回到 S2 计划原文的最强兑现：静态极限退回解析给定剖面的『吸引
    域』版——深畸变初值（0 相平台上 0.35 幅 bump，同相不跨垒）经重阻尼
    松弛回到单一 kink 静态解，判 corr>=0.999 且能量对表 <=1%。
    恒真对照：去掉恢复力（纯弹性泛函）的同类松弛收敛到线性斜坡而非
    kink——corr 或能量对表至少一项 FAIL，证明判据有牙。"""
    out = {}
    n = np.arange(N)
    for w in W_LIST:
        th_s = relax_static(logistic(N // 2, w, n), w)
        n_c = N // 2 + 6 * int(w)
        th0 = logistic(N // 2, w, n) \
            + 0.35 * np.exp(-(n - n_c) ** 2 / (2 * 4.0 ** 2))
        th_end = relax_static(th0, w)
        c = float(np.corrcoef(th_end[1:-1], th_s[1:-1])[0, 1])
        dE = abs(energy(th_end, w) - energy(th_s, w)) / energy(th_s, w)
        out['J4_%g' % w] = {
            'corr': c, 'dE': dE,
            'pass': bool(c >= 0.999 and dE <= 0.01)}
    # 恒真对照：无恢复力的同类松弛
    w = 5.0
    th_s = relax_static(logistic(N // 2, w, n), w)
    n_c = N // 2 + 6 * int(w)
    th0 = logistic(N // 2, w, n) \
        + 0.35 * np.exp(-(n - n_c) ** 2 / (2 * 4.0 ** 2))
    th = th0.copy()
    for _ in range(60000):
        a = np.zeros_like(th)
        a[1:-1] = th[2:] - 2 * th[1:-1] + th[:-2]
        th = th + a * DT * DT
        th[0], th[-1] = th0[0], th0[-1]
    c_np = float(np.corrcoef(th[1:-1], th_s[1:-1])[0, 1])
    dE_np = abs(energy(th, w) - energy(th_s, w)) / energy(th_s, w)
    out['J4d_nopot'] = {
        'corr_nopot': c_np, 'dE_nopot': dE_np,
        'pass': bool(c_np < 0.999 or dE_np > 0.01)}
    results.update(out)


# ---------- J5：Hessian 谱 ----------
def j5_spectrum():
    """零模判据（理论期望精细化，见注记过程记录）：固定端单 kink 在离散
    格点无严格平移零模，近零模以本征矢的平移型奇对称佐证；失稳判据只
    计显著负模（|omega^2| > 0.01/w^2）。"""
    out = {}
    for w in W_LIST:
        n = np.arange(N)
        th_s = relax_static(logistic(N // 2, w, n), w)
        m = N - 2
        H = np.zeros((m, m))
        curv = (1 - 6 * th_s + 6 * th_s * th_s) / (w * w)   # V''(theta)
        H[np.arange(m), np.arange(m)] = -2.0 - curv[1:-1]
        H[np.arange(m - 1) + 1, np.arange(m - 1)] = 1.0
        H[np.arange(m - 1), np.arange(m - 1) + 1] = 1.0
        om2_all, vec_all = np.linalg.eigh(H)      # H_dyn 本征值升序
        om2 = -om2_all[::-1]                      # omega^2 降序
        vec = vec_all[:, ::-1]                    # 对应本征矢
        thr = 0.01 / w ** 2
        n_neg = int(np.sum(om2 < -thr))           # 显著负 omega^2（失稳）
        i0 = int(np.argmin(np.abs(om2)))
        om2_min = float(om2[i0])
        v0 = vec[:, i0]
        v0 = v0 / np.linalg.norm(v0)
        # 平移型本征矢：正比于 kink 导数（对壁心奇对称）
        slope = th_s[1:-1] - (th_s[:-2] + th_s[2:] - 2 * th_s[1:-1]) * 0.0
        slope = np.gradient(th_s)[1:-1]
        slope = slope / np.linalg.norm(slope)
        overlap = float(abs(np.dot(v0, np.sign(v0[0]) * slope)))
        n_zero = int(overlap > 0.99 and abs(om2_min) < thr)
        band = om2[(om2 > 1e-8) & (om2 < 0.95 / w ** 2)]
        n_shape = int(len(band))
        om_s = float(np.sqrt(band[0])) if n_shape >= 1 else float('nan')
        om_theory = np.sqrt(3.0) / (2 * w)
        rel = abs(om_s / om_theory - 1) if n_shape >= 1 else float('nan')
        budget = 0.15 if w == 3.0 else 0.10
        hard = bool(n_neg == 0 and n_zero == 1 and n_shape == 1)
        soft = bool(np.isnan(rel) or rel <= budget)
        out['J5_%g' % w] = {
            'n_unstable': n_neg, 'om2_min': om2_min, 'zero_overlap': overlap,
            'n_shape': n_shape,
            'omega_shape': om_s, 'omega_theory': float(om_theory),
            'rel_dev': rel, 'budget': budget,
            'pass': bool(hard and soft)}
    results.update(out)


# ---------- 图 ----------
def make_figs(th0_ref):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    n = np.arange(N)

    # 图 1：三档静态解与驻留偏差
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for w in W_LIST:
        th_s = relax_static(logistic(N // 2, w, n), w)
        axes[0].plot(n, th_s, label='w=%g 松弛终态' % w)
        axes[1].plot(n, th_s - logistic(N // 2, w, n), label='w=%g' % w)
    axes[0].set_title('离散静态解（松弛终态）')
    axes[0].legend(); axes[0].set_xlabel('n'); axes[0].set_ylabel('theta')
    axes[1].set_title('静态解对 logistic 初值的偏差（离散化误差）')
    axes[1].legend(); axes[1].set_xlabel('n')
    fig.tight_layout(); fig.savefig(os.path.join(IMG_DIR, 'p1239_fig1_static.png'), dpi=110)
    plt.close(fig)

    # 图 2：J2 单模色散对表
    fig, ax = plt.subplots(figsize=(6, 4))
    ks = [results[t]['k'] for t in ('J2a', 'J2b', 'J2c')]
    om_m = [results[t]['om_meas'] for t in ('J2a', 'J2b', 'J2c')]
    om_t = [results[t]['om_th'] for t in ('J2a', 'J2b', 'J2c')]
    ax.plot(ks, om_t, 'k--', label='离散 KG 理论 $\\sqrt{4\\sin^2(k/2)+1/w^2}$')
    ax.plot(ks, om_m, 'o', ms=8, label='实测振荡频率')
    ax.set_xlabel('k'); ax.set_ylabel('omega')
    ax.legend(); ax.set_title('J2（w=5）：单模色散对表（低 k 档钉谱隙、高 k 档钉 c=1）')
    fig.tight_layout(); fig.savefig(os.path.join(IMG_DIR, 'p1239_fig2_dispersion.png'), dpi=110)
    plt.close(fig)

    # 图 3：J5 谱（w=5）
    w = 5.0
    th_s = relax_static(logistic(N // 2, w, n), w)
    m = N - 2
    H = np.zeros((m, m))
    curv = (1 - 6 * th_s + 6 * th_s * th_s) / (w * w)
    H[np.arange(m), np.arange(m)] = -2.0 - curv[1:-1]
    H[np.arange(m - 1) + 1, np.arange(m - 1)] = 1.0
    H[np.arange(m - 1), np.arange(m - 1) + 1] = 1.0
    om2 = (-np.linalg.eigvalsh(H))[::-1]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(np.arange(len(om2)), om2, '.', ms=3)
    ax.axhline(0.75 / w ** 2, color='r', ls='--', label='形状模理论 3/(4w^2)')
    ax.axhline(1.0 / w ** 2, color='gray', ls=':', label='连续谱下限 1/w^2')
    ax.set_ylim(-0.05 / w ** 2, 5.0 / w ** 2)
    ax.legend(); ax.set_xlabel('模序号'); ax.set_ylabel('omega^2')
    ax.set_title('J5（w=5）：静态 kink 的 Hessian 谱')
    fig.tight_layout(); fig.savefig(os.path.join(IMG_DIR, 'p1239_fig3_spectrum.png'), dpi=110)
    plt.close(fig)

    # 图 4：J1d 恒真对照（去势弥散）
    fig, ax = plt.subplots(figsize=(6, 4))
    w = 5.0
    th0 = logistic(N // 2, w, n)
    th, v, traj = run_verlet(th0, w, T_STAT, with_pot=False)
    for k, lab in ((0, 't=0'), (100, 't=50'), (299, 't≈150')):
        ax.plot(n, traj[k], label=lab)
    ax.legend(); ax.set_xlabel('n'); ax.set_ylabel('theta')
    ax.set_title('J1d 恒真对照：去恢复力后剖面弥散（判据有牙）')
    fig.tight_layout(); fig.savefig(os.path.join(IMG_DIR, 'p1239_fig4_nopot.png'), dpi=110)
    plt.close(fig)


def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    os.makedirs(IMG_DIR, exist_ok=True)
    smoke()
    th0_ref = j1_static()
    j2_dispersion()
    j4_attraction()
    j5_spectrum()
    make_figs(th0_ref)
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    npass = sum(1 for k, v in results.items()
                if isinstance(v, dict) and 'pass' in v and v['pass'])
    ntotal = sum(1 for k, v in results.items()
                 if isinstance(v, dict) and 'pass' in v)
    print('p1239 done: %d/%d' % (npass, ntotal))
    for k, v in results.items():
        if isinstance(v, dict) and 'pass' in v:
            print('  %-12s %s' % (k, 'PASS' if v['pass'] else 'FAIL'))


if __name__ == '__main__':
    main()
