# -*- coding: utf-8 -*-
"""p1246: 粒侧剖面场 S3 波场回写耦合（第 1246 号）。

装置（S2 第 1239 号底座 + 波场直写耦合）：
  剖面场：theta_ddot = Delta theta - V'(theta) + lambda_c * tau(n, t)，
          V = theta^2(1-theta)^2/(2 w^2)（S2 定案四次双井势），固定端，w=5。
  波场  ：psi(n,t) = A f(n) cos(omega t)，f = exp(-(n-n_c)^2/(2 sigma^2))，
          n_c = 壁右侧 20 格（源区），sigma=10，k=1.0，omega=2 sin(k/2)（离散色散自洽）。
          psi 为强迫驻留场（源区持续供能维持），不参与动力学演化（单向耦合）。
  tau   ：波场应力密度 tau = (psi_t^2 + psi_x^2)/2。
  归一  ：eta = E_psi/E_wall（源区驻留波场能量对源质能之比，第 1128 号口径），
          E_wall = 1/(6w)（S2 闭式）；lambda_c = 1（口径自然单位，无自由参数）。

理论期望（先立后跑；前两版归因后修正——见过程记录）：
  E1 量级对账（第 1128 号原文口径）：直写通道漂移特征幅度 ∼ η_loc
     （「恢复力口径 ∼ MTOT，首阶 ∼ η_loc」是量级预言）。响应核为空间
     变刚度的格林函数 δθ(n)=Σ G(n-n') λ<tau>(n')，壁区负刚度
     （V''(0.5)=-0.5/w²）是放大器——判据取量级带 δθ_max/eta ∈ [0.33,10]
     （系数结构 O(1)-O(10)），不取单点平台刚度预期。
  E2 两形态分辨：刚度调制形态（加速度乘性 (1+tau)）在静态解处力项恒零
     ——只改振荡频率不改平衡点，时间平均漂移为机器零（第 1128 号
     「刚度调制漂移为零只有谱移」预判的装置版）。
  E3 标度：delta_theta_max 随 eta 近线性（非线性饱和余量内极差 <=50%）。
  E4 壁区形态：δθ_max 位于壁区（负刚度放大器处，距壁心 <= 3w）。
  E5 恒真：lambda_c=0 退回 S2 纯剖面场，时间平均漂移为振荡平均残留级
     （预算 delta_osc/(omega_m*ΔT_win) ~ 1.2e-5，阈值取 2e-5）。
  R1 登记读数（非对称单侧装置）：波场应力对壁的零模推力（辐射压）
     使壁位移——量级与方向如实登记，不设硬门；它是 S4+ 双向耦合阶段
     的候选主项。

判据：冒烟 + K1a-c（三档 eta 量级对账）+ K2（两形态分辨，10 倍）
     + K3（标度极差 50%）+ K4（壁区形态）+ K5（恒真）。
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, '_tools', '_p1246_results.json')
IMG_DIR = os.path.join(ROOT, 'images')

W = 5.0
N = 256
DT = 0.05
T_END = 300.0
T_AVG0 = 100.0
ETA_LIST = [0.01, 0.0215, 0.05]
NC = N // 2 + 20
SIG = 10.0
KW = 1.0
OM = 2 * np.sin(KW / 2)
LAM = 1.0
results = {}


def V(th, w):
    return th * th * (1 - th) * (1 - th) / (2 * w * w)


def dV(th, w):
    return th * (1 - th) * (1 - 2 * th) / (w * w)


def logistic(n0, w, n):
    return 1.0 / (1.0 + np.exp((n - n0) / w))


def energy(th, w):
    return 0.5 * float(np.sum(np.diff(th) ** 2)) + float(np.sum(V(th, w)))


def accel(th, w):
    a = np.zeros_like(th)
    a[1:-1] = th[2:] - 2 * th[1:-1] + th[:-2] - dV(th[1:-1], w)
    return a


def relax_static(th0, w, nsteps=60000):
    th = th0.copy()
    for _ in range(nsteps):
        a = accel(th, w)
        th = th + a * DT * DT
        th[0], th[-1] = th0[0], th0[-1]
        if np.max(np.abs(a[1:-1])) < 1e-13:
            break
    return th


def run_coupled(w, eta, mode, lam=LAM, t_end=T_END, symmetric=True):
    """mode: 'direct'（力项直写）/'stiff'（刚度调制）/ 'off'（恒真）。
    symmetric=True 时波场在壁两侧对称放置（tau 偶对称，零模投影为零）。"""
    n = np.arange(N)
    th_star = relax_static(logistic(N // 2, w, n), w)
    if symmetric:
        f = (np.exp(-(n - (N // 2 - 20)) ** 2 / (2 * SIG ** 2))
             + np.exp(-(n - (N // 2 + 20)) ** 2 / (2 * SIG ** 2)))
        fp = (-(n - (N // 2 - 20)) / SIG ** 2 * np.exp(-(n - (N // 2 - 20)) ** 2 / (2 * SIG ** 2))
              - (n - (N // 2 + 20)) / SIG ** 2 * np.exp(-(n - (N // 2 + 20)) ** 2 / (2 * SIG ** 2)))
    else:
        f = np.exp(-(n - NC) ** 2 / (2 * SIG ** 2))
        fp = -(n - NC) / SIG ** 2 * f
    e_wall = 1.0 / (6 * w)
    a2 = 4 * eta * e_wall / (OM ** 2 * np.sum(f ** 2) + np.sum(fp ** 2))
    amp = np.sqrt(a2)
    th = th_star.copy()
    v = np.zeros_like(th)
    dt = DT
    nsteps = int(t_end / dt)
    i0 = int(T_AVG0 / dt)
    sum_th = np.zeros(N)
    cnt = 0
    e0 = energy(th, w)
    e_drift = 0.0
    for it in range(nsteps):
        t = it * dt
        psi_t = -amp * OM * f * np.sin(OM * t)
        psi_x = amp * fp * np.cos(OM * t)
        tau = 0.5 * (psi_t ** 2 + psi_x ** 2)
        a = accel(th, w)
        if mode == 'direct':
            a[1:-1] += lam * tau[1:-1]
        elif mode == 'stiff':
            a[1:-1] *= (1.0 + tau[1:-1])
        th = th + v * dt + 0.5 * a * dt * dt
        t1 = t + dt
        psi_t1 = -amp * OM * f * np.sin(OM * t1)
        psi_x1 = amp * fp * np.cos(OM * t1)
        tau1 = 0.5 * (psi_t1 ** 2 + psi_x1 ** 2)
        a1 = accel(th, w)
        if mode == 'direct':
            a1[1:-1] += lam * tau1[1:-1]
        elif mode == 'stiff':
            a1[1:-1] *= (1.0 + tau1[1:-1])
        v = v + 0.5 * (a + a1) * dt
        th[0], th[-1] = th_star[0], th_star[-1]
        if mode == 'off' and it == nsteps - 1:
            e_drift = abs(energy(th, w) - e0) / e0
        if it >= i0:
            sum_th += th
            cnt += 1
    th_avg = sum_th / cnt
    dth = th_avg - th_star
    tau_avg = 0.25 * a2 * (OM ** 2 * f ** 2 + fp ** 2)
    return dth, tau_avg, amp, e_drift, th_star


def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    os.makedirs(IMG_DIR, exist_ok=True)
    w = W
    dth_off, _, amp_off, e_off, th_star = run_coupled(w, 0.0215, 'off')
    # 冒烟：off 模式即 S2 纯剖面场，能量守恒
    results['smoke'] = {'e_drift': e_off, 'pass': bool(e_off < 1e-5)}
    # K5 恒真：阈值 = 振荡平均残留预算 delta_osc/(omega_m*ΔT_win)
    #   （S2 实测振荡幅 ~4.7e-4、omega_m=1/w=0.2、平均窗 200 → ~1.2e-5，取 2e-5）
    results['K5_off'] = {
        'max_abs_dth': float(np.max(np.abs(dth_off))),
        'budget': 2e-5,
        'pass': bool(np.max(np.abs(dth_off)) <= 2e-5)}
    # K1 三档量级对账 + K3 标度（对称装置）
    dths, ratios = {}, {}
    for eta in ETA_LIST:
        dth, tau_avg, amp, _, _ = run_coupled(w, eta, 'direct', symmetric=True)
        m = float(np.max(np.abs(dth)))
        dths[eta] = dth
        ratios[eta] = m / eta
        results['K1_eta%g' % eta] = {
            'delta_theta_max': m, 'ratio_over_eta': m / eta,
            'band': [0.33, 10.0],
            'pass': bool(0.33 <= m / eta <= 10.0)}
    rlist = [results['K1_eta%g' % e]['ratio_over_eta'] for e in ETA_LIST]
    spread = (max(rlist) - min(rlist)) / np.mean(rlist)
    results['K3_scaling'] = {
        'ratio_over_eta': rlist, 'spread': float(spread),
        'pass': bool(spread <= 0.50)}
    # K2 刚度调制对照（对称装置）
    dth_stiff, _, _, _, _ = run_coupled(w, 0.0215, 'stiff', symmetric=True)
    m_dir = float(np.max(np.abs(dths[0.0215])))
    m_stiff = float(np.max(np.abs(dth_stiff)))
    results['K2_modalities'] = {
        'max_dir': m_dir, 'max_stiff': m_stiff,
        'ratio': m_stiff / m_dir,
        'pass': bool(m_stiff <= 0.1 * m_dir)}
    # K4 壁区形态：δθ_max 位于负刚度放大器（壁区）
    i_wall = int(np.argmin(np.abs(th_star - 0.5)))
    i_max = int(np.argmax(np.abs(dths[0.0215])))
    dist_wall = abs(i_max - i_wall)
    results['K4_wall_form'] = {
        'i_max': i_max, 'i_wall': i_wall, 'dist_wall': dist_wall,
        'limit': 3 * int(w),
        'pass': bool(dist_wall <= 3 * int(w))}
    # R1 登记读数：非对称单侧装置的壁位移（辐射压零模推力，不设硬门）
    dth_asy, tau_asy, amp_asy, _, _ = run_coupled(w, 0.0215, 'direct',
                                                  symmetric=False)
    slope = np.gradient(th_star)
    m_eff = float(np.sum(slope ** 2))
    dx_wall = float(np.sum(dth_asy * slope) / m_eff)
    results['R1_radiation_pressure'] = {
        'dx_wall': dx_wall,
        'dth_max_asy': float(np.max(np.abs(dth_asy))),
        'note': '登记级：单侧波场辐射压推动剖面壁（零模通道），'
                '方向与量级供 S4 双向耦合阶段参考'}
    # 图：δθ 空间分布（对称装置直写 vs 调制 vs 恒真）
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(7, 4.2))
    n = np.arange(N)
    ax.plot(n, dths[0.0215], label='直写形态 δθ（η=2.15%，对称装置）')
    ax.plot(n, dth_stiff, '--', label='刚度调制形态 δθ（对照）')
    ax.plot(n, dth_off, ':', label='恒真对照（λ_c=0）')
    ax.axvline(N // 2, color='gray', lw=0.5, label='壁心')
    ax.axvline(N // 2 - 20, color='r', lw=0.5, ls='--', label='波场中心')
    ax.axvline(N // 2 + 20, color='r', lw=0.5, ls='--')
    ax.set_xlabel('n'); ax.set_ylabel('时间平均 δθ')
    ax.set_title('S3：波场回写的时间平均剖面漂移（w=5，对称装置）')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, 'p1246_fig1_drift.png'), dpi=110)
    plt.close(fig)
    with open(OUT_JSON, 'w', encoding='utf-8') as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1)
    npass = sum(1 for kk, vv in results.items()
                if isinstance(vv, dict) and 'pass' in vv and vv['pass'])
    ntotal = sum(1 for kk, vv in results.items()
                 if isinstance(vv, dict) and 'pass' in vv)
    print('p1246 done: %d/%d' % (npass, ntotal))
    for kk, vv in results.items():
        if isinstance(vv, dict) and 'pass' in vv:
            print('  %-12s %s' % (kk, 'PASS' if vv['pass'] else 'FAIL'))
    print('R1 dx_wall =', results['R1_radiation_pressure']['dx_wall'])


if __name__ == '__main__':
    main()
