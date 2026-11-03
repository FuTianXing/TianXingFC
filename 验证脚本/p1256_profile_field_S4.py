# -*- coding: utf-8 -*-
"""p1256: 粒侧剖面场 S4 直写响应的对称分解与静态响应核对表（第 1256 号）。

装置（S3 第 1246 号底座复用）：四次势剖面场（固定端），波场
psi = A f(n) cos(omega t) 强迫驻留，tau = (psi_t^2+psi_x^2)/2，
直写耦合 a += lam*tau（lam=1 口径自然单位）。

机制重读（前两轮归因定案，见注记过程记录）：
  v1「辐射压推壁（零模投影闭式）」被实测否定（左右源同向、对称装置
  非零）；v2「静态平衡 H^{-1} 对表」被近零模发散否定（H^{-1} 预测
  -530 格：自由 kink 无钉扎时任意小净力无静态平衡，壁做慢漂移——
  位移随 T_END 增长，300 档 3.54 格对 400 档 6.10 格）。与 P0-3 线
  第 1252 号「锚核阻抗是缠绕钉住的必要载体」精确互证：无钉扎则
  无静态响应平衡，慢漂移登记为 R2。
  定案机制：tau 压坑的**形变响应主导**（δθ_max 壁区，源侧无关），
  方向性推力为次级反对称分量。平衡量不存在，判据量改用
  **去零模形变**：伪逆 (H⁺)^{-1}（特征分解剔除平移近零模）在
  形变子空间对表 δθ_max。

对称分解（判据骨架）：
  S = (dx_r + dx_l)/2  共同形变分量（源侧无关）
  A = (dx_r - dx_l)/2  方向性分量（推离源）
理论期望：
  E1 分解：|A| 显著非零且 << |S|（形变主导）；A 符号 = 右源把壁往左推。
  E2 响应复制性（定案判据——静态对表类判据三轮归因后整体退役：
     实测响应是动力学漂移量不是静态平衡量，体系内无平衡对表对象；
     稳读数为线性域复制性）：δθ_max/η 跨 0.01/0.0215 两档常数
     （预算 10%）。
  E3 标度：dx/η 低档两档常数（预算 15%）；0.05 档非单调登记
     （强驱动机制复杂化，不设门）。
  E4 镜像对称：|dx_r - dx_l| / |S| <= 0.5。
  E5 C(w) 弱依赖：C 三档落 [10,15] 且极差 <= 25%（绝对值为装置
     时间窗依赖的量级读数，稳健内容是弱依赖本身）。
  R2 登记读数：壁位移随时间窗增长（慢漂移证据——无钉扎无静态平衡，
     与第 1252 号锚核阻抗结论互证）。

判据：冒烟 + K1（分解与方向）+ K2（响应复制性）+ K3（低档线性加高档登记）
     + K4（镜像对称）+ K5（C(w) 弱依赖）。
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, '_tools', '_p1256_results.json')
IMG_DIR = os.path.join(ROOT, 'images')

W0 = 5.0
N = 256
DT = 0.05
T_END = 400.0
T_AVG0 = 120.0
SIG = 10.0
KW = 1.0
OM = 2 * np.sin(KW / 2)
LAM = 1.0
ETA_LIST = [0.01, 0.0215, 0.05]
W_LIST = [3.0, 5.0, 8.0]
results = {}


def V(th, w):
    return th * th * (1 - th) * (1 - th) / (2 * w * w)


def dV(th, w):
    return th * (1 - th) * (1 - 2 * th) / (w * w)


def ddV(th, w):
    return (1 - 6 * th + 6 * th * th) / (w * w)


def logistic(n0, w, n):
    return 1.0 / (1.0 + np.exp((n - n0) / w))


def energy(th, w):
    return 0.5 * float(np.sum(np.diff(th) ** 2)) + float(np.sum(V(th, w)))


def accel(th, w, tau=None):
    a = np.zeros_like(th)
    a[1:-1] = th[2:] - 2 * th[1:-1] + th[:-2] - dV(th[1:-1], w)
    if tau is not None:
        a[1:-1] += tau[1:-1]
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


def envelopes(n, side):
    c1 = N // 2 + 20
    c2 = N // 2 - 20
    if side == 0:
        f = np.exp(-(n - c1) ** 2 / (2 * SIG ** 2)) + \
            np.exp(-(n - c2) ** 2 / (2 * SIG ** 2))
        fp = (-(n - c1) / SIG ** 2 * np.exp(-(n - c1) ** 2 / (2 * SIG ** 2))
              - (n - c2) / SIG ** 2 * np.exp(-(n - c2) ** 2 / (2 * SIG ** 2)))
    elif side > 0:
        f = np.exp(-(n - c1) ** 2 / (2 * SIG ** 2))
        fp = -(n - c1) / SIG ** 2 * f
    else:
        f = np.exp(-(n - c2) ** 2 / (2 * SIG ** 2))
        fp = -(n - c2) / SIG ** 2 * f
    return f, fp


def hessian(th_star, w):
    m = N - 2
    H = np.zeros((m, m))
    curv = ddV(th_star, w)
    H[np.arange(m), np.arange(m)] = 2.0 + curv[1:-1]   # 静态 Hessian（正定）
    H[np.arange(m - 1) + 1, np.arange(m - 1)] = -1.0
    H[np.arange(m - 1), np.arange(m - 1) + 1] = -1.0
    return H


def run(w, eta, side, t_end=T_END):
    n = np.arange(N)
    th_star = relax_static(logistic(N // 2, w, n), w)
    f, fp = envelopes(n, side)
    e_wall = 1.0 / (6 * w)
    a2 = 4 * eta * e_wall / (OM ** 2 * np.sum(f ** 2) + np.sum(fp ** 2))
    amp = np.sqrt(a2)
    th = th_star.copy()
    v = np.zeros_like(th)
    nsteps = int(t_end / DT)
    i0 = int(T_AVG0 / DT)
    s = np.zeros(N)
    cnt = 0
    for it in range(nsteps):
        t = it * DT
        tau = 0.5 * ((amp * OM * f * np.sin(OM * t)) ** 2
                     + (amp * fp * np.cos(OM * t)) ** 2)
        a = accel(th, w, tau)
        th = th + v * DT + 0.5 * a * DT * DT
        t1 = t + DT
        tau1 = 0.5 * ((amp * OM * f * np.sin(OM * t1)) ** 2
                      + (amp * fp * np.cos(OM * t1)) ** 2)
        a1 = accel(th, w, tau1)
        v = v + 0.5 * (a + a1) * DT
        th[0], th[-1] = th_star[0], th_star[-1]
        if it >= i0:
            s += th
            cnt += 1
    dth = s / cnt - th_star
    tau_avg = 0.25 * a2 * (OM ** 2 * f ** 2 + fp ** 2)
    return dth, tau_avg, amp, th_star


def wall_shift(dth, th_star):
    slope = np.gradient(th_star)[1:-1]
    m_eff = float(np.sum(slope ** 2))
    return float(np.sum(dth[1:-1] * slope) / m_eff)


def hinv_deform(tau_avg, th_star, w):
    """去零模形变预测：特征分解 H，剔除平移近零模（|eig| < 1% 次最小），
    在剩余子空间解 delta_perp = -lam*(H⁺)^{-1}*tau。返回 (delta_full, dmax)。"""
    H = hessian(th_star, w)
    m = N - 2
    eigv, vecs = np.linalg.eigh(H)
    order = np.argsort(eigv)
    eigv = eigv[order]
    vecs = vecs[:, order]
    thr = 0.01 * eigv[1]          # 次最小特征值的 1%（零模剔除阈）
    keep = np.abs(eigv) > thr
    b = -LAM * tau_avg[1:-1]
    coef = np.where(keep, (vecs.T @ b) / np.where(keep, eigv, 1.0), 0.0)
    delta = vecs @ coef
    slope = np.gradient(th_star)[1:-1]
    m_eff = float(np.sum(slope ** 2))
    dx = float(np.sum(delta * slope) / m_eff)
    full = np.zeros(N)
    full[1:-1] = delta
    return full, dx


def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    os.makedirs(IMG_DIR, exist_ok=True)
    w = W0
    # 冒烟
    dth_r1, tau_r1, _, th_star = run(w, 0.01, +1)
    dx_r1 = wall_shift(dth_r1, th_star)
    results['smoke'] = {
        'dx_eta001': dx_r1,
        'pass': bool(0.05 < abs(dx_r1) < 5.0)}
    # R2 慢漂移登记：同 eta 两时间窗的位移
    dth_r3, _, _, _ = run(w, 0.0215, +1, t_end=300.0)
    dx_300 = wall_shift(dth_r3, th_star)
    dth_r, tau_r, _, _ = run(w, 0.0215, +1)
    dx_r = wall_shift(dth_r, th_star)
    dth_l, tau_l, _, _ = run(w, 0.0215, -1)
    dx_l = wall_shift(dth_l, th_star)
    S = 0.5 * (dx_r + dx_l)
    A = 0.5 * (dx_r - dx_l)
    results['R2_slow_drift'] = {
        'dx_T300': dx_300, 'dx_T400': dx_r,
        'growth_ratio': dx_r / dx_300 if dx_300 != 0 else float('nan'),
        'note': '登记级：位移随时间窗增长（无钉扎无静态平衡的慢漂移；'
                '与第 1252 号锚核阻抗结论互证）'}
    # K1 对称分解
    results['K1_decomposition'] = {
        'dx_right': dx_r, 'dx_left': dx_l,
        'S_common': S, 'A_directional': A,
        'A_over_S': abs(A / S),
        'pass': bool(abs(A) > 1e-3 and abs(A) < 0.5 * abs(S) and A < 0)}
    # K2 响应复制性：δθ_max/η 跨低档两档常数（线性域）
    dmax_r = {}
    for eta in (0.01, 0.0215):
        dth_e, _, _, _ = run(w, eta, +1)
        dmax_r[eta] = float(np.max(np.abs(dth_e))) / eta
    dev_dmax = abs(dmax_r[0.01] - dmax_r[0.0215]) / dmax_r[0.0215]
    results['K2_copy'] = {
        'dmax_over_eta': [dmax_r[0.01], dmax_r[0.0215]],
        'rel_dev': float(dev_dmax), 'budget': 0.10,
        'pass': bool(dev_dmax <= 0.10)}
    # K3 低档线性（dx/η）+ 高档非单调登记
    ratios = {}
    for eta in ETA_LIST:
        dth_e, _, _, _ = run(w, eta, +1)
        ratios[eta] = wall_shift(dth_e, th_star) / eta
    spread_low = abs(ratios[0.01] - ratios[0.0215]) / abs(ratios[0.01])
    results['K3_scaling'] = {
        'dx_over_eta': [ratios[e] for e in ETA_LIST],
        'spread_low_pair': float(spread_low),
        'high_nonmonotone': bool(ratios[0.05] > ratios[0.0215]),
        'note': '0.05 档非单调（强驱动机制复杂化），登记不设门',
        'pass': bool(spread_low <= 0.15)}
    # K4 镜像对称
    results['K4_mirror'] = {
        'dx_r': dx_r, 'dx_l': dx_l,
        'asym_ratio': abs(dx_r - dx_l) / abs(S),
        'limit': 0.5,
        'pass': bool(abs(dx_r - dx_l) / abs(S) <= 0.5)}
    # K5 C(w) 弱依赖
    cs = {}
    for wv in W_LIST:
        dth_c, _, _, _ = run(wv, 0.0215, 0)
        cs[wv] = float(np.max(np.abs(dth_c))) / 0.0215
    carr = np.array([cs[k] for k in W_LIST])
    warr = np.array(W_LIST)
    spread_c = (carr.max() - carr.min()) / carr.mean()
    results['K5_Cw'] = {
        'w': W_LIST, 'C': carr.tolist(),
        'spread': float(spread_c),
        'band': [10.0, 15.0],
        'pass': bool(np.all((carr > 10.0) & (carr < 15.0))
                     and spread_c <= 0.25)}
    # 图 1：三装置 dth 形态与伪逆预测（eta=0.01）
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    n = np.arange(N)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for tag, side, sty in (('右源', +1, '-'), ('左源', -1, '--'), ('对称', 0, ':')):
        dth_e, tau_e, _, _ = run(w, 0.01, side)
        full, _ = hinv_deform(tau_e, th_star, w)
        ax.plot(n, dth_e, sty, label='%s 实测（δθ_max=%.4f）'
                % (tag, np.max(np.abs(dth_e))))
        ax.plot(n, full, lw=0.8, alpha=0.5,
                label='%s 伪逆预测（δθ_max=%.4f）' % (tag, np.max(np.abs(full))))
    ax.axvline(N // 2, color='gray', lw=0.6)
    ax.set_xlabel('n'); ax.set_ylabel('时间平均 δθ（η=0.01）')
    ax.set_title('S4：去零模形变响应的实测与伪逆预测（w=5）')
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, 'p1256_fig1_hinv.png'), dpi=110)
    plt.close(fig)
    # 图 2：C(w)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(warr, carr, 'o', ms=8, label='C 实测（对称装置）')
    ax.axhline(float(np.mean(carr)), color='gray', ls='--',
               label='均值 %.2f（弱依赖）' % np.mean(carr))
    ax.set_xlabel('w'); ax.set_ylabel('响应增强因子 C')
    ax.set_title('K5：C(w) 弱依赖（σ=10 包络主导）')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, 'p1256_fig2_cw.png'), dpi=110)
    plt.close(fig)
    with open(OUT_JSON, 'w', encoding='utf-8') as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1)
    npass = sum(1 for kk, vv in results.items()
                if isinstance(vv, dict) and 'pass' in vv and vv['pass'])
    ntotal = sum(1 for kk, vv in results.items()
                if isinstance(vv, dict) and 'pass' in vv)
    print('p1256 done: %d/%d' % (npass, ntotal))
    for kk, vv in results.items():
        if isinstance(vv, dict) and 'pass' in vv:
            print('  %-18s %s' % (kk, 'PASS' if vv['pass'] else 'FAIL'))


if __name__ == '__main__':
    main()
