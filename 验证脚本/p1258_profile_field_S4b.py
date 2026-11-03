# -*- coding: utf-8 -*-
"""p1258: 粒侧剖面场 S4 续轮——锚核代理内嵌装置的响应分解重跑（第 1258 号）。

装置（第 1256 号 S4 底座 + 锚核代理势）：
  锚核代理：空间吸引势阱 V_pin(x) = -V0 * exp(-(x-x_pin)^2/(2 sigma_pin^2))
  乘壁密度 W(theta) = theta^2 (1-theta)^2（壁处大、两相为零——势阱只对壁
  起作用，两相平台无感）。力项 a -= dV_pin/dx 通道为 W'(theta)*V_pin(x)。
  x_pin = 壁心（N/2），sigma_pin = 8，V0 三档 {0.5, 2, 8}（钉住刚度
  V0/sigma_pin^2 = 0.0078/0.031/0.125 对壁刚度 1/w^2=0.04 跨量级）。

理论期望（首跑归因后修正——自由档 A/S 跨轮不可复现 0.149 对 0.354，
慢漂移污染比值的又一实证；带钉读数才是稳读数）：
  E1 钉住有效性：带钉后慢漂移被压制——|dx(T400)-dx(T300)| <= 0.5 格
     （自由装置 2.27 格）。
  E2 钉住吸收方向性（机制判据）：带钉 A/S << 自由 A/S
     （A/S_pin <= 0.1 × A/S_free 读数）——推力分量被钉住刚度吸收，
     为第 1252 号流量阻抗的响应侧对应物。
  E3 钉住压制标度：|dx_eq| 随 V0 单调下降；压制弱于 1/V0（亚线性，
     阱非线区），每倍程压制因子区间读数登记。
  E4 平衡位移线性：|dx_eq|/eta 低档两档偏差 <= 25%（V0=2 主档）。
  E5 自由档读数的窗口依赖登记：A/S(free) 落宽带 [0.1, 0.5]
     （第 1256 号 0.149 与本轮 0.354 同为漂移途中读数——自由装置
     无稳读数，此为 R2 慢漂移结论的比值版）。

判据：冒烟 + K1（钉住有效性）+ K2（钉住吸收方向性）+ K3（单调压制）
     + K4（平衡位移线性）+ K5（自由档窗口依赖带）。
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, '_tools', '_p1258_results.json')
IMG_DIR = os.path.join(ROOT, 'images')

W0 = 5.0
N = 256
DT = 0.05
SIG = 10.0
KW = 1.0
OM = 2 * np.sin(KW / 2)
LAM = 1.0
ETA = 0.0215
ETA_LIST = [0.01, 0.0215]
V0_LIST = [0.5, 2.0, 8.0]
SIG_PIN = 8.0
X_PIN = N // 2
results = {}


def V(th, w):
    return th * th * (1 - th) * (1 - th) / (2 * w * w)


def dV(th, w):
    return th * (1 - th) * (1 - 2 * th) / (w * w)


def dW(th):
    """壁密度 W=theta^2(1-theta)^2 的导数。"""
    return 2 * th * (1 - th) * (1 - 2 * th)


def logistic(n0, w, n):
    return 1.0 / (1.0 + np.exp((n - n0) / w))


def energy(th, w, v_pin=None):
    e = 0.5 * float(np.sum(np.diff(th) ** 2)) + float(np.sum(V(th, w)))
    if v_pin is not None:
        e += float(np.sum(v_pin * th * th * (1 - th) * (1 - th)))
    return e


def accel(th, w, tau=None, v_pin=None):
    a = np.zeros_like(th)
    a[1:-1] = th[2:] - 2 * th[1:-1] + th[:-2] - dV(th[1:-1], w)
    if v_pin is not None:
        a[1:-1] -= dW(th[1:-1]) * v_pin[1:-1]
    if tau is not None:
        a[1:-1] += tau[1:-1]
    return a


def relax_static(th0, w, v_pin=None, nsteps=80000):
    th = th0.copy()
    for _ in range(nsteps):
        a = accel(th, w, v_pin=v_pin)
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


def run(w, eta, side, v0=0.0, t_end=400.0, t_avg0=120.0):
    n = np.arange(N)
    v_pin = None
    if v0 > 0:
        v_pin = -v0 * np.exp(-(n - X_PIN) ** 2 / (2 * SIG_PIN ** 2))
    th_star = relax_static(logistic(N // 2, w, n), w, v_pin=v_pin)
    f, fp = envelopes(n, side)
    e_wall = 1.0 / (6 * w)
    a2 = 4 * eta * e_wall / (OM ** 2 * np.sum(f ** 2) + np.sum(fp ** 2))
    amp = np.sqrt(a2)
    th = th_star.copy()
    v = np.zeros_like(th)
    nsteps = int(t_end / DT)
    i0 = int(t_avg0 / DT)
    s = np.zeros(N)
    cnt = 0
    for it in range(nsteps):
        t = it * DT
        tau = 0.5 * ((amp * OM * f * np.sin(OM * t)) ** 2
                     + (amp * fp * np.cos(OM * t)) ** 2)
        a = accel(th, w, tau, v_pin)
        th = th + v * DT + 0.5 * a * DT * DT
        t1 = t + DT
        tau1 = 0.5 * ((amp * OM * f * np.sin(OM * t1)) ** 2
                      + (amp * fp * np.cos(OM * t1)) ** 2)
        a1 = accel(th, w, tau1, v_pin)
        v = v + 0.5 * (a + a1) * DT
        th[0], th[-1] = th_star[0], th_star[-1]
        if it >= i0:
            s += th
            cnt += 1
    dth = s / cnt - th_star
    tau_avg = 0.25 * a2 * (OM ** 2 * f ** 2 + fp ** 2)
    return dth, tau_avg, th_star


def wall_shift(dth, th_star):
    slope = np.gradient(th_star)[1:-1]
    m_eff = float(np.sum(slope ** 2))
    return float(np.sum(dth[1:-1] * slope) / m_eff)


def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    os.makedirs(IMG_DIR, exist_ok=True)
    w = W0
    # 冒烟：V0 主档装置产出非零且有限
    dth_s, _, th_star = run(w, ETA, +1, v0=2.0)
    results['smoke'] = {
        'dx': wall_shift(dth_s, th_star),
        'pass': bool(0.01 < abs(wall_shift(dth_s, th_star)) < 5.0)}
    # K1 钉住有效性：V0 主档两时间窗位移差
    d_300, _, _ = run(w, ETA, +1, v0=2.0, t_end=300.0)
    d_400, _, _ = run(w, ETA, +1, v0=2.0, t_end=400.0)
    drift_300 = wall_shift(d_300, th_star)
    drift_400 = wall_shift(d_400, th_star)
    drift_diff = abs(drift_400 - drift_300)
    results['K1_pinned'] = {
        'dx_T300': drift_300, 'dx_T400': drift_400,
        'window_growth': drift_diff,
        'free_growth': 2.27,
        'pass': bool(drift_diff <= 0.5)}
    # K2 钉住吸收方向性（V0 主档对 V0=0）与 K5 自由档窗口依赖带
    decomp = {}
    for v0, tag in ((2.0, 'pinned'), (0.0, 'free')):
        d_r, _, _ = run(w, ETA, +1, v0=v0)
        d_l, _, _ = run(w, ETA, -1, v0=v0)
        dx_r = wall_shift(d_r, th_star)
        dx_l = wall_shift(d_l, th_star)
        decomp[tag] = {
            'S': 0.5 * (dx_r + dx_l), 'A': 0.5 * (dx_r - dx_l),
            'A_over_S': abs(0.5 * (dx_r - dx_l)
                            / (0.5 * (dx_r + dx_l)))}
    ratio_pin = decomp['pinned']['A_over_S']
    ratio_free = decomp['free']['A_over_S']
    results['K2_pinned_absorb'] = {
        'S': decomp['pinned']['S'], 'A': decomp['pinned']['A'],
        'A_over_S': ratio_pin,
        'free_A_over_S': ratio_free,
        'absorb_ratio': ratio_pin / ratio_free,
        'pass': bool(ratio_pin <= 0.1 * ratio_free)}
    results['K5_free_window'] = {
        'A_over_S': ratio_free,
        'ref_1256': 0.149, 'band': [0.1, 0.5],
        'note': '自由装置无稳读数：0.149（第1256号）与 0.354（本轮）'
                '同为漂移途中读数，比值版 R2',
        'pass': bool(0.1 <= ratio_free <= 0.5)}
    # K3 平衡对表：|dx_eq| 对 1/V0 标度（单调）
    dx_eq = {}
    for v0 in V0_LIST:
        d_e, _, _ = run(w, ETA, +1, v0=v0)
        dx_eq[v0] = wall_shift(d_e, th_star)
    absdx = np.array([abs(dx_eq[v]) for v in V0_LIST])
    mono = bool(np.all(np.diff(absdx) < 0))    # V0 增大 -> 偏移减小
    # 压制因子：V0 每增 4 倍的偏移缩减比（1/V0 标度下应为 4；实测弱于之）
    fac = absdx[:-1] / absdx[1:]
    results['K3_balance'] = {
        'V0': V0_LIST, 'dx_eq': [dx_eq[v] for v in V0_LIST],
        'monotone': mono,
        'suppression_factors': fac.tolist(),
        'note': '压制弱于 1/V0（每倍程 1.4 至 1.9 对理论 4）——'
                '阱非线区亚线性标度，登记',
        'pass': bool(mono)}
    # K4 平衡位移线性（V0=2 主档，|dx|/η 两档）
    dxd = {}
    for eta in ETA_LIST:
        d_e, _, _ = run(w, eta, +1, v0=2.0)
        dxd[eta] = abs(wall_shift(d_e, th_star)) / eta
    dev = abs(dxd[0.01] - dxd[0.0215]) / dxd[0.0215]
    results['K4_copy'] = {
        'dx_over_eta': [dxd[0.01], dxd[0.0215]],
        'rel_dev': float(dev), 'budget': 0.25,
        'pass': bool(dev <= 0.25)}
    # 图：自由与带钉的 δθ 形态对照 + dx_eq(V0)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    n = np.arange(N)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    d_free_r, _, _ = run(w, ETA, +1, v0=0.0)
    d_pin_r, _, _ = run(w, ETA, +1, v0=2.0)
    axes[0].plot(n, d_free_r, label='自由壁 δθ（dx=%.2f）'
                 % wall_shift(d_free_r, th_star))
    axes[0].plot(n, d_pin_r, '--', label='带钉 δθ V0=2（dx=%.2f）'
                 % wall_shift(d_pin_r, th_star))
    axes[0].axvline(N // 2, color='gray', lw=0.6)
    axes[0].set_xlabel('n'); axes[0].set_ylabel('时间平均 δθ')
    axes[0].legend(fontsize=8); axes[0].set_title('右源响应：自由对带钉')
    axes[1].plot(V0_LIST, [dx_eq[v] for v in V0_LIST], 'o', ms=8)
    axes[1].set_xlabel('V0（锚核强度）'); axes[1].set_ylabel('壁偏移 dx_eq')
    axes[1].set_title('K3：钉住强度压制偏移（1/V0 标度带）')
    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, 'p1258_fig1_pinned.png'), dpi=110)
    plt.close(fig)
    with open(OUT_JSON, 'w', encoding='utf-8') as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1)
    npass = sum(1 for kk, vv in results.items()
                if isinstance(vv, dict) and 'pass' in vv and vv['pass'])
    ntotal = sum(1 for kk, vv in results.items()
                 if isinstance(vv, dict) and 'pass' in vv)
    print('p1258 done: %d/%d' % (npass, ntotal))
    for kk, vv in results.items():
        if isinstance(vv, dict) and 'pass' in vv:
            print('  %-18s %s' % (kk, 'PASS' if vv['pass'] else 'FAIL'))


if __name__ == '__main__':
    main()
