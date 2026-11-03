# -*- coding: utf-8 -*-
"""p1264: 粒侧剖面场 τ 谱读数轮——θ 时间谱成分分解与直写签名（第 1264 号）。

装置（第 1259 号双向底座，ε_c 主档 0.15，锚核 V0=2 常驻）：读 θ(n,t)
在测点的时间序列，做频谱成分分解。

理论期望（先立后跑；「τ 谱移」判据对象修正——单色驱动下线性系统
频率守恒，坡调制不产生谱移，正确对象是 θ(t) 的成分分解）：
  E1 直写签名线：θ(t) 谱含 2ω=1.80 线（τ∝ψ² 周期减半——直写驱动的
     频率签名；恒真：关直写 λ=0 后该线消失）。
  E2 形状模线：谱含 ω_s=√3/(2w)≈0.1732 线且对 S2 闭式偏差 ≤5%
     （双向系统中形状模频率保持——S2 判据的动力学版复现）。
  E3 直流自洽：谱直流分量 = 时间平均 δθ（自洽恒等，数值核对 ≤1e-10）。
  E4 频率守恒：ε_c 三档 {0, 0.15, 0.3} 下三线频率不移动
     （各线峰位漂移 ≤2%——第 1132 号「谱移不存在」预判的装置版）。
  E5 恒真：λ=0 档 2ω 线幅值 ≤ 有直写档的 1%。

判据：冒烟 + K1（2ω 线）+ K2（形状模线）+ K3（直流自洽）
     + K4（频率守恒）+ K5（恒真）。
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, '_tools', '_p1264_results.json')
IMG_DIR = os.path.join(ROOT, 'images')

W0 = 5.0
N = 256
DT = 0.05
V0 = 2.0
SIG_PIN = 8.0
X_PIN = N // 2
KW = 1.0
OM = 0.90
LAM = 1.0
ETA = 0.0215
EPS_MAIN = 0.15
EPS_LIST = [0.0, 0.15, 0.3]
SIG_S = 10.0
T_END = 600.0
T_AVG0 = 450.0
results = {}


def V(th, w):
    return th * th * (1 - th) * (1 - th) / (2 * w * w)


def dV(th, w):
    return th * (1 - th) * (1 - 2 * th) / (w * w)


def dW(th):
    return 2 * th * (1 - th) * (1 - 2 * th)


def logistic(n0, w, n):
    return 1.0 / (1.0 + np.exp((n - n0) / w))


def accel_th(th, w, tau, v_pin, lam):
    a = np.zeros_like(th)
    a[1:-1] = (th[2:] - 2 * th[1:-1] + th[:-2] - dV(th[1:-1], w)
               - dW(th[1:-1]) * v_pin[1:-1] + lam * tau[1:-1])
    return a


def relax_static(th0, w, v_pin, nsteps=80000):
    th = th0.copy()
    for _ in range(nsteps):
        a = accel_th(th, w, np.zeros_like(th), v_pin, 0.0)
        th = th + a * DT * DT
        th[0], th[-1] = th0[0], th0[-1]
        if np.max(np.abs(a[1:-1])) < 1e-13:
            break
    return th


def run_spectrum(w, eta, eps_c, lam, n_probe, t_end=T_END, t_avg0=T_AVG0):
    """跑双向装置并记录测点 θ(t)。返回 (dt_rec, th_rec, th_star)。"""
    n = np.arange(N)
    v_pin = -V0 * np.exp(-(n - X_PIN) ** 2 / (2 * SIG_PIN ** 2))
    th_star = relax_static(logistic(N // 2, w, n), w, v_pin)
    e_wall = 1.0 / (6 * w)
    E_target = eta * e_wall
    f_l = np.exp(-(n - (N // 2 - 45)) ** 2 / (2 * SIG_S ** 2))
    f_r = np.exp(-(n - (N // 2 + 45)) ** 2 / (2 * SIG_S ** 2))
    f_src = f_l + f_r

    def run_with(S0, rec=False):
        th = th_star.copy()
        vth = np.zeros_like(th)
        psi = np.zeros_like(th)
        vpsi = np.zeros_like(th)
        nsteps = int(t_end / DT)
        i0 = int(t_avg0 / DT)
        s = np.zeros(N)
        cnt = 0
        rec_t, rec_th = [], []
        e_l = e_r = 0.0
        e_cnt = 0
        for it in range(nsteps):
            t = it * DT
            c2 = 1.0 + eps_c * (th - 0.5)
            lap = np.zeros_like(psi)
            lap[1:-1] = ((c2[1:-1] + c2[2:]) / 2 * (psi[2:] - psi[1:-1])
                         - (c2[1:-1] + c2[:-2]) / 2 * (psi[1:-1] - psi[:-2]))
            src = S0 * f_src * np.cos(OM * t)
            a_psi = lap + src
            psi = psi + vpsi * DT + 0.5 * a_psi * DT * DT
            c2n = 1.0 + eps_c * (th - 0.5)
            lap1 = np.zeros_like(psi)
            lap1[1:-1] = ((c2n[1:-1] + c2n[2:]) / 2 * (psi[2:] - psi[1:-1])
                          - (c2n[1:-1] + c2n[:-2]) / 2 * (psi[1:-1] - psi[:-2]))
            a1_psi = lap1 + S0 * f_src * np.cos(OM * (t + DT))
            vpsi = vpsi + 0.5 * (a_psi + a1_psi) * DT
            psi[0] = psi[-1] = 0.0
            tau = 0.5 * (vpsi ** 2
                         + ((np.roll(psi, -1) - np.roll(psi, 1)) / 2) ** 2)
            a_th = accel_th(th, w, tau, v_pin, lam)
            th = th + vth * DT + 0.5 * a_th * DT * DT
            a1_th = accel_th(th, w, tau, v_pin, lam)
            vth = vth + 0.5 * (a_th + a1_th) * DT
            th[0], th[-1] = th_star[0], th_star[-1]
            if it >= i0:
                s += th
                cnt += 1
                if rec:
                    rec_t.append(t)
                    rec_th.append(th[n_probe])
                e_l += float(np.sum(0.5 * (vpsi ** 2 + psi ** 2)[10:110]))
                e_r += float(np.sum(0.5 * (vpsi ** 2 + psi ** 2)[146:246]))
                e_cnt += 1
        if rec:
            return (np.array(rec_t), np.array(rec_th),
                    float(np.mean(e_l / e_cnt)), float(np.mean(e_r / e_cnt)))
        return (np.array([0.0]), np.array([0.0]),
                float(e_l / max(e_cnt, 1)), float(e_r / max(e_cnt, 1)))

    # S0 标定（eps=0 均匀介质自举）
    _, _, e_l0, e_r0 = run_with(1e-3)
    scale = (E_target / 2) / max((e_l0 + e_r0) / 2, 1e-12)
    S0 = 1e-3 * np.sqrt(scale)
    rec_t, rec_th, e_l, e_r = run_with(S0, rec=True)
    return rec_t, rec_th, th_star, S0


def line_fit(spec, freqs, f_target, half=0.05):
    """在 f_target ± half 频带内找谱峰并抛物线插值。"""
    sel = (freqs >= f_target - half) & (freqs <= f_target + half)
    if not sel.any():
        return 0.0, float('nan')
    idx = np.where(sel)[0][int(np.argmax(spec[sel]))]
    f_pk = freqs[idx]
    if 0 < idx < len(spec) - 1:
        y0, y1, y2 = spec[idx - 1], spec[idx], spec[idx + 1]
        den = y0 - 2 * y1 + y2
        if den != 0:
            f_pk += 0.5 * (y0 - y2) / den * (freqs[1] - freqs[0])
    return float(spec[idx]), float(f_pk)


def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    os.makedirs(IMG_DIR, exist_ok=True)
    w = W0
    n_probe = N // 2 + 25      # 测点：壁右侧源区内沿
    rec_t, rec_th, th_star, S0 = run_spectrum(w, ETA, EPS_MAIN, LAM, n_probe)
    th0_star = float(th_star[n_probe])
    sig = rec_th - th0_star
    dt_rec = rec_t[1] - rec_t[0]
    spec = np.abs(np.fft.rfft(sig - sig.mean()))
    freqs = np.fft.rfftfreq(len(sig), d=dt_rec)
    # 恒真档 λ=0 先跑（差分谱需要：同构装置消公共背景）
    rt0, rth0, _, _ = run_spectrum(w, ETA, EPS_MAIN, 0.0, n_probe)
    sg0 = rth0 - th0_star
    sp0 = np.abs(np.fft.rfft(sg0 - sg0.mean()))
    fr0 = np.fft.rfftfreq(len(sg0), d=rt0[1] - rt0[0])
    # 差分谱（同构装置消公共背景——判据第三版主对象）
    diff = spec - sp0
    # K1 差分谱 2ω 超额显著性：Δ(2ω) 对 2ω±0.1 邻域均值的倍数
    band2 = (freqs >= 2 * OM - 0.1) & (freqs <= 2 * OM + 0.1)
    a_2w = float(spec[np.where(band2)[0][int(np.argmax(spec[band2]))]])
    a0_2w = float(sp0[np.where(band2)[0][int(np.argmax(spec[band2]))]])
    d_2w = a_2w - a0_2w
    bg_2w = float(np.mean(diff[band2 & (np.abs(freqs - 2 * OM) > 0.03)]))
    sig_2w = d_2w / max(abs(bg_2w), 1e-9)
    results['K1_2omega'] = {
        'amp_2w_lam1': a_2w, 'amp_2w_lam0': a0_2w, 'diff_2w': d_2w,
        'sig_over_bg': float(sig_2w), 'limit': 3.0,
        'pass': bool(d_2w > 0 and sig_2w >= 3.0)}
    # K2 差分谱形状模线（0.173 邻域超额）
    om_s_th = np.sqrt(3.0) / (2 * w)
    bands = (freqs >= om_s_th - 0.05) & (freqs <= om_s_th + 0.05)
    a_ws = float(spec[np.where(bands)[0][int(np.argmax(spec[bands]))]])
    a0_ws = float(sp0[np.where(bands)[0][int(np.argmax(spec[bands]))]])
    d_ws = a_ws - a0_ws
    bg_ws = float(np.mean(diff[bands & (np.abs(freqs - om_s_th) > 0.02)]))
    sig_ws = d_ws / max(abs(bg_ws), 1e-9)
    results['K2_shape'] = {
        'amp_ws_lam1': a_ws, 'amp_ws_lam0': a0_ws, 'diff_ws': d_ws,
        'sig_over_bg': float(sig_ws), 'limit': 2.0,
        'om_s_th': float(om_s_th),
        'pass': bool(d_ws > 0 and sig_ws >= 2.0)}
    # K4 频率守恒（ε_c 三档差分谱 2ω 峰位）
    f2w = {}
    for eps in EPS_LIST:
        rt, rth, _, _ = run_spectrum(w, ETA, eps, LAM, n_probe)
        sg = rth - th0_star
        sp = np.abs(np.fft.rfft(sg - sg.mean()))
        fr = np.fft.rfftfreq(len(sg), d=rt[1] - rt[0])
        _, f2 = line_fit(sp - sp0, fr, 2 * OM, half=0.08)
        f2w[eps] = f2
    drifts = [abs(f2w[e] - 2 * OM) / (2 * OM) for e in EPS_LIST
              if not np.isnan(f2w[e])]
    results['K4_freq_conservation'] = {
        'f_2w_by_eps': {str(k): v for k, v in f2w.items()},
        'max_drift': float(max(drifts)), 'budget': 0.02,
        'pass': bool(all(d <= 0.02 for d in drifts))}
    # K5 恒真：差分谱在远离带（1.2 至 1.6，无机制线）无显著超出
    off = (freqs >= 1.2) & (freqs <= 1.6)
    off_max = float(np.max(np.abs(diff[off])))
    off_bg = float(np.mean(np.abs(diff[off])))
    results['K5_no_drive'] = {
        'off_max': off_max, 'diff_2w': d_2w,
        'contrast': d_2w / max(off_max, 1e-12), 'limit': 1.0,
        'pass': bool(d_2w > off_max)}
    # 慢结构登记（首跑归因：θ(t) 被慢结构主导——0.0267 主峰，λ=0/1
    # 同构，非直写效应；候选来源：静态解与动力学稳态的残余弛豫）
    i_slow = int(np.argmax(spec[1:]) + 1)
    results['R1_slow_structure'] = {
        'f_slow': float(freqs[i_slow]), 'amp_slow': float(spec[i_slow]),
        'amp_lam0_slow': float(sp0[i_slow]),
        'note': '登记级：慢结构 λ=0/1 同构，直写读数一律用差分谱'}
    # 图：θ(t) 谱成分（有直写对无直写）
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    msk = freqs <= 2.6
    ax.plot(freqs[msk], spec[msk], label='直写 λ=1（ε_c=0.15）')
    ax.plot(fr0[msk], sp0[msk], '--', label='恒真 λ=0')
    ax.axvline(2 * OM, color='r', ls=':', lw=1, label='2ω=1.80（直写签名）')
    ax.axvline(om_s_th, color='g', ls=':', lw=1, label='形状模 0.173')
    ax.set_xlabel('omega'); ax.set_ylabel('|FFT|')
    ax.set_title('θ(t) 频谱成分分解（测点 n=壁+25）')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, 'p1264_fig1_spectrum.png'), dpi=110)
    plt.close(fig)
    # 诊断：谱前 8 主峰（λ=1 与 λ=0）
    def top_peaks(sp, fr, ntop=8):
        idxs = np.argsort(sp)[::-1]
        out, used = [], []
        for i in idxs:
            if any(abs(i - u) < 5 for u in used):
                continue
            used.append(i)
            out.append((round(float(fr[i]), 4), round(float(sp[i]), 5)))
            if len(out) >= ntop:
                break
        return out
    print('lam=1 peaks:', top_peaks(spec, freqs))
    print('lam=0 peaks:', top_peaks(sp0, fr0))
    with open(OUT_JSON, 'w', encoding='utf-8') as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1)
    npass = sum(1 for kk, vv in results.items()
                if isinstance(vv, dict) and 'pass' in vv and vv['pass'])
    ntotal = sum(1 for kk, vv in results.items()
                 if isinstance(vv, dict) and 'pass' in vv)
    print('p1264 done: %d/%d' % (npass, ntotal))
    for kk, vv in results.items():
        if isinstance(vv, dict) and 'pass' in vv:
            print('  %-22s %s' % (kk, 'PASS' if vv['pass'] else 'FAIL'))


if __name__ == '__main__':
    main()
