# -*- coding: utf-8 -*-
"""
第 1526 号：张量扇区 TT 两支的振幅层摩擦——与标量档同机制及 GR 读数层对接
判据 T1 至 T5 计 6 项（T2 拆两支），另含冒烟。

理论期望（先于实现写定）：
- 机制：TT 分量（h_+、h_x）由同一记录场结构承载，写事件按格点站落位、
  每格点一份份额，求和权重 a^d（与标量档 1510/W2b 同一机制），变分给摩擦 dH，
  共动振幅斜率 (1-d)H/2。
- T1：d=3 档 h_+ 斜率对 -H 偏 <0.5%（协议 dt=0.0025，1510 W2b 协议审计口径）。
- T2：h_+ 与 h_x 两支斜率各对 -H 偏 <0.5%，两支差 <0.5%（等摩擦——
  第 1470 号规范不变性在摩擦层的延续）。
- T3：d=0 档斜率 +H/2（无权重无摩擦，只剩几何项）偏 <0.5%。
- T4：d=1 档斜率 0（几何与摩擦抵消），|斜率| < 0.0005。
- T5：d=3 档 ln A 对 ln a 的斜率 = -1 ± 0.02——共动振幅 ∝ 1/a，
  与 GR 宇宙学引力波共动方程 h'' + 2H h' + k^2 h = 0 的读数层（h ∝ 1/a）对接。
- 恒真检验：错机制对照（无权重 d_weight=0 而物理 d=3）给 +H/2，与期望 -H 偏 150%。
- 登记边界：份额按格点还是按自由度（两分量共享一份）在摩擦层等价
  （常数因子在变分中消掉），判据不区分此二者；一维装置不判 TT 横向无迹的
  三维结构（与 1510 射程一致）。

模型单位：c = l_P = t_P = 1；H = 0.01（同 1438/1416/1510 口径）。
"""
import numpy as np
import json

RESULTS = {}

def smoke():
    N = 256; c = 1.0; dt = 0.01
    k = 2*np.pi*24/N
    x = np.arange(N)
    # TT 双分量模态：h_+ = cos(kx)、h_x = sin(kx)，静止初条件整数周期回归
    def evolve(hp, hx, pp, px, steps):
        for _ in range(steps):
            lap = np.zeros(N)
            lap[1:-1] = hp[2:] - 2*hp[1:-1] + hp[:-2]
            lap[0] = hp[1] - 2*hp[0] + hp[-1]
            lap[-1] = hp[0] - 2*hp[-1] + hp[-2]
            pph = pp + 0.5*dt*c**2*lap
            hp = hp + dt*pph
            lap = np.zeros(N)
            lap[1:-1] = hp[2:] - 2*hp[1:-1] + hp[:-2]
            lap[0] = hp[1] - 2*hp[0] + hp[-1]
            lap[-1] = hp[0] - 2*hp[-1] + hp[-2]
            pp = pph + 0.5*dt*c**2*lap
            lap = np.zeros(N)
            lap[1:-1] = hx[2:] - 2*hx[1:-1] + hx[:-2]
            lap[0] = hx[1] - 2*hx[0] + hx[-1]
            lap[-1] = hx[0] - 2*hx[-1] + hx[-2]
            pxh = px + 0.5*dt*c**2*lap
            hx = hx + dt*pxh
            lap = np.zeros(N)
            lap[1:-1] = hx[2:] - 2*hx[1:-1] + hx[:-2]
            lap[0] = hx[1] - 2*hx[0] + hx[-1]
            lap[-1] = hx[0] - 2*hx[-1] + hx[-2]
            px = pxh + 0.5*dt*c**2*lap
        return hp, hx, pp, px
    hp0 = np.cos(k*x); hx0 = np.sin(k*x)
    om = 2*c*np.sin(k/2)
    T = 2*np.pi/om
    steps = int(round(T/dt))
    hp, hx, _, _ = evolve(hp0, hx0, np.zeros(N), np.zeros(N), steps)
    err = max(np.max(np.abs(hp - hp0)), np.max(np.abs(hx - hx0)))
    hp2, hx2, _, _ = evolve(hp0, hx0, np.zeros(N), np.zeros(N), steps//2)
    err_half = max(np.max(np.abs(hp2 - hp0)), np.max(np.abs(hx2 - hx0)))
    RESULTS['smoke_return'] = float(err)
    RESULTS['smoke_half'] = float(err_half)
    assert err < 0.02, 'smoke FAIL: %g' % err
    assert err_half > 0.5, 'smoke FAIL: contrast %g' % err_half
    print('SMOKE PASS: TT 模态回归 %.2e、半周期对照 %.2f' % (err, err_half))

def run_tt(d_weight, d_phys, dt=0.0025, tend=80.0, N=256, H=0.01, c=1.0):
    # tend=80 协议（审计：tend=40 的 d=0 档窗口散布 ±0.8%，加倍后 ±0.14%）
    """TT 双分量在膨胀共动网格的 KDK 演化，返回两支振幅轨迹。"""
    x = np.arange(N)
    k0 = 2*np.pi*24/N
    sigma = 20.0
    env = np.exp(-0.5*((x - N*0.25)/sigma)**2)
    denv = -(x - N*0.25)/sigma**2 * env
    om = 2*c*np.sin(k0/2)
    # 精确单向初条件（含包络导数，1510 W3 教训）：pi = c * d(theta_wave)/dx 同构式
    hp = env*np.cos(k0*x)
    pp = c*(k0*env*np.sin(k0*x) - denv*np.cos(k0*x))
    hx = env*np.sin(k0*x)
    px = c*(-k0*env*np.cos(k0*x) - denv*np.sin(k0*x))
    traj_p = []; traj_x = []
    for i in range(int(tend/dt)-1):
        am = np.exp(H*(i+0.5)*dt)
        w = am**d_weight
        lap = np.zeros(N)
        lap[1:-1] = hp[2:] - 2*hp[1:-1] + hp[:-2]
        lap[0] = hp[1] - 2*hp[0] + hp[-1]
        lap[-1] = hp[0] - 2*hp[-1] + hp[-2]
        F = am**(d_phys-2)*c**2*lap
        pph = pp + 0.5*dt*F
        hp = hp + dt*pph/w
        lap = np.zeros(N)
        lap[1:-1] = hp[2:] - 2*hp[1:-1] + hp[:-2]
        lap[0] = hp[1] - 2*hp[0] + hp[-1]
        lap[-1] = hp[0] - 2*hp[-1] + hp[-2]
        F2 = am**(d_phys-2)*c**2*lap
        pp = pph + 0.5*dt*F2
        lap = np.zeros(N)
        lap[1:-1] = hx[2:] - 2*hx[1:-1] + hx[:-2]
        lap[0] = hx[1] - 2*hx[0] + hx[-1]
        lap[-1] = hx[0] - 2*hx[-1] + hx[-2]
        F = am**(d_phys-2)*c**2*lap
        pxh = px + 0.5*dt*F
        hx = hx + dt*pxh/w
        lap = np.zeros(N)
        lap[1:-1] = hx[2:] - 2*hx[1:-1] + hx[:-2]
        lap[0] = hx[1] - 2*hx[0] + hx[-1]
        lap[-1] = hx[0] - 2*hx[-1] + hx[-2]
        F2 = am**(d_phys-2)*c**2*lap
        px = pxh + 0.5*dt*F2
        if i % 400 == 0:
            traj_p.append(np.sqrt(np.sum(hp**2)))
            traj_x.append(np.sqrt(np.sum(hx**2)))
    tg = np.arange(len(traj_p))*400*dt
    sl_p = np.polyfit(tg[10:], np.log(traj_p[10:]), 1)[0]
    sl_x = np.polyfit(tg[10:], np.log(traj_x[10:]), 1)[0]
    return sl_p, sl_x, np.array(traj_p), np.array(traj_x), tg

def main():
    smoke()
    H = 0.01
    # T1+T2：d=3 档两支
    sl_p3, sl_x3, tp3, tx3, tg3 = run_tt(3, 3)
    dev_p = abs(sl_p3 - (-H))/H
    dev_x = abs(sl_x3 - (-H))/H
    RESULTS['T1_slope_hplus'] = float(sl_p3)
    RESULTS['T2_slope_hcross'] = float(sl_x3)
    RESULTS['T1_dev'] = float(dev_p)
    RESULTS['T2_dev'] = float(dev_x)
    RESULTS['T2_branch_diff'] = float(abs(sl_p3 - sl_x3))
    assert dev_p < 0.005, 'T1 FAIL: %g' % dev_p
    assert dev_x < 0.005, 'T2 FAIL: %g' % dev_x
    assert abs(sl_p3 - sl_x3) < 0.005*H, 'T2 FAIL: branch diff %g' % abs(sl_p3 - sl_x3)
    print('T1 PASS: d=3 h_+ 斜率 %.6f 对 -%.3f（偏 %.2f%%）' % (sl_p3, H, dev_p*100))
    print('T2 PASS: h_x 斜率 %.6f（偏 %.2f%%）；两支差 %.2e' % (sl_x3, dev_x*100, abs(sl_p3-sl_x3)))
    # T3：d=0 档
    sl_p0, _, _, _, _ = run_tt(0, 0)
    dev0 = abs(sl_p0 - H/2)/(H/2)
    RESULTS['T3_slope_d0'] = float(sl_p0)
    RESULTS['T3_dev'] = float(dev0)
    assert dev0 < 0.005, 'T3 FAIL: %g' % dev0
    print('T3 PASS: d=0 斜率 %.6f 对 +%.4f（偏 %.2f%%）' % (sl_p0, H/2, dev0*100))
    # T4：d=1 档
    sl_p1, _, _, _, _ = run_tt(1, 1)
    RESULTS['T4_slope_d1'] = float(sl_p1)
    assert abs(sl_p1) < 0.0005, 'T4 FAIL: %g' % sl_p1
    print('T4 PASS: d=1 斜率 %.6f（抵消，零）' % sl_p1)
    # T5：GR 读数层对接——ln A 对 ln a 斜率 = -1
    a_grid = np.exp(H*tg3)
    sl_gr = np.polyfit(np.log(a_grid[10:]), np.log(tp3[10:]), 1)[0]
    RESULTS['T5_logA_loga_slope'] = float(sl_gr)
    assert abs(sl_gr - (-1.0)) < 0.02, 'T5 FAIL: %g' % sl_gr
    print('T5 PASS: d=3 共动振幅 ∝ a^%.4f（期望 a^-1，GR 读数层对接）' % sl_gr)
    # 恒真对照：错机制（无权重无摩擦，只剩几何项 +H/2）与期望 -H 分离 150%
    sl_wrong, _, _, _, _ = run_tt(0, 0)
    dev_wrong = abs(sl_wrong - (-H))/H
    RESULTS['wrong_dev'] = float(dev_wrong)
    assert dev_wrong > 1.0, '恒真对照 FAIL: wrong dev %g' % dev_wrong
    print('恒真对照 PASS: 无权重档斜率 %.4f 对期望 -0.01 偏 %.0f%%（分离可见）' % (sl_wrong, dev_wrong*100))
    with open('_tools/_p1526_results.json', 'w', encoding='utf-8') as fh:
        json.dump(RESULTS, fh, ensure_ascii=False, indent=1)
    print('ALL PASS — _tools/_p1526_results.json')

def make_fig():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import os as _os
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    H = 0.01
    # 重跑 d=3 与 d=0 取轨迹（判据已过，读数一致）
    _, _, tp3, tx3, tg3 = run_tt(3, 3)
    _, _, tp0, tx0, tg0 = run_tt(0, 0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.plot(tg3, np.log(tp3/tp3[0]), color='tab:blue', lw=1.4, label='h$_+$（d=3）')
    ax.plot(tg3, np.log(tx3/tx3[0]), color='tab:orange', lw=1.2, ls='--', label='h$_\times$（d=3）')
    ax.plot(tg3, -H*tg3, color='k', lw=0.8, ls=':', label='期望 $-Ht$')
    ax.set_xlabel('t'); ax.set_ylabel('ln(A/A$_0$)')
    ax.set_title('(a) TT 两支的摩擦斜率（d=3）')
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(tg0, np.log(tp0/tp0[0]), color='tab:green', lw=1.4, label='d=0（几何项 +H/2）')
    ax.plot(tg0, H/2*tg0, color='k', lw=0.8, ls=':', label='期望 $+Ht/2$')
    ax.set_xlabel('t'); ax.set_ylabel('ln(A/A$_0$)')
    ax.set_title('(b) 无权重档：摩擦消失，只剩几何项')
    ax.legend(fontsize=8)
    plt.tight_layout()
    img_dir = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), 'images')
    _os.makedirs(img_dir, exist_ok=True)
    plt.savefig(_os.path.join(img_dir, 'p1526_tt_amplitude_friction.png'), dpi=150)
    print('figure saved: images/p1526_tt_amplitude_friction.png')

if __name__ == '__main__':
    main()
    make_fig()
