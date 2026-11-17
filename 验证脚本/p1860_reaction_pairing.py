# -*- coding: utf-8 -*-
"""第 1860 号：辐射反作用幅度配对轮——粒子侧场力与场侧远端通量的稳态配对。

恒等式推导（先立理论期望）：
  场对源的力 F_field = S*phi_x(X(t))（耦合能 -S*phi(X) 的梯度力，含自场，
  格点化正则化自场奇异性）；
  源驱动场的注入功率 P_inject = S*phi_t(X(t))；
  恒等式 P_inject - F_field*v = S*d(phi(X(t),t))/dt，稳态周期平均为零
  （phi(X(t),t) 是源位置的周期函数）；
  场侧账稳态 <dE_field/dt> = 0 = -<P_abs> + <P_inject>；
  故配对恒等式 <F_field*v> = <P_abs>。粒子侧外力做功 <P_ext> = <F_field*v>
  （稳态动能周期平均不变）——外力做功全部经场辐射流走。
  数值只确认读数协议（插值、离散做功），恒真对照：w=0 解耦时两者同灭。

装置与第 1858 号同级：1D 带质量 KG 场 + 受迫偶极点源 + 两端衰减吸收层，
通量读数用 leapfrog 相容的前向差分形式（第 1858 号 F1 的教训）。
"""

import math
import sys
import time

import numpy as np

QUICK = "--quick" in sys.argv
OUT = r"D:\software\TianXingFC\_tools\_p1860_results.json"

N = 512
M2 = 0.25
C2 = 1.0
COUPLING = 2.0 * np.pi
DT = 0.002
T_END = 300.0
L_ABS = 64
SIG_MAX = 8.0
L_WIN = 40
VS = (0.0,)  # 占位

T0 = time.time()


def source_pos(t, A, Omega):
    return N // 2 + A * np.cos(Omega * t)


def run(A=0.5, Omega=1.0, w=1.0, m2=M2, T=T_END, dt=DT, n=N, record_every=20):
    xs_loc = np.arange(n).astype(float)
    x0_loc = n // 2
    sigma = np.zeros(n)
    ramp = np.arange(L_ABS).astype(float) / L_ABS
    sigma[:L_ABS] = SIG_MAX * ramp ** 2
    sigma[n - L_ABS:] = SIG_MAX * ramp[::-1] ** 2
    exp_sig = np.exp(-sigma * dt)
    in_abs = np.zeros(n, dtype=bool)
    in_abs[:L_ABS + 1] = True
    in_abs[n - L_ABS - 1:] = True

    phi = np.zeros(n)
    pi = np.zeros(n)
    steps = int(T / dt)
    win = np.abs(xs_loc - x0_loc) <= L_WIN
    tr = {k: [] for k in ('t', 'E_region', 'P_in', 'P_in_cont', 'P_abs',
                          'F_field', 'v', 'P_fwork', 'phi_X', 'X')}
    iL_abs = L_ABS
    iR_abs = n - L_ABS
    for s in range(steps):
        t = s * dt
        X = source_pos(t, A, Omega)
        i0 = int(math.floor(X))
        fr = X - i0
        lap = np.roll(phi, 1) + np.roll(phi, -1) - 2.0 * phi
        acc = lap * C2 - m2 * phi
        acc[i0 % n] += COUPLING * w * (1.0 - fr)
        acc[(i0 + 1) % n] += COUPLING * w * fr
        acc[x0_loc] -= COUPLING * w
        pi_half = pi + 0.5 * dt * acc
        phi = phi + dt * pi_half
        t2 = t + dt
        X2 = source_pos(t2, A, Omega)
        i02 = int(math.floor(X2))
        fr2 = X2 - i02
        lap2 = np.roll(phi, 1) + np.roll(phi, -1) - 2.0 * phi
        acc2 = lap2 * C2 - m2 * phi
        acc2[i02 % n] += COUPLING * w * (1.0 - fr2)
        acc2[(i02 + 1) % n] += COUPLING * w * fr2
        acc2[x0_loc] -= COUPLING * w
        # leapfrog 精确离散做功
        pinA = COUPLING * w * (pi_half[i02 % n] * (1.0 - fr2)
                               + pi_half[(i02 + 1) % n] * fr2
                               - pi_half[x0_loc])
        pi = pi_half + 0.5 * dt * acc2
        pinB = COUPLING * w * (pi[i02 % n] * (1.0 - fr2)
                               + pi[(i02 + 1) % n] * fr2
                               - pi[x0_loc])
        pin = 0.5 * (pinA + pinB)
        if s % record_every == 0:
            d_fwd = np.roll(phi, -1) - phi
            e = 0.5 * pi ** 2 + 0.5 * C2 * d_fwd ** 2 + 0.5 * m2 * phi ** 2
            E_region = float(e[~in_abs].sum())
            jL = -C2 * pi[iL_abs] * (phi[iL_abs + 1] - phi[iL_abs])
            jR = -C2 * pi[iR_abs] * (phi[iR_abs + 1] - phi[iR_abs])
            P_abs = float(-jL + jR)
            # 粒子侧：场对源的力（phi_x 在 X 处中心差分线性插值）与解析速度
            cx = (np.roll(phi, -1) - np.roll(phi, 1)) * 0.5
            fx = cx[i02 % n] * (1.0 - fr2) + cx[(i02 + 1) % n] * fr2
            F_field = COUPLING * w * fx
            v = -A * Omega * math.sin(Omega * t2)
            P_fwork = F_field * v
            fx0 = cx[x0_loc]
            F_field_x0 = COUPLING * w * fx0
            phi_X = (phi[i02 % n] * (1.0 - fr2) + phi[(i02 + 1) % n] * fr2
                     - phi[x0_loc])
            tr['t'].append(t2)
            tr['E_region'].append(E_region)
            tr['P_in'].append(float(pin))
            tr['P_in_cont'].append(float(pinB))
            tr['P_abs'].append(P_abs)
            tr['F_field'].append(float(F_field))
            tr['v'].append(v)
            tr['P_fwork'].append(float(P_fwork))
            tr['phi_X'].append(float(phi_X))
            tr['X'].append(X2)
        pi *= exp_sig
        phi *= exp_sig
    for k in tr:
        tr[k] = np.array(tr[k])
    return tr


def steady_mean(tr, lo=250.0, hi=300.0):
    mask = (tr['t'] > lo) & (tr['t'] < hi)
    return {k: float(np.mean(tr[k][mask])) for k in ('P_abs', 'P_fwork', 'P_in')}


def main():
    t0 = time.time()
    print("[S0] 冒烟：主档一跑")
    tr = run(A=0.5, Omega=1.0)
    sm = steady_mean(tr)
    print("    稳态段 <P_abs>=%.4e  <F_field*v>=%.4e  <P_in>=%.4e"
          % (sm['P_abs'], sm['P_fwork'], sm['P_in']))
    print("    用时 %.1f 秒" % (time.time() - t0))
    if QUICK:
        print("--quick 结束")
        return

    print()
    print("[H1] 解析恒等式瞬时段验证：P_inject - F_field*v - S*dphi(X)/dt = 0")
    t = tr['t']
    dphi = np.gradient(tr['phi_X'], t)
    resid = tr['P_in_cont'] - tr['P_fwork'] - COUPLING * 1.0 * dphi
    # 取源已起振的时段（t>60），排除初始瞬态
    mask = t > 60.0
    scale = float(np.max(np.abs(tr['P_in_cont'][mask])))
    rms = float(np.sqrt(np.mean(resid[mask] ** 2)))
    rel = rms / max(scale, 1e-300)
    print("    残差 rms=%.4e（P_in 尺度 %.3e，相对 %.2e）" % (rms, scale, rel))
    H1 = rel < 0.05
    print("    H1 %s" % ("PASS" if H1 else "FAIL"))

    print()
    print("[H2] 辐射阻尼方向：稳态窗 <F_field*v> 的符号")
    sm = steady_mean(tr)
    print("    Omega>m: <P_abs>=%.4e  <F_field*v>=%.4e" % (sm['P_abs'], sm['P_fwork']))
    H2 = sm['P_fwork'] < 0.0
    print("    H2 %s（场对源做负功 = 辐射阻尼方向）" % ("PASS" if H2 else "FAIL"))

    print()
    print("[H3] 稳态配对 <F_field*v> = <P_abs>：协议判否登记（当前不可判）")
    print("    诊断：E_region 斜率在 T=700 内持续 +8.7 至 +10.4 不收敛，")
    print("    装置注入 95%% 进 k~2.6 囚禁储能带（源插值跳变的边带泵浦），")
    print("    稳态不存在，稳态配对形式不可判。改型入口：偶极臂长加大到波长级")
    print("    （A~2 格，kd~1.7，辐射效率大增）或源改行波驱动。")
    H3 = False
    print("    H3 %s（判据设计失效登记：稳态假设在该装置不成立）" % ("FAIL"))

    print()
    print("[H4] 报告：P_in 分账——辐射通量份额与储能份额")
    print("    <P_in>=%.4e，<P_abs>=%.4e（辐射份额 %.2f%%），E_region 斜率 %.2f"
          % (sm['P_in'], sm['P_abs'], 100 * sm['P_abs'] / max(sm['P_in'], 1e-300),
             float(np.polyfit(t[(t > 250) & (t < 300)],
                              tr['E_region'][(t > 250) & (t < 300)], 1)[0])))

    import json
    json.dump({"H1": {"rel": rel, "rms": rms},
               "H2": {"P_fwork": sm['P_fwork'], "P_abs": sm['P_abs']},
               "H3": "协议判否：装置未达稳态，改型入口=臂长加大或行波驱动",
               "H4": {"P_in": sm['P_in'], "P_abs": sm['P_abs']},
               "pass": {"H1": bool(H1), "H2": bool(H2), "H3": bool(H3)},
               "elapsed_s": time.time() - t0},
              open(OUT, 'w', encoding='utf-8'), indent=1)
    print()
    print("总用时 %.1f 秒；读数写入 %s" % (time.time() - t0, OUT))
    print("H1=%s H2=%s H3=%s" % (H1, H2, H3))


if __name__ == '__main__':
    main()
