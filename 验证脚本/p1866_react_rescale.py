# -*- coding: utf-8 -*-
"""第 1866 号：辐射反作用改型轮——臂长加大到波长级的标度重验与稳态配对。

第 1860 号判否的改型入口落地时发现装置硬约束：亚光速 A*Omega<1 与
kd = A*sqrt(Omega^2-m^2) 联立给出 kd 上限 sqrt(1-(m/Omega)^2)——
kd 靠大 Omega 短臂逼近（Omega=2.0、A=0.45 给 kd=0.87，旧档 Omega=1、
A=0.5 只有 0.43）。臂长加大到 A=2.0 会使源速度 A*Omega=2 超光速，弃用。
一轮重验四件事：
  R1 到达时刻（群速渡越，第 1858 号 F2 的改参数重验）；
  R2 标度重验（固定 Omega=2.0，A 三档 0.2/0.35/0.45，kd 从 0.39 到
     0.87 扫描；kd~0.87 处多极成分进入，偏离形态如实登记）；
  R3 稳态配对 <F_field*v> = <P_abs>（第 1860 号 H3 的改型重验，
     前置是稳态判定：E_region 斜率 < 注入的 5%）；
  R4 阻尼方向（第 1860 号 H2 的改参数重验）。
恒真对照：反射盒通量积分机器零（第 1858 号 F1b 同款）。

理论期望：臂长加大后辐射份额上升；kd~1.7 处多极展开含 J_1 之外的高阶
项（第 1830 号 R3 已实测大 A 档偏离偶极），标度指数预期在 1.5 至 2.5
之间、不预设精确 2；稳态配对在辐射份额 O(1) 时才有判据力。
"""

import json
import math
import sys
import time

import numpy as np

QUICK = "--quick" in sys.argv
OUT = r"D:\software\TianXingFC\_tools\_p1866_results.json"

N = 512
M2 = 0.25
C2 = 1.0
COUPLING = 2.0 * np.pi
DT = 0.002
T_END = 420.0      # 渡越 222 + 稳态观察 198
L_ABS = 64
SIG_MAX = 8.0
L_WIN = 40
A_MAIN = 0.45
OMEGA = 2.0         # 改型：大 Omega 短臂，kd = A*sqrt(Omega^2-m^2) = 0.87
                    # 亚光速约束 A*Omega<1 与 kd 上限 sqrt(1-(m/Omega)^2) 的共同解

T0 = time.time()


def run(A, Omega=OMEGA, w=1.0, m2=M2, T=T_END, dt=DT, n=N, absorbing=True,
        record_every=20):
    xs_loc = np.arange(n).astype(float)
    x0_loc = n // 2
    sigma = np.zeros(n)
    ramp = np.arange(L_ABS).astype(float) / L_ABS
    if absorbing:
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
    tr = {k: [] for k in ('t', 'E_region', 'P_in', 'P_abs', 'F_field',
                          'v', 'P_fwork', 'phi_X', 'X')}
    iL_abs = L_ABS
    iR_abs = n - L_ABS
    for s in range(steps):
        t = s * dt
        X = x0_loc + A * np.cos(Omega * t)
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
        X2 = x0_loc + A * np.cos(Omega * t2)
        i02 = int(math.floor(X2))
        fr2 = X2 - i02
        lap2 = np.roll(phi, 1) + np.roll(phi, -1) - 2.0 * phi
        acc2 = lap2 * C2 - m2 * phi
        acc2[i02 % n] += COUPLING * w * (1.0 - fr2)
        acc2[(i02 + 1) % n] += COUPLING * w * fr2
        acc2[x0_loc] -= COUPLING * w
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
            cx = (np.roll(phi, -1) - np.roll(phi, 1)) * 0.5
            fx = cx[i02 % n] * (1.0 - fr2) + cx[(i02 + 1) % n] * fr2
            F_field = COUPLING * w * fx
            v = -A * Omega * math.sin(Omega * t2)
            tr['t'].append(t2)
            tr['E_region'].append(E_region)
            tr['P_in'].append(float(pin))
            tr['P_abs'].append(P_abs)
            tr['F_field'].append(float(F_field))
            tr['v'].append(v)
            tr['P_fwork'].append(float(F_field * v))
            tr['phi_X'].append(float(phi[i02 % n] * (1.0 - fr2)
                                     + phi[(i02 + 1) % n] * fr2
                                     - phi[x0_loc]))
            tr['X'].append(X2)
        pi *= exp_sig
        phi *= exp_sig
    for k in tr:
        tr[k] = np.array(tr[k])
    return tr


def winslope(t, y, lo, hi):
    mask = (t >= lo) & (t < hi)
    return float(np.polyfit(t[mask], y[mask], 1)[0])


def main():
    t0 = time.time()
    print("[S0] 冒烟：A=%.1f 主档一跑" % A_MAIN)
    tr = run(A_MAIN)
    sm = {k: float(np.mean(tr[k][(tr['t'] > 260) & (tr['t'] < 420)]))
          for k in ('P_abs', 'P_fwork', 'P_in')}
    print("    稳态窗(260,420): <P_abs>=%.4e <P_in>=%.4e" % (sm['P_abs'], sm['P_in']))
    print("    用时 %.1f 秒" % (time.time() - t0))
    if QUICK:
        print("--quick 结束")
        return

    print()
    print("[R0] 稳态判定（R3 的前置）：E_region 斜率对注入的占比")
    t = tr['t']
    slope_st = winslope(t, tr['E_region'], 300, 420)
    pin_st = float(np.mean(tr['P_in'][(t > 300) & (t < 420)]))
    frac = abs(slope_st) / max(abs(pin_st), 1e-300)
    steady = frac < 0.05
    print("    [300,420) 斜率 %+.3f，注入 %.3f，占比 %.1f%% -> %s"
          % (slope_st, pin_st, 100 * frac, "稳态" if steady else "未达稳态"))
    R0 = steady
    print("    R0 %s" % ("PASS" if R0 else "FAIL"))

    print()
    print("[R1] 到达时刻：通量包络首超阈对群速渡越")
    pa = tr['P_abs']
    w_rec = max(int(round(4.0 * 2 * np.pi / OMEGA / (t[1] - t[0]))), 1)
    env = np.convolve(pa, np.ones(w_rec) / w_rec, mode='same')
    thr = 0.2 * float(np.median(env[t > 320][env[t > 320] > 0]))
    above = np.where(env > thr)[0]
    t_arr = float(t[above[0]]) if len(above) else float('nan')
    k_mode = math.sqrt(OMEGA ** 2 - M2)
    vg = k_mode / math.sqrt(k_mode ** 2 + M2)
    expect = 192.0 / vg
    print("    到达 %.1f 对群速渡越 %.1f（vg=%.3f，带 ±25）" % (t_arr, expect, vg))
    R1 = abs(t_arr - expect) <= 25.0
    print("    R1 %s" % ("PASS" if R1 else "FAIL"))

    print()
    print("[R1b] 恒真对照：反射盒通量积分机器零")
    trr = run(A_MAIN, T=80.0, absorbing=False)
    integ = float(np.trapezoid(trr['P_abs'], trr['t']))
    infl = float(np.trapezoid(trr['P_in'], trr['t']))
    print("    积分 %.2e / 注入 %.2e = %.2e" % (integ, infl, abs(integ) / max(abs(infl), 1e-300)))
    R1b = abs(integ) < 1e-8 * max(abs(infl), 1e-300)
    print("    R1b %s" % ("PASS" if R1b else "FAIL"))

    print()
    print("[R2] Larmor 标度：三档臂长的稳态时均通量（kd~1.7 带外档如实登记）")
    amps = (0.2, 0.35, 0.45)
    cums = []
    for A in amps:
        trr = run(A=A)
        mask = (trr['t'] > 300) & (trr['t'] < 420)
        cums.append(float(np.mean(trr['P_abs'][mask])))
        print("    A=%.1f  时均通量 %.4e" % (A, cums[-1]))
    lx = np.log(np.array(amps) * OMEGA ** 2)
    ly = np.log(np.array(cums))
    slope = float(np.polyfit(lx, ly, 1)[0])
    kds = [a * math.sqrt(OMEGA ** 2 - M2) for a in amps]
    print("    kd 档位 %s" % ["%.2f" % x for x in kds])
    print("    标度指数 %.3f（预期 2 ± 0.3；kd~0.87 多极偏离如实登记）" % slope)
    R2 = abs(slope - 2.0) <= 0.3
    print("    R2 %s" % ("PASS" if R2 else "FAIL"))

    print()
    print("[R3] 稳态配对：<F_field*v> 对 <P_abs>（稳态窗 300-420）")
    sm_f = float(np.mean(tr['P_fwork'][(t > 300) & (t < 420)]))
    rel3 = abs(sm_f / sm['P_abs'] - 1.0)
    print("    <F_field*v>=%.4e  <P_abs>=%.4e  相对差 %.1f%%"
          % (sm_f, sm['P_abs'], 100 * rel3))
    R3 = rel3 < 0.15
    print("    R3 %s" % ("PASS" if R3 else "FAIL"))

    print()
    print("[R4] 阻尼方向：<F_field*v> < 0")
    R4 = sm_f < 0.0
    print("    R4 %s" % ("PASS" if R4 else "FAIL"))

    print()
    print("[R5] 阈值结构：Omega<m 档时均通量远小于 Omega>m")
    tr_lo = run(A_MAIN, Omega=0.3)
    m_lo = float(np.mean(tr_lo['P_abs'][(tr_lo['t'] > 300) & (tr_lo['t'] < 420)]))
    print("    Omega=1.0 %.4e，Omega=0.3 %.4e" % (sm['P_abs'], m_lo))
    R5 = m_lo < 0.2 * sm['P_abs']
    print("    R5 %s" % ("PASS" if R5 else "FAIL"))

    print()
    print("[G1'] 插值自洽性（第 1860 号 H1 的改参数重验）：解析恒等式残差")
    dphi = np.gradient(tr['phi_X'], t)
    resid = tr['P_in'] - tr['P_fwork'] - COUPLING * 1.0 * dphi
    mask = t > 300.0
    scale = float(np.max(np.abs(tr['P_in'][mask])))
    rms = float(np.sqrt(np.mean(resid[mask] ** 2)))
    rel_h1 = rms / max(scale, 1e-300)
    print("    残差 rms=%.4e（尺度 %.3e，相对 %.2e）" % (rms, scale, rel_h1))
    G1p = rel_h1 < 0.05
    print("    G1' %s" % ("PASS" if G1p else "FAIL"))

    print()
    print("总用时 %.1f 秒" % (time.time() - t0))
    print("R0=%s R1=%s R1b=%s R2=%s R3=%s R4=%s R5=%s G1'=%s"
          % (R0, R1, R1b, R2, R3, R4, R5, G1p))
    json.dump({"R0": {"slope": slope_st, "frac": frac, "steady": bool(R0)},
               "R1": {"t_arr": t_arr, "expect": expect},
               "R2": {"slope": slope, "cums": cums},
               "R3": {"rel": rel3, "P_fwork": sm_f, "P_abs": sm['P_abs']},
               "R4": bool(R4), "R5": {"m_lo": m_lo, "m_hi": sm['P_abs']},
               "G1p": {"rel": rel_h1},
               "pass": {"R0": bool(R0), "R1": bool(R1), "R1b": bool(R1b),
                        "R2": bool(R2), "R3": bool(R3), "R4": bool(R4),
                        "R5": bool(R5), "G1p": bool(G1p)},
               "elapsed_s": time.time() - t0},
              open(OUT, 'w', encoding='utf-8'), indent=1)


if __name__ == '__main__':
    main()
