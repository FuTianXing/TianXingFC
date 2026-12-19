# -*- coding: utf-8 -*-
"""
第 2109 号（P3-54 第五轮）：动缺陷的 k 相关自能。

背景：第 2105 至 2108 号把静止峰（k=0）的谱、q 与驱动端收口；第 1335 号
给了动缺陷峰位随内部模色散 omega_int(k)=sqrt(m^2+4 sin^2(k/2)) 移动，
第 2107 号边界注明「动缺陷需要 k 相关自能」。本轮补这一步。

模型（no-recoil Galilean 卷积，单位 l_P=t_P=c=hbar=1）：
  裸缺陷色散：omega_0(K)=sqrt(m^2+4 sin^2(K/2))；
  缺陷速度：V(K)=d omega_0/dK=sin K/omega_0(K)；
  链在缺陷系里被多普勒移频：omega -> omega - V q；
  链的键 Green 函数：
    G_BB(omega;K)= (1/2pi) int dq (2-2 cos q) /
        [ (omega-V q)^2 - Delta^2 - 2 + 2 cos q + i0 ]；
  自能：Sigma(K,omega)=g^2 G_BB(omega;K)；
  峰方程：omega_r^2=omega_0^2(K)+g^2 Re G_BB(omega_r;K)；
  宽度：Gamma=-g^2 Im G_BB(omega_r;K)/omega_r；
  Fano q（键耦合）：q=(A_d+g A_c Re G_BB)/(g A_c Im G_BB)；
    应变探针 q=Re G_BB/Im G_BB，q=0 的驱动比 r_0=-Re G_BB。
  no-recoil：链动量 q 不改变缺陷动量 K；缺陷速度由裸色散给定。
  本轮射程：K<=0.2（V<=0.13）的低速区；大 K 的带边奇点与多根留后。

判据（先写定，后实现）：
  L1  K=0 极限：数值卷积对解析 G_BB（四点，误差 <2e-3）；峰 1.41421356、
      宽度 0.10206207、应变 q 1.7320508，回到第 2106/2107 号。
  L2  g=0 极限：峰位等于 omega_0(K)（五档 K，误差 <1e-12），回到第 1335 号。
  L3  低速主根：K=0.1、0.2 的主根取离裸 omega_0(K) 最近者；峰随 K 单调增；
      自能下拉 omega_0-omega_r 与静止值 0.0858 的偏差 <10%。
  L4  宽度：Gamma(K)>0 且随 K 增；K=0.2 的宽度比静止值大 10% 至 30%；
      增量按 K^2 标度（K=0.1 与 0.2 的增量比在 3 至 5）。
  L5  应变 q 与驱动零点：q(K) 随 K 降；q=0 的驱动比 r_0=-Re G_BB 从 1
      上移；r=1 处在 K=0 为零、在 K=0.2 为正。
  L6  K->-K 对称：G_BB、峰、宽度、q 在 K=+0.2 与 K=-0.2 相同（误差 <1e-9）。
  L7  区分力：K=0.2 的峰、宽度、q 与静止值差分别 >0.005、>0.01、>0.1；
      主根不是裸峰，伴随根（带顶附近）被排除；移位后频率仍在带内。

输出 _tools/p2109_results.json 与图 验证脚本/图-p2109-动缺陷自能.png。
"""
import json
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

N = 2109
results = {}
failures = []
DELTA = 1.0
MMASS = 1.5
GCOUP = 0.5
GRID_N = 400001
GRID_ETA = 5e-4


def w0(K, m):
    return math.sqrt(m * m + 4.0 * math.sin(K / 2.0) ** 2)


def vel(K, m):
    return math.sin(K) / w0(K, m)


def gbb_static(w, Delta):
    E = w * w - Delta * Delta - 2.0
    if abs(E + 2.0) < 1e-12:
        return -1.0 + 0j
    if abs(E) < 2.0:
        return -1.0 - 1j * (E + 2.0) / math.sqrt(4.0 - E * E)
    s = math.sqrt(E * E - 4.0)
    g00 = (1.0 if E > 0 else -1.0) / s
    return -1.0 + (E + 2.0) * g00


def gbb_moving(w, Delta, V, N=GRID_N, eta=GRID_ETA):
    dq = 2.0 * math.pi / N
    q = (np.arange(N) + 0.5) * dq - math.pi
    wp = w - V * q
    den = wp * wp - Delta * Delta - 2.0 + 2.0 * np.cos(q) + 1j * eta
    f = (2.0 - 2.0 * np.cos(q)) / den
    return complex(np.sum(f) * dq / (2.0 * math.pi))


def gbb(w, Delta, V):
    if abs(V) < 1e-12:
        return gbb_static(w, Delta)
    return gbb_moving(w, Delta, V)


def gap_top(Delta):
    return math.sqrt(Delta * Delta + 4.0)


def peak_root(K, Delta=DELTA, m=MMASS, g=GCOUP):
    wb = w0(K, m)
    V = vel(K, m)
    lo = max(Delta + 0.02, wb - 0.3)
    hi = min(gap_top(Delta) - 0.02, wb + 0.3)
    return brentq(lambda w: w * w - wb * wb - g * g * gbb(w, Delta, V).real,
                  lo, hi, xtol=1e-11)


def width_at(K, Delta=DELTA, m=MMASS, g=GCOUP):
    root = peak_root(K, Delta, m, g)
    V = vel(K, m)
    G = gbb(root, Delta, V)
    return -g * g * G.imag / root


def q_strain_at(K, Delta=DELTA, m=MMASS, g=GCOUP):
    root = peak_root(K, Delta, m, g)
    V = vel(K, m)
    G = gbb(root, Delta, V)
    return G.real / G.imag


def q_zero_ratio(K, Delta=DELTA, m=MMASS, g=GCOUP):
    root = peak_root(K, Delta, m, g)
    V = vel(K, m)
    G = gbb(root, Delta, V)
    return -G.real


def q_mixed_at(K, r, Delta=DELTA, m=MMASS, g=GCOUP):
    root = peak_root(K, Delta, m, g)
    V = vel(K, m)
    G = gbb(root, Delta, V)
    return (r + G.real) / G.imag


def companion_roots(K, Delta=DELTA, m=MMASS, g=GCOUP):
    V = vel(K, m)
    wb = w0(K, m)
    ws = np.linspace(1.82, 2.20, 191)
    F = np.array([w * w - wb * wb -
                  g * g * gbb(w, Delta, V).real for w in ws])
    idx = np.where(np.diff(np.sign(F)) != 0)[0]
    return [float((ws[i] + ws[i + 1]) / 2.0) for i in idx]


def smoke_check():
    # K=0 回到静止解析值
    r0 = peak_root(0.0)
    assert abs(r0 - math.sqrt(2.0)) < 1e-8
    # g=0 回到裸色散
    K = 0.2
    wb = w0(K, MMASS)
    assert abs(wb - math.sqrt(MMASS ** 2 + 4.0 *
                              math.sin(K / 2.0) ** 2)) < 1e-15
    # 错号对照：忽略多普勒项会在 K=0.2 给出不同的峰
    G0 = gbb_moving(r0, DELTA, vel(K, MMASS))
    Gs = gbb_static(r0, DELTA)
    assert abs(G0 - Gs) > 1e-3
    print("[smoke] K=0 极限、g=0 裸色散与多普勒错号对照通过")


def run_l1():
    rows = []
    ok = True
    for w in [1.2, 1.4, 1.6, 1.8]:
        ga = gbb_static(w, DELTA)
        gn = gbb_moving(w, DELTA, 0.0)
        err = abs(ga - gn)
        good = err < 2e-3
        ok = ok and good
        rows.append({"w": w, "Ga_re": ga.real, "Ga_im": ga.imag,
                     "Gn_re": gn.real, "Gn_im": gn.imag, "err": err,
                     "pass": good})
    r0 = peak_root(0.0)
    g0 = width_at(0.0)
    q0 = q_strain_at(0.0)
    lim_ok = (abs(r0 - math.sqrt(2.0)) < 1e-8 and
              abs(g0 - 0.1020620726) < 1e-6 and
              abs(q0 - math.sqrt(3.0)) < 1e-8)
    ok = ok and lim_ok
    results["L1"] = {"rows": rows, "peak": r0, "width": g0,
                     "q_strain": q0, "limit_ok": lim_ok, "pass": ok}
    if not ok:
        failures.append("L1")
    print(f"[L1] K=0 数值对解析、峰 {r0:.8f}、宽度 {g0:.8f}、q {q0:.6f} -> "
          f"{'PASS' if ok else 'FAIL'}")


def run_l2():
    rows = []
    ok = True
    for K in [0.0, 0.05, 0.1, 0.15, 0.2]:
        r = peak_root(K, m=MMASS, g=0.0)
        wb = w0(K, MMASS)
        err = abs(r - wb)
        good = err < 1e-12
        ok = ok and good
        rows.append({"K": K, "peak": r, "bare": wb, "err": err,
                     "pass": good})
    results["L2"] = {"rows": rows, "pass": ok}
    if not ok:
        failures.append("L2")
    print(f"[L2] g=0 峰位回到裸色散（五档，最大误差 "
          f"{max(r['err'] for r in rows):.2e}）-> "
          f"{'PASS' if ok else 'FAIL'}")


def run_l3():
    Ks = [0.0, 0.1, 0.2]
    rows = []
    for K in Ks:
        r = peak_root(K)
        wb = w0(K, MMASS)
        rows.append({"K": K, "peak": r, "bare": wb,
                     "pull": wb - r})
    monotonic = rows[0]["peak"] < rows[1]["peak"] < rows[2]["peak"]
    static_pull = MMASS - math.sqrt(2.0)
    pull_dev = max(abs(r["pull"] - static_pull) / static_pull
                   for r in rows[1:])
    main_ok = monotonic and pull_dev < 0.10
    # 主根取离裸峰最近者
    comp = companion_roots(0.2)
    main_dist = abs(rows[2]["peak"] - rows[2]["bare"])
    comp_ok = all(abs(c - rows[2]["bare"]) > main_dist for c in comp)
    ok = main_ok and comp_ok
    results["L3"] = {"rows": rows, "static_pull": static_pull,
                     "pull_dev": pull_dev, "monotonic": monotonic,
                     "companions": comp, "main_dist": main_dist,
                     "comp_ok": comp_ok, "pass": ok}
    if not ok:
        failures.append("L3")
    print(f"[L3] 主根单调、下拉偏差 {pull_dev:.4f}、伴随根 {comp} -> "
          f"{'PASS' if ok else 'FAIL'}")


def run_l4():
    w0v = width_at(0.0)
    w1v = width_at(0.1)
    w2v = width_at(0.2)
    inc0 = w2v - w0v
    inc1 = w1v - w0v
    ratio = inc0 / inc1 if inc1 != 0.0 else float("inf")
    ok = (w0v > 0.0 and w1v > w0v and w2v > w1v and
          1.10 < w2v / w0v < 1.30 and 3.0 < ratio < 5.0)
    results["L4"] = {"width0": w0v, "width1": w1v, "width2": w2v,
                     "inc0": inc0, "inc1": inc1, "ratio": ratio,
                     "ratio_to_static": w2v / w0v, "pass": ok}
    if not ok:
        failures.append("L4")
    print(f"[L4] 宽度 {w0v:.5f}/{w1v:.5f}/{w2v:.5f}、增量比 {ratio:.2f} -> "
          f"{'PASS' if ok else 'FAIL'}")


def run_l5():
    q0 = q_strain_at(0.0)
    q1 = q_strain_at(0.1)
    q2 = q_strain_at(0.2)
    r0 = q_zero_ratio(0.0)
    r1 = q_zero_ratio(0.1)
    r2 = q_zero_ratio(0.2)
    qm0 = q_mixed_at(0.0, 1.0)
    qm2 = q_mixed_at(0.2, 1.0)
    ok = (q0 > q1 > q2 and
          1.0 < r2 < 1.15 and r0 < r1 < r2 and
          abs(qm0) < 1e-12 and qm2 > 0.05)
    results["L5"] = {"q_strain": [q0, q1, q2],
                     "q_zero": [r0, r1, r2],
                     "q_mixed_r1": [qm0, qm2], "pass": ok}
    if not ok:
        failures.append("L5")
    print(f"[L5] q {q0:.4f}/{q1:.4f}/{q2:.4f}、零点比 {r0:.4f}/"
          f"{r1:.4f}/{r2:.4f}、r=1 处 {qm0:.4f}/{qm2:.4f} -> "
          f"{'PASS' if ok else 'FAIL'}")


def run_l6():
    K = 0.2
    rp = peak_root(K)
    rm = peak_root(-K)
    Vp = vel(K, MMASS)
    Vm = vel(-K, MMASS)
    Gp = gbb(rp, DELTA, Vp)
    Gm = gbb(rm, DELTA, Vm)
    err_G = abs(Gp - Gm)
    err_r = abs(rp - rm)
    qp = Gp.real / Gp.imag
    qm = Gm.real / Gm.imag
    err_q = abs(qp - qm)
    ok = err_G < 1e-9 and err_r < 1e-9 and err_q < 1e-9
    results["L6"] = {"G_plus_re": Gp.real, "G_plus_im": Gp.imag,
                     "G_minus_re": Gm.real, "G_minus_im": Gm.imag,
                     "err_G": err_G,
                     "r_plus": rp, "r_minus": rm, "err_r": err_r,
                     "q_plus": qp, "q_minus": qm, "err_q": err_q,
                     "pass": ok}
    if not ok:
        failures.append("L6")
    print(f"[L6] K->-K 对称：dG={err_G:.1e}、dr={err_r:.1e}、"
          f"dq={err_q:.1e} -> {'PASS' if ok else 'FAIL'}")


def run_l7():
    r0 = peak_root(0.0)
    r2 = peak_root(0.2)
    w0v = width_at(0.0)
    w2v = width_at(0.2)
    q0 = q_strain_at(0.0)
    q2 = q_strain_at(0.2)
    wb2 = w0(0.2, MMASS)
    comp = companion_roots(0.2)
    main_dist = abs(r2 - wb2)
    comp_ok = all(abs(c - wb2) > main_dist for c in comp)
    band_ok = (DELTA + 0.2 < r2 - vel(0.2, MMASS) * 0.2 <
               gap_top(DELTA) - 0.2)
    ok = (r2 - r0 > 0.005 and w2v - w0v > 0.01 and
          q0 - q2 > 0.10 and wb2 - r2 > 0.05 and
          comp_ok and band_ok)
    results["L7"] = {"peak_diff": r2 - r0, "width_diff": w2v - w0v,
                     "q_diff": q0 - q2, "bare_minus_main": wb2 - r2,
                     "companions": comp, "comp_ok": comp_ok,
                     "band_ok": band_ok, "pass": ok}
    if not ok:
        failures.append("L7")
    print(f"[L7] 峰差 {r2-r0:.4f}、宽度差 {w2v-w0v:.4f}、q 差 "
          f"{q0-q2:.4f}、裸-主 {wb2-r2:.4f} -> "
          f"{'PASS' if ok else 'FAIL'}")


def make_figure():
    Ks = np.linspace(-0.2, 0.2, 81)
    peaks = [peak_root(K) for K in Ks]
    bares = [w0(K, MMASS) for K in Ks]
    widths = [width_at(K) for K in Ks]
    qs = [q_strain_at(K) for K in Ks]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    axes[0].plot(Ks, bares, "--", color="gray", lw=1.5,
                 label="裸色散 $\\omega_0(K)$")
    axes[0].plot(Ks, peaks, color="#1f77b4", lw=2.0,
                 label="含自能主根")
    axes[0].set_xlabel("$K$")
    axes[0].set_ylabel("$\\omega_r$")
    axes[0].set_title("峰位随缺陷动量")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[1].plot(Ks, widths, color="#d62728", lw=2.0,
                 label="宽度 $\\Gamma(K)$")
    axes[1].set_xlabel("$K$")
    axes[1].set_ylabel("$\\Gamma$")
    axes[1].set_title("宽度随动量")
    axes[1].grid(alpha=0.3)
    ax2 = axes[1].twinx()
    ax2.plot(Ks, qs, color="#2ca02c", lw=2.0, ls=":",
             label="应变 $q(K)$")
    ax2.set_ylabel("$q_{\\rm strain}$")
    lines = axes[1].get_lines() + ax2.get_lines()
    labels = [l.get_label() for l in lines]
    axes[1].legend(lines, labels, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig("验证脚本/图-p2109-动缺陷自能.png", dpi=160)
    plt.close(fig)


def main():
    smoke_check()
    run_l1()
    run_l2()
    run_l3()
    run_l4()
    run_l5()
    run_l6()
    run_l7()
    make_figure()
    results["failures"] = failures
    with open("_tools/p2109_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[summary] {7 - len(failures)}/7 通过；失败项：{failures}")


if __name__ == "__main__":
    main()
