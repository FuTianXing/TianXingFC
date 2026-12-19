# -*- coding: utf-8 -*-
"""
第 2106 号（P3-54 第三轮）：侧耦合缺陷的 Fano q 微观分账。

背景：第 2105 号把 q 参数化为 q=A_d/(g A_c)，并留下「q 的微观驱动分账」
与「一维带边 van Hove 发散下的 Δ 依赖」两项。本轮在一维有隙声学链上
放一个内部振子，内部坐标 x 与链的局域应变 B=u_1-u_0 耦合，用链的键
Green 函数 G_BB 把 q 从输入参数改成模型可算量。

模型（单位：链质量 1、键弹簧 1、l_P=t_P=c=hbar=1）：
  链： (omega^2-Delta^2-2) u_n + u_{n+1}+u_{n-1}=0，
        E=omega^2-Delta^2-2，带 E in [-2,2]，即 omega in [Delta,sqrt(Delta^2+4)]。
  缺陷：(omega^2-m^2) x = g B + F_d。
  耦合：g x B；驱动 F_d 作用于 x，F_c 作用于 B。
  G_00 = (1/2pi) int dk /(E+2 cos k+i0)
       = 1/sqrt(E^2-4)（带外，符号随 E），-i/sqrt(4-E^2)（带内）。
  G_01 = (1-E G_00)/2（由 E G_00+2G_01=1）。
  G_BB = 2(G_00-G_01) = -1+(E+2)G_00。
       带内：-1 - i(E+2)/sqrt(4-E^2)；带外实。
  自能：Sigma=g^2 G_BB；共振 omega_r^2=m^2-g^2 Re G_BB(omega_r)；
       带内 Re G_BB=-1 精确，故 omega_r^2=m^2-g^2。
  宽度：Gamma=-g^2 Im G_BB(omega_r)/omega_r（FWHM）。
  Fano q：q=(A_d+g A_c Re G_BB)/(g A_c Im G_BB)；
       带内键耦合：q=(A_d-g A_c)/(g A_c) * (-sqrt(4-E^2)/(E+2))。

判据（先写定，后实现）：
  H1  G_00、G_BB 的闭式与自适应数值积分对表（带内三点、带外两点），
      并核恒等式 E G_00+2G_01=1、G_BB=-1+(E+2)G_00。
  H2  带内结构：Re G_BB=-1（五点精确），Im G_BB=-(E+2)/sqrt(4-E^2)；
      带底 G_BB(Delta)=-1；带顶 |G_BB| 发散；带外大 omega 衰减。
  H3  自能与宽度：Delta=1、m=1.5、g=0.5 时 omega_r=sqrt(m^2-g^2)=sqrt2，
      E_r=-1，Gamma=-g^2 Im G_BB/omega_r>0，且 Re D(omega_r)=0。
  H4  q 的闭式与一般式一致（四档驱动比）；q 在 A_d=g A_c 处为零；
      最小模型 q_0=A_d/(g A_c) 与微观 q 的差额由 -g A_c 项给出。
  H5  带边极限：键耦合 q 在带底发散、带顶趋零；同址耦合两端都趋零。
  H6  符号翻转：A_d/g A_c=0.5 与 2 时 q 异号，=1 时 q=0。
  H7  恒真/区分力：忽略 Re G_BB（同址或最小模型）在同一点给出不同的 q；
      键耦合与同址耦合的带底极限不同（一发散一有限）。

输出 _tools/p2106_results.json 与图 验证脚本/图-p2106-侧耦合q.png。
"""
import json
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import quad

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

N = 2106
results = {}
failures = []


def E_of(w, Delta):
    return w * w - Delta * Delta - 2.0


def m_upper(Delta):
    return math.sqrt(Delta * Delta + 4.0)


def g00_analytic(w, Delta):
    E = E_of(w, Delta)
    if abs(E) < 2.0:
        return -1j / math.sqrt(4.0 - E * E)
    s = math.sqrt(E * E - 4.0)
    return (1.0 if E > 0 else -1.0) / s


def g01_analytic(w, Delta):
    E = E_of(w, Delta)
    return 0.5 - 0.5 * E * g00_analytic(w, Delta)


def gbb_analytic(w, Delta):
    E = E_of(w, Delta)
    # 带底 E=-2：G_00 发散而 G_BB 有限，取极限 -1
    if abs(E + 2.0) < 1e-12:
        return -1.0 + 0j
    if abs(E) < 2.0:
        return -1.0 - 1j * (E + 2.0) / math.sqrt(4.0 - E * E)
    return -1.0 + (E + 2.0) * g00_analytic(w, Delta)


def g00_numeric(w, Delta, eta=1e-4):
    E = E_of(w, Delta)
    pts = [math.acos(-E / 2.0)] if abs(E) < 2.0 else None

    def re(k):
        return (1.0 / (E + 2.0 * np.cos(k) + 1j * eta)).real

    def im(k):
        return (1.0 / (E + 2.0 * np.cos(k) + 1j * eta)).imag

    vr = quad(re, 0.0, math.pi, points=pts, limit=800)[0]
    vi = quad(im, 0.0, math.pi, points=pts, limit=800)[0]
    return (vr + 1j * vi) / math.pi


def gbb_numeric(w, Delta, eta=1e-4):
    E = E_of(w, Delta)
    pts = [math.acos(-E / 2.0)] if abs(E) < 2.0 else None

    def re(k):
        return ((2.0 - 2.0 * np.cos(k)) /
                (E + 2.0 * np.cos(k) + 1j * eta)).real

    def im(k):
        return ((2.0 - 2.0 * np.cos(k)) /
                (E + 2.0 * np.cos(k) + 1j * eta)).imag

    vr = quad(re, 0.0, math.pi, points=pts, limit=800)[0]
    vi = quad(im, 0.0, math.pi, points=pts, limit=800)[0]
    return (vr + 1j * vi) / math.pi


def q_general(Ad, Ac, g, w, Delta):
    G = gbb_analytic(w, Delta)
    return (Ad + g * Ac * G.real) / (g * Ac * G.imag)


def q_bond_closed(Ad, Ac, g, w, Delta):
    E = E_of(w, Delta)
    return ((Ad - g * Ac) / (g * Ac) *
            (-math.sqrt(4.0 - E * E) / (E + 2.0)))


def q_onsite(Ad, Ac, g, w, Delta):
    G = g00_analytic(w, Delta)
    return Ad / (g * Ac * G.imag)


def width_bond(g, w, Delta):
    G = gbb_analytic(w, Delta)
    return -g * g * G.imag / w


def width_onsite(g, w, Delta):
    G = g00_analytic(w, Delta)
    return -g * g * G.imag / w


def smoke_check():
    D = 1.0
    # 带外实、带内虚
    assert abs(g00_analytic(0.5, D).imag) < 1e-15
    assert abs(g00_analytic(1.5, D).real) < 1e-15
    # 带底 G_BB=-1
    assert abs(gbb_analytic(D, D) + 1.0) < 1e-12
    # 驱动平衡处 q=0
    assert abs(q_bond_closed(0.5, 1.0, 0.5, 1.5, D)) < 1e-12
    # 错号对照：把 Re G_BB 置零会在同一点给出不同的 q
    w = math.sqrt(2.0)
    qb = q_bond_closed(1.0, 1.0, 0.5, w, D)
    q_wrong = q_onsite(1.0, 1.0, 0.5, w, D)
    assert abs(qb - q_wrong) > 1.0
    print("[smoke] 分支、带底、驱动平衡与错号对照通过")


def run_h1():
    Delta = 1.0
    rows = []
    ok = True
    for w in [0.5, 1.2, 1.5, 2.0, 2.2, 2.3]:
        a0, n0 = g00_analytic(w, Delta), g00_numeric(w, Delta)
        ab, nb = gbb_analytic(w, Delta), gbb_numeric(w, Delta)
        e0 = abs(a0 - n0)
        eb = abs(ab - nb)
        # 恒等式
        E = E_of(w, Delta)
        id1 = abs(E * a0 + 2.0 * g01_analytic(w, Delta) - 1.0)
        id2 = abs(ab - (-1.0 + (E + 2.0) * a0))
        good = e0 < 3e-3 and eb < 3e-3 and id1 < 1e-12 and id2 < 1e-12
        ok = ok and good
        rows.append({"w": w, "E": E, "g00_err": e0, "gbb_err": eb,
                     "id1": id1, "id2": id2, "pass": good})
    results["H1"] = {"rows": rows, "pass": ok}
    if not ok:
        failures.append("H1")
    print(f"[H1] G_00/G_BB 闭式对数值积分与两条恒等式 -> "
          f"{'PASS' if ok else 'FAIL'}")


def run_h2():
    Delta = 1.0
    rows = []
    ok = True
    for w in [1.2, 1.5, 1.8, 2.0, 2.2]:
        G = gbb_analytic(w, Delta)
        E = E_of(w, Delta)
        re_err = abs(G.real + 1.0)
        im_err = abs(G.imag + (E + 2.0) / math.sqrt(4.0 - E * E))
        good = re_err < 1e-12 and im_err < 1e-12
        ok = ok and good
        rows.append({"w": w, "ReG": G.real, "ImG": G.imag,
                     "re_err": re_err, "im_err": im_err, "pass": good})
    bottom = gbb_analytic(Delta, Delta)
    g_bottom = abs(bottom + 1.0) < 1e-12
    top = m_upper(Delta)
    g_top = abs(gbb_analytic(top - 1e-8, Delta)) > 1e3
    g_far = abs(gbb_analytic(20.0, Delta)) < 0.01
    ok = ok and g_bottom and g_top and g_far
    results["H2"] = {"rows": rows, "bottom": bottom.real,
                     "top_diverges": g_top, "far_decay": g_far, "pass": ok}
    if not ok:
        failures.append("H2")
    print(f"[H2] 带内 Re=-1、Im 公式、带底 -1、带顶发散与带外衰减 -> "
          f"{'PASS' if ok else 'FAIL'}")


def run_h3():
    Delta, m, g = 1.0, 1.5, 0.5
    wr = math.sqrt(m * m - g * g)
    Er = E_of(wr, Delta)
    Gamma = width_bond(g, wr, Delta)
    D_re = wr * wr - m * m - g * g * gbb_analytic(wr, Delta).real
    band_ok = Delta < wr < m_upper(Delta)
    good = (abs(wr * wr - (m * m - g * g)) < 1e-12 and
            abs(Er + 1.0) < 1e-12 and abs(D_re) < 1e-12 and
            Gamma > 0.0 and band_ok)
    results["H3"] = {"Delta": Delta, "m": m, "g": g, "omega_r": wr,
                     "E_r": Er, "Gamma": Gamma, "ReD": D_re,
                     "band_ok": band_ok, "pass": good}
    if not good:
        failures.append("H3")
    print(f"[H3] omega_r^2=m^2-g^2、E_r=-1、Gamma={Gamma:.8f}>0、带内 -> "
          f"{'PASS' if good else 'FAIL'}")


def run_h4():
    Delta, m, g, Ac = 1.0, 1.5, 0.5, 1.0
    wr = math.sqrt(m * m - g * g)
    rows = []
    ok = True
    for ratio in [0.5, 1.0, 2.0, 4.0]:
        Ad = ratio * g * Ac
        qb = q_bond_closed(Ad, Ac, g, wr, Delta)
        qg = q_general(Ad, Ac, g, wr, Delta)
        q0 = Ad / (g * Ac)
        err = abs(qb - qg)
        good = err < 1e-12
        ok = ok and good
        rows.append({"ratio": ratio, "q_micro": qb, "q_general": qg,
                     "q_minimal": q0, "err": err, "pass": good})
    q_zero = abs(q_bond_closed(g * Ac, Ac, g, wr, Delta)) < 1e-12
    ok = ok and q_zero
    results["H4"] = {"rows": rows, "zero_at_balance": q_zero, "pass": ok}
    if not ok:
        failures.append("H4")
    print(f"[H4] q 闭式对一般式、q(A_d=gA_c)=0、最小模型差额 -> "
          f"{'PASS' if ok else 'FAIL'}")


def run_h5():
    Delta, g, Ac, ratio = 1.0, 0.5, 1.0, 2.0
    Ad = ratio * g * Ac
    eps = 1e-6
    w_bot = math.sqrt(Delta * Delta + 2.0 + (-2.0 + eps))
    w_top = math.sqrt(Delta * Delta + 2.0 + (2.0 - eps))
    qb_bot = q_bond_closed(Ad, Ac, g, w_bot, Delta)
    qb_top = q_bond_closed(Ad, Ac, g, w_top, Delta)
    qo_bot = q_onsite(Ad, Ac, g, w_bot, Delta)
    qo_top = q_onsite(Ad, Ac, g, w_top, Delta)
    good = (abs(qb_bot) > 1e3 and abs(qb_top) < 1e-2 and
            abs(qo_bot) < 1e-2 and abs(qo_top) < 1e-2)
    results["H5"] = {"eps": eps, "q_bond_bottom": qb_bot,
                     "q_bond_top": qb_top, "q_onsite_bottom": qo_bot,
                     "q_onsite_top": qo_top, "pass": good}
    if not good:
        failures.append("H5")
    print(f"[H5] 键耦合带底发散、带顶趋零；同址两端趋零 -> "
          f"{'PASS' if good else 'FAIL'}")


def run_h6():
    Delta, m, g, Ac = 1.0, 1.5, 0.5, 1.0
    wr = math.sqrt(m * m - g * g)
    q_lo = q_bond_closed(0.5 * g * Ac, Ac, g, wr, Delta)
    q_mid = q_bond_closed(1.0 * g * Ac, Ac, g, wr, Delta)
    q_hi = q_bond_closed(2.0 * g * Ac, Ac, g, wr, Delta)
    good = q_lo > 0.0 and abs(q_mid) < 1e-12 and q_hi < 0.0
    results["H6"] = {"q_ratio_0.5": q_lo, "q_ratio_1": q_mid,
                     "q_ratio_2": q_hi, "pass": good}
    if not good:
        failures.append("H6")
    print(f"[H6] q 在 A_d/gA_c=0.5 为正、=1 为零、=2 为负 -> "
          f"{'PASS' if good else 'FAIL'}")


def run_h7():
    Delta, m, g, Ac = 1.0, 1.5, 0.5, 1.0
    wr = math.sqrt(m * m - g * g)
    # 取弱缺陷驱动档：键耦合与同址耦合在此档给出相反符号的 q
    Ad = 0.5 * g * Ac
    qb = q_bond_closed(Ad, Ac, g, wr, Delta)
    qo = q_onsite(Ad, Ac, g, wr, Delta)
    qmin = Ad / (g * Ac)
    rel_onsite = abs(qb - qo) / max(abs(qo), 1e-12)
    rel_min = abs(qb - qmin) / abs(qmin)
    # 带底极限的区分力
    eps = 1e-6
    w_bot = math.sqrt(Delta * Delta + 2.0 + (-2.0 + eps))
    gap = abs(q_bond_closed(Ad, Ac, g, w_bot, Delta)) / max(
        abs(q_onsite(Ad, Ac, g, w_bot, Delta)), 1e-12)
    good = rel_onsite > 1.0 and rel_min > 0.5 and gap > 1e3
    results["H7"] = {"q_bond": qb, "q_onsite": qo, "q_minimal": qmin,
                     "rel_onsite": rel_onsite, "rel_minimal": rel_min,
                     "bottom_gap_ratio": gap, "pass": good}
    if not good:
        failures.append("H7")
    print(f"[H7] 键 vs 同址、微观 vs 最小模型、带底极限的区分力 -> "
          f"{'PASS' if good else 'FAIL'}")


def make_plot():
    Delta = 1.0
    lo, hi = Delta, m_upper(Delta)
    ws = np.linspace(lo + 1e-4, hi - 1e-4, 1201)
    G = np.array([gbb_analytic(float(w), Delta) for w in ws])
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=150)
    ax = axes[0]
    ax.plot(ws, G.real, "C0", label=r"$\mathrm{Re}\,G_{BB}$")
    ax.axhline(-1.0, color="C0", lw=0.6, ls=":")
    ax.set_ylim(-1.2, -0.6)
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$\mathrm{Re}\,G_{BB}$")
    ax.set_title(r"(a) 键 Green 函数（$\Delta=1$）")
    ax2 = ax.twinx()
    ax2.plot(ws, G.imag, "C3", label=r"$\mathrm{Im}\,G_{BB}$")
    ax2.set_ylabel(r"$\mathrm{Im}\,G_{BB}$")
    ax.axvline(lo, color="k", lw=0.6)
    ax.axvline(hi, color="k", lw=0.6)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    m, g, Ac = 1.5, 0.5, 1.0
    wr = math.sqrt(m * m - g * g)
    for ratio, style, lab in [(0.5, "C2", r"$A_d/gA_c=0.5$"),
                              (1.0, "C1", r"$A_d/gA_c=1$"),
                              (2.0, "C0", r"$A_d/gA_c=2$")]:
        q = np.array([q_bond_closed(ratio * g * Ac, Ac, g, float(w), Delta)
                      for w in ws])
        ax.plot(ws, q, style, lw=1.2, label=lab)
    ax.axhline(0.0, color="k", lw=0.5)
    ax.axvline(lo, color="k", lw=0.6)
    ax.axvline(hi, color="k", lw=0.6)
    ax.set_ylim(-8, 8)
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$q$")
    ax.set_title(r"(b) 带内 $q$（键耦合，$\omega_r=\sqrt{2}$ 附近）")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig("验证脚本/图-p2106-侧耦合q.png")
    plt.close(fig)
    print("[plot] 已保存 验证脚本/图-p2106-侧耦合q.png")


if __name__ == "__main__":
    print("第 2106 号 P3-54：侧耦合缺陷的 Fano q 微观分账")
    smoke_check()
    run_h1()
    run_h2()
    run_h3()
    run_h4()
    run_h5()
    run_h6()
    run_h7()
    make_plot()
    n_pass = 7 - len(failures)
    print(f"\n[summary] 判据 {n_pass}/7 通过" +
          (f"，失败：{failures}" if failures else ""))
    with open("_tools/p2106_results.json", "w", encoding="utf-8") as f:
        json.dump({"seed": N, "results": results, "failures": failures,
                   "n_pass": n_pass}, f, ensure_ascii=False, indent=1,
                  default=float)
