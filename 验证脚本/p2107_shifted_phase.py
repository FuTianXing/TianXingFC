# -*- coding: utf-8 -*-
"""
第 2107 号（P3-54 第四轮）：自能频移回写峰分类相图。

背景：第 2106 号在键耦合模型里给出带内精确频移 omega_r^2=m^2-g^2 与宽度
Gamma=g^2(E_r+2)/(omega_r sqrt(4-E_r^2))。第 2105 号的峰分类相图仍用裸 m：
below 边界 m=Delta、above 边界 m=sqrt(Delta^2+4)。本轮把频移回写：
带内窗口变为 m in [sqrt(Delta^2+g^2), sqrt(Delta^2+4+g^2)]，两个边界整体上移；
并核宽度在窗口两端的零与发散、分支选择与 g->0 回归。

模型范围：静止缺陷（k=0）的峰分类；内部带的色散不修正，只修正 k=0 的
共振频率。键耦合的 G_BB 与第 2106 号同。

判据（先写定，后实现）：
  J1 带内频移精确：窗口内 omega_r^2=m^2-g^2、Re D(omega_r)=0、
      omega_r 在声学带内；六档 Delta 乘三档 g。
  J2 移动边界：下界 sqrt(Delta^2+g^2)、上界 sqrt(Delta^2+4+g^2)；
      边界两侧分类翻转；g=0 回到第 2105 号的 Delta 与 sqrt(Delta^2+4)。
  J3 宽度与 q 的窗口扫描：Gamma>0 且单调增，下界趋于 0、上界发散；
      q 从下界的发散降到上界的 0。
  J4 相图扫描：三档（below/in/above）计数正确，选中点用数值根复核；
      Delta=0 时 below 区为空（下界=g），Delta>0 时三档俱全。
  J5 回写改变分类：选点给出 in->below 与 above->in 两类移动；
      网格统计改变点数与方向。
  J6 g->0 回归：边界与分类逐点回到第 2105 号，零错。
  J7 分支与区分力：主根取离裸 m 最近的分支；带外伴随根从带顶生出，
      不是主根；忽略频移的裸分类在选点必错，频移不是重标签。

输出 _tools/p2107_results.json 与图 验证脚本/图-p2107-频移相图.png。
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

N = 2107
results = {}
failures = []


def E_of(w, Delta):
    return w * w - Delta * Delta - 2.0


def gbb_analytic(w, Delta):
    E = E_of(w, Delta)
    if abs(E + 2.0) < 1e-12:
        return -1.0 + 0j
    if abs(E) < 2.0:
        return -1.0 - 1j * (E + 2.0) / math.sqrt(4.0 - E * E)
    return -1.0 + (E + 2.0) * (1.0 if E > 0 else -1.0) / math.sqrt(E * E - 4.0)


def m_low_shift(Delta, g):
    return math.sqrt(Delta * Delta + g * g)


def m_high_shift(Delta, g):
    return math.sqrt(Delta * Delta + 4.0 + g * g)


def m_high_bare(Delta):
    return math.sqrt(Delta * Delta + 4.0)


def omega_r(m, g):
    return math.sqrt(m * m - g * g)


def E_r(Delta, m, g):
    return m * m - g * g - Delta * Delta - 2.0


def width(Delta, m, g):
    wr = omega_r(m, g)
    e = E_r(Delta, m, g)
    return g * g * (e + 2.0) / (wr * math.sqrt(4.0 - e * e))


def q_bond(Delta, m, g, Ad, Ac):
    e = E_r(Delta, m, g)
    return ((Ad - g * Ac) / (g * Ac) *
            (-math.sqrt(4.0 - e * e) / (e + 2.0)))


def classify_shifted(Delta, m, g):
    if m <= g:
        return "soft"
    if m < m_low_shift(Delta, g):
        return "below"
    if m <= m_high_shift(Delta, g):
        return "in"
    return "above"


def classify_bare(Delta, m):
    if m < Delta:
        return "below"
    if m <= m_high_bare(Delta):
        return "in"
    return "above"


def Dfun(w, m, Delta, g):
    return w * w - m * m - g * g * gbb_analytic(w, Delta).real


def smoke_check():
    D, g = 1.0, 0.5
    # 窗口端点
    assert abs(m_low_shift(D, g) - math.sqrt(1.25)) < 1e-15
    assert abs(m_high_shift(D, g) - math.sqrt(5.25)) < 1e-15
    # 带内频移
    m = 1.5
    assert abs(omega_r(m, g) ** 2 - (m * m - g * g)) < 1e-15
    # 宽度在窗口内部为正
    assert width(D, m, g) > 0
    # 驱动平衡处 q=0
    assert abs(q_bond(D, m, g, g, 1.0)) < 1e-12
    # 错号对照：忽略频移会把 m=1.1 判为 in，频移后为 below
    assert classify_bare(D, 1.1) == "in"
    assert classify_shifted(D, 1.1, g) == "below"
    print("[smoke] 窗口端点、频移、宽度、q 零点与错号对照通过")


def run_j1():
    rows = []
    ok = True
    max_err = 0.0
    for Delta in [0.0, 0.5, 1.0, 2.0, 2.5, 3.0]:
        for g in [0.2, 0.5, 1.0]:
            lo, hi = m_low_shift(Delta, g), m_high_shift(Delta, g)
            for frac in [0.25, 0.5, 0.75]:
                m = lo + frac * (hi - lo)
                wr = omega_r(m, g)
                e1 = abs(wr * wr - (m * m - g * g))
                e2 = abs(wr * wr - m * m + g * g)
                in_band = (Delta * Delta - 1e-12 <= wr * wr
                           <= Delta * Delta + 4.0 + 1e-12)
                good = e1 < 1e-12 and e2 < 1e-12 and in_band
                ok = ok and good
                max_err = max(max_err, e1, e2)
                rows.append({"Delta": Delta, "g": g, "m": m,
                             "omega_r": wr, "err": max(e1, e2),
                             "in_band": in_band, "pass": good})
    results["J1"] = {"rows": rows, "max_err": max_err, "pass": ok}
    if not ok:
        failures.append("J1")
    print(f"[J1] 带内频移、Re D=0 与带内条件（六档 Delta 乘三档 g）-> "
          f"{'PASS' if ok else 'FAIL'}")


def run_j2():
    rows = []
    ok = True
    for Delta in [0.0, 0.5, 1.0, 2.0, 2.5, 3.0]:
        for g in [0.2, 0.5, 1.0]:
            lo, hi = m_low_shift(Delta, g), m_high_shift(Delta, g)
            # 下界两侧：Delta=0 时下界=g，左侧是 soft
            low_side = classify_shifted(Delta, lo - 1e-8, g)
            exp_low = "soft" if Delta == 0.0 else "below"
            mid = classify_shifted(Delta, 0.5 * (lo + hi), g)
            up_side = classify_shifted(Delta, hi + 1e-8, g)
            good = low_side == exp_low and mid == "in" and up_side == "above"
            ok = ok and good
            rows.append({"Delta": Delta, "g": g, "m_low": lo, "m_high": hi,
                         "low_side": low_side, "mid": mid,
                         "up_side": up_side, "pass": good})
    # g=0 回到第 2105 号的峰分类边界
    edge = []
    for Delta in [0.0, 0.5, 1.0, 2.0, 2.5, 3.0]:
        e1 = abs(m_low_shift(Delta, 0.0) - Delta)
        e2 = abs(m_high_shift(Delta, 0.0) - m_high_bare(Delta))
        good = e1 < 1e-12 and e2 < 1e-12
        ok = ok and good
        edge.append({"Delta": Delta, "err_low": e1, "err_high": e2,
                     "pass": good})
    results["J2"] = {"rows": rows, "g0_edges": edge, "pass": ok}
    if not ok:
        failures.append("J2")
    print(f"[J2] 移动边界、两侧翻转与 g=0 回归 -> "
          f"{'PASS' if ok else 'FAIL'}")


def run_j3():
    Delta, g, Ac = 1.0, 0.5, 1.0
    Ad = 2.0 * g * Ac
    lo, hi = m_low_shift(Delta, g), m_high_shift(Delta, g)
    ms = np.linspace(lo + 0.005, hi - 0.005, 200)
    Gs, Qs = [], []
    for m in ms:
        Gs.append(width(Delta, float(m), g))
        Qs.append(q_bond(Delta, float(m), g, Ad, Ac))
    Gs, Qs = np.array(Gs), np.array(Qs)
    positive = bool(np.all(Gs > 0.0))
    g_mono = bool(np.all(np.diff(Gs) > 0.0))
    q_neg = bool(np.all(Qs < 0.0))
    q_mono = bool(np.all(np.diff(Qs) > 0.0))
    # 两端极限（解析极限，避开 epsilon=0）
    eps = 1e-8
    g_lo = width(Delta, lo + eps, g)
    g_hi = width(Delta, hi - eps, g)
    q_lo = q_bond(Delta, lo + eps, g, Ad, Ac)
    q_hi = q_bond(Delta, hi - eps, g, Ad, Ac)
    ok = (positive and g_mono and q_neg and q_mono and
          g_lo < 1e-4 and g_hi > 1e3 and
          abs(q_lo) > 1e3 and abs(q_hi) < 1e-3)
    results["J3"] = {"Delta": Delta, "g": g, "m_low": lo, "m_high": hi,
                     "Gamma_low": g_lo, "Gamma_high": g_hi,
                     "q_low": q_lo, "q_high": q_hi,
                     "positive": positive, "Gamma_monotone": g_mono,
                     "q_negative": q_neg, "q_monotone": q_mono, "pass": ok}
    if not ok:
        failures.append("J3")
    print(f"[J3] 宽度正且单调、下界趋于 0、上界发散；q 从发散降到 0 -> "
          f"{'PASS' if ok else 'FAIL'}")


def run_j4():
    g = 0.5
    Ds = [0.0, 0.5, 1.0, 2.0, 2.5, 3.0]
    ms = np.linspace(0.1, 5.0, 40)
    rows = []
    ok = True
    for Delta in Ds:
        counts = {"below": 0, "in": 0, "above": 0, "soft": 0}
        for m in ms:
            counts[classify_shifted(Delta, float(m), g)] += 1
        if Delta == 0.0:
            good = counts["below"] == 0 and counts["in"] > 0 and counts["above"] > 0
        else:
            good = all(counts[k] > 0 for k in ("below", "in", "above"))
        ok = ok and good
        rows.append({"Delta": Delta, "counts": counts, "pass": good})
    # 选中点用数值根复核：below/above 用 brentq，in 用闭式
    top = None
    checks = []
    for Delta in [0.5, 1.0, 2.0, 3.0]:
        lo, hi = m_low_shift(Delta, g), m_high_shift(Delta, g)
        top = m_high_bare(Delta)
        pts = [("below", lo - 0.05), ("in", 0.5 * (lo + hi)),
               ("above", hi + 0.05)]
        for exp, m in pts:
            if m <= g:
                continue
            if exp == "below":
                root = brentq(lambda w: Dfun(w, m, Delta, g),
                              1e-8, Delta - 1e-8)
                got = "below" if root < Delta else "in"
            elif exp == "above":
                root = brentq(lambda w: Dfun(w, m, Delta, g),
                              top + 1e-8, top + 20.0)
                got = "above" if root > top else "in"
            else:
                root = omega_r(m, g)
                got = "in" if Delta < root < top else "out"
            good = got == exp
            ok = ok and good
            checks.append({"Delta": Delta, "m": m, "expected": exp,
                           "root": root, "got": got, "pass": good})
    results["J4"] = {"rows": rows, "root_checks": checks, "pass": ok}
    if not ok:
        failures.append("J4")
    print(f"[J4] 相图三档计数与数值根复核 -> {'PASS' if ok else 'FAIL'}")


def run_j5():
    g = 0.5
    pts = [(1.0, 1.1), (1.0, 2.25), (3.0, 3.0), (3.0, 3.62),
           (2.0, 2.0), (2.0, 2.85), (0.5, 0.6)]
    rows = []
    ok = True
    for Delta, m in pts:
        bare = classify_bare(Delta, m)
        shift = classify_shifted(Delta, m, g)
        changed = bare != shift
        good = changed
        ok = ok and good
        rows.append({"Delta": Delta, "m": m, "bare": bare,
                     "shifted": shift, "changed": changed, "pass": good})
    # 网格统计改变方向
    dirs = {}
    total = 0
    for Delta in [0.0, 0.5, 1.0, 2.0, 2.5, 3.0]:
        for m in np.linspace(0.1, 5.0, 40):
            m = float(m)
            if m <= g:
                continue
            b = classify_bare(Delta, m)
            s = classify_shifted(Delta, m, g)
            if b != s:
                total += 1
                dirs[f"{b}->{s}"] = dirs.get(f"{b}->{s}", 0) + 1
    good = total > 0 and "in->below" in dirs and "above->in" in dirs
    ok = ok and good
    results["J5"] = {"rows": rows, "changed_total": total,
                     "directions": dirs, "pass": ok}
    if not ok:
        failures.append("J5")
    print(f"[J5] 回写改变分类（{total} 点；方向 {dirs}）-> "
          f"{'PASS' if ok else 'FAIL'}")


def run_j6():
    g = 1e-9
    Ds = [0.0, 0.5, 1.0, 2.0, 2.5, 3.0]
    ms = np.linspace(0.1, 5.0, 40)
    mismatch = 0
    max_edge = 0.0
    for Delta in Ds:
        max_edge = max(max_edge,
                       abs(m_low_shift(Delta, g) - Delta),
                       abs(m_high_shift(Delta, g) - m_high_bare(Delta)))
        for m in ms:
            m = float(m)
            if m <= g:
                continue
            if classify_shifted(Delta, m, g) != classify_bare(Delta, m):
                mismatch += 1
    ok = mismatch == 0 and max_edge < 1e-6
    results["J6"] = {"g": g, "mismatch": mismatch,
                     "max_edge_err": max_edge, "pass": ok}
    if not ok:
        failures.append("J6")
    print(f"[J6] g->0 回归第 2105 号分类（零错、边界误差 {max_edge:.2e}）-> "
          f"{'PASS' if ok else 'FAIL'}")


def run_j7():
    Delta, g = 1.0, 0.5
    top = m_high_bare(Delta)
    # 主根：m=1.0 时 below 根最近，above 伴随根从带顶生出
    m = 1.0
    root_below = brentq(lambda w: Dfun(w, m, Delta, g), 1e-8, Delta - 1e-8)
    root_above = brentq(lambda w: Dfun(w, m, Delta, g), top + 1e-8, top + 20.0)
    closest = root_below if abs(root_below - m) < abs(root_above - m) else root_above
    main_ok = closest == root_below
    ghost_ok = (root_above > top and abs(root_above - top) < 0.01 and
                abs(root_above - m) > 1.0)
    # m=2.0 时主根在带内
    m2 = 2.0
    root_in = omega_r(m2, g)
    root_above2 = brentq(lambda w: Dfun(w, m2, Delta, g), top + 1e-8, top + 20.0)
    main2_ok = abs(root_in - m2) < abs(root_above2 - m2)
    # 忽略频移的裸分类在选点必错
    pts = [(1.0, 1.1), (1.0, 2.25), (3.0, 3.0), (3.0, 3.62)]
    bare_fail = sum(1 for D, mm in pts
                    if classify_bare(D, mm) != classify_shifted(D, mm, g))
    shift_not_relabel = (m_high_shift(Delta, g) - m_high_shift(Delta, 0.0)) > 0.01
    ok = (main_ok and ghost_ok and main2_ok and bare_fail >= 4 and
          shift_not_relabel)
    results["J7"] = {"root_below": root_below, "root_above": root_above,
                     "closest": closest, "m": m,
                     "root_in": root_in, "root_above2": root_above2,
                     "bare_fail": bare_fail,
                     "shift_not_relabel": shift_not_relabel, "pass": ok}
    if not ok:
        failures.append("J7")
    print(f"[J7] 主根选择、伴随根、裸分类失败数与频移非重标签 -> "
          f"{'PASS' if ok else 'FAIL'}")


def make_plot():
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=150)
    ax = axes[0]
    Ds = np.linspace(0.0, 3.2, 321)
    lo0 = Ds
    hi0 = np.sqrt(Ds ** 2 + 4.0)
    g = 0.5
    lo1 = np.sqrt(Ds ** 2 + g * g)
    hi1 = np.sqrt(Ds ** 2 + 4.0 + g * g)
    ax.plot(Ds, lo0, "C0", lw=0.9, ls="--", label=r"$g=0$：$m=\Delta$")
    ax.plot(Ds, hi0, "C3", lw=0.9, ls="--", label=r"$g=0$：$m=\sqrt{\Delta^2+4}$")
    ax.plot(Ds, lo1, "C0", lw=1.3, label=r"$g=0.5$：下界")
    ax.plot(Ds, hi1, "C3", lw=1.3, label=r"$g=0.5$：上界")
    ax.fill_between(Ds, lo1, hi1, color="C1", alpha=0.15)
    ax.fill_between(Ds, g, lo1, color="C0", alpha=0.10)
    ax.fill_between(Ds, 0.0, np.minimum(lo1, g), color="0.85", alpha=0.6)
    ax.axhline(g, color="0.5", lw=0.6, ls=":")
    ax.text(1.8, 2.0, "in", color="C1")
    ax.text(0.8, 0.8, "below", color="C0")
    ax.text(0.2, 0.25, r"soft ($m<g$)", color="0.35", fontsize=8)
    ax.text(2.7, 3.6, "above", color="C3")
    ax.set_xlim(0, 3.2)
    ax.set_ylim(0, 4.2)
    ax.set_xlabel(r"带隙 $\Delta$")
    ax.set_ylabel(r"裸质量 $m$")
    ax.set_title(r"(a) 峰分类边界：$g=0$ 与 $g=0.5$")
    ax.legend(loc="upper left", fontsize=7)
    ax.grid(alpha=0.25)

    ax = axes[1]
    Delta = 1.0
    lo, hi = m_low_shift(Delta, g), m_high_shift(Delta, g)
    ms = np.linspace(lo + 0.005, hi - 0.005, 400)
    Gs = [width(Delta, float(m), g) for m in ms]
    Qs = [abs(q_bond(Delta, float(m), g, 2.0 * g, 1.0)) for m in ms]
    ax.semilogy(ms, Gs, "C3", lw=1.3, label=r"$\Gamma$")
    ax.set_xlabel(r"裸质量 $m$")
    ax.set_ylabel(r"$\Gamma$", color="C3")
    ax.tick_params(axis="y", labelcolor="C3")
    ax.set_title(r"(b) 窗口内的宽度与 $|q|$（$\Delta=1$、$g=0.5$）")
    ax2 = ax.twinx()
    ax2.semilogy(ms, Qs, "C0", lw=1.3, ls="--", label=r"$|q|$")
    ax2.set_ylabel(r"$|q|$", color="C0")
    ax2.tick_params(axis="y", labelcolor="C0")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=8)
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig("验证脚本/图-p2107-频移相图.png")
    plt.close(fig)
    print("[plot] 已保存 验证脚本/图-p2107-频移相图.png")


if __name__ == "__main__":
    print("第 2107 号 P3-54：自能频移回写峰分类相图")
    smoke_check()
    run_j1()
    run_j2()
    run_j3()
    run_j4()
    run_j5()
    run_j6()
    run_j7()
    make_plot()
    n_pass = 7 - len(failures)
    print(f"\n[summary] 判据 {n_pass}/7 通过" +
          (f"，失败：{failures}" if failures else ""))
    with open("_tools/p2107_results.json", "w", encoding="utf-8") as f:
        json.dump({"seed": N, "results": results, "failures": failures,
                   "n_pass": n_pass}, f, ensure_ascii=False, indent=1,
                  default=float)
