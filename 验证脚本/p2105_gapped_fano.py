# -*- coding: utf-8 -*-
"""
第 2105 号（P3-54 续）：有隙介质中的集体模可分性与 Fano 参数的最小模型。

背景：第 1330 号给无隙声学支 omega_ac = 2|sin(k/2)| 与内部模
omega_int = sqrt(m^2+4 sin^2(k/2))，可分性边界 m=2；第 1335 号给吸收峰位
与谱内/谱外判据，并指出 m<2 的谱内峰与连续谱耦合后应为 Fano 型，但
Fano 参数 q 未算、驱动耦合方式未指定。P3-54 档案另留「有隙介质中声学支
下界不为零时的可分性条件重算」。

本轮先写定判据，再实现：
  G1  有隙声学支带边：omega_ac(0)=Delta、omega_ac(pi)=sqrt(Delta^2+4)；
      内部模 [m, sqrt(m^2+4)] 不随 Delta 变（模型假设：带隙只改写介质
      声学支，不改写缺陷内部振子）。
  G2  上可分界：m_c(Delta)=sqrt(Delta^2+4)，二分求根；Delta=0 回到 2。
  G3  下带隙束缚界（仅 Delta>2）：m_low(Delta)=sqrt(Delta^2-4)；
      Delta=2 回到 0；Delta<2 无正解。
  G4  相图：Delta<=2 两档（重叠 / 内部带在声学带上方）；Delta>2 三档
      （内部带在带隙下方 / 重叠 / 上方）；网格逐点对表。
  G5  吸收峰位与谱内/谱外：k=0 峰位 m，k>0 峰位 omega_int(k)；
      以有隙声学带 [Delta, sqrt(Delta^2+4)] 判 below/in/above；带隙束缚
      峰进入连续谱的临界 k 由 omega_int(k)=Delta 解出；无隙档复现第 1335
      号读数。
  G6  Fano 参数：最小两通道模型 q=A_d/(g A_c)，线形
      sigma(eps)=(q+eps)^2/(1+eps^2)；峰值位置 eps=1/q、零点 eps=-q、
      峰高 q^2+1；q->inf 回到 Lorentz、q=0 为反共振凹陷；q 由驱动分账
      定，常密度近似下不随 Delta 变。
  G7  恒真/区分力对照：Delta=0 回到第 1330 号；q->inf 对称化；q->-q
      峰侧翻转；忽略 Delta>2 的下带隙档时 m=2.0、Delta=3 必被误分类。

单位 l_P=t_P=c=hbar=1。种子 2105。输出 _tools/p2105_results.json 与图
验证脚本/图-p2105-有隙介质与Fano.png。
"""
import json
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

N = 2105
results = {}
failures = []


def omega_ac(k, Delta):
    return math.sqrt(Delta ** 2 + 4.0 * math.sin(k / 2.0) ** 2)


def omega_int(k, m):
    return math.sqrt(m ** 2 + 4.0 * math.sin(k / 2.0) ** 2)


def m_upper(Delta):
    return math.sqrt(Delta ** 2 + 4.0)


def m_lower(Delta):
    return math.sqrt(Delta ** 2 - 4.0) if Delta > 2.0 else None


def classify_band(Delta, m):
    """内部带 [m, sqrt(m^2+4)] 相对声学带 [Delta, sqrt(Delta^2+4)] 的位置。"""
    if m > m_upper(Delta):
        return "above"
    low = m_lower(Delta)
    if low is not None and m < low:
        return "below"
    return "overlap"


def classify_peak(Delta, m, k=0.0):
    w = omega_int(k, m)
    if w < Delta:
        return "below"
    if w <= m_upper(Delta):
        return "in"
    return "above"


def bisect(f, a, b, n=200):
    fa, fb = f(a), f(b)
    if fa == 0:
        return a
    if fb == 0:
        return b
    if fa * fb > 0:
        return None
    for _ in range(n):
        mid = 0.5 * (a + b)
        fm = f(mid)
        if fa * fm <= 0:
            b, fb = mid, fm
        else:
            a, fa = mid, fm
    return 0.5 * (a + b)


def fano(eps, q):
    return (q + eps) ** 2 / (1.0 + eps ** 2)


def fano_peak(eps, q):
    """数值找 sigma 的极大与极小；返回 (eps_max, sigma_max, eps_min, sigma_min)。"""
    s = fano(eps, q)
    imax = int(np.argmax(s))
    imin = int(np.argmin(s))
    return float(eps[imax]), float(s[imax]), float(eps[imin]), float(s[imin])


def smoke_check():
    assert abs(omega_ac(0.0, 0.0)) < 1e-15
    assert abs(omega_ac(math.pi, 0.0) - 2.0) < 1e-15
    assert abs(omega_ac(0.0, 1.0) - 1.0) < 1e-15
    assert abs(omega_ac(math.pi, 1.0) - math.sqrt(5.0)) < 1e-15
    assert abs(omega_int(1.0, 1.0) - math.sqrt(1.0 + 4.0 * math.sin(0.5) ** 2)) < 1e-15
    assert abs(omega_int(0.0, 5.0) - 5.0) < 1e-15
    # 第 1335 号复现读数：m=1、k=1 的峰位 1.38542246
    assert abs(omega_int(1.0, 1.0) - 1.38542246) < 1e-7
    # Fano 解析点：q=1、eps=1 给 2；eps=-1 给 0
    assert abs(fano(1.0, 1.0) - 2.0) < 1e-15
    assert abs(fano(-1.0, 1.0)) < 1e-15
    # 错号对照：把带隙加到内部模而不是声学支，G1 的带边关系必须不再成立
    # 错模型在 Delta=1、m=1、k=pi 给 sqrt(1+1+4)=sqrt6，正模型给 sqrt5
    wrong = math.sqrt(1.0 ** 2 + 1.0 ** 2 + 4.0 * math.sin(math.pi / 2) ** 2)
    assert abs(wrong - m_upper(1.0)) > 0.1
    print("[smoke] 带边、第 1335 号复现、Fano 解析点与错号对照通过")


def run_g1():
    rows = []
    ok = True
    for Delta in [0.0, 0.5, 1.0, 2.0, 3.0]:
        ac0, acpi = omega_ac(0.0, Delta), omega_ac(math.pi, Delta)
        row = {
            "Delta": Delta,
            "ac0": ac0, "acpi": acpi,
            "ac0_err": abs(ac0 - Delta),
            "acpi_err": abs(acpi - m_upper(Delta)),
        }
        good = row["ac0_err"] < 1e-14 and row["acpi_err"] < 1e-14
        row["pass"] = good
        ok = ok and good
        rows.append(row)
    results["G1"] = {"rows": rows, "pass": ok}
    if not ok:
        failures.append("G1")
    print(f"[G1] 有隙声学带边五档 -> {'PASS' if ok else 'FAIL'}")


def run_g2():
    rows = []
    ok = True
    for Delta in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        root = bisect(lambda m: m - omega_ac(math.pi, Delta), 0.0, 10.0)
        exp = m_upper(Delta)
        err = abs(root - exp) if root is not None else float("inf")
        good = err < 1e-10
        ok = ok and good
        rows.append({"Delta": Delta, "m_c": root, "expected": exp,
                     "err": err, "pass": good})
    results["G2"] = {"rows": rows, "pass": ok}
    if not ok:
        failures.append("G2")
    print(f"[G2] 上可分界 m_c(Delta)=sqrt(Delta^2+4) 七档 -> "
          f"{'PASS' if ok else 'FAIL'}")


def run_g3():
    rows = []
    ok = True
    for Delta in [2.0, 2.5, 3.0, 4.0]:
        root = bisect(lambda m: math.sqrt(m * m + 4.0) - Delta, 0.0, 10.0)
        exp = m_lower(Delta)
        if exp is None:
            good = root is None or abs(root) < 1e-12
            err = abs(root) if root is not None else 0.0
            expv = 0.0
        else:
            err = abs(root - exp) if root is not None else float("inf")
            good = err < 1e-10
            expv = exp
        ok = ok and good
        rows.append({"Delta": Delta, "m_low": root, "expected": expv,
                     "err": err, "pass": good})
    # Delta<2 无正解：f(0)=2-Delta>0，f 单调增，二分返回 None
    no_root = bisect(lambda m: math.sqrt(m * m + 4.0) - 1.0, 0.0, 10.0)
    no_ok = no_root is None
    ok = ok and no_ok
    results["G3"] = {"rows": rows, "Delta_lt_2_no_root": no_ok, "pass": ok}
    if not ok:
        failures.append("G3")
    print(f"[G3] 下带隙界 m_low(Delta)=sqrt(Delta^2-4)（Delta>2）与 "
          f"Delta<2 无正解 -> {'PASS' if ok else 'FAIL'}")


def run_g4():
    rows = []
    ok = True
    for Delta in [0.0, 0.5, 1.0, 2.0, 2.5, 3.0]:
        counts = {"above": 0, "overlap": 0, "below": 0}
        max_err = 0.0
        for m in np.linspace(0.1, 4.0, 40):
            c = classify_band(Delta, float(m))
            counts[c] += 1
            # 解析条件直接复核
            if c == "above":
                good = m > m_upper(Delta)
            elif c == "below":
                low = m_lower(Delta)
                good = low is not None and m < low
            else:
                good = m <= m_upper(Delta) and (m_lower(Delta) is None or m >= m_lower(Delta))
            max_err = max(max_err, 0.0 if good else 1.0)
        row = {"Delta": Delta, "counts": counts, "mismatch": max_err,
               "no_below": counts["below"] == 0, "three_bands": all(v > 0 for v in counts.values())}
        if Delta <= 2.0:
            good = row["no_below"] and counts["above"] + counts["overlap"] == 40
        else:
            good = row["three_bands"]
        row["pass"] = good and max_err == 0.0
        ok = ok and row["pass"]
        rows.append(row)
    results["G4"] = {"rows": rows, "pass": ok}
    if not ok:
        failures.append("G4")
    print(f"[G4] 相图：Delta<=2 两档、Delta>2 三档 -> {'PASS' if ok else 'FAIL'}")


def run_g5():
    rows = []
    ok = True
    # 无隙档复现第 1335 号三读数
    rep = [
        (0.0, 0.5, 0.0, "in"),
        (0.0, 5.0, 0.0, "above"),
        (0.0, 1.0, 1.0, "in"),
    ]
    for Delta, m, k, exp in rep:
        got = classify_peak(Delta, m, k)
        good = got == exp
        ok = ok and good
        rows.append({"Delta": Delta, "m": m, "k": k, "peak": omega_int(k, m),
                     "class": got, "expected": exp, "pass": good})
    # 有隙档：k=0 峰位与三分类
    for Delta, m, exp in [(1.0, 0.5, "below"), (1.0, 1.0, "in"),
                          (1.0, 2.5, "above"), (2.5, 2.0, "below"),
                          (2.5, 3.0, "in"), (2.5, 4.0, "above")]:
        got = classify_peak(Delta, m, 0.0)
        good = got == exp and abs(omega_int(0.0, m) - m) < 1e-15
        ok = ok and good
        rows.append({"Delta": Delta, "m": m, "k": 0.0, "peak": m,
                     "class": got, "expected": exp, "pass": good})
    # 带隙束缚峰进入连续谱的临界 k：omega_int(k)=Delta
    crit = []
    for Delta, m in [(1.0, 0.5), (2.5, 2.0), (1.0, 1.2)]:
        if Delta <= m:
            crit.append({"Delta": Delta, "m": m, "k_c": 0.0,
                         "expected": 0.0, "pass": True})
            continue
        arg = math.sqrt(Delta ** 2 - m ** 2) / 2.0
        if arg > 1.0:
            crit.append({"Delta": Delta, "m": m, "k_c": None,
                         "expected": None, "pass": True})
            continue
        kc = 2.0 * math.asin(arg)
        root = bisect(lambda k: omega_int(k, m) - Delta, 0.0, math.pi)
        err = abs(root - kc) if root is not None else float("inf")
        good = err < 1e-10
        ok = ok and good
        crit.append({"Delta": Delta, "m": m, "k_c": root, "expected": kc,
                     "err": err, "pass": good})
    results["G5"] = {"rows": rows, "critical_k": crit, "pass": ok}
    if not ok:
        failures.append("G5")
    print(f"[G5] 峰位与谱内/谱外、带隙束缚峰临界 k -> {'PASS' if ok else 'FAIL'}")


def run_g6():
    eps = np.linspace(-200.0, 200.0, 800001)
    rows = []
    ok = True
    for q in [0.5, 1.0, 2.0, 10.0]:
        emax, smax, emin, smin = fano_peak(eps, q)
        exp_emax, exp_smax, exp_emin, exp_smin = 1.0 / q, q * q + 1.0, -q, 0.0
        # 网格步长 0.0005，峰位容差 1e-3
        good = (abs(emax - exp_emax) < 1e-3 and abs(smax - exp_smax) < 1e-2 and
                abs(emin - exp_emin) < 1e-3 and abs(smin - exp_smin) < 1e-8)
        ok = ok and good
        rows.append({"q": q, "eps_peak": emax, "expected_peak": exp_emax,
                     "sigma_max": smax, "expected_max": exp_smax,
                     "eps_zero": emin, "sigma_min": smin, "pass": good})
    # q=0 反共振：eps=0 处为零，两侧趋 1
    q0_center = fano(0.0, 0.0)
    q0_side = fano(10.0, 0.0)
    q0_ok = abs(q0_center) < 1e-15 and abs(q0_side - 100.0 / 101.0) < 1e-12
    # q->inf：归一化线形趋于 1/(1+eps^2)
    qbig = 1e6
    test_eps = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    norm = fano(test_eps, qbig) / (qbig ** 2 + 1.0)
    lor = 1.0 / (1.0 + test_eps ** 2)
    inf_err = float(np.max(np.abs(norm - lor)))
    inf_ok = inf_err < 5e-6
    # q -> -q 峰侧翻转
    emax_pos = fano_peak(eps, 1.0)[0]
    emax_neg = fano_peak(eps, -1.0)[0]
    sign_ok = emax_pos > 0 and emax_neg < 0 and abs(emax_pos + emax_neg) < 1e-3
    ok = ok and q0_ok and inf_ok and sign_ok
    results["G6"] = {
        "rows": rows, "q0_ok": q0_ok, "qinf_err": inf_err, "qinf_ok": inf_ok,
        "sign_flip_ok": sign_ok, "q_definition": "q=A_d/(g A_c), g=pi*V*rho",
        "Delta_independence": "常密度近似下 q 不随 Delta 变；带隙只改连续谱边界与宽度",
        "pass": ok,
    }
    if not ok:
        failures.append("G6")
    print(f"[G6] Fano q 峰值/零点/极限/符号翻转 -> {'PASS' if ok else 'FAIL'}")


def run_g7():
    # Delta=0 回到 1330：m_c=2，只有 overlap/above 两档
    mc0 = bisect(lambda m: m - omega_ac(math.pi, 0.0), 0.0, 10.0)
    g0 = abs(mc0 - 2.0) < 1e-10
    counts0 = {"above": 0, "overlap": 0, "below": 0}
    for m in np.linspace(0.1, 4.0, 40):
        counts0[classify_band(0.0, float(m))] += 1
    g0 = g0 and counts0["below"] == 0
    # q->inf 对称化：归一化线形在 eps=±1 的差随 1/q 消失
    q = 1e6
    asym = abs(fano(1.0, q) - fano(-1.0, q)) / (q * q + 1.0)
    g_inf = asym < 5e-6
    # q->-q 峰侧翻转
    g_sign = fano_peak(np.linspace(-50, 50, 200001), 1.0)[0] > 0 and \
        fano_peak(np.linspace(-50, 50, 200001), -1.0)[0] < 0
    # 忽略 Delta>2 的下带隙档：m=2.0、Delta=3 应被误判为 overlap
    full = classify_band(3.0, 2.0)
    reduced = "above" if 2.0 > m_upper(3.0) else "overlap"
    g_control = full == "below" and reduced == "overlap"
    ok = g0 and g_inf and g_sign and g_control
    results["G7"] = {
        "delta0_mc": mc0, "delta0_two_bands": counts0["below"] == 0,
        "qinf_asym": asym, "sign_flip": g_sign,
        "full_class_Delta3_m2": full, "reduced_class": reduced,
        "pass": ok,
    }
    if not ok:
        failures.append("G7")
    print(f"[G7] 无隙极限、q 极限、符号翻转与下带隙档区分力 -> "
          f"{'PASS' if ok else 'FAIL'}")


def make_plot():
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=150)
    ax = axes[0]
    Ds = np.linspace(0.0, 3.2, 321)
    upper = np.sqrt(Ds ** 2 + 4.0)
    lower = np.where(Ds > 2.0, np.sqrt(np.maximum(Ds ** 2 - 4.0, 0.0)), np.nan)
    ax.plot(Ds, upper, "C0", label=r"$m_c(\Delta)=\sqrt{\Delta^2+4}$")
    ax.plot(Ds, lower, "C3", label=r"$m_{\rm low}(\Delta)=\sqrt{\Delta^2-4}$")
    ax.fill_between(Ds, 0.0, upper, color="C0", alpha=0.08)
    ax.fill_between(Ds, np.nan_to_num(lower, nan=0.0), upper, color="C1", alpha=0.12)
    ax.axhline(0.0, color="k", lw=0.6)
    ax.set_xlim(0, 3.2)
    ax.set_ylim(0, 4.2)
    ax.set_xlabel(r"带隙 $\Delta$")
    ax.set_ylabel(r"内部模质量 $m$")
    ax.set_title("(a) 有隙介质的可分性相图")
    ax.text(1.9, 3.9, "above", color="C0")
    ax.text(0.15, 1.2, "overlap", color="C1")
    ax.text(2.55, 0.5, "below", color="C3")
    ax.plot([0.0], [2.0], "ko", ms=5)
    ax.annotate(r"$\Delta=0$: $m_c=2$", (0.0, 2.0), xytext=(0.35, 2.35),
                arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=8)
    ax.plot([1.0], [0.5], "ks", ms=4)
    ax.annotate("带隙束缚峰", (1.0, 0.5), xytext=(1.25, 0.85),
                arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=8)
    ax.plot([2.5], [2.0], "k^", ms=4)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    eps = np.linspace(-6.0, 6.0, 2401)
    for q, style, lab in [(0.0, "C2", r"$q=0$（反共振）"),
                          (1.0, "C0", r"$q=1$"),
                          (2.0, "C1", r"$q=2$"),
                          (1e6, "C3", r"$q\to\infty$（Lorentz）")]:
        s = fano(eps, q)
        s = s / np.max(s) if q > 0 else s
        ax.plot(eps, s, style, lw=1.3, label=lab)
    ax.axvline(0.0, color="k", lw=0.5)
    ax.set_xlim(-6, 6)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel(r"$\varepsilon=2(\omega-m)/\Gamma$")
    ax.set_ylabel(r"归一化吸收 $\sigma/\sigma_{\max}$")
    ax.set_title("(b) Fano 线形与驱动分账 $q$")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig("验证脚本/图-p2105-有隙介质与Fano.png")
    plt.close(fig)
    print("[plot] 已保存 验证脚本/图-p2105-有隙介质与Fano.png")


if __name__ == "__main__":
    print("第 2105 号 P3-54：有隙介质重算与 Fano 参数")
    smoke_check()
    run_g1()
    run_g2()
    run_g3()
    run_g4()
    run_g5()
    run_g6()
    run_g7()
    make_plot()
    n_pass = 7 - len(failures)
    print(f"\n[summary] 判据 {n_pass}/7 通过" +
          (f"，失败：{failures}" if failures else ""))
    with open("_tools/p2105_results.json", "w", encoding="utf-8") as f:
        json.dump({"seed": N, "results": results, "failures": failures,
                   "n_pass": n_pass}, f, ensure_ascii=False, indent=1, default=int)
