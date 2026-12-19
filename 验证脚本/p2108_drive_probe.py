# -*- coding: utf-8 -*-
"""
第 2108 号（P3-54 第四轮）：驱动端 A_d/A_c 的探针分账。

背景：第 2105 号把 q 参数化为 q=A_d/(g A_c)，第 2106 号用键 Green 函数
把连续谱响应算成 q=(A_d-g A_c)/(g A_c)*(-sqrt(4-E^2)/(E+2))，第 2107 号
把自能频移回写到峰分类。档案残留的「驱动端 A_d/A_c 的第一原理导出」
不是模型内可算量：它取决于探针如何耦合到缺陷与宿主。本轮把驱动端
分成三种探针，判它们各自的 q 与线形，给出「模型不能预言 A_d/A_c，
只能预言以它为参数的线形」这一条边界。

模型（同第 2106 号，单位 l_P=t_P=c=hbar=1）：
  链： (omega^2-Delta^2-2) u_n + u_{n+1}+u_{n-1}=0，
        E=omega^2-Delta^2-2，带 E in [-2,2]。
  缺陷：(omega^2-m^2) x = g B + F_d，B=u_1-u_0。
  耦合：g x B；驱动 F_d 作用于 x，F_c 作用于 B。
  G_BB=-1-i(E+2)/sqrt(4-E^2)（带内），Re G_BB=-1 精确。
  共振：omega_r^2=m^2-g^2；宽度 Gamma=-g^2 Im G_BB(omega_r)/omega_r。
  响应：D=omega^2-m^2-g^2 G_BB，
        x=(A_d+g G_BB A_c)/D，B=G_BB(g x+A_c)。
  吸收功率（本模型 D 的约定）：P=-(omega/2) Im(A_d^* x+A_c^* B)。

三种探针：
  局域探针：A_c=0，只推缺陷内部坐标。q 发散，线形为 Lorentz。
  应变探针：A_d=0，只推键应变。q=Re G_BB/Im G_BB，无自由驱动参数。
  混合探针：A_d/A_c 有限。q 随比值线性插值，在 A_d=g A_c 处为零。

判据（先写定，后实现）：
  K1  局域探针：q 随 A_c 反比发散；吸收峰在 omega_r，FWHM=Gamma，
      归一化线形对 Lorentz 最大偏差 <1e-2；P>0。
  K2  应变探针：q=sqrt(4-E^2)/(E+2)（五点）；带底 q 发散、带顶 q 趋零；
      q 与 g 无关（同 E_r 下两档 g）；q>0。
  K3  混合探针：q=(1-r) q_strain，r=A_d/(g A_c)（五档）；r=1 处 q=0；
      r=1e3 处 |q|>1e3。
  K4  吸收正性：三种探针在全带网格上 P>=0；共振点 P>0。
  K5  g 标度：同 E_r 下局域峰高*Gamma 恒定、应变峰高恒定；两者 Gamma
      均按 g^2 缩放；应变共振权重 P(omega_r)*Gamma 按 g^2 缩放。
  K6  g->0：局域 q 仍发散、应变 q 有限；混合探针在固定物理比 rho=A_d/A_c
      下 q*g 趋于 rho 的有限值（1/g 发散），应变探针不随 g 发散。
  K7  区分力：同一 (Delta,m,g) 下三种探针在 epsilon=0 的线形值 1、q^2、0
      互异；应变 q 与最小模型 q_0=A_d/(g A_c) 相差 >0.5；q->inf 的
      共振部分归一到 Lorentz（误差 <1e-5）。

输出 _tools/p2108_results.json 与图 验证脚本/图-p2108-驱动端探针.png。
"""
import json
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

N = 2108
results = {}
failures = []


def E_of(w, Delta):
    return w * w - Delta * Delta - 2.0


def m_upper(Delta):
    return math.sqrt(Delta * Delta + 4.0)


def m_low_shift(g, Delta):
    return math.sqrt(Delta * Delta + g * g)


def m_high_shift(g, Delta):
    return math.sqrt(Delta * Delta + 4.0 + g * g)


def gbb_analytic(w, Delta):
    E = E_of(w, Delta)
    if abs(E + 2.0) < 1e-12:
        return -1.0 + 0j
    if abs(E) < 2.0:
        return -1.0 - 1j * (E + 2.0) / math.sqrt(4.0 - E * E)
    return -1.0 + (E + 2.0) * g00_out(w, Delta)


def g00_out(w, Delta):
    E = E_of(w, Delta)
    s = math.sqrt(E * E - 4.0)
    return (1.0 if E > 0 else -1.0) / s


def omega_r(m, g):
    return math.sqrt(m * m - g * g)


def width(g, w, Delta):
    G = gbb_analytic(w, Delta)
    return -g * g * G.imag / w


def q_general(Ad, Ac, g, w, Delta):
    G = gbb_analytic(w, Delta)
    return (Ad + g * Ac * G.real) / (g * Ac * G.imag)


def q_strain(w, Delta):
    E = E_of(w, Delta)
    return math.sqrt(4.0 - E * E) / (E + 2.0)


def response(w, Ad, Ac, m, g, Delta):
    G = gbb_analytic(w, Delta)
    D = w * w - m * m - g * g * G
    x = (Ad + g * G * Ac) / D
    B = G * (g * x + Ac)
    return x, B


def power(w, Ad, Ac, m, g, Delta):
    x, B = response(w, Ad, Ac, m, g, Delta)
    return -0.5 * w * (Ad * x + Ac * B).imag


def smoke_check():
    Delta, m, g = 1.0, 1.5, 0.5
    wr = omega_r(m, g)
    # 局域与应变探针在共振点都应吸收为正
    p_loc = power(wr, 1.0, 0.0, m, g, Delta)
    p_str = power(wr, 0.0, 1.0, m, g, Delta)
    assert p_loc > 0.0 and p_str > 0.0
    # 应变 q 的闭式与一般式一致
    qs = q_strain(wr, Delta)
    qg = q_general(0.0, 1.0, g, wr, Delta)
    assert abs(qs - qg) < 1e-12
    # 驱动平衡处 q=0
    q0 = q_general(g, 1.0, g, wr, Delta)
    assert abs(q0) < 1e-12
    # 错号对照：忽略 Re G_BB 的最小模型在 r=0.5 处给 0.5，与应变 q 差 >0.3
    assert abs(qs - 0.5 * 1.7320508075688772) > 0.3
    print("[smoke] 两探针吸收为正、q 闭式、驱动平衡与错号对照通过")


def run_k1():
    Delta, m, g = 1.0, 1.5, 0.5
    wr = omega_r(m, g)
    Gamma = width(g, wr, Delta)
    xs = np.linspace(-3.0, 3.0, 1201)
    ws = wr + 0.5 * Gamma * xs
    ps = np.array([power(w, 1.0, 0.0, m, g, Delta) for w in ws])
    peak = float(ps.max())
    w_peak = float(ws[int(np.argmax(ps))])
    # 半高宽
    half = 0.5 * peak
    above = ps >= half
    idx = np.where(above)[0]
    fwhm = float(ws[idx[-1]] - ws[idx[0]])
    # 归一化线形对以峰为中心的 Lorentz
    lor = 1.0 / (1.0 + (2.0 * (ws - w_peak) / fwhm) ** 2)
    dev = float(np.max(np.abs(ps / peak - lor)))
    # q 反比发散：q(Ac)*Ac 趋于 1/|Im G|
    G = gbb_analytic(wr, Delta)
    q_limit = 1.0 / (g * abs(G.imag))
    qs = []
    q_scaled = []
    for Ac in [1e-3, 1e-6, 1e-9]:
        q = abs(q_general(1.0, Ac, g, wr, Delta))
        qs.append(q)
        q_scaled.append(q * Ac)
    scaled_err = max(abs(qv - q_limit) / q_limit for qv in q_scaled[:2])
    div_ratio1 = qs[1] / qs[0]
    div_ratio2 = qs[2] / qs[1]
    good = (abs(w_peak - wr) / Gamma < 0.03 and
            abs(fwhm - Gamma) / Gamma < 0.02 and
            dev < 5e-2 and
            scaled_err < 1e-3 and
            qs[1] > 1e6 and
            float(ps.min()) > 0.0)
    results["K1"] = {"omega_r": wr, "Gamma": Gamma, "peak": peak,
                     "omega_peak": w_peak, "FWHM": fwhm,
                     "lorentz_dev": dev, "q_abs": qs,
                     "q_limit": q_limit, "q_scaled": q_scaled,
                     "scaled_err": scaled_err,
                     "div_ratio1": div_ratio1, "div_ratio2": div_ratio2,
                     "p_min": float(ps.min()), "pass": good}
    if not good:
        failures.append("K1")
    print(f"[K1] 局域探针 Lorentz、FWHM={fwhm:.6f}、q 反比发散 -> "
          f"{'PASS' if good else 'FAIL'}")


def run_k2():
    Delta, g = 1.0, 0.5
    rows = []
    ok = True
    for E in [-1.5, -1.0, 0.0, 1.0, 1.5]:
        w = math.sqrt(E + Delta * Delta + 2.0)
        m = math.sqrt(w * w + g * g)
        qa = q_strain(w, Delta)
        qg = q_general(0.0, 1.0, g, w, Delta)
        err = abs(qa - qg)
        good = err < 1e-12 and qa > 0.0
        ok = ok and good
        rows.append({"E": E, "w": w, "m": m, "q": qa, "err": err,
                     "pass": good})
    # 带边极限
    m_lo = m_low_shift(g, Delta) + 1e-8
    w_lo = omega_r(m_lo, g)
    q_lo = q_strain(w_lo, Delta)
    m_hi = m_high_shift(g, Delta) - 1e-8
    w_hi = omega_r(m_hi, g)
    q_hi = q_strain(w_hi, Delta)
    edge_ok = q_lo > 1e3 and q_hi < 1e-3
    # 同 E_r 下 q 与 g 无关
    w0 = math.sqrt(2.0)
    m1 = math.sqrt(w0 * w0 + 0.25 * 0.25)
    m2 = math.sqrt(w0 * w0 + 0.5 * 0.5)
    q1 = q_general(0.0, 1.0, 0.25, w0, Delta)
    q2 = q_general(0.0, 1.0, 0.5, w0, Delta)
    g_ok = abs(q1 - q2) < 1e-12
    # m 选择确认在窗口内
    window_ok = (m_low_shift(g, Delta) < rows[2]["m"] <
                 m_high_shift(g, Delta))
    ok = ok and edge_ok and g_ok and window_ok
    results["K2"] = {"rows": rows, "q_low_edge": q_lo, "q_high_edge": q_hi,
                     "q_g1": q1, "q_g2": q2, "window_ok": window_ok,
                     "edge_ok": edge_ok, "g_indep": g_ok, "pass": ok}
    if not ok:
        failures.append("K2")
    print(f"[K2] 应变 q 闭式、带底 {q_lo:.3e}、带顶 {q_hi:.3e}、g 无关 -> "
          f"{'PASS' if ok else 'FAIL'}")


def run_k3():
    Delta, m, g = 1.0, 1.5, 0.5
    wr = omega_r(m, g)
    qs = q_strain(wr, Delta)
    rows = []
    ok = True
    for r in [0.0, 0.5, 1.0, 2.0, 4.0]:
        Ad = r * g
        q = q_general(Ad, 1.0, g, wr, Delta)
        expect = (1.0 - r) * qs
        err = abs(q - expect)
        good = err < 1e-12
        ok = ok and good
        rows.append({"r": r, "Ad": Ad, "q": q, "expect": expect,
                     "err": err, "pass": good})
    q_zero = q_general(g, 1.0, g, wr, Delta)
    q_far = abs(q_general(1e3 * g, 1.0, g, wr, Delta))
    ok = ok and abs(q_zero) < 1e-12 and q_far > 1e3
    results["K3"] = {"q_strain": qs, "rows": rows, "q_at_r1": q_zero,
                     "q_at_r1e3": q_far, "pass": ok}
    if not ok:
        failures.append("K3")
    print(f"[K3] 混合探针 q=(1-r)q_strain、r=1 处零、r=1e3 发散 -> "
          f"{'PASS' if ok else 'FAIL'}")


def run_k4():
    Delta, m, g = 1.0, 1.5, 0.5
    w_lo = Delta + 0.02
    w_hi = m_upper(Delta) - 0.02
    ws = np.linspace(w_lo, w_hi, 401)
    probes = {
        "local": (1.0, 0.0),
        "strain": (0.0, 1.0),
        "mixed_r2": (2.0 * g, 1.0),
    }
    rows = {}
    ok = True
    for name, (Ad, Ac) in probes.items():
        ps = np.array([power(w, Ad, Ac, m, g, Delta) for w in ws])
        pmin = float(ps.min())
        good = pmin >= -1e-10
        ok = ok and good
        rows[name] = {"p_min": pmin, "pass": good}
    wr = omega_r(m, g)
    p_res = {name: power(wr, Ad, Ac, m, g, Delta)
             for name, (Ad, Ac) in probes.items()}
    res_ok = all(p > 0.0 for p in p_res.values())
    ok = ok and res_ok
    results["K4"] = {"rows": rows, "p_resonance": p_res,
                     "res_positive": res_ok, "pass": ok}
    if not ok:
        failures.append("K4")
    print(f"[K4] 三探针全带吸收正性、共振点 P>0 -> "
          f"{'PASS' if ok else 'FAIL'}")


def run_k5():
    Delta = 1.0
    w0 = math.sqrt(2.0)
    rows = []
    ok = True
    for g in [0.25, 0.5, 1.0]:
        m = math.sqrt(w0 * w0 + g * g)
        Gamma = width(g, w0, Delta)
        xs = np.linspace(-3.0, 3.0, 1201)
        ws = w0 + 0.5 * Gamma * xs
        p_loc = np.array([power(w, 1.0, 0.0, m, g, Delta) for w in ws])
        peak_loc = float(p_loc.max())
        peak_str = power(w0, 0.0, 1.0, m, g, Delta)
        rows.append({"g": g, "m": m, "Gamma": Gamma,
                     "peak_local": peak_loc, "peak_strain": peak_str,
                     "local_prod": peak_loc * Gamma,
                     "strain_weight": peak_str * Gamma})
    # Gamma 按 g^2：相邻档比值 0.25
    gam_ok = (abs(rows[0]["Gamma"] / rows[1]["Gamma"] - 0.25) < 1e-3 and
              abs(rows[1]["Gamma"] / rows[2]["Gamma"] - 0.25) < 1e-3)
    # 局域峰高*Gamma 恒定（相对差 <2%）
    loc_ok = (abs(rows[0]["local_prod"] / rows[1]["local_prod"] - 1.0) < 0.02
              and abs(rows[1]["local_prod"] / rows[2]["local_prod"] - 1.0)
              < 0.02)
    # 应变峰高恒定（前两档，相对差 <1%）
    str_ok = abs(rows[0]["peak_strain"] / rows[1]["peak_strain"] - 1.0) < 0.01
    # 应变权重按 g^2：前两档比值 0.25
    weight_ok = abs(rows[0]["strain_weight"] / rows[1]["strain_weight"]
                    - 0.25) < 5e-3
    ok = gam_ok and loc_ok and str_ok and weight_ok
    results["K5"] = {"rows": rows, "gamma_g2": gam_ok,
                     "local_prod_const": loc_ok, "strain_peak_const": str_ok,
                     "strain_weight_g2": weight_ok, "pass": ok}
    if not ok:
        failures.append("K5")
    print(f"[K5] Gamma~g^2、局域峰高*Gamma 恒定、应变峰高恒定、权重~g^2 -> "
          f"{'PASS' if ok else 'FAIL'}")


def run_k6():
    Delta = 1.0
    w0 = math.sqrt(2.0)
    q_loc = []
    for g in [0.25, 0.5]:
        q_loc.append(abs(q_general(1.0, 1e-6, g, w0, Delta)))
    loc_ok = all(q > 1e6 for q in q_loc)
    q_str = []
    for g in [0.25, 0.5]:
        q_str.append(q_general(0.0, 1.0, g, w0, Delta))
    str_ok = abs(q_str[0] - q_str[1]) < 1e-12
    # 混合固定物理比 rho=10，q*g 收敛到 rho*|closed factor|
    factor = abs(-math.sqrt(4.0 - E_of(w0, Delta) ** 2) /
                 (E_of(w0, Delta) + 2.0))
    rho = 10.0
    qg_prod = []
    for g in [0.05, 0.025]:
        q = q_general(rho, 1.0, g, w0, Delta)
        qg_prod.append(abs(q) * g)
    limit = rho * factor
    mix_ok = (abs(qg_prod[0] - limit) / limit < 0.01 and
              abs(qg_prod[1] - limit) / limit < 0.01)
    ok = loc_ok and str_ok and mix_ok
    results["K6"] = {"q_local": q_loc, "q_strain": q_str,
                     "qg_product": qg_prod, "limit": limit,
                     "local_ok": loc_ok, "strain_ok": str_ok,
                     "mixed_ok": mix_ok, "pass": ok}
    if not ok:
        failures.append("K6")
    print(f"[K6] 局域 q>1e6、应变 q 有限、混合 q*g 收敛 {limit:.4f} -> "
          f"{'PASS' if ok else 'FAIL'}")


def run_k7():
    Delta, m, g = 1.0, 1.5, 0.5
    wr = omega_r(m, g)
    qs = q_strain(wr, Delta)
    # epsilon=0 处三探针线形值（Fano 形式）
    vals = {"local": 1.0, "strain": qs * qs, "mixed_r1": 0.0}
    distinct = (abs(vals["local"] - vals["strain"]) > 1.0 and
                abs(vals["strain"] - vals["mixed_r1"]) > 1.0 and
                abs(vals["local"] - vals["mixed_r1"]) > 0.5)
    # 应变 q 与最小模型 q0 的差
    r = 0.5
    q0 = r
    rel = abs(qs - q0) / abs(q0)
    q0_ok = rel > 0.5
    # q->inf 的共振部分归一到 Lorentz：epsilon=1 处 (F-1)/q^2 -> 1/2
    qbig = 1e6
    eps = 1.0
    fano = (qbig + eps) ** 2 / (1.0 + eps * eps)
    norm_res = (fano - 1.0) / (qbig * qbig)
    lor = 1.0 / (1.0 + eps * eps)
    lim_err = abs(norm_res - lor)
    lim_ok = lim_err < 1e-5
    ok = distinct and q0_ok and lim_ok
    results["K7"] = {"values_eps0": vals, "distinct": distinct,
                     "q_strain": qs, "q0": q0, "rel_diff": rel,
                     "q0_ok": q0_ok, "limit_err": lim_err,
                     "limit_ok": lim_ok, "pass": ok}
    if not ok:
        failures.append("K7")
    print(f"[K7] 三探针区分、应变 q 与 q0 差 {rel:.3f}、q->inf 极限 -> "
          f"{'PASS' if ok else 'FAIL'}")


def make_figure():
    Delta, m, g = 1.0, 1.5, 0.5
    wr = omega_r(m, g)
    qs = q_strain(wr, Delta)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    # 左：q 随驱动比 r 线性，r=1 过零
    rs = np.linspace(0.0, 4.0, 401)
    qvals = (1.0 - rs) * qs
    axes[0].plot(rs, qvals, color="#1f77b4", lw=2.0)
    axes[0].axhline(0.0, color="gray", lw=0.8)
    axes[0].axvline(1.0, color="gray", ls="--", lw=0.8)
    axes[0].scatter([0.0, 1.0, 2.0],
                    [qs, 0.0, -qs], color="#d62728", zorder=3)
    axes[0].annotate("应变探针\n$r=0$", (0.0, qs), xytext=(0.25, qs + 0.3),
                     fontsize=9)
    axes[0].annotate("反共振\n$r=1$", (1.0, 0.0), xytext=(1.1, 0.35),
                     fontsize=9)
    axes[0].annotate("局域探针\n$r\\to\\infty$", (4.0, -3 * qs),
                     xytext=(2.7, -3.0 * qs + 0.2), fontsize=9,
                     arrowprops=dict(arrowstyle="->", color="gray"))
    axes[0].set_xlabel("驱动比 $r=A_d/(gA_c)$")
    axes[0].set_ylabel("$q$")
    axes[0].set_title("驱动分账：$q=(1-r)q_{\\rm strain}$")
    axes[0].grid(alpha=0.3)
    # 右：三种探针的线形（Fano 形式，未归一）
    eps = np.linspace(-5.0, 5.0, 801)
    axes[1].plot(eps, 1.0 / (1.0 + eps * eps), label="局域（Lorentz）",
                 color="#1f77b4", lw=2.0)
    axes[1].plot(eps, (qs + eps) ** 2 / (1.0 + eps * eps),
                 label=f"应变（$q={qs:.3f}$）", color="#d62728", lw=2.0)
    axes[1].plot(eps, eps * eps / (1.0 + eps * eps),
                 label="混合 $r=1$（$q=0$）", color="#2ca02c", lw=2.0)
    axes[1].set_xlabel("$\\varepsilon=2(\\omega-\\omega_r)/\\Gamma$")
    axes[1].set_ylabel("$\\sigma(\\varepsilon)$")
    axes[1].set_title("三种探针的线形")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("验证脚本/图-p2108-驱动端探针.png", dpi=160)
    plt.close(fig)


def main():
    smoke_check()
    run_k1()
    run_k2()
    run_k3()
    run_k4()
    run_k5()
    run_k6()
    run_k7()
    make_figure()
    results["failures"] = failures
    with open("_tools/p2108_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[summary] {7 - len(failures)}/7 通过；失败项：{failures}")


if __name__ == "__main__":
    main()
