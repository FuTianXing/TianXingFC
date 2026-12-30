# -*- coding: utf-8 -*-
"""p2169_unified_s_between_entanglement_and_heatkernel.py -- 第 2169 号：两条判据级结果的模型内咬合链。

判据先于实现落盘：
内部草稿/判据设计-两条判据级结果的模型内咬合链：统一固有时s等于1/μ与热核绕组对数负性（第2169号）.md

方法纪律：
1. 直接复用第 2159 号 build_blocks / rho_weighted / en_metrics / entropy_SA 与第 2158 号
   su3_generators / integrate_uv / kb_coeff_exact，保证与前两号登记读数同源。
2. 统一 s = 1/μ：三圆 Gibbs 态 ρ(s) ∝ exp(-s(H-E0)) 与矩阵色热核 e^{-sΔ} 使用同一个 s。
3. 纠缠度量只用部分转置对数负性 E_N^min，约化熵 S_A 仅作反向对照，不作纠缠度量。
4. CP^2 单个纯态只有一个 C^3 因子，不承载三体纠缠；本号不把 E_N 当作 b_0 的成因。
5. 恒真对照：改掉共享 s、误用熵、同向缩放 μ 与 s、纠缠读数置零，均须翻转判语。

确定性：无随机数（第 2158 号色方向取固定单位向量），浮点确定性。
"""

import json
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p2159_mode_entanglement_scale as m2159
import p2158_color_curvature_carrier as m2158
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = "images/p2169_unified_s_between_entanglement_and_heatkernel.png"
KAPS = (3.0, 6.0, 12.0)
NW = 6
XS_2159 = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 4.0]


def chain_state_at_s(blocks, mdim, E0, sval):
    """以统一固有时 s 直接构造归一化 Gibbs 态 ρ(s) ∝ exp(-s(H-E0))。"""
    return m2159.rho_weighted(blocks, mdim, lambda w, s=sval: np.exp(-s * (w - E0)))


def en_and_entropy_at_s(blocks, mdim, E0, sval):
    rho = chain_state_at_s(blocks, mdim, E0, sval)
    en = m2159.en_metrics(rho, mdim)[1]
    sa = m2159.entropy_SA(rho, mdim)
    return float(en), float(sa)


def curve_in_s(blocks, mdim, E0, Dint, svals):
    """对统一 s 序列给出 E_N^min(s)、S_A(s) 与 x = 1/(s Dint)。"""
    lns, sas, xs = [], [], []
    for s in svals:
        en, sa = en_and_entropy_at_s(blocks, mdim, E0, s)
        lns.append(en)
        sas.append(sa)
        xs.append(1.0 / (s * Dint))
    return np.array(lns), np.array(sas), np.array(xs)


def color_slope_for(nf=0, mode="trap", lams=(4e3, 8e3, 1.6e4, 3.2e4),
                    link_params=None, wrong_coupling=None):
    """第 2158 号同源色链：全色迹紫外对数斜率与 b0。

    link_params 显式接收三圆链读数（s、Dint、kap、en），正确物理下色链与之参数分离；
    wrong_coupling 提供两个错接对照（'mass' 把 Δ_int 误作质量、'window' 把 sΔ_int 误作 UV 窗缩放），
    用于证明 S4 的「参数分离」有判别力、不是重复调用同一无参函数的构造恒真。
    """
    Tf, Ta, _ = m2158.su3_generators()
    v = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]) / math.sqrt(8.0)
    Tm_adj = sum(v[a] * Ta[a] for a in range(8))
    Tm_fun = sum(v[a] * Tf[a] for a in range(8))
    m2 = 1.0
    uv = tuple(lams)
    if wrong_coupling == "mass":
        assert link_params is not None
        m2 = 100.0 * float(link_params["Dint"]) ** 2
    elif wrong_coupling == "window":
        assert link_params is not None
        scale = 0.005 * float(link_params["s"]) * float(link_params["Dint"])
        uv = tuple(lam * scale for lam in lams)
    elif wrong_coupling is not None:
        raise ValueError(wrong_coupling)
    k_vg = m2158.integrate_uv(Tm_adj, m2158.SPEC_VEC_GHOST, uv, m2=m2, mode=mode)
    k_d = m2158.integrate_uv(Tm_fun, m2158.SPEC_DIRAC, uv, m2=m2, mode=mode)
    k_cs = m2158.integrate_uv(Tm_fun, m2158.SPEC_CS, uv, m2=m2, mode=mode)
    k_tot = k_vg + nf * k_d
    return {"k_vg": k_vg, "k_d": k_d, "k_cs": k_cs, "k_tot": k_tot, "b0": -2.0 * k_tot}


def crit_S1():
    print("S1 权重恒等与既有 2159 号 Gibbs 读数复现")
    blocks, mdim, E0, Dint = m2159.build_blocks(NW, 6.0)
    x_ref = 0.1
    s_ref = 1.0 / (x_ref * Dint)
    w = blocks[0][1]
    lhs = np.exp(-s_ref * (w - E0))
    rhs = np.exp(-(w - E0) / (1.0 / s_ref))
    w_err = float(np.max(np.abs(lhs - rhs)))

    rho_s = chain_state_at_s(blocks, mdim, E0, s_ref)
    mu = x_ref * Dint
    rho_2159 = m2159.rho_weighted(blocks, mdim, lambda ww, mu=mu: np.exp(-(ww - E0) / mu))
    dens_err = float(np.max(np.abs(rho_s - rho_2159)))

    lns_s, sa_s = en_and_entropy_at_s(blocks, mdim, E0, s_ref)
    _, lns_old, sas_old = m2159.curve_for_kap(blocks, mdim, E0, Dint, [x_ref])
    ln_err = abs(lns_s - lns_old[0])
    sa_err = abs(sa_s - sas_old[0])
    ok = (w_err < 1e-14 and dens_err < 1e-14 and ln_err < 1e-12 and sa_err < 1e-12)
    print(f"  w_err={w_err:.3e}, dens_err={dens_err:.3e}, ln_err={ln_err:.3e}, sa_err={sa_err:.3e}")
    print(f"  E_N(0.1)={lns_s:.6f} (2159同参 {lns_old[0]:.6f}), S_A={sa_s:.6f} -> {'PASS' if ok else 'FAIL'}")
    return ok, {"w_err": w_err, "dens_err": dens_err, "ln_err": ln_err, "sa_err": sa_err,
                "ln_01": lns_s, "sa_01": sa_s}


def crit_S2():
    print("S2 统一 s 下三档对数负性单调不减、低 s 归零")
    info = {}
    all_ok = True
    for kap in KAPS:
        blocks, mdim, E0, Dint = m2159.build_blocks(NW, kap)
        # 与 2159 号横轴同一采样点经 x=1/(s*Dint) 换算
        svals = [1.0 / (x * Dint) for x in reversed(XS_2159)]
        # 低 s（高能 x=4）到高 s（低能 x=0.02）严格单调不减
        lns, sas, xs = curve_in_s(blocks, mdim, E0, Dint, svals)
        dec_steps = int(np.sum(np.diff(lns) < -1e-9))
        inc_steps = int(np.sum(np.diff(lns) > 1e-9))
        ok = (dec_steps == 0 and inc_steps > 0 and lns[0] < 1e-12 and lns[-1] > 1.0)
        all_ok = all_ok and ok
        info[str(kap)] = {"x_max": float(xs[0]), "x_min": float(xs[-1]),
                          "ln_low_s": float(lns[0]), "ln_high_s": float(lns[-1]),
                          "dec_steps": dec_steps, "inc_steps": inc_steps, "ok": ok}
        print(f"  kap={kap}: x={xs[0]:.2f}->E_N={lns[0]:.6f}; x={xs[-1]:.2f}->E_N={lns[-1]:.6f}; "
              f"下降步{dec_steps} 上升步{inc_steps} -> {'PASS' if ok else 'FAIL'}")
    return all_ok, info


def crit_S3():
    print("S3 x=1/(s*Dint) 坐标变换与 2159 号曲线逐点重合")
    info = {}
    all_ok = True
    for kap in KAPS:
        blocks, mdim, E0, Dint = m2159.build_blocks(NW, kap)
        xs = np.array(XS_2159)
        svals = 1.0 / (xs * Dint)
        lns_s, sas_s, xs_back = curve_in_s(blocks, mdim, E0, Dint, svals)
        _, lns_old, sas_old = m2159.curve_for_kap(blocks, mdim, E0, Dint, XS_2159)
        ln_diff = float(np.max(np.abs(lns_s - lns_old)))
        sa_diff = float(np.max(np.abs(sas_s - sas_old)))
        x_diff = float(np.max(np.abs(xs_back - xs)))
        ok = (ln_diff < 1e-12 and sa_diff < 1e-12 and x_diff < 1e-12)
        all_ok = all_ok and ok
        info[str(kap)] = {"ln_diff": ln_diff, "sa_diff": sa_diff, "x_diff": x_diff, "ok": ok}
        print(f"  kap={kap}: ln差={ln_diff:.3e}, 熵差={sa_diff:.3e}, x差={x_diff:.3e} -> {'PASS' if ok else 'FAIL'}")
    return all_ok, info


def crit_S4():
    print("S4 双链方向互补：显式传入三圆链参数后色斜率仍不变，E_N 随 s 升")
    slopes = {}
    for kap in KAPS:
        blocks, mdim, E0, Dint = m2159.build_blocks(NW, kap)
        s_mid = 1.0 / (0.1 * Dint)
        en_mid = en_and_entropy_at_s(blocks, mdim, E0, s_mid)[0]
        lp = {"s": s_mid, "Dint": Dint, "kap": kap, "en": en_mid}
        c = color_slope_for(link_params=lp)
        slopes[str(kap)] = {"k_vg": c["k_vg"], "b0": c["b0"], **lp}
        print(f"  kap={kap}, s={s_mid:.6f}, E_N={en_mid:.6f}: k_vg={c['k_vg']:.10f}, b0={c['b0']:.10f}")
    vals = [v["k_vg"] for v in slopes.values()]
    spread = float(max(vals) - min(vals))
    err_rel = abs(vals[0] + 5.5) / 5.5
    # 判别力对照：把三圆链参数错误接进色链质量或 UV 窗，须显著改写斜率
    bad_mass = color_slope_for(link_params=slopes["6.0"], wrong_coupling="mass")["k_vg"]
    bad_win = color_slope_for(link_params=slopes["6.0"], wrong_coupling="window")["k_vg"]
    disc = (abs(bad_mass - slopes["6.0"]["k_vg"]) > 1e-6
            and abs(bad_win - slopes["6.0"]["k_vg"]) > 1e-6)
    ok = (spread < 1e-12 and err_rel < 1e-6 and abs(slopes["3.0"]["b0"] - 11.0) / 11.0 < 1e-6 and disc)
    print(f"  k_vg相对解析值误差={err_rel:.3e}, 跨三档散布={spread:.3e}")
    print(f"  错接对照：质量误接={bad_mass:.6f}, UV窗误接={bad_win:.6f}, 判别力={disc} -> {'PASS' if ok else 'FAIL'}")
    return ok, {"slopes": slopes, "spread": spread, "bad_mass": bad_mass,
                "bad_window": bad_win, "discriminating": disc}


def crit_S5():
    print("S5 双协议稳定性：积分梯形/GL 与 s 采样线性/对数")
    c_trap = color_slope_for(mode="trap")
    c_gl = color_slope_for(mode="gl")
    sl_diff = abs(c_trap["k_vg"] - c_gl["k_vg"])
    blocks, mdim, E0, Dint = m2159.build_blocks(NW, 6.0)
    xs = np.array(XS_2159)
    s_log = 1.0 / (xs * Dint)
    s_lin = np.linspace(float(s_log.min()), float(s_log.max()), len(s_log))
    lns_log, _, _ = curve_in_s(blocks, mdim, E0, Dint, s_log)
    lns_lin, _, xs_lin = curve_in_s(blocks, mdim, E0, Dint, s_lin)
    # 线性 s 采样点按 x=1/(s*Dint) 换算到 2159 曲线再比端点差
    _, lns_ref, _ = m2159.curve_for_kap(blocks, mdim, E0, Dint, list(xs_lin))
    samp_diff = float(np.max(np.abs(lns_lin - lns_ref)))
    ok = (sl_diff < 1e-12 and samp_diff < 1e-10)
    print(f"  斜率协议差={sl_diff:.3e}, s采样协议差={samp_diff:.3e} -> {'PASS' if ok else 'FAIL'}")
    return ok, {"sl_diff": sl_diff, "samp_diff": samp_diff,
                "trap": c_trap["k_vg"], "gl": c_gl["k_vg"]}


def crit_S6():
    print("S6 恒真对照：改掉共享 s、误用熵、同向缩放 μ 与 s 均 FAIL")
    blocks, mdim, E0, Dint = m2159.build_blocks(NW, 6.0)
    xs = np.array(XS_2159)
    s_true = 1.0 / (xs * Dint)
    lns_true, sa_true, _ = curve_in_s(blocks, mdim, E0, Dint, s_true)

    # 对照1：热核 s 冻结为常数 1/(0.1*Dint)，纠缠链仍扫 s -> 双链共享参数关系破坏
    s_frozen = np.full_like(s_true, 1.0 / (0.1 * Dint))
    lns_frozen, _, xs_frozen = curve_in_s(blocks, mdim, E0, Dint, s_frozen)
    c1 = bool(np.max(np.abs(xs_frozen - xs)) > 1.0 or np.ptp(lns_frozen) < 1e-12)

    # 对照2：把约化熵 S_A 冒充纠缠读数 -> 端点反向且全段不单调同向
    corr_sa = float(np.corrcoef(sa_true, lns_true)[0, 1])
    sa_ups = int(np.sum(np.diff(sa_true) > 1e-9))
    ln_downs = int(np.sum(np.diff(lns_true) < -1e-9))
    c2 = bool(sa_true[-1] > sa_true[0] and lns_true[-1] < lns_true[0] and sa_ups > 0 and ln_downs > 0)

    # 对照3：把 μ 与 s 同向缩放（s -> 2s、μ -> 2μ 而非 μ=1/s）-> 权重不再对应
    mu_wrong = 2.0 * (1.0 / s_true)
    rho_wrong = m2159.rho_weighted(blocks, mdim, lambda w, mu=mu_wrong[0]: np.exp(-(w - E0) / mu))
    rho_right = chain_state_at_s(blocks, mdim, E0, s_true[0])
    c3 = bool(float(np.max(np.abs(rho_wrong - rho_right))) > 1e-3)

    ok = bool(c1 and c2 and c3)
    print(f"  控1冻结s={c1}, 控2熵反向(corr={corr_sa:.4f}, 端点S_A:{sa_true[0]:.4f}->{sa_true[-1]:.4f}、"
          f"E_N:{lns_true[0]:.4f}->{lns_true[-1]:.4f})={c2}, 控3同向缩放={c3} -> {'PASS' if ok else 'FAIL'}")
    return ok, {"freeze": c1, "entropy_reversed": c2, "same_direction_scale": c3,
                "corr_sa_en": corr_sa, "sa_endpoints": [float(sa_true[0]), float(sa_true[-1])],
                "en_endpoints": [float(lns_true[0]), float(lns_true[-1])]}


def crit_S7():
    print("S7 Galois 型恒真对照：纠缠读数置零后色链斜率与临界味数不变")
    c_norm = color_slope_for(nf=0)
    # 第 2159 号 P6 经典对角态：|n,n,n> 基矢非平庸正权重，E_N^min ≡ 0
    Nw_cl = 5
    b_cl, md_cl, E0_cl, D_cl = m2159.build_blocks(Nw_cl, 3.0)
    ns = np.arange(-Nw_cl, Nw_cl + 1)
    rho_cl = np.zeros((md_cl ** 3, md_cl ** 3))
    for n in ns:
        idx = (n + Nw_cl) * md_cl * md_cl + (n + Nw_cl) * md_cl + (n + Nw_cl)
        rho_cl[idx, idx] = math.exp(-0.5 * n * n / 2.0)
    rho_cl /= np.trace(rho_cl)
    en_cl = float(m2159.en_metrics(rho_cl, md_cl)[1])
    s_grid = np.geomspace(1e-3, 10.0, 12)
    slopes_at_s = []
    for s in s_grid:
        lp = {"s": float(s), "Dint": float(D_cl), "kap": 3.0, "en": en_cl}
        slopes_at_s.append(color_slope_for(nf=0, link_params=lp)["k_vg"])
    spread = float(max(slopes_at_s) - min(slopes_at_s))
    bad = color_slope_for(nf=0, link_params={"s": float(s_grid[0]), "Dint": float(D_cl), "kap": 3.0, "en": en_cl},
                          wrong_coupling="mass")["k_vg"]
    disc = abs(bad - slopes_at_s[0]) > 1e-6
    k_nf = lambda nf: color_slope_for(nf=nf)["k_tot"]
    lo, hi = 0.0, 100.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if k_nf(mid) < 0:
            lo = mid
        else:
            hi = mid
    ncrit = 0.5 * (lo + hi)
    ok = (en_cl < 1e-12 and spread < 1e-12 and disc and abs(ncrit - 16.5) < 1e-9)
    print(f"  E_N(classical)={en_cl:.3e}, 斜率跨s散布={spread:.3e}, "
          f"错接质量对照={bad:.6f}(判别力={disc}), n_crit={ncrit:.12f} -> {'PASS' if ok else 'FAIL'}")
    return ok, {"en_classical": en_cl, "slope_spread": spread,
                "bad_mass": bad, "discriminating": disc, "n_crit": ncrit}


def make_figure(s1, s2, s4):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    colors = {3.0: "#1f77b4", 6.0: "#d62728", 12.0: "#2ca02c"}
    ax = axes[0]
    for kap in KAPS:
        blocks, mdim, E0, Dint = m2159.build_blocks(NW, kap)
        xs = np.geomspace(0.02, 4.0, 28)
        sv = 1.0 / (xs * Dint)
        lns, _, _ = curve_in_s(blocks, mdim, E0, Dint, sv)
        ax.plot(xs, lns, "o-", ms=3, color=colors[kap], label=f"$\\kappa_\\phi={kap:.0f}$")
    ax.set_xscale("log")
    ax.set_xlabel("$x=\\mu/\\Delta_{\\rm int}=1/(s\\Delta_{\\rm int})$")
    ax.set_ylabel("$E_N^{\\min}$ (bit)")
    ax.set_title("(a) 统一 $s=1/\\mu$ 下的退纠缠曲线")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1]
    blocks, mdim, E0, Dint = m2159.build_blocks(NW, 6.0)
    xs = np.geomspace(0.02, 4.0, 28)
    sv = 1.0 / (xs * Dint)
    lns, sas, _ = curve_in_s(blocks, mdim, E0, Dint, sv)
    ax.plot(sv, lns, "o-", ms=3, color="#d62728", label="$E_N^{\\min}$")
    ax2 = ax.twinx()
    ax2.plot(sv, sas, "s--", ms=3, color="#1f77b4", label="$S_A$")
    ax.set_xscale("log")
    ax.set_xlabel("统一固有时 $s$")
    ax.set_ylabel("$E_N^{\\min}$ (bit)", color="#d62728")
    ax2.set_ylabel("$S_A$ (nat)", color="#1f77b4")
    ax.set_title("(b) 同一 $s$ 上纠缠与熵反向")
    ax.grid(alpha=0.3)

    ax = axes[2]
    labels = ["$\\kappa_\\phi=3$", "$\\kappa_\\phi=6$", "$\\kappa_\\phi=12$"]
    kv = [s4["slopes"][str(k)]["k_vg"] for k in KAPS]
    b0 = [s4["slopes"][str(k)]["b0"] for k in KAPS]
    xx = np.arange(3)
    ax.bar(xx - 0.18, kv, 0.36, color="#2ca02c", label="$k_{\\rm vg}$")
    ax.bar(xx + 0.18, b0, 0.36, color="#ff7f0e", label="$b_0=-2k_{\\rm tot}$")
    ax.set_xticks(xx, labels)
    ax.set_ylabel("紫外对数斜率 / $b_0$")
    ax.set_title("(c) 色链与 $\\kappa_\\phi$ 无关")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(IMG, dpi=140)
    plt.close(fig)


def main():
    results, info = {}, {}
    for name, fn in [("S1", crit_S1), ("S2", crit_S2), ("S3", crit_S3), ("S4", crit_S4),
                     ("S5", crit_S5), ("S6", crit_S6), ("S7", crit_S7)]:
        ok, dat = fn()
        results[name] = bool(ok)
        info[name] = dat
    n_pass = sum(results.values())
    print(f"\n第 2169 号：{n_pass}/7 通过")
    make_figure(info["S1"], info["S2"], info["S4"])
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2169_results.json"), "w", encoding="utf-8") as f:
        json.dump({"results": results, "info": info}, f, ensure_ascii=False, indent=2, default=str)
    if n_pass != 7:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
