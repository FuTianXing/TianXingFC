"""第 2206 号：屏蔽尺度体系内对表（判据 Z1 至 Z6）。

把体系既有质量标度（有质量矢量 m_A=g v/2、电子质量标定的内部锁定能隙、
希格斯径向 125 GeV、无质量/Debye 屏蔽）换算成屏蔽长度与临界种子间距，
与第 2203 号阈值 kappa_c n^{-1/3}=1.71792187 对表，给出 BCC 单轨道窗口判定。

结果写入 验证脚本/_p2206_results.json，图写入 images/p2206_screening_scale_framework_table.png。
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import math
import time

import numpy as np

HBARC = 0.1973269804  # GeV fm
V = 246.0  # GeV
MW = 80.377  # GeV
ME = 0.51099895e-3  # GeV
MH = 125.10  # GeV
KC = 1.71792187
C_LIGHT = 299792458.0
FM_M = 1e-15
LP_M = 1.616255e-35
DSTAR_M = C_LIGHT * 1e-6  # t_* = 1e-6 s horizon scale


def classify(d_fm, dmax_fm):
    if math.isinf(dmax_fm):
        return True, "BCC"
    return (d_fm < dmax_fm), ("BCC" if d_fm < dmax_fm else "FCC")


def main():
    t0 = time.time()
    out = {}
    verdicts = {}

    # Z1 known scales
    gW = 2.0 * MW / V
    lamW = HBARC / MW
    lamE = HBARC / ME
    lamH = HBARC / MH
    lamW_from_g = 2.0 * HBARC / (gW * V)
    z1_err = abs(lamW - lamW_from_g) / lamW
    z1 = (
        abs(gW * V / 2.0 - MW) < 1e-12
        and abs(lamW - 2.4550e-3) < 1e-6
        and abs(lamE - 386.159) < 1e-2
        and abs(lamH - 1.5774e-3) < 1e-6
        and z1_err < 1e-12
    )
    verdicts["Z1"] = bool(z1)
    out["Z1_scales"] = {
        "gW": float(gW),
        "lambda_W_fm": float(lamW),
        "lambda_e_fm": float(lamE),
        "lambda_H_fm": float(lamH),
        "lambda_W_from_g_fm": float(lamW_from_g),
        "identity_rel_error": float(z1_err),
        "pass": bool(z1),
    }

    # Z2 threshold mapping
    dmaxW = KC * lamW
    dmaxE = KC * lamE
    dmaxH = KC * lamH
    nminW = (dmaxW * FM_M) ** -3
    nminE = (dmaxE * FM_M) ** -3
    mbar = KC * HBARC  # GeV fm
    nmin_from_lam_err = abs(nminE ** (1.0 / 3.0) * (lamE * FM_M) * KC - 1.0)
    z2 = (
        abs(mbar - 0.338992) < 1e-5
        and abs(dmaxW - 4.2175e-3) < 1e-6
        and abs(nminW - 1.3330e52) / 1.3330e52 < 1e-3
        and abs(dmaxE - 663.39) < 0.1
        and abs(nminE - 3.4252e36) / 3.4252e36 < 1e-3
        and nmin_from_lam_err < 1e-10
    )
    verdicts["Z2"] = bool(z2)
    out["Z2_mapping"] = {
        "kappa_c_times_hbarc_GeV_fm": float(mbar),
        "dmax_W_fm": float(dmaxW),
        "dmax_e_fm": float(dmaxE),
        "dmax_H_fm": float(dmaxH),
        "nmin_W_m3": float(nminW),
        "nmin_e_m3": float(nminE),
        "nmin_inverse_identity_rel_error": float(nmin_from_lam_err),
        "pass": bool(z2),
    }

    # Z3 benchmark classification
    dP_fm = LP_M / FM_M
    dstar_fm = DSTAR_M / FM_M
    benchmarks = [
        ("Planck", dP_fm),
        ("1fm", 1.0),
        ("horizon", dstar_fm),
    ]
    routes = [
        ("massless", math.inf),
        ("e_gap_0.511MeV", dmaxE),
        ("W_80.377GeV", dmaxW),
        ("H_125.10GeV", dmaxH),
    ]
    table = {}
    expected = {
        "Planck": {"massless": True, "e_gap_0.511MeV": True, "W_80.377GeV": True, "H_125.10GeV": True},
        "1fm": {"massless": True, "e_gap_0.511MeV": True, "W_80.377GeV": False, "H_125.10GeV": False},
        "horizon": {"massless": True, "e_gap_0.511MeV": False, "W_80.377GeV": False, "H_125.10GeV": False},
    }
    all_match = True
    for bname, d_fm in benchmarks:
        row = {}
        for rname, dmax_fm in routes:
            ok, label = classify(d_fm, dmax_fm)
            row[rname] = {"window": bool(ok), "label": label, "dmax_fm": None if math.isinf(dmax_fm) else float(dmax_fm)}
            all_match = all_match and (ok == expected[bname][rname])
        mmax = KC * HBARC / d_fm  # GeV
        row["_m_max_GeV"] = float(mmax)
        row["_d_fm"] = float(d_fm)
        table[bname] = row
    z3 = all_match and abs(table["Planck"]["_m_max_GeV"] - 2.097e19) / 2.097e19 < 1e-3 and abs(table["1fm"]["_m_max_GeV"] - 0.33899) < 1e-4 and abs(table["horizon"]["_m_max_GeV"] - 1.131e-18) / 1.131e-18 < 1e-2
    verdicts["Z3"] = bool(z3)
    out["Z3_classification"] = {"table": table, "all_match_expected": bool(all_match), "pass": bool(z3)}

    # Z4 vector coupling sensitivity
    gs = [0.1, 0.3, 0.65, 1.0]
    z4_rows = []
    for g in gs:
        dmax = KC * 2.0 * HBARC / (g * V)
        z4_rows.append({"g": g, "dmax_fm": float(dmax)})
    mono = all(z4_rows[i]["dmax_fm"] > z4_rows[i + 1]["dmax_fm"] for i in range(len(z4_rows) - 1))
    ratio_err = abs(z4_rows[0]["dmax_fm"] * gs[0] - z4_rows[-1]["dmax_fm"] * gs[-1]) / (z4_rows[0]["dmax_fm"] * gs[0])
    bounds_ok = 0.0027 <= z4_rows[-1]["dmax_fm"] <= 0.028 and z4_rows[0]["dmax_fm"] >= 0.0027 and z4_rows[0]["dmax_fm"] <= 0.028
    z4 = mono and bounds_ok and ratio_err < 1e-10
    verdicts["Z4"] = bool(z4)
    out["Z4_vector_g"] = {"rows": z4_rows, "monotonic": bool(mono), "const_product_rel_error": float(ratio_err), "pass": bool(z4)}

    # Z5 Debye threshold
    coeff = 4.0 * math.pi / (KC * KC)
    threshold_gW = coeff * gW * gW
    n_test = 1.0
    T_test = coeff * gW * gW * (n_test ** (1.0 / 3.0))
    kappaD_test = math.sqrt(4.0 * math.pi * gW * gW * n_test / T_test)
    back_err = abs(kappaD_test * (n_test ** (-1.0 / 3.0)) - KC) / KC
    z5 = abs(coeff - 4.25797) < 1e-4 and abs(threshold_gW - 1.818) < 0.01 and back_err < 1e-10
    verdicts["Z5"] = bool(z5)
    out["Z5_debye"] = {
        "coefficient_4pi_over_kc2": float(coeff),
        "threshold_T_over_g2_n1third_at_gW": float(threshold_gW),
        "threshold_T_over_n1third_at_gW": float(threshold_gW),
        "back_substitution_rel_error": float(back_err),
        "pass": bool(z5),
    }

    # Z6 summary decision
    summary = {
        "Planck_density": "all_massive_routes_BCC",
        "d_1fm": "massless_and_e_gap_BCC_W_H_FCC",
        "horizon_ctstar": "only_massless_BCC_all_massive_FCC",
        "horizon_mmax_eV": float(KC * HBARC / dstar_fm * 1e9),
        "w_mmax_at_planck_GeV": float(table["Planck"]["_m_max_GeV"]),
        "e_dmax_fm": float(dmaxE),
        "W_dmax_fm": float(dmaxW),
        "H_dmax_fm": float(dmaxH),
    }
    z6 = (
        all_match
        and table["Planck"]["W_80.377GeV"]["window"]
        and not table["1fm"]["W_80.377GeV"]["window"]
        and table["1fm"]["e_gap_0.511MeV"]["window"]
        and not table["horizon"]["e_gap_0.511MeV"]["window"]
        and table["horizon"]["massless"]["window"]
    )
    verdicts["Z6"] = bool(z6)
    out["Z6_summary"] = {"summary": summary, "pass": bool(z6)}

    out["verdicts"] = verdicts
    out["n_pass"] = int(sum(1 for v in verdicts.values() if v))
    out["n_total"] = len(verdicts)
    out["elapsed_sec"] = round(time.time() - t0, 3)

    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2206_results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)

    print("=== 第2206号判据结果 ===")
    print(f"Z1 gW={gW:.8f}, lamW={lamW:.8e} fm, lamE={lamE:.6f} fm, lamH={lamH:.6e} fm, err={z1_err:.1e} -> {verdicts['Z1']}")
    print(f"Z2 mbar={mbar:.8f} GeV fm, dmaxW={dmaxW:.6e} fm, dmaxE={dmaxE:.4f} fm, nminW={nminW:.4e} m^-3, err={nmin_from_lam_err:.1e} -> {verdicts['Z2']}")
    print(f"Z3 match={all_match}, mmax(Planck/1fm/horizon)=({table['Planck']['_m_max_GeV']:.3e}/{table['1fm']['_m_max_GeV']:.5f}/{table['horizon']['_m_max_GeV']:.3e}) GeV -> {verdicts['Z3']}")
    print(f"Z4 rows={z4_rows}, err={ratio_err:.1e} -> {verdicts['Z4']}")
    print(f"Z5 coeff={coeff:.6f}, thresh_gW={threshold_gW:.6f}, err={back_err:.1e} -> {verdicts['Z5']}")
    print(f"Z6 summary={summary} -> {verdicts['Z6']}")
    print(f"TOTAL {out['n_pass']}/{out['n_total']} elapsed={out['elapsed_sec']}s")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.8))

        # (a) d_max vs mediator mass
        ax = axes[0, 0]
        ms = np.logspace(-21, 2, 200)  # GeV
        dmax_line = KC * HBARC / ms
        ax.loglog(ms, dmax_line, color="#3182bd", lw=1.5, label=r"$d_{\max}=\kappa_c\hbar c/(mc^2)$")
        for m, lab, col in [(ME, "e (0.511 MeV)", "#31a354"), (MW, "W (80.4 GeV)", "#e6550d"), (MH, "H (125 GeV)", "#756bb1")]:
            ax.plot([m], [KC * HBARC / m], "o", color=col, ms=6, label=lab)
        for d, lab, col in [(1.0, "d=1 fm", "#636363"), (dstar_fm, "d=ct* (t*=1e-6 s)", "#de2d26"), (dP_fm, "d=l_P", "#969696")]:
            ax.axhline(d, color=col, ls=":", lw=1, alpha=0.8)
        ax.text(1e-18, 3e19, "上区: BCC 单轨道窗口", fontsize=8, color="#3182bd")
        ax.text(1e-4, 1e-18, "下区: 强屏蔽 FCC 区", fontsize=8, color="#de2d26")
        ax.set_xlabel("媒介质量 m c^2 (GeV)")
        ax.set_ylabel("临界种子间距 d_max (fm)")
        ax.set_xlim(1e-21, 1e2)
        ax.set_ylim(1e-20, 1e20)
        ax.set_title("(a) 媒介质量-种子间距窗口 (Z1, Z2)")
        ax.legend(fontsize=7, loc="lower left")

        # (b) classification matrix
        ax = axes[0, 1]
        labels = ["Planck", "1 fm", "ct*"]
        rnames = ["massless", "e 0.511 MeV", "W 80.4 GeV", "H 125 GeV"]
        mat = np.ones((4, 3))
        for j, b in enumerate(["Planck", "1fm", "horizon"]):
            for i, r in enumerate(["massless", "e_gap_0.511MeV", "W_80.377GeV", "H_125.10GeV"]):
                mat[i, j] = 1.0 if table[b][r]["window"] else 0.0
        ax.imshow(mat, cmap=plt.cm.RdYlGn, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(3))
        ax.set_xticklabels(labels)
        ax.set_yticks(range(4))
        ax.set_yticklabels(rnames)
        for i in range(4):
            for j in range(3):
                ax.text(j, i, "BCC" if mat[i, j] > 0.5 else "FCC", ha="center", va="center", fontsize=9)
        ax.set_title("(b) 三档种子间距下的窗口判定 (Z3)")

        # (c) W-route d_max vs g
        ax = axes[1, 0]
        gg = np.linspace(0.1, 1.0, 100)
        dm = KC * 2.0 * HBARC / (gg * V)
        ax.plot(gg, dm, color="#e6550d", lw=1.5)
        for g, d in [(0.1, 0.02757), (0.65, 0.004241), (1.0, 0.002757)]:
            ax.plot([g], [KC * 2 * HBARC / (g * V)], "o", color="black", ms=4)
        ax.set_yscale("log")
        ax.set_xlabel("矢量耦合 g")
        ax.set_ylabel("d_max (fm)")
        ax.set_title("(c) 有质量矢量 d_max 随 g 变化 (Z4)")

        # (d) Debye boundary
        ax = axes[1, 1]
        th = coeff * gg * gg
        ax.plot(gg, th, color="#31a354", lw=1.5)
        ax.fill_between(gg, th, 5.0, color="#e5f5e0", alpha=0.7)
        ax.fill_between(gg, 0.0, th, color="#fee0d2", alpha=0.7)
        ax.plot([gW], [threshold_gW], "o", color="#e6550d", ms=6)
        ax.text(0.15, 3.2, "高温/弱屏蔽\nBCC 窗口", fontsize=8, color="#006d2c")
        ax.text(0.55, 0.3, "低温/强屏蔽\nFCC 区", fontsize=8, color="#a50f15")
        ax.set_xlabel("Debye 耦合 g")
        ax.set_ylabel("T / (n^{1/3}) 阈值")
        ax.set_ylim(0, 5)
        ax.set_title(f"(d) Debye 屏蔽边界: 4π/κ_c²={coeff:.4f} (Z5)")

        fig.suptitle("第2206号：体系内质量标度与第2203号屏蔽窗口对表", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig("images/p2206_screening_scale_framework_table.png", dpi=150)
        plt.close(fig)
    except Exception as exc:
        print("plot failed:", exc)
        out["plot_error"] = str(exc)
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2206_results.json"), "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=2)

    return out


if __name__ == "__main__":
    main()
