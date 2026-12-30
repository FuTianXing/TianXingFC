"""第 2203 号：Yukawa 屏蔽下 BCC 单轨道稳定窗口（判据 Y1 至 Y6）。

对象：
  Y1 Yukawa 格点求和的截断收敛与密度缩放核对；
  Y2 弱/强屏蔽端 SC/BCC/FCC 的基态排序；
  Y3 BCC-FCC 基态交叉根的二分求解与截断漂移；
  Y4 十档网格单交叉与 SC 永非最低的负对照；
  Y5 无量纲屏蔽阈值 kappa_c n^{-1/3}、kappa_c r_s、lambda_D,c n^{1/3}；
  Y6 BCC/FCC Voronoi 顶点度数与轨道数闭合单轨道窗口。

结果写入 验证脚本/_p2203_results.json，图写入 images/p2203_yukawa_screening_bcc_window.png。
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import math
import time
from collections import Counter

import numpy as np
from scipy.spatial import Voronoi

GEN_SHIFT = np.array([0.12345, 0.23456, 0.34567])


def lattice_base(kind):
    if kind == "SC":
        base = np.array([[0.0, 0.0, 0.0]])
    elif kind == "BCC":
        base = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    elif kind == "FCC":
        base = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
    else:
        raise ValueError(kind)
    L = float(len(base)) ** (1.0 / 3.0)
    return base, L


def yukawa_energy(kind, kappa, rcut, length_scale=1.0):
    """密度 n=1 晶格在 Yukawa 势 exp(-kappa r)/r 下的每粒子能量。"""
    base, L0 = lattice_base(kind)
    L = L0 * length_scale
    nmax = int(np.ceil(rcut / L)) + 1
    rg = np.arange(-nmax, nmax + 1)
    X, Y, Z = np.meshgrid(rg, rg, rg, indexing="ij")
    total = 0.0
    rc2 = rcut * rcut
    for b in base:
        px = (X + b[0]) * L
        py = (Y + b[1]) * L
        pz = (Z + b[2]) * L
        r2 = px * px + py * py + pz * pz
        m = (r2 > 1e-12) & (r2 < rc2)
        r = np.sqrt(r2[m])
        total += float(np.sum(np.exp(-kappa * r) / r))
    return 0.5 * total


def delta_bcc_fcc(kappa, rcut):
    return yukawa_energy("BCC", kappa, rcut) - yukawa_energy("FCC", kappa, rcut)


def auto_rcut(kappa):
    return max(30.0, 30.0 / kappa)


def find_root(rcut, lo=1.5, hi=2.0, tol=1e-12, maxit=80):
    flo = delta_bcc_fcc(lo, rcut)
    fhi = delta_bcc_fcc(hi, rcut)
    if flo >= 0 or fhi <= 0:
        raise RuntimeError("root not bracketed")
    for _ in range(maxit):
        mid = 0.5 * (lo + hi)
        fm = delta_bcc_fcc(mid, rcut)
        if fm < 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    root = 0.5 * (lo + hi)
    return root, delta_bcc_fcc(root, rcut)


def make_lattice(kind, reps=2):
    base, L0 = lattice_base(kind)
    L = L0 * reps
    pts = []
    for ix in range(reps):
        for iy in range(reps):
            for iz in range(reps):
                for b in base:
                    pts.append([(ix + b[0]) / reps, (iy + b[1]) / reps, (iz + b[2]) / reps])
    return np.array(pts, dtype=float), L


def periodic_voronoi_stats(frac, L, deg_tol=1e-3, sig_round=4):
    pos = ((np.asarray(frac) + GEN_SHIFT) % 1.0) * L
    rep = []
    for nx in (-1, 0, 1):
        for ny in (-1, 0, 1):
            for nz in (-1, 0, 1):
                rep.append(pos + np.array([nx, ny, nz], dtype=float) * L)
    vor = Voronoi(np.vstack(rep))
    vs = vor.vertices
    m = (
        (vs[:, 0] > 1e-6) & (vs[:, 0] < L - 1e-6)
        & (vs[:, 1] > 1e-6) & (vs[:, 1] < L - 1e-6)
        & (vs[:, 2] > 1e-6) & (vs[:, 2] < L - 1e-6)
    )
    inside = vs[m]
    degs = []
    sigs = []
    for v in inside:
        d = np.linalg.norm((v[None, :] - pos + L / 2.0) % L - L / 2.0, axis=1)
        d = np.sort(d)
        degs.append(int(np.sum(np.abs(d - d[0]) < deg_tol)))
        sigs.append(tuple(float(x) for x in np.round(d[:6] / d[0], sig_round)))
    return {
        "n_vertices": int(len(inside)),
        "degree_counts": {str(k): int(v) for k, v in sorted(Counter(degs).items())},
        "signature_clusters": int(len(set(sigs))),
    }


def main():
    t0 = time.time()
    out = {}
    verdicts = {}

    # Y1: cutoff convergence and density scaling
    def pair_energies(kappa, rcut):
        return {
            "SC": yukawa_energy("SC", kappa, rcut),
            "BCC": yukawa_energy("BCC", kappa, rcut),
            "FCC": yukawa_energy("FCC", kappa, rcut),
        }

    conv1 = {str(rc): pair_energies(1.0, rc) for rc in (25, 30, 35)}
    drift1 = max(
        abs(conv1[str(a)][k] - conv1[str(b)][k])
        for k in ("SC", "BCC", "FCC")
        for a, b in ((25, 30), (25, 35), (30, 35))
    )
    conv05 = {str(rc): pair_energies(0.5, rc) for rc in (50, 60, 70)}
    drift05 = max(
        abs(conv05[str(a)][k] - conv05[str(b)][k])
        for k in ("SC", "BCC", "FCC")
        for a, b in ((50, 60), (50, 70), (60, 70))
    )
    base_e = yukawa_energy("BCC", 1.0, 30)
    scaled_e = yukawa_energy("BCC", 0.5, 60, length_scale=2.0)
    scale_err = abs(scaled_e - base_e / 2.0)
    y1 = (drift1 < 1e-8) and (drift05 < 1e-7) and (scale_err < 1e-8)
    verdicts["Y1"] = bool(y1)
    out["Y1_protocol"] = {
        "kappa1_cutoff_energies": conv1,
        "kappa1_drift": float(drift1),
        "kappa05_cutoff_energies": conv05,
        "kappa05_drift": float(drift05),
        "base_BCC_kappa1_rc30": float(base_e),
        "scaled_BCC_kappa05_rc60_scale2": float(scaled_e),
        "scale_error_to_half": float(scale_err),
        "pass": bool(y1),
    }

    # Y2: anchor ordering at weak and strong screening
    weak = [0.5, 1.0, 1.5]
    strong = [2.0, 3.0, 4.0]
    anchors = {}
    for k in weak + strong:
        anchors[str(k)] = pair_energies(k, auto_rcut(k))
    weak_ok = True
    for k in weak:
        e = anchors[str(k)]
        weak_ok = weak_ok and (e["BCC"] < e["FCC"] < e["SC"]) and (e["FCC"] - e["BCC"] > 1e-5)
    strong_ok = True
    for k in strong:
        e = anchors[str(k)]
        strong_ok = strong_ok and (e["FCC"] < e["BCC"] < e["SC"]) and (e["BCC"] - e["FCC"] > 1e-5)
    y2 = weak_ok and strong_ok
    verdicts["Y2"] = bool(y2)
    out["Y2_anchor_ordering"] = {
        "energies": anchors,
        "weak_order_ok": bool(weak_ok),
        "strong_order_ok": bool(strong_ok),
        "pass": bool(y2),
    }

    # Y3: critical screening root and cutoff check
    root25, f25 = find_root(25.0)
    root30, f30 = find_root(30.0)
    f_lo = delta_bcc_fcc(1.5, 25.0)
    f_hi = delta_bcc_fcc(2.0, 25.0)
    root_drift = abs(root25 - root30)
    y3 = (
        1.70 <= root30 <= 1.74
        and f_lo < 0 < f_hi
        and root_drift < 1e-6
        and abs(f30) < 1e-9
    )
    verdicts["Y3"] = bool(y3)
    out["Y3_crossover"] = {
        "root_rc25": float(root25),
        "root_rc30": float(root30),
        "f_at_root_rc25": float(f25),
        "f_at_root_rc30": float(f30),
        "root_drift": float(root_drift),
        "f_1p5": float(f_lo),
        "f_2p0": float(f_hi),
        "pass": bool(y3),
    }
    root = root30

    # Y4: grid single sign change and SC never lowest
    scan_k = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]
    scan = []
    for k in scan_k:
        e = pair_energies(k, auto_rcut(k))
        scan.append({
            "kappa": k,
            "SC": e["SC"],
            "BCC": e["BCC"],
            "FCC": e["FCC"],
            "BCC_minus_FCC": e["BCC"] - e["FCC"],
            "SC_minus_min": e["SC"] - min(e["BCC"], e["FCC"]),
        })
    signs = [1 if row["BCC_minus_FCC"] > 0 else -1 for row in scan]
    changes = sum(1 for i in range(len(signs) - 1) if signs[i] != signs[i + 1])
    change_between = [(scan[i]["kappa"], scan[i + 1]["kappa"]) for i in range(len(signs) - 1) if signs[i] != signs[i + 1]]
    sc_margins = [row["SC_minus_min"] for row in scan]
    y4 = (changes == 1 and change_between == [(1.5, 1.75)] and all(x > 0 for x in sc_margins))
    verdicts["Y4"] = bool(y4)
    out["Y4_scan"] = {
        "scan": scan,
        "sign_changes": int(changes),
        "change_between": change_between,
        "sc_margin_min": float(min(sc_margins)),
        "pass": bool(y4),
    }

    # Y5: dimensionless thresholds
    r_s = (3.0 / (4.0 * np.pi)) ** (1.0 / 3.0)
    kappa_dimless = root  # n = 1
    kappa_rs = root * r_s
    lambda_dimless = 1.0 / root
    y5 = (
        1.6 <= kappa_dimless <= 1.8
        and 1.0 <= kappa_rs <= 1.1
        and 0.55 <= lambda_dimless <= 0.65
    )
    verdicts["Y5"] = bool(y5)
    out["Y5_thresholds"] = {
        "kappa_c_n_minus_third": float(kappa_dimless),
        "kappa_c_times_r_s": float(kappa_rs),
        "lambda_Dc_n_third": float(lambda_dimless),
        "r_s": float(r_s),
        "pass": bool(y5),
    }

    # Y6: geometric closure
    v_bcc = periodic_voronoi_stats(*make_lattice("BCC", 2))
    v_fcc = periodic_voronoi_stats(*make_lattice("FCC", 2))
    y6 = (
        v_bcc["n_vertices"] == 96
        and v_bcc["degree_counts"] == {"4": 96}
        and v_bcc["signature_clusters"] == 1
        and v_fcc["n_vertices"] == 96
        and v_fcc["degree_counts"] == {"4": 64, "6": 32}
        and v_fcc["signature_clusters"] == 2
    )
    verdicts["Y6"] = bool(y6)
    out["Y6_geometry"] = {"BCC": v_bcc, "FCC": v_fcc, "pass": bool(y6)}

    out["verdicts"] = verdicts
    out["n_pass"] = int(sum(1 for v in verdicts.values() if v))
    out["n_total"] = len(verdicts)
    out["elapsed_sec"] = round(time.time() - t0, 2)

    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2203_results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)

    print("=== 第2203号判据结果 ===")
    print(f"Y1 drift_k1={drift1:.2e}, drift_k05={drift05:.2e}, scale_err={scale_err:.2e} -> {verdicts['Y1']}")
    print(f"Y2 weak_order={weak_ok}, strong_order={strong_ok} -> {verdicts['Y2']}")
    print(f"Y3 root25={root25:.8f}, root30={root30:.8f}, drift={root_drift:.2e}, f30={f30:.2e} -> {verdicts['Y3']}")
    print(f"Y4 changes={changes} between={change_between}, SC margin min={min(sc_margins):.4e} -> {verdicts['Y4']}")
    print(f"Y5 k_c n^-1/3={kappa_dimless:.8f}, k_c r_s={kappa_rs:.8f}, lambda_c n^1/3={lambda_dimless:.8f} -> {verdicts['Y5']}")
    print(f"Y6 BCC={v_bcc}, FCC={v_fcc} -> {verdicts['Y6']}")
    print(f"TOTAL {out['n_pass']}/{out['n_total']} elapsed={out['elapsed_sec']}s")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))

        ax = axes[0, 0]
        ks = np.array([row["kappa"] for row in scan])
        diffs = np.array([row["BCC_minus_FCC"] for row in scan])
        ax.plot(ks, diffs, "o-", color="#3182bd", label="E_BCC - E_FCC")
        ax.axhline(0.0, color="black", lw=1, ls=":")
        ax.axvline(root, color="#de2d26", ls="--", lw=1.2, label=f"kappa_c = {root:.4f}")
        ax.set_xlabel("kappa n^{-1/3}")
        ax.set_ylabel("E_BCC - E_FCC (每粒子)")
        ax.set_title("(a) BCC-FCC 基态能量差交叉 (Y3, Y4)")
        ax.legend(fontsize=8)

        ax = axes[0, 1]
        for kind, color in (("SC", "#9ecae1"), ("BCC", "#e6550d"), ("FCC", "#fdae6b")):
            ys = np.array([row[kind] for row in scan])
            ax.plot(ks, ys, "o-", color=color, label=kind)
        ax.set_yscale("log")
        ax.set_xlabel("kappa n^{-1/3}")
        ax.set_ylabel("E/N")
        ax.set_title("(b) 三立方 Bravais 的 Yukawa 格点能量 (Y2)")
        ax.legend(fontsize=8)

        ax = axes[1, 0]
        ax.axvspan(0.5, root, color="#fee6ce")
        ax.axvspan(root, 4.0, color="#deebf7")
        ax.axvline(root, color="#de2d26", ls="--", lw=1.2)
        ax.text((0.5 + root) / 2, 0.68, "BCC 基态\n全四叉单轨道", ha="center", fontsize=9)
        ax.text((root + 4.0) / 2, 0.68, "FCC 基态\n2 条轨道", ha="center", fontsize=9)
        ax.set_xlim(0.5, 4.0)
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_xlabel("kappa n^{-1/3}")
        ax.set_title(f"(c) 单轨道四叉窗口: kappa_c n^-1/3={root:.4f}, lambda_D n^1/3={lambda_dimless:.4f} (Y5)")
        ax.axvline(0.5, color="gray", lw=0.5)

        ax = axes[1, 1]
        x = np.arange(2)
        deg4 = [v_bcc["degree_counts"].get("4", 0), v_fcc["degree_counts"].get("4", 0)]
        other = [v_bcc["n_vertices"] - deg4[0], v_fcc["n_vertices"] - deg4[1]]
        ax.bar(x, deg4, color="#31a354", label="4 叉顶点")
        ax.bar(x, other, bottom=deg4, color="#bdbdbd", label="其他度数顶点")
        ax.set_xticks(x)
        ax.set_xticklabels(["BCC", "FCC"])
        ax.set_ylabel("Voronoi 顶点数")
        ax.set_ylim(0, 120)
        for i, v in enumerate([v_bcc, v_fcc]):
            ax.text(i, v["n_vertices"] + 3, f"{v['signature_clusters']} 轨道", ha="center", fontsize=8)
        ax.set_title("(d) 基态几何: BCC 单轨道 vs FCC 2 轨道 (Y6)")
        ax.legend(fontsize=8)

        fig.suptitle("第2203号：Yukawa 屏蔽下的 BCC 单轨道稳定窗口", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig("images/p2203_yukawa_screening_bcc_window.png", dpi=150)
        plt.close(fig)
    except Exception as exc:
        print("plot failed:", exc)
        out["plot_error"] = str(exc)
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2203_results.json"), "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=2)

    return out


if __name__ == "__main__":
    main()
