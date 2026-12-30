"""第 2200 号：原初缺陷网络单轨道性的长程互斥选择机制（判据 S1 至 S7）。

对象：
  S1 Ewald 实现的 NaCl 独立标准核对；
  S2 SC/BCC/FCC 的 Wigner 晶格 Madelung 常数与基态排序；
  S3 Ewald 协议稳定性与解析梯度自检；
  S4 SC/BCC/FCC 种子晶格 Voronoi 顶点度数与轨道数（BCC 唯一单轨道四叉）；
  S5 20 个随机初值的局部淬火二分类（BCC 全局极小 vs 多轨道亚稳态）；
  S6 受困态的盆地跳跃逃逸与零扰动对照；
  S7 局部淬火成功末态的 Voronoi 与近邻壳层几何闭合。

脚本只依赖 numpy、scipy、matplotlib。结果写入 验证脚本/_p2200_results.json，
图写入 images/p2200_primordial_bcc_wigner_selection.png。
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import math
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import Voronoi
from scipy.special import erfc

ALPHA = 4.0
RCUT_FAC = 4.5
KCUT_FAC = 6.0
ENERGY_TOL = 1e-7
DEG_TOL = 1e-3
SIG_ROUND = 4
GEN_SHIFT = np.array([0.12345, 0.23456, 0.34567])


def ewald_energy_grad(frac, L, alpha=ALPHA, rcut_fac=RCUT_FAC, kcut_fac=KCUT_FAC, charges=None):
    """三维周期 Ewald 能量与梯度；charges 缺省为全 +1，净电荷背景修正不在此函数内。"""
    frac = np.asarray(frac, dtype=float)
    N = len(frac)
    if charges is None:
        charges = np.ones(N)
    charges = np.asarray(charges, dtype=float)
    pos = frac * L
    V = L ** 3
    alpha2 = alpha * alpha
    rcut = rcut_fac / alpha
    kcut = 2.0 * alpha * kcut_fac
    nmax = int(np.ceil(rcut / L)) + 1
    shifts = np.array(
        [[i, j, k] for i in range(-nmax, nmax + 1)
         for j in range(-nmax, nmax + 1)
         for k in range(-nmax, nmax + 1)],
        dtype=float,
    ) * L

    E_real = 0.0
    grad = np.zeros_like(pos)
    for i in range(N):
        for j in range(N):
            qq = charges[i] * charges[j]
            rv = shifts.copy()
            if i != j:
                rv = rv + (pos[i] - pos[j])
            r = np.linalg.norm(rv, axis=1)
            m = (r > 1e-10) & (r < rcut)
            if np.any(m):
                rm = r[m]
                rv_m = rv[m]
                E_real += 0.5 * qq * np.sum(erfc(alpha * rm) / rm)
                coef = (
                    erfc(alpha * rm) / rm ** 3
                    + (2.0 * alpha / np.sqrt(np.pi)) * np.exp(-alpha2 * rm * rm) / (rm * rm)
                )
                grad[i] += qq * np.sum((-coef)[:, None] * rv_m, axis=0)

    kmax = int(np.ceil(kcut * L / (2.0 * np.pi)))
    kk = np.arange(-kmax, kmax + 1)
    KX, KY, KZ = np.meshgrid(kk, kk, kk, indexing="ij")
    K = (2.0 * np.pi / L) * np.stack([KX.ravel(), KY.ravel(), KZ.ravel()], axis=1)
    K2 = np.sum(K * K, axis=1)
    m = (K2 > 0) & (K2 <= kcut * kcut)
    K = K[m]
    K2 = K2[m]
    A = np.exp(-K2 / (4.0 * alpha2)) / K2
    Z = np.exp(1j * (pos @ K.T))
    S = np.sum(charges[:, None] * Z, axis=0)
    E_rec = (2.0 * np.pi / V) * np.sum(A * (np.abs(S) ** 2))
    W = (
        np.real(1j * Z * np.conj(S)[None, :])
        * (A * (4.0 * np.pi / V))[None, :]
        * charges[:, None]
    )
    grad += np.einsum("nk,km->nm", W, K)
    E_self = alpha / np.sqrt(np.pi) * np.sum(charges ** 2)
    return float(E_real + E_rec - E_self), grad


def phys_energy_per_ion(frac, L, alpha=ALPHA, rcut_fac=RCUT_FAC, kcut_fac=KCUT_FAC):
    """等电荷 +1 点电荷加均匀负背景的物理每离子能量。"""
    N = len(frac)
    V = L ** 3
    E, _ = ewald_energy_grad(frac, L, alpha=alpha, rcut_fac=rcut_fac, kcut_fac=kcut_fac)
    Q = float(N)
    E_phys = E - math.pi * Q * Q / (2.0 * V * alpha * alpha)
    return E_phys / N


def madelung_alphaM(frac, L, alpha=ALPHA, rcut_fac=RCUT_FAC, kcut_fac=KCUT_FAC):
    n = len(frac) / L ** 3
    r_s = (3.0 / (4.0 * np.pi * n)) ** (1.0 / 3.0)
    return -2.0 * phys_energy_per_ion(frac, L, alpha, rcut_fac, kcut_fac) * r_s


def make_lattice(kind, reps=2):
    if kind == "SC":
        base = [(0.0, 0.0, 0.0)]
        ncell = 1
    elif kind == "BCC":
        base = [(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)]
        ncell = 2
    elif kind == "FCC":
        base = [(0.0, 0.0, 0.0), (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5)]
        ncell = 4
    else:
        raise ValueError(kind)
    a = float(ncell) ** (1.0 / 3.0)
    L = a * reps
    pts = []
    for ix in range(reps):
        for iy in range(reps):
            for iz in range(reps):
                for b in base:
                    pts.append([(ix + b[0]) / reps, (iy + b[1]) / reps, (iz + b[2]) / reps])
    return np.array(pts, dtype=float), L


def periodic_voronoi_stats(frac, L, deg_tol=DEG_TOL, sig_round=SIG_ROUND):
    pos = ((np.asarray(frac) + GEN_SHIFT) % 1.0) * L
    N = len(pos)
    each_side = [-1, 0, 1]
    rep = []
    for nx in each_side:
        for ny in each_side:
            for nz in each_side:
                rep.append(pos + np.array([nx, ny, nz], dtype=float) * L)
    rep = np.vstack(rep)
    vor = Voronoi(rep)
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
    sig_counts = Counter(sigs)
    return {
        "n_vertices": int(len(inside)),
        "degree_counts": {str(k): int(v) for k, v in sorted(Counter(degs).items())},
        "signature_clusters": int(len(sig_counts)),
        "top_signatures": [
            {"signature": list(k), "count": int(v)} for k, v in sig_counts.most_common(5)
        ],
        "n_seeds": int(N),
    }


def shell_summary(frac, L, tol=1e-3):
    """按周期像逐个计数近邻壳层（同一粒子的正负方向周期像各计一个邻居）。"""
    pos = (np.asarray(frac) % 1.0) * L
    N = len(pos)
    all_d = []
    for i in range(N):
        for j in range(N):
            diff = pos[i] - pos[j]
            diff = (diff + L / 2.0) % L - L / 2.0
            for nx in (-1, 0, 1):
                for ny in (-1, 0, 1):
                    for nz in (-1, 0, 1):
                        if i == j and nx == 0 and ny == 0 and nz == 0:
                            continue
                        r = np.linalg.norm(diff + np.array([nx, ny, nz], dtype=float) * L)
                        if 1e-9 < r < 3.0:
                            all_d.append(float(r))
    all_d = np.sort(np.array(all_d))
    shells = []
    for val in all_d:
        if not shells or abs(val - shells[-1][0]) > tol:
            shells.append([float(val), 1])
        else:
            shells[-1][1] += 1
    return [
        {"distance": round(s[0], 5), "per_ion_count": round(s[1] / N, 3)}
        for s in shells[:5]
    ]


def _quench_from_frac(frac, L, alpha=ALPHA, rcut_fac=RCUT_FAC, kcut_fac=KCUT_FAC, maxiter=400):
    N = len(frac)

    def obj(x):
        fr = x.reshape(N, 3)
        E, gr = ewald_energy_grad(fr, L, alpha=alpha, rcut_fac=rcut_fac, kcut_fac=kcut_fac)
        return E, (gr * L).ravel()

    res = minimize(
        obj,
        np.asarray(frac, dtype=float).ravel(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": 1e-15, "gtol": 1e-9},
    )
    fr = res.x.reshape(N, 3) % 1.0
    E_phys = phys_energy_per_ion(fr, L, alpha, rcut_fac, kcut_fac)
    return fr, E_phys, int(res.nit)


def _quench_task(args):
    seed, f0 = args
    pts, L = make_lattice("BCC", 2)
    f, E, nit = _quench_from_frac(f0, L)
    return {"seed": int(seed), "frac": f, "energy_per_ion": float(E), "nit": int(nit)}


def main():
    t0 = time.time()
    out = {}
    verdicts = {}

    # ---------- S1: NaCl 独立标准 ----------
    fcc_na = np.array([
        [0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5], [0.5, 0.5, 0.5],
    ])
    q_na = np.array([1, 1, 1, 1, -1, -1, -1, -1], dtype=float)
    nacl_vals = {}
    for alpha in (4.0, 6.0):
        E_cell, _ = ewald_energy_grad(fcc_na, 1.0, alpha=alpha, rcut_fac=4.5, kcut_fac=6.0, charges=q_na)
        nacl_vals[str(alpha)] = E_cell / 4.0
    nacl_std = -1.7475649 / 0.5
    nacl_drift = abs(nacl_vals["4.0"] - nacl_vals["6.0"])
    s1 = (
        abs(nacl_vals["4.0"] - nacl_std) < 1e-5
        and abs(nacl_vals["6.0"] - nacl_std) < 1e-5
        and nacl_drift < 1e-7
    )
    verdicts["S1"] = bool(s1)
    out["S1_nacl"] = {
        "per_pair_alpha4": nacl_vals["4.0"],
        "per_pair_alpha6": nacl_vals["6.0"],
        "standard": nacl_std,
        "drift": nacl_drift,
        "pass": bool(s1),
    }

    # ---------- S2: 三晶格 Madelung 常数与基态排序 ----------
    lattices = {}
    for kind in ("SC", "BCC", "FCC"):
        frac, L = make_lattice(kind, 2)
        vals = {}
        for alpha in (4.0, 5.0, 6.0):
            vals[str(alpha)] = madelung_alphaM(frac, L, alpha=alpha, rcut_fac=RCUT_FAC, kcut_fac=KCUT_FAC)
        lattices[kind] = {
            "N": int(len(frac)),
            "L": float(L),
            "alphaM_by_alpha": vals,
            "alphaM": vals["4.0"],
        }
    ref = {"BCC": 1.7918585, "FCC": 1.7917512, "SC": 1.7601197}
    m_bcc = lattices["BCC"]["alphaM"]
    m_fcc = lattices["FCC"]["alphaM"]
    m_sc = lattices["SC"]["alphaM"]
    alpha_drift_max = max(
        max(abs(v - lattices[k]["alphaM"]) for v in lattices[k]["alphaM_by_alpha"].values())
        for k in ("SC", "BCC", "FCC")
    )
    s2 = (
        all(abs(lattices[k]["alphaM"] - ref[k]) < 1e-5 for k in ref)
        and (m_bcc > m_fcc > m_sc)
        and (m_bcc - m_fcc > 5e-5)
    )
    verdicts["S2"] = bool(s2)
    out["S2_lattices"] = {
        "lattices": lattices,
        "ref": ref,
        "gap_BCC_minus_FCC": m_bcc - m_fcc,
        "alpha_drift_max": alpha_drift_max,
        "ordering_BCC_gt_FCC_gt_SC": bool(m_bcc > m_fcc > m_sc),
        "pass": bool(s2),
    }

    # ---------- S3: 协议稳定性与梯度自检 ----------
    frac_b, L_b = make_lattice("BCC", 2)
    a_std = madelung_alphaM(frac_b, L_b, alpha=4.0, rcut_fac=4.5, kcut_fac=6.0)
    a_k55 = madelung_alphaM(frac_b, L_b, alpha=4.0, rcut_fac=4.5, kcut_fac=5.5)
    a_k65 = madelung_alphaM(frac_b, L_b, alpha=4.0, rcut_fac=4.5, kcut_fac=6.5)
    drift_k = max(abs(a_std - a_k55), abs(a_std - a_k65))
    rng_g = np.random.default_rng(31415)
    f_test = rng_g.random((6, 3))
    L_test = 6.0 ** (1.0 / 3.0)
    q_test = np.array([1.0, -1.0, 1.0, 1.0, -1.0, 1.0])
    E0, g0 = ewald_energy_grad(f_test, L_test, alpha=4.0, rcut_fac=4.5, kcut_fac=6.0, charges=q_test)
    eps = 1e-5
    gfd = np.zeros_like(g0)
    for i in range(len(f_test)):
        for d in range(3):
            fp = f_test.copy()
            fm = f_test.copy()
            fp[i, d] += eps / L_test
            fm[i, d] -= eps / L_test
            Ep, _ = ewald_energy_grad(fp, L_test, alpha=4.0, rcut_fac=4.5, kcut_fac=6.0, charges=q_test)
            Em, _ = ewald_energy_grad(fm, L_test, alpha=4.0, rcut_fac=4.5, kcut_fac=6.0, charges=q_test)
            gfd[i, d] = (Ep - Em) / (2.0 * eps)
    grad_rel = float(np.max(np.abs(g0 - gfd)) / np.max(np.abs(gfd)))
    s3 = (alpha_drift_max < 1e-6) and (drift_k < 1e-6) and (grad_rel < 1e-6)
    verdicts["S3"] = bool(s3)
    out["S3_protocol"] = {
        "alpha_drift_max": alpha_drift_max,
        "kcut_drift_5p5_vs_6p5": drift_k,
        "gradient_max_relative_error": grad_rel,
        "pass": bool(s3),
    }

    # ---------- S4: 三晶格 Voronoi 顶点度数与轨道数 ----------
    vor_lattices = {}
    for kind in ("SC", "BCC", "FCC"):
        frac, L = make_lattice(kind, 2)
        vor_lattices[kind] = periodic_voronoi_stats(frac, L)
    v_sc = vor_lattices["SC"]
    v_bcc = vor_lattices["BCC"]
    v_fcc = vor_lattices["FCC"]
    s4 = (
        v_sc["n_vertices"] == 8
        and v_sc["degree_counts"] == {"8": 8}
        and v_sc["signature_clusters"] == 1
        and v_bcc["n_vertices"] == 96
        and v_bcc["degree_counts"] == {"4": 96}
        and v_bcc["signature_clusters"] == 1
        and v_fcc["n_vertices"] == 96
        and v_fcc["degree_counts"] == {"4": 64, "6": 32}
        and v_fcc["signature_clusters"] == 2
    )
    verdicts["S4"] = bool(s4)
    out["S4_voronoi_lattices"] = {"SC": v_sc, "BCC": v_bcc, "FCC": v_fcc, "pass": bool(s4)}

    # ---------- S5: 20 个随机初值局部淬火 ----------
    N_B = len(frac_b)
    E_bcc_ref = phys_energy_per_ion(frac_b, L_b)
    seeds = list(range(20))
    rng42 = np.random.default_rng(42)
    tasks = [(sd, rng42.random((N_B, 3))) for sd in seeds]
    results = []
    try:
        with ProcessPoolExecutor(max_workers=4) as ex:
            for r in ex.map(_quench_task, tasks):
                results.append(r)
    except Exception as exc:
        out["parallel_note"] = f"parallel failed ({exc}); serial fallback"
        results = []
        for sd, f0 in tasks:
            pts_tmp, L_tmp = make_lattice("BCC", 2)
            f, E, nit = _quench_from_frac(f0, L_tmp)
            results.append({"seed": int(sd), "frac": f, "energy_per_ion": float(E), "nit": int(nit)})

    successes = []
    failures = []
    for r in results:
        gap = r["energy_per_ion"] - E_bcc_ref
        r["gap_to_bcc"] = float(gap)
        if abs(gap) < ENERGY_TOL:
            successes.append(r)
        else:
            failures.append(r)

    failed_vor = []
    for r in sorted(failures, key=lambda x: x["seed"]):
        vs = periodic_voronoi_stats(r["frac"], L_b)
        failed_vor.append({
            "seed": r["seed"],
            "energy_per_ion": r["energy_per_ion"],
            "gap": r["gap_to_bcc"],
            "voronoi": vs,
        })

    s5 = (
        6 <= len(successes) <= 18
        and len(failures) >= 1
        and all(f["gap_to_bcc"] > 0.01 for f in failures)
        and all(v["voronoi"]["signature_clusters"] > 1 for v in failed_vor)
    )
    verdicts["S5"] = bool(s5)
    out["S5_quenches"] = {
        "reference_BCC_per_ion": float(E_bcc_ref),
        "n_total": len(results),
        "n_success": len(successes),
        "n_failed": len(failures),
        "success_seeds": [r["seed"] for r in successes],
        "failed_seeds": [r["seed"] for r in failures],
        "failed_details": failed_vor,
        "all_energies": [
            {"seed": r["seed"], "energy_per_ion": r["energy_per_ion"], "gap": r["gap_to_bcc"]}
            for r in results
        ],
        "pass": bool(s5),
    }

    # ---------- S6: 盆地跳跃逃逸与零扰动对照 ----------
    rng_bh = np.random.default_rng(7)
    bh_results = []
    for v in sorted(failed_vor, key=lambda x: x["seed"]):
        seed = v["seed"]
        cur = next(r for r in failures if r["seed"] == seed)
        cur_f = cur["frac"].copy()
        cur_E = cur["energy_per_ion"]
        # 零扰动对照
        f_ctrl, E_ctrl, _ = _quench_from_frac(cur_f, L_b)
        zero_shift = abs(E_ctrl - cur_E)
        reached = False
        steps = 0
        final_E = cur_E
        for step in range(1, 6):
            kick = rng_bh.normal(scale=0.15, size=cur_f.shape)
            f_try, E_try, _ = _quench_from_frac((cur_f + kick) % 1.0, L_b)
            if E_try < cur_E:
                cur_f, cur_E = f_try, E_try
            final_E = cur_E
            if abs(cur_E - E_bcc_ref) < ENERGY_TOL:
                reached = True
                steps = step
                break
        bh_results.append({
            "seed": seed,
            "initial_energy": v["energy_per_ion"],
            "zero_kick_energy": E_ctrl,
            "zero_kick_shift": float(zero_shift),
            "reached_BCC": bool(reached),
            "steps": int(steps),
            "final_energy": float(final_E),
        })
    s6 = (
        len(bh_results) == len(failed_vor)
        and all(b["reached_BCC"] for b in bh_results)
        and all(b["zero_kick_shift"] < 1e-8 for b in bh_results)
    )
    verdicts["S6"] = bool(s6)
    out["S6_basinhopping"] = {
        "kappa_kick_sigma": 0.15,
        "max_steps": 5,
        "results": bh_results,
        "pass": bool(s6),
    }

    # ---------- S7: 成功末态的几何闭合 ----------
    first_success = sorted(successes, key=lambda x: x["seed"])[0]
    f_rel = first_success["frac"]
    v_rel = periodic_voronoi_stats(f_rel, L_b)
    shells_rel = shell_summary(f_rel, L_b)
    shells_ideal = shell_summary(frac_b, L_b)
    ideal_sig = (1.0, 1.0, 1.0, 1.0, 1.6125, 1.6125)
    top_sig = tuple(v_rel["top_signatures"][0]["signature"]) if v_rel["top_signatures"] else ()
    sig_match = (
        len(top_sig) == 6
        and all(abs(top_sig[i] - ideal_sig[i]) < 1e-3 for i in range(6))
    )
    shell_match = (
        len(shells_rel) >= 3
        and all(abs(shells_rel[i]["per_ion_count"] - shells_ideal[i]["per_ion_count"]) < 0.05 for i in range(3))
        and all(abs(shells_rel[i]["distance"] - shells_ideal[i]["distance"]) < 1e-3 for i in range(3))
    )
    s7 = (
        v_rel["n_vertices"] == 96
        and v_rel["degree_counts"] == {"4": 96}
        and v_rel["signature_clusters"] == 1
        and sig_match
        and shell_match
    )
    verdicts["S7"] = bool(s7)
    out["S7_closure"] = {
        "first_success_seed": first_success["seed"],
        "voronoi": v_rel,
        "shells_relaxed": shells_rel,
        "shells_ideal": shells_ideal,
        "signature_match": bool(sig_match),
        "shell_match": bool(shell_match),
        "pass": bool(s7),
    }

    out["verdicts"] = verdicts
    out["n_pass"] = int(sum(1 for v in verdicts.values() if v))
    out["n_total"] = len(verdicts)
    out["elapsed_sec"] = round(time.time() - t0, 2)

    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2200_results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)

    # ---------- 打印摘要 ----------
    print("=== 第2200号判据结果 ===")
    print(f"S1 NaCl per-pair: alpha4={nacl_vals['4.0']:.8f}, alpha6={nacl_vals['6.0']:.8f}, std={nacl_std:.8f}, drift={nacl_drift:.2e} -> {verdicts['S1']}")
    print(f"S2 alphaM: SC={m_sc:.8f}, BCC={m_bcc:.8f}, FCC={m_fcc:.8f}, gap_BCC-FCC={m_bcc-m_fcc:.3e} -> {verdicts['S2']}")
    print(f"S3 alpha_drift={alpha_drift_max:.2e}, kcut_drift={drift_k:.2e}, grad_rel={grad_rel:.2e} -> {verdicts['S3']}")
    print(f"S4 Voronoi: SC={v_sc['degree_counts']}/{v_sc['signature_clusters']}orb, BCC={v_bcc['degree_counts']}/{v_bcc['signature_clusters']}orb, FCC={v_fcc['degree_counts']}/{v_fcc['signature_clusters']}orb -> {verdicts['S4']}")
    print(f"S5 quench: {len(successes)}/{len(results)} BCC, {len(failures)} failed -> {verdicts['S5']}")
    for v in failed_vor:
        print(f"   failed seed {v['seed']}: E={v['energy_per_ion']:.8f}, gap={v['gap']:.5f}, verts={v['voronoi']['n_vertices']}, deg={v['voronoi']['degree_counts']}, orbits={v['voronoi']['signature_clusters']}")
    print(f"S6 basin hopping: {sum(1 for b in bh_results if b['reached_BCC'])}/{len(bh_results)} reached, steps={[b['steps'] for b in bh_results]}, zero_shift_max={max(b['zero_kick_shift'] for b in bh_results):.2e} -> {verdicts['S6']}")
    print(f"S7 closure: verts={v_rel['n_vertices']}, deg={v_rel['degree_counts']}, orbits={v_rel['signature_clusters']}, sig={top_sig}, shells={shells_rel[:3]} -> {verdicts['S7']}")
    print(f"TOTAL {out['n_pass']}/{out['n_total']} elapsed={out['elapsed_sec']}s")

    # ---------- 图 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))

        ax = axes[0, 0]
        names = ["SC", "BCC", "FCC"]
        vals = [m_sc, m_bcc, m_fcc]
        colors = ["#9ecae1", "#e6550d", "#fdae6b"]
        bars = ax.bar(names, vals, color=colors, edgecolor="black")
        ax.set_ylim(min(vals) - 0.02, max(vals) + 0.015)
        ax.set_ylabel("Madelung 常数 alpha_M")
        ax.set_title("(a) 立方 Bravais 晶格的库仑基态 (S2)")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.6f}", ha="center", fontsize=8)
        ax.text(0.5, 0.05, f"BCC-FCC = {m_bcc - m_fcc:.2e}", transform=ax.transAxes, ha="center", fontsize=8)

        ax = axes[0, 1]
        x = np.arange(3)
        deg4 = [v_sc["degree_counts"].get("4", 0), v_bcc["degree_counts"].get("4", 0), v_fcc["degree_counts"].get("4", 0)]
        other = [v_sc["n_vertices"] - deg4[0], v_bcc["n_vertices"] - deg4[1], v_fcc["n_vertices"] - deg4[2]]
        ax.bar(x, deg4, label="4 叉顶点", color="#31a354")
        ax.bar(x, other, bottom=deg4, label="其他度数顶点", color="#bdbdbd")
        ax.set_xticks(x)
        ax.set_xticklabels(["SC", "BCC", "FCC"])
        ax.set_ylabel("Voronoi 顶点数")
        ax.set_title("(b) 顶点度数与轨道数 (S4)", pad=8)
        ax.set_ylim(0, 122)
        for i, v in enumerate([v_sc, v_bcc, v_fcc]):
            ax.text(i, v["n_vertices"] + 4, f"{v['signature_clusters']} 轨道", ha="center", fontsize=8)
        ax.legend(fontsize=8, loc="upper left")

        ax = axes[1, 0]
        es = np.array([r["energy_per_ion"] for r in results])
        ax.scatter(np.arange(len(es)), es, c=np.where(np.abs(es - E_bcc_ref) < ENERGY_TOL, "#3182bd", "#de2d26"), s=30)
        ax.axhline(E_bcc_ref, color="#3182bd", ls="--", lw=1, label=f"BCC 极小 {E_bcc_ref:.6f}")
        ax.set_xlabel("随机初值序号")
        ax.set_ylabel("末态每离子能量")
        ax.set_title(f"(c) 20 个随机初值局部淬火: {len(successes)} 成功 / {len(failures)} 受困 (S5)")
        ax.legend(fontsize=8)

        ax = axes[1, 1]
        steps_arr = [b["steps"] if b["reached_BCC"] else 6 for b in bh_results]
        ax.bar(np.arange(len(steps_arr)), steps_arr, color="#756bb1")
        ax.set_xticks(np.arange(len(steps_arr)))
        ax.set_xticklabels([str(b["seed"]) for b in bh_results])
        ax.set_xlabel("受困初值 seed")
        ax.set_ylabel("盆地跳跃步数至 BCC")
        ax.set_title(f"(d) 受困态盆地跳跃逃逸: {sum(b['reached_BCC'] for b in bh_results)}/{len(bh_results)} (S6)")
        ax.set_ylim(0, 5.8)

        fig.suptitle("第2200号：长程互斥种子的 BCC 基态、Voronoi 单轨道与全局寻优", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig("images/p2200_primordial_bcc_wigner_selection.png", dpi=150)
        plt.close(fig)
    except Exception as exc:
        print("plot failed:", exc)
        out["plot_error"] = str(exc)
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2200_results.json"), "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=2)

    return out


if __name__ == "__main__":
    main()
