"""第 2209 号：有限温与更大体系下 BCC 单轨道选择（判据 F1 至 F8）。

对象：
  F1 向量化 Ewald 实现与解析梯度核对；
  F2 N=54 公度盒零温局部淬火与 Voronoi；
  F3 N=32,64 非公度立方盒淬火能量代价与缺陷；
  F4 BAOAB Langevin 协议与步长核对；
  F5 N=16 慢冷与快冷 BCC 结晶比例；
  F6 N=54 温度扫描、四叉序参量与熔化区间；
  F7 第 2200 号受困 seed 4/7 的有限温寿命；
  F8 BCC/FCC 声子 Hessian 稳定性和 HCP 竞争者。

只依赖 numpy、scipy、matplotlib。结果写入 验证脚本/_p2209_results.json，
图写入 images/p2209_finite_temperature_bcc_selection.png。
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

ENERGY_TOL = 1e-5
GEN_SHIFT = np.array([0.12345, 0.23456, 0.34567])
_CTX_CACHE = {}


def alpha_for_n(N):
    L = float(N) ** (1.0 / 3.0)
    return max(2.5, 9.6 / L)


def get_ctx(N, kcut_fac=4.0):
    key = (int(N), float(kcut_fac))
    if key in _CTX_CACHE:
        return _CTX_CACHE[key]
    L = float(N) ** (1.0 / 3.0)
    alpha = alpha_for_n(N)
    rcut = 4.5 / alpha
    if rcut >= 0.5 * L:
        raise RuntimeError(f"N={N}: rcut={rcut} not below L/2={0.5 * L}")
    kcut = 2.0 * alpha * kcut_fac
    kmax = int(math.ceil(kcut * L / (2.0 * math.pi)))
    kk = np.arange(-kmax, kmax + 1)
    KX, KY, KZ = np.meshgrid(kk, kk, kk, indexing="ij")
    K = (2.0 * math.pi / L) * np.stack([KX.ravel(), KY.ravel(), KZ.ravel()], axis=1)
    K2 = np.sum(K * K, axis=1)
    mask = (K2 > 0.0) & (K2 <= kcut * kcut)
    K = K[mask]
    K2 = K2[mask]
    A = np.exp(-K2 / (4.0 * alpha * alpha)) / K2
    ctx = {
        "N": int(N),
        "L": L,
        "V": L ** 3,
        "alpha": alpha,
        "alpha2": alpha * alpha,
        "rcut": rcut,
        "kcut_fac": float(kcut_fac),
        "K": K,
        "A": A,
        "n_k": int(len(K)),
    }
    _CTX_CACHE[key] = ctx
    return ctx


def ewald_energy_grad(pos, ctx, charges=None):
    """三维周期立方盒 Ewald 能量与对位置的解析梯度（梯度为 dE/dr）。"""
    pos = np.asarray(pos, dtype=float)
    N = len(pos)
    if charges is None:
        charges = np.ones(N)
    charges = np.asarray(charges, dtype=float)
    L = ctx["L"]
    alpha = ctx["alpha"]
    rcut = ctx["rcut"]

    diff = pos[:, None, :] - pos[None, :, :]
    diff = diff - L * np.round(diff / L)
    r2 = np.sum(diff * diff, axis=2)
    r = np.sqrt(r2)
    mask = (r > 1e-10) & (r < rcut)
    rm = np.where(mask, r, 1.0)
    am = np.where(mask, alpha / rm, 0.0)
    erfc_term = np.where(mask, erfc(alpha * rm) / rm, 0.0)
    qq = charges[:, None] * charges[None, :]
    E_real = 0.5 * float(np.sum(qq * erfc_term))

    coef = np.zeros_like(rm)
    coef[mask] = (
        erfc(alpha * rm[mask]) / rm[mask] ** 3
        + (2.0 * alpha / math.sqrt(math.pi)) * np.exp(-alpha * alpha * rm[mask] ** 2) / rm[mask] ** 2
    )
    grad = -np.einsum("ij,ijk->ik", qq * coef, diff)

    K = ctx["K"]
    A = ctx["A"]
    Z = np.exp(1j * (pos @ K.T))
    S = np.sum(charges[:, None] * Z, axis=0)
    E_rec = (2.0 * math.pi / ctx["V"]) * float(np.sum(A * (np.abs(S) ** 2)))
    W = (
        np.real(1j * Z * np.conj(S)[None, :])
        * (A * (4.0 * math.pi / ctx["V"]))[None, :]
        * charges[:, None]
    )
    grad = grad + W @ K
    E_self = alpha / math.sqrt(math.pi) * float(np.sum(charges ** 2))
    E = E_real + E_rec - E_self
    return float(E), grad


def physical_energy_per_ion(pos, ctx, charges=None):
    N = len(pos)
    if charges is None:
        charges = np.ones(N)
    Q = float(np.sum(charges))
    E, _ = ewald_energy_grad(pos, ctx, charges)
    E_phys = E - math.pi * Q * Q / (2.0 * ctx["V"] * ctx["alpha"] ** 2)
    return E_phys / N


def make_lattice(kind, reps):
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


def periodic_voronoi_stats(frac, L, deg_tol=1e-3, sig_round=4):
    pos = ((np.asarray(frac) + GEN_SHIFT) % 1.0) * L
    N = len(pos)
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
    deg_count = Counter(degs)
    sig_count = Counter(sigs)
    f4 = deg_count.get(4, 0) / max(len(degs), 1)
    return {
        "n_vertices": int(len(inside)),
        "degree_counts": {str(k): int(v) for k, v in sorted(deg_count.items())},
        "f4": float(f4),
        "signature_clusters": int(len(sig_count)),
        "top_signatures": [
            {"signature": list(k), "count": int(v)} for k, v in sig_count.most_common(5)
        ],
        "n_seeds": int(N),
    }


def quench(frac, N, kcut_fac=4.0, maxiter=300):
    ctx = get_ctx(N, kcut_fac)
    L = ctx["L"]
    Nn = len(frac)

    def obj(x):
        fr = x.reshape(Nn, 3)
        E, gr = ewald_energy_grad(fr * L, ctx)
        return E, (gr * L).ravel()

    res = minimize(
        obj,
        np.asarray(frac, dtype=float).ravel(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": 1e-15, "gtol": 1e-8},
    )
    fr = res.x.reshape(Nn, 3) % 1.0
    E = physical_energy_per_ion(fr * L, ctx)
    return fr, float(E), int(res.nit)


def _quench_task(args):
    N, seed, kcut_fac = args
    rng = np.random.default_rng(20261229 + seed)
    f0 = rng.random((N, 3))
    fr, E, nit = quench(f0, N, kcut_fac)
    return {"N": int(N), "seed": int(seed), "frac": fr, "energy_per_ion": float(E), "nit": int(nit)}


def _energy_fixed_N(frac, N, ctx=None):
    if ctx is None:
        ctx = get_ctx(N)
    return physical_energy_per_ion(frac * ctx["L"], ctx)


def _langevin_run_task(args):
    """固定温度或线性降温的 BAOAB 轨迹。args 为字典。"""
    kind = args["kind"]
    N = int(args["N"])
    seed = int(args["seed"])
    dt = float(args["dt"])
    gamma = float(args.get("gamma", 1.0))
    T_start = float(args["T_start"])
    T_end = float(args.get("T_end", T_start))
    nsteps = int(args["nsteps"])
    ctx = get_ctx(N, args.get("kcut_fac", 4.0))
    L = ctx["L"]
    rng = np.random.default_rng(seed)
    if kind == "from_random":
        frac0 = rng.random((N, 3))
    elif kind == "from_bcc":
        frac0, _ = make_lattice("BCC", int(round((N / 2.0) ** (1.0 / 3.0))))
        if len(frac0) != N:
            raise ValueError("from_bcc requires N=2m^3")
        frac0 = (frac0 + rng.normal(scale=0.005, size=frac0.shape)) % 1.0
    elif kind == "from_frac":
        frac0 = np.asarray(args["frac0"], dtype=float) % 1.0
    else:
        raise ValueError(kind)

    pos = frac0 * L
    vel = rng.normal(scale=math.sqrt(max(T_start, 1e-12)), size=(N, 3))
    _, grad = ewald_energy_grad(pos, ctx)
    force = -grad
    c1 = math.exp(-gamma * dt)
    c2_fac = math.sqrt(max(1.0 - c1 * c1, 0.0))
    T_hist = []
    E_hist = []
    K_hist = []
    snapshot_steps = set(args.get("snapshots", []))
    snapshots = {}

    for step in range(1, nsteps + 1):
        if nsteps > 1:
            T = T_start + (T_end - T_start) * (step - 1) / (nsteps - 1)
        else:
            T = T_start
        vel = vel + 0.5 * dt * force
        pos = (pos + 0.5 * dt * vel) % L
        vel = c1 * vel + c2_fac * math.sqrt(max(T, 0.0)) * rng.normal(size=(N, 3))
        pos = (pos + 0.5 * dt * vel) % L
        E_tmp, grad = ewald_energy_grad(pos, ctx)
        force = -grad
        vel = vel + 0.5 * dt * force
        if step > nsteps // 2:
            T_hist.append(T)
            E_phys = (E_tmp - math.pi * N * N / (2.0 * ctx["V"] * ctx["alpha"] ** 2)) / N
            E_hist.append(E_phys)
            K_hist.append(0.5 * float(np.sum(vel * vel)) / (1.5 * N))
        if step in snapshot_steps:
            snapshots[step] = (pos / L).copy()

    # 末端快照与零温淬火
    fr_end = (pos / L) % 1.0
    fr_q, E_q, nit = quench(fr_end, N, args.get("kcut_fac", 4.0))
    out = {
        "kind": kind,
        "N": int(N),
        "seed": int(seed),
        "dt": dt,
        "T_start": T_start,
        "T_end": T_end,
        "nsteps": int(nsteps),
        "mean_T_pot": float(np.mean(E_hist)) if E_hist else None,
        "mean_K_temperature": float(np.mean(K_hist)) if K_hist else None,
        "energy_per_ion_final_T": float(physical_energy_per_ion(pos, ctx)),
        "quench_energy_per_ion": float(E_q),
        "quench_nit": int(nit),
        "final_frac": fr_end,
        "quench_frac": fr_q,
    }
    if snapshots:
        out["snapshots"] = {str(k): v for k, v in snapshots.items()}
    return out


def _trapped_lifetime_task(args):
    """从受困态出发，固定温度 BAOAB，定期零温淬火检测是否回到 BCC。"""
    N = int(args["N"])
    seed = int(args["seed"])
    T = float(args["T"])
    dt = float(args["dt"])
    gamma = float(args.get("gamma", 1.0))
    nsteps = int(args["nsteps"])
    check_every = int(args.get("check_every", 200))
    ctx = get_ctx(N, args.get("kcut_fac", 4.0))
    L = ctx["L"]
    rng = np.random.default_rng(seed + 900000)
    frac0 = np.asarray(args["frac0"], dtype=float) % 1.0
    pos = frac0 * L
    vel = rng.normal(scale=math.sqrt(T), size=(N, 3))
    _, grad = ewald_energy_grad(pos, ctx)
    force = -grad
    c1 = math.exp(-gamma * dt)
    c2_fac = math.sqrt(max(1.0 - c1 * c1, 0.0))
    bcc_E = float(args["bcc_energy_per_ion"])
    escape_step = None
    escape_energy = None
    checked = []
    for step in range(1, nsteps + 1):
        vel = vel + 0.5 * dt * force
        pos = (pos + 0.5 * dt * vel) % L
        vel = c1 * vel + c2_fac * math.sqrt(T) * rng.normal(size=(N, 3))
        pos = (pos + 0.5 * dt * vel) % L
        _, grad = ewald_energy_grad(pos, ctx)
        force = -grad
        vel = vel + 0.5 * dt * force
        if step % check_every == 0:
            fr_now = (pos / L) % 1.0
            _, E_check, _ = quench(fr_now, N, args.get("kcut_fac", 4.0), maxiter=120)
            checked.append({"step": int(step), "quench_energy_per_ion": float(E_check)})
            if abs(E_check - bcc_E) < ENERGY_TOL:
                escape_step = int(step)
                escape_energy = float(E_check)
                break
    return {
        "N": int(N),
        "seed_initial": int(args["seed_initial"]),
        "run_seed": int(seed),
        "T": T,
        "dt": dt,
        "nsteps_max": int(nsteps),
        "escape_step": escape_step,
        "escape_time": None if escape_step is None else float(escape_step * dt),
        "escape_energy_per_ion": escape_energy,
        "n_checks": len(checked),
        "checked": checked,
    }


def _temp_scan_task(args):
    """从理想 BCC 出发，在固定 T 下等温弛豫并测 Voronoi 四叉占比与势能。"""
    N = int(args["N"])
    T = float(args["T"])
    dt = float(args["dt"])
    gamma = float(args.get("gamma", 1.0))
    nsteps = int(args["nsteps"])
    seed = int(args["seed"])
    ctx = get_ctx(N, args.get("kcut_fac", 4.0))
    L = ctx["L"]
    rng = np.random.default_rng(seed)
    frac0, _ = make_lattice("BCC", int(round((N / 2.0) ** (1.0 / 3.0))))
    frac0 = (frac0 + rng.normal(scale=0.003, size=frac0.shape)) % 1.0
    pos = frac0 * L
    vel = rng.normal(scale=math.sqrt(T), size=(N, 3))
    _, grad = ewald_energy_grad(pos, ctx)
    force = -grad
    c1 = math.exp(-gamma * dt)
    c2_fac = math.sqrt(max(1.0 - c1 * c1, 0.0))
    E_hist = []
    K_hist = []
    msd_half = []
    pos_mid = None
    for step in range(1, nsteps + 1):
        vel = vel + 0.5 * dt * force
        pos = pos + 0.5 * dt * vel
        vel = c1 * vel + c2_fac * math.sqrt(T) * rng.normal(size=(N, 3))
        pos = pos + 0.5 * dt * vel
        E_tmp, grad = ewald_energy_grad(pos, ctx)
        force = -grad
        vel = vel + 0.5 * dt * force
        if step == nsteps // 2:
            pos_mid = pos.copy()
        if step > nsteps // 2:
            E_phys = (E_tmp - math.pi * N * N / (2.0 * ctx["V"] * ctx["alpha"] ** 2)) / N
            E_hist.append(E_phys)
            K_hist.append(0.5 * float(np.sum(vel * vel)) / (1.5 * N))
        if step in (nsteps,):
            pass
    if pos_mid is None:
        pos_mid = pos.copy()
    msd = float(np.mean(np.sum((pos - pos_mid) ** 2, axis=1)))
    fr_end = (pos / L) % 1.0
    vs_end = periodic_voronoi_stats(fr_end, L)
    return {
        "N": int(N),
        "T": T,
        "seed": int(seed),
        "mean_energy_per_ion": float(np.mean(E_hist)),
        "mean_K_temperature": float(np.mean(K_hist)),
        "msd_second_half": float(msd),
        "f4_end": float(vs_end["f4"]),
        "voronoi_end": vs_end,
        "degree_counts_end": vs_end["degree_counts"],
    }


def _hcp_energy_per_ion(eta, alpha=4.5, kcut_fac=4.0):
    """正交 4 原子 HCP 胞的 Ewald 能量（每离子），eta=c/a。"""
    a = (4.0 / (math.sqrt(3.0) * eta)) ** (1.0 / 3.0)
    Lvec = np.array([a, math.sqrt(3.0) * a, eta * a], dtype=float)
    frac = np.array([
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.5, 1.0 / 6.0, 0.5],
        [0.0, 2.0 / 3.0, 0.5],
    ], dtype=float)
    pos = frac * Lvec
    N = len(pos)
    V = float(np.prod(Lvec))
    rcut = 4.5 / alpha
    nmax = [int(math.ceil(rcut / Lvec[i])) + 1 for i in range(3)]
    shifts = []
    for nx in range(-nmax[0], nmax[0] + 1):
        for ny in range(-nmax[1], nmax[1] + 1):
            for nz in range(-nmax[2], nmax[2] + 1):
                shifts.append([nx * Lvec[0], ny * Lvec[1], nz * Lvec[2]])
    shifts = np.array(shifts, dtype=float)
    E_real = 0.0
    for i in range(N):
        for j in range(N):
            rv = shifts.copy()
            if i != j:
                rv = rv + (pos[i] - pos[j])
            r = np.linalg.norm(rv, axis=1)
            m = (r > 1e-10) & (r < rcut)
            if np.any(m):
                E_real += 0.5 * float(np.sum(erfc(alpha * r[m]) / r[m]))
    kcut = 2.0 * alpha * kcut_fac
    kxmax = int(math.ceil(kcut * Lvec[0] / (2.0 * math.pi)))
    kymax = int(math.ceil(kcut * Lvec[1] / (2.0 * math.pi)))
    kzmax = int(math.ceil(kcut * Lvec[2] / (2.0 * math.pi)))
    kx = 2.0 * math.pi / Lvec[0] * np.arange(-kxmax, kxmax + 1)
    ky = 2.0 * math.pi / Lvec[1] * np.arange(-kymax, kymax + 1)
    kz = 2.0 * math.pi / Lvec[2] * np.arange(-kzmax, kzmax + 1)
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    K = np.stack([KX.ravel(), KY.ravel(), KZ.ravel()], axis=1)
    K2 = np.sum(K * K, axis=1)
    m = (K2 > 0.0) & (K2 <= kcut * kcut)
    K = K[m]
    K2 = K2[m]
    A = np.exp(-K2 / (4.0 * alpha * alpha)) / K2
    Z = np.exp(1j * (pos @ K.T))
    S = np.sum(Z, axis=0)
    E_rec = (2.0 * math.pi / V) * float(np.sum(A * np.abs(S) ** 2))
    E_self = alpha / math.sqrt(math.pi) * N
    E = E_real + E_rec - E_self - math.pi * N * N / (2.0 * V * alpha * alpha)
    return float(E / N)


def _error_matrix_hessian(N, kind="BCC", reps=2, eps=1e-5):
    frac, L = make_lattice(kind, reps)
    N = len(frac)
    ctx = get_ctx(N)
    pos = frac * L
    dim = 3 * N
    H = np.zeros((dim, dim), dtype=float)
    for k in range(dim):
        i = k // 3
        a = k % 3
        pp = pos.copy()
        pm = pos.copy()
        pp[i, a] += eps
        pm[i, a] -= eps
        _, gp = ewald_energy_grad(pp, ctx)
        _, gm = ewald_energy_grad(pm, ctx)
        H[:, k] = ((gp - gm) / (2.0 * eps)).ravel()
    H = 0.5 * (H + H.T)
    # 投影掉三平移模
    T = np.zeros((dim, 3), dtype=float)
    for a in range(3):
        T[a::3, a] = 1.0 / math.sqrt(N)
    P = np.eye(dim) - T @ T.T
    Hp = P @ H @ P
    eig = np.linalg.eigvalsh(0.5 * (Hp + Hp.T))
    eig_sorted = np.sort(eig)
    # 投影后仍有三个数值零模，取第 4 小
    return {
        "eigenvalues_low": [float(x) for x in eig_sorted[:8]],
        "min_nonzero": float(eig_sorted[3]),
        "max_eigenvalue": float(eig_sorted[-1]),
        "n_negative_below_1e5": int(np.sum(eig_sorted < -1e-5)),
    }


def main():
    t0 = time.time()
    out = {}
    verdicts = {}

    # ---------- F1: Ewald 实现与梯度核对 ----------
    ref_alpha = {"SC": 1.7601197, "BCC": 1.7918585, "FCC": 1.7917512}
    madelung = {}
    for kind in ("SC", "BCC", "FCC"):
        frac, L = make_lattice(kind, 2)
        N_k = len(frac)
        ctx = get_ctx(N_k, 4.0)
        E = physical_energy_per_ion(frac * L, ctx)
        n = N_k / L ** 3
        r_s = (3.0 / (4.0 * math.pi * n)) ** (1.0 / 3.0)
        madelung[kind] = -2.0 * E * r_s
    mad_diff = max(abs(madelung[k] - ref_alpha[k]) for k in ref_alpha)

    # kcut 收敛
    ctx40 = get_ctx(16, 4.0)
    ctx45 = get_ctx(16, 4.5)
    frac_b, L = make_lattice("BCC", 2)
    e40 = physical_energy_per_ion(frac_b * L, ctx40)
    e45 = physical_energy_per_ion(frac_b * L, ctx45)
    kcut_drift = abs(e40 - e45)

    # 解析梯度对中心差分
    rng_g = np.random.default_rng(31415)
    pos_t = rng_g.random((8, 3)) * L
    E0, g0 = ewald_energy_grad(pos_t, ctx40)
    eps = 1e-5
    gfd = np.zeros_like(g0)
    for i in range(len(pos_t)):
        for d in range(3):
            pp = pos_t.copy()
            pm = pos_t.copy()
            pp[i, d] += eps
            pm[i, d] -= eps
            Ep, _ = ewald_energy_grad(pp, ctx40)
            Em, _ = ewald_energy_grad(pm, ctx40)
            gfd[i, d] = (Ep - Em) / (2.0 * eps)
    grad_rel = float(np.max(np.abs(g0 - gfd)) / max(np.max(np.abs(gfd)), 1e-12))
    f1 = mad_diff < 1e-5 and grad_rel < 1e-7 and kcut_drift < 1e-7
    verdicts["F1"] = bool(f1)
    out["F1_ewald"] = {
        "madelung": madelung,
        "ref": ref_alpha,
        "madelung_max_diff": float(mad_diff),
        "kcut_drift": float(kcut_drift),
        "grad_rel_error": float(grad_rel),
        "n_k_16": int(ctx40["n_k"]),
        "pass": bool(f1),
    }
    print(f"F1 Ewald: mad_diff={mad_diff:.2e}, grad_rel={grad_rel:.2e}, kcut_drift={kcut_drift:.2e} -> {f1}")

    # 理想 BCC 参考能量（N=16/54 与 N=32/64 比较用理想 N=54 外推）
    frac54_b, L54 = make_lattice("BCC", 3)
    ctx54 = get_ctx(54, 4.0)
    E_bcc54 = physical_energy_per_ion(frac54_b * L54, ctx54)
    frac16_b, L16 = make_lattice("BCC", 2)
    ctx16 = get_ctx(16, 4.0)
    E_bcc16 = physical_energy_per_ion(frac16_b * L16, ctx16)
    v_bcc54 = periodic_voronoi_stats(frac54_b, L54)
    v_bcc16 = periodic_voronoi_stats(frac16_b, L16)
    out["references"] = {
        "E_BCC_N16": float(E_bcc16),
        "E_BCC_N54": float(E_bcc54),
        "Voronoi_BCC_N16": v_bcc16,
        "Voronoi_BCC_N54": v_bcc54,
        "alpha_N16": ctx16["alpha"],
        "alpha_N54": ctx54["alpha"],
    }

    # ---------- F2: N=54 零温局部淬火 ----------
    tasks54 = [(54, sd, 4.0) for sd in range(12)]
    with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 1)) as ex:
        res54 = list(ex.map(_quench_task, tasks54))
    succ54 = []
    fail54 = []
    for r in res54:
        gap = r["energy_per_ion"] - E_bcc54
        r["gap"] = float(gap)
        if abs(gap) < ENERGY_TOL:
            succ54.append(r)
        else:
            fail54.append(r)
    failed_vor54 = []
    for r in fail54:
        vs = periodic_voronoi_stats(r["frac"], L54)
        failed_vor54.append({
            "seed": r["seed"],
            "gap": r["gap"],
            "voronoi": vs,
        })
    f2 = (
        4 <= len(succ54) <= 11
        and all(v["gap"] > 0.005 for v in failed_vor54)
        and all(v["voronoi"]["signature_clusters"] > 1 for v in failed_vor54)
    )
    verdicts["F2"] = bool(f2)
    out["F2_N54"] = {
        "n_total": 12,
        "n_success": len(succ54),
        "success_seeds": [r["seed"] for r in succ54],
        "failed_details": failed_vor54,
        "all_gaps": [{"seed": r["seed"], "energy_per_ion": r["energy_per_ion"], "gap": r["gap"]} for r in res54],
        "ideal_voronoi": v_bcc54,
        "pass": bool(f2),
    }
    print(f"F2 N=54 quench: {len(succ54)}/12 BCC, failed={len(fail54)} -> {f2}")

    # ---------- F3: N=32,64 非公度立方盒 ----------
    incomm = {}
    f3_list = []
    for N_in in (32, 64):
        ctx_in = get_ctx(N_in, 4.0)
        tasks = [(N_in, sd, 4.0) for sd in range(6)]
        with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 1)) as ex:
            rs = list(ex.map(_quench_task, tasks))
        for r in rs:
            r["gap_to_ideal_bcc"] = r["energy_per_ion"] - E_bcc54
        emin = min(r["energy_per_ion"] for r in rs)
        best = min(rs, key=lambda r: r["energy_per_ion"])
        vbest = periodic_voronoi_stats(best["frac"], ctx_in["L"])
        all_vs = []
        for r in sorted(rs, key=lambda x: x["energy_per_ion"]):
            vs = periodic_voronoi_stats(r["frac"], ctx_in["L"])
            all_vs.append({
                "seed": r["seed"],
                "energy_per_ion": r["energy_per_ion"],
                "gap_to_ideal_bcc": r["gap_to_ideal_bcc"],
                "voronoi": vs,
            })
        nonideal = (
            vbest["degree_counts"].get("4", 0) < vbest["n_vertices"]
            or vbest["signature_clusters"] > 1
        )
        f3_list.append(emin - E_bcc54 > 1e-5 and nonideal)
        incomm[str(N_in)] = {
            "n_total": 6,
            "min_energy_per_ion": float(emin),
            "min_gap_to_ideal_bcc": float(emin - E_bcc54),
            "best_seed": int(best["seed"]),
            "best_voronoi": vbest,
            "all": all_vs,
        }
    f3 = all(f3_list)
    verdicts["F3"] = bool(f3)
    out["F3_incommensurate"] = {"N32": incomm["32"], "N64": incomm["64"], "pass": bool(f3)}
    print(f"F3 incommensurate gaps: N32={incomm['32']['min_gap_to_ideal_bcc']:.2e}, N64={incomm['64']['min_gap_to_ideal_bcc']:.2e} -> {f3}")

    # ---------- F4: Langevin 协议核对 ----------
    # 用 N=16 在 T=0.02 下对三档 dt 做固定温度等温检查，从理想 BCC 出发（同一初始与速度种子）
    dt_list = [0.0025, 0.005, 0.01]
    total_time = 24.0
    tasks = []
    for j, dt in enumerate(dt_list):
        nsteps = int(round(total_time / dt))
        for rep in range(20):
            tasks.append({
                "kind": "from_bcc",
                "N": 16,
                "seed": 88000 + 100 * j + rep,
                "dt": dt,
                "gamma": 1.0,
                "T_start": 0.02,
                "T_end": 0.02,
                "nsteps": nsteps,
            })
    with ProcessPoolExecutor(max_workers=min(18, os.cpu_count() or 1)) as ex:
        r4_all = list(ex.map(_langevin_run_task, tasks))
    r4 = []
    for dt in dt_list:
        rr = [x for x in r4_all if abs(x["dt"] - dt) < 1e-15]
        r4.append({
            "dt": dt,
            "mean_K_temperature": float(np.mean([x["mean_K_temperature"] for x in rr])),
            "mean_T_pot": float(np.mean([x["mean_T_pot"] for x in rr])),
            "n_replicas": len(rr),
        })
    kt_errs = [abs(x["mean_K_temperature"] - 0.02) / 0.02 for x in r4]
    epots = {str(x["dt"]): x["mean_T_pot"] for x in r4}
    epot_drift = abs(epots["0.0025"] - epots["0.005"])
    f4 = all(e < 0.02 for e in kt_errs) and epot_drift < 2e-3
    verdicts["F4"] = bool(f4)
    out["F4_protocol"] = {
        "T": 0.02,
        "dt_list": dt_list,
        "n_replicas_per_dt": 20,
        "total_time": total_time,
        "nsteps_per_dt": {str(dt): int(round(total_time / dt)) for dt in dt_list},
        "mean_K_temperature": [x["mean_K_temperature"] for x in r4],
        "rel_err_kinetic_T": kt_errs,
        "mean_potential_per_ion": epots,
        "epot_drift_dt0025_005": float(epot_drift),
        "pass": bool(f4),
    }
    print(f"F4 Langevin: kt_err={kt_errs}, epot_drift={epot_drift:.2e} -> {f4}")

    # ---------- F5: N=16 慢冷 vs 快冷 ----------
    reps_cool = 12
    T_hi, T_lo = 0.04, 0.001
    tasks_slow = []
    tasks_fast = []
    for sd in range(reps_cool):
        seed = 70000 + sd
        tasks_slow.append({
            "kind": "from_random", "N": 16, "seed": seed, "dt": 0.005,
            "gamma": 1.0, "T_start": T_hi, "T_end": T_lo, "nsteps": 6000,
        })
        tasks_fast.append({
            "kind": "from_random", "N": 16, "seed": seed, "dt": 0.005,
            "gamma": 1.0, "T_start": T_hi, "T_end": T_lo, "nsteps": 600,
        })
    with ProcessPoolExecutor(max_workers=min(reps_cool, os.cpu_count() or 1)) as ex:
        rslow = list(ex.map(_langevin_run_task, tasks_slow))
    with ProcessPoolExecutor(max_workers=min(reps_cool, os.cpu_count() or 1)) as ex:
        rfast = list(ex.map(_langevin_run_task, tasks_fast))
    for label, rr in (("slow", rslow), ("fast", rfast)):
        for x in rr:
            gap = x["quench_energy_per_ion"] - E_bcc16
            x["gap_to_bcc"] = float(gap)
            x["is_bcc"] = bool(abs(gap) < ENERGY_TOL)
            vs = periodic_voronoi_stats(x["quench_frac"], L16)
            x["voronoi"] = vs
    n_bcc_slow = sum(1 for x in rslow if x["is_bcc"])
    n_bcc_fast = sum(1 for x in rfast if x["is_bcc"])
    mean_slow = float(np.mean([x["quench_energy_per_ion"] for x in rslow]))
    mean_fast = float(np.mean([x["quench_energy_per_ion"] for x in rfast]))
    f5 = (n_bcc_slow > n_bcc_fast) and (n_bcc_slow >= 6) and (mean_slow < mean_fast)
    verdicts["F5"] = bool(f5)
    out["F5_cooling"] = {
        "N": 16,
        "n_replicas": reps_cool,
        "T_hi": T_hi,
        "T_lo": T_lo,
        "slow_steps": 6000,
        "fast_steps": 600,
        "slow_BCC": int(n_bcc_slow),
        "fast_BCC": int(n_bcc_fast),
        "slow_mean_quench_energy": mean_slow,
        "fast_mean_quench_energy": mean_fast,
        "slow": [{k: v for k, v in x.items() if k not in ("final_frac", "quench_frac")} for x in rslow],
        "fast": [{k: v for k, v in x.items() if k not in ("final_frac", "quench_frac")} for x in rfast],
        "pass": bool(f5),
    }
    print(f"F5 cooling: slow={n_bcc_slow}/12, fast={n_bcc_fast}/12, means={mean_slow:.5f}/{mean_fast:.5f} -> {f5}")

    # ---------- 补充诊断（不计入判据）：N=54 慢冷与快冷 ----------
    tasks_sup = []
    for sd in range(4):
        tasks_sup.append({
            "kind": "from_random", "N": 54, "seed": 50000 + sd, "dt": 0.005,
            "gamma": 1.0, "T_start": 0.03, "T_end": 0.002, "nsteps": 4000,
        })
        tasks_sup.append({
            "kind": "from_random", "N": 54, "seed": 50000 + sd, "dt": 0.005,
            "gamma": 1.0, "T_start": 0.03, "T_end": 0.002, "nsteps": 400,
        })
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as ex:
        rsup = list(ex.map(_langevin_run_task, tasks_sup))
    sup_slow = [x for x in rsup if x["nsteps"] == 4000]
    sup_fast = [x for x in rsup if x["nsteps"] == 400]
    for group in (sup_slow, sup_fast):
        for x in group:
            x["gap_to_bcc"] = float(x["quench_energy_per_ion"] - E_bcc54)
            x["is_bcc"] = bool(abs(x["gap_to_bcc"]) < ENERGY_TOL)
    out["supp_N54_cooling"] = {
        "N": 54,
        "n_replicas": 4,
        "T_hi": 0.03,
        "T_lo": 0.002,
        "slow_steps": 4000,
        "fast_steps": 400,
        "slow_BCC": int(sum(1 for x in sup_slow if x["is_bcc"])),
        "fast_BCC": int(sum(1 for x in sup_fast if x["is_bcc"])),
        "slow_gaps": [float(x["gap_to_bcc"]) for x in sup_slow],
        "fast_gaps": [float(x["gap_to_bcc"]) for x in sup_fast],
        "note": "补充诊断，不计入 F1 至 F8 判据",
    }
    print(f"SUP N=54 cooling: slow BCC={out['supp_N54_cooling']['slow_BCC']}/4, fast BCC={out['supp_N54_cooling']['fast_BCC']}/4")

    # ---------- F6: N=54 温度扫描 ----------
    T_scan = [0.003, 0.006, 0.009, 0.012, 0.02, 0.04]
    tasks = []
    for j, T in enumerate(T_scan):
        tasks.append({
            "N": 54, "T": T, "seed": 60000 + j, "dt": 0.005,
            "gamma": 1.0, "nsteps": 1600,
        })
    with ProcessPoolExecutor(max_workers=min(len(T_scan), os.cpu_count() or 1)) as ex:
        rscan = list(ex.map(_temp_scan_task, tasks))
    rscan = sorted(rscan, key=lambda x: x["T"])
    f4_vals = [x["f4_end"] for x in rscan]
    msd_vals = [x["msd_second_half"] for x in rscan]
    e_vals = [x["mean_energy_per_ion"] for x in rscan]
    T_vals = [x["T"] for x in rscan]
    # msd 交点线性插值（固态 msd<0.05，液态 msd>0.05）
    msd_threshold = 0.05
    Tm_cross = None
    for j in range(len(T_vals) - 1):
        if msd_vals[j] <= msd_threshold <= msd_vals[j + 1]:
            frac = (msd_vals[j] - msd_threshold) / (msd_vals[j] - msd_vals[j + 1])
            Tm_cross = float(T_vals[j] + frac * (T_vals[j + 1] - T_vals[j]))
            break
    low_ok = msd_vals[0] < msd_threshold and abs(rscan[0]["mean_energy_per_ion"] - E_bcc54) < 0.05
    high_ok = msd_vals[-1] > msd_threshold and (rscan[-1]["mean_energy_per_ion"] - rscan[0]["mean_energy_per_ion"]) > 0.03
    f6 = bool(low_ok and high_ok and Tm_cross is not None and T_scan[0] < Tm_cross < T_scan[-1])
    verdicts["F6"] = bool(f6)
    out["F6_temperature_scan"] = {
        "N": 54,
        "T_scan": T_scan,
        "results": rscan,
        "f4_values": f4_vals,
        "msd_values": msd_vals,
        "msd_threshold": msd_threshold,
        "mean_energy_values": e_vals,
        "Tm_msd_half_crossing": Tm_cross,
        "low_ok": bool(low_ok),
        "high_ok": bool(high_ok),
        "pass": bool(f6),
    }
    print(f"F6 T-scan: msd={['%.3f' % v for v in msd_vals]}, Tm={Tm_cross} -> {f6}")

    # ---------- F7: 受困态有限温寿命 ----------
    # 重建第 2200 号 seed 4 与 seed 7 受困态
    rng42 = np.random.default_rng(42)
    init20 = [rng42.random((16, 3)) for _ in range(20)]
    trapped_seeds = [4, 7, 8, 11]
    trapped = {}
    for sd in trapped_seeds:
        fr, Eq, _ = quench(init20[sd], 16, 4.0)
        trapped[sd] = {"frac": fr, "energy": float(Eq), "gap": float(Eq - E_bcc16)}
    # 同步受困态 gap 与第 2200 号登记值核对
    trap_gap_mean = float(np.mean([trapped[sd]["gap"] for sd in trapped_seeds]))
    gap_ref_ok = abs(trap_gap_mean - 0.015267175060822424) < 2e-4
    T_life = [0.005, 0.02, 0.04, 0.06, 0.08]
    tasks_life = []
    for T in T_life:
        for sd in trapped_seeds:
            tasks_life.append({
                "N": 16, "T": T, "seed": 100000 + sd, "seed_initial": sd,
                "frac0": trapped[sd]["frac"], "bcc_energy_per_ion": E_bcc16,
                "dt": 0.005, "gamma": 1.0, "nsteps": 3000, "check_every": 200,
            })
    with ProcessPoolExecutor(max_workers=min(18, os.cpu_count() or 1)) as ex:
        rlife = list(ex.map(_trapped_lifetime_task, tasks_life))
    by_T = {}
    for T in T_life:
        rr = [x for x in rlife if abs(x["T"] - T) < 1e-12]
        n_esc = sum(1 for x in rr if x["escape_step"] is not None)
        times = [x["escape_time"] if x["escape_time"] is not None else x["nsteps_max"] * x["dt"] for x in rr]
        by_T[str(T)] = {
            "n_replicas": len(rr),
            "n_escaped": int(n_esc),
            "escape_fraction": float(n_esc / len(rr)),
            "mean_escape_time_censored": float(np.mean(times)),
            "runs": [
                {k: v for k, v in x.items() if k != "checked"} for x in rr
            ],
        }
    low_escape_zero = by_T["0.005"]["n_escaped"] == 0
    high_half = by_T["0.04"]["escape_fraction"] >= 0.5 and by_T["0.06"]["escape_fraction"] >= 0.5 and by_T["0.08"]["escape_fraction"] >= 0.5
    means = [by_T[str(T)]["mean_escape_time_censored"] for T in T_life]
    monotone_desc = all(means[j + 1] <= means[j] + 1e-12 for j in range(len(means) - 1))
    f7 = bool(gap_ref_ok and low_escape_zero and high_half and monotone_desc)
    verdicts["F7"] = bool(f7)
    out["F7_trapped_lifetime"] = {
        "trapped_seeds": trapped_seeds,
        "trapped_gaps": {str(sd): float(trapped[sd]["gap"]) for sd in trapped_seeds},
        "trapped_gap_mean": trap_gap_mean,
        "reference_gap": 0.015267175060822424,
        "gap_ref_ok": bool(gap_ref_ok),
        "T_list": T_life,
        "by_T": by_T,
        "means_censored": means,
        "pass": bool(f7),
    }
    print(f"F7 lifetime: gap={trap_gap_mean:.6f}, escaped={[by_T[str(T)]['n_escaped'] for T in T_life]}, means={['%.2f' % m for m in means]} -> {f7}")

    # ---------- F8: 声子稳定性与 HCP 竞争者 ----------
    hess_bcc = _error_matrix_hessian(16, "BCC", 2)
    hess_fcc = _error_matrix_hessian(16, "FCC", 2)
    eta0 = math.sqrt(8.0 / 3.0)
    eta_list = [eta0 * f for f in (0.88, 0.94, 0.97, 1.0, 1.03, 1.06, 1.12)]
    hcp_scan = [{"eta": float(e), "energy_per_ion": _hcp_energy_per_ion(float(e))} for e in eta_list]
    hcp_best = min(hcp_scan, key=lambda x: x["energy_per_ion"])
    e_hcp_min = hcp_best["energy_per_ion"]
    f8 = (
        hess_bcc["min_nonzero"] > -1e-5
        and hess_fcc["min_nonzero"] > -1e-5
        and e_hcp_min > E_bcc16 + 1e-5
    )
    verdicts["F8"] = bool(f8)
    out["F8_phonon_hcp"] = {
        "BCC_hessian": hess_bcc,
        "FCC_hessian": hess_fcc,
        "HCP_scan": hcp_scan,
        "HCP_best": hcp_best,
        "E_BCC_N16": float(E_bcc16),
        "HCP_gap_to_BCC": float(e_hcp_min - E_bcc16),
        "pass": bool(f8),
    }
    print(f"F8 phonon/HCP: min_eig BCC={hess_bcc['min_nonzero']:.2e}, FCC={hess_fcc['min_nonzero']:.2e}, HCP gap={e_hcp_min-E_bcc16:.2e} -> {f8}")

    out["verdicts"] = verdicts
    out["n_pass"] = int(sum(bool(v) for v in verdicts.values()))
    out["n_total"] = len(verdicts)
    out["elapsed_sec"] = float(time.time() - t0)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2209_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"TOTAL {out['n_pass']}/{out['n_total']} elapsed={out['elapsed_sec']:.1f}s")

    # ---------- 图 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        ax = axes[0, 0]
        ax.bar(["SC", "BCC", "FCC"], [madelung["SC"], madelung["BCC"], madelung["FCC"]], color=["#888", "#2b7", "#47a"])
        ax.set_ylabel("Madelung 常数")
        ax.set_title("(a) Ewald 三晶格 Madelung 核对")
        ax = axes[0, 1]
        ax.plot(T_vals, msd_vals, "o-", color="#2b7", label="MSD")
        ax.axhline(msd_threshold, color="gray", ls="--", lw=0.8)
        ax.set_xlabel("温度 $T$")
        ax.set_ylabel("第二半段均方位移")
        ax.set_title("(b) N=54 温度扫描与熔化")
        ax.legend()
        ax = axes[1, 0]
        ax.plot([x["T"] for x in rscan], [x["mean_energy_per_ion"] for x in rscan], "s-", color="#b52")
        ax.set_xlabel("温度 $T$")
        ax.set_ylabel("势能每离子")
        ax.set_title("(c) N=54 势能随温度")
        ax = axes[1, 1]
        ax.plot(T_life, [by_T[str(T)]["escape_fraction"] for T in T_life], "o-", color="#a2a", label="逃逸比例")
        ax.set_xlabel("温度 $T$")
        ax.set_ylabel("3000 步内逃逸比例")
        ax.set_title("(d) 受困态有限温寿命")
        ax.set_ylim(-0.05, 1.05)
        ax.legend()
        plt.tight_layout()
        plt.savefig("images/p2209_finite_temperature_bcc_selection.png", dpi=160)
        plt.close()
    except Exception as exc:
        print("plot failed", exc)


if __name__ == "__main__":
    main()
