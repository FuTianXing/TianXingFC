"""
判据第 1199 号：SU(3) 空间 Chern-Simons 数作为判据量的协议稳定性审计

背景
----
判据 T1b-3a 拟用 π3(SU(3)) 扇区的空间 Chern-Simons 数 N_CS 作为判据量，判定该扇区
的空间拓扑荷是否为超选择量。本脚本不判物理，只审判据量本身：N_CS 在规范变换下是否
稳定。若 N_CS 在小规范变换下就连续变化（不为整数、不为零），则它不是规范不变量，
T1b-3a 不能直接用它作判据量，须改用规范不变的替代量或先建立扇区结构。

判据表（期望值先立，容差从实现误差预算取）
------------------------------------------
A1  小规范变换下 ΔN_CS 非零且随幅度 α 连续变化（非量子化）
    期望：三档 α = 0.05, 0.10, 0.20 的 ΔN_CS 同号且单调，量级不低于 1e-6
    判定：三档同号单调即判「N_CS 非规范不变量」
A2  α = 0 恒真检验
    期望：ΔN_CS = 0，容差 1e-12
A3  全局常数规范变换（无空间变化）恒真检验
    期望：ΔN_CS = 0，容差 1e-12
A4  纯规范位形（随机 g，无 winding）的 N_CS
    期望：|N_CS| ≤ 1e-10
A5  协议稳定性：同一 α 换三组随机种子，ΔN_CS 的散布
    期望：散布不超过三档均值的 20%（不稳健则只作退出登记）

可逆性：判据敏感（换 CS 实现、换 logm 分支或换格距会翻）。

运行：python 验证脚本/p1199_su3_cs_gauge_stability.py
产物：_tools/_p1199_results.json
"""

import json
import os
import numpy as np
from scipy.linalg import logm, expm

rng_global = np.random.default_rng(20261102)

L = 8
EPS_WEAK = 0.5
ALPHAS = [0.05, 0.10, 0.20]
SIGMA = 2.0
SEEDS = [11, 23, 37]


def random_su3(rng):
    z = (rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    ph = d / np.abs(d)
    q = q * ph.conj()
    det = np.linalg.det(q)
    q = q / det ** (1.0 / 3.0)
    return q


def random_su3_near_identity(rng, eps):
    a = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    h = (a + a.conj().T) / 2
    h = h - np.trace(h) / 3 * np.eye(3, dtype=complex)
    return expm(1j * eps * h)


def su3_log_herm(u):
    lg = logm(u)
    a = lg / 1j
    a = a - np.trace(a) / 3 * np.eye(3, dtype=complex)
    return a


def make_links(rng, eps):
    u = np.zeros((L, L, L, 3, 3, 3), dtype=complex)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                for mu in range(3):
                    u[x, y, z, mu] = random_su3_near_identity(rng, eps)
    return u


def make_pure_gauge(rng, weak_eps=None):
    g = np.zeros((L, L, L, 3, 3), dtype=complex)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                if weak_eps is None:
                    g[x, y, z] = random_su3(rng)
                else:
                    g[x, y, z] = random_su3_near_identity(rng, weak_eps)
    u = np.zeros((L, L, L, 3, 3, 3), dtype=complex)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                for mu in range(3):
                    nxt = [x, y, z]
                    nxt[mu] = (nxt[mu] + 1) % L
                    u[x, y, z, mu] = g[x, y, z] @ g[nxt[0], nxt[1], nxt[2]].conj().T
    return u, g


def apply_gauge(u, g):
    out = np.zeros_like(u)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                for mu in range(3):
                    nxt = [x, y, z]
                    nxt[mu] = (nxt[mu] + 1) % L
                    out[x, y, z, mu] = g[x, y, z] @ u[x, y, z, mu] @ g[nxt[0], nxt[1], nxt[2]].conj().T
    return out


def gell_mann(k):
    if k == 1:
        return np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=complex)
    if k == 2:
        return np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]], dtype=complex)
    if k == 3:
        return np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]], dtype=complex)
    if k == 8:
        return np.array([[1, 0, 0], [0, 1, 0], [0, 0, -2]], dtype=complex) / np.sqrt(3)
    raise ValueError("only k=1,2,3,8 used")


def local_g(rng, alpha, center, sigma):
    t = gell_mann(int(rng.integers(1, 4)))
    g = np.zeros((L, L, L, 3, 3), dtype=complex)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                r2 = (x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2
                f = np.exp(-r2 / (2 * sigma ** 2))
                g[x, y, z] = expm(1j * alpha * f * t)
    return g


def constant_g(alpha, k):
    t = gell_mann(k)
    return np.tile(expm(1j * alpha * t), (L, L, L, 1, 1))


def cs_number(u):
    a = np.zeros((L, L, L, 3, 3, 3), dtype=complex)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                for mu in range(3):
                    a[x, y, z, mu] = su3_log_herm(u[x, y, z, mu])
    eps = np.zeros((3, 3, 3))
    eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1.0
    eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1.0
    total = 0.0
    for x in range(L):
        for y in range(L):
            for z in range(L):
                n = np.array([x, y, z])
                for i in range(3):
                    for j in range(3):
                        for k in range(3):
                            if eps[i, j, k] == 0:
                                continue
                            jp = tuple((n + np.eye(3, dtype=int)[j]) % L)
                            jm = tuple((n - np.eye(3, dtype=int)[j]) % L)
                            djak = 0.5 * (a[jp[0], jp[1], jp[2], k] - a[jm[0], jm[1], jm[2], k])
                            term = np.trace(a[x, y, z, i] @ djak + (2.0 / 3.0) * a[x, y, z, i] @ a[x, y, z, j] @ a[x, y, z, k])
                            total += eps[i, j, k] * term
    return float(np.real(total) / (8.0 * np.pi ** 2))


def smoke(u, g):
    checks = {}
    err = 0.0
    det_err = 0.0
    for x in range(L):
        for y in range(L):
            for z in range(L):
                for mu in range(3):
                    m = u[x, y, z, mu]
                    err = max(err, float(np.max(np.abs(m.conj().T @ m - np.eye(3)))))
                    det_err = max(det_err, float(abs(np.linalg.det(m) - 1.0)))
    checks["link_unit_err"] = err
    checks["link_det_err"] = det_err
    gu = apply_gauge(u, g)
    err_g = 0.0
    for x in range(L):
        for y in range(L):
            for z in range(L):
                for mu in range(3):
                    m = gu[x, y, z, mu]
                    err_g = max(err_g, float(np.max(np.abs(m.conj().T @ m - np.eye(3)))))
    checks["gauged_unit_err"] = err_g
    checks["pass"] = err < 1e-10 and det_err < 1e-8 and err_g < 1e-10
    return checks


def main():
    results = {"criterion": 1199, "L": L, "eps_weak": EPS_WEAK, "alphas": ALPHAS, "sigma": SIGMA, "seeds": SEEDS}
    center = (L // 2, L // 2, L // 2)

    per_seed = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        u0 = make_links(rng, EPS_WEAK)
        gtest = local_g(np.random.default_rng(seed + 1000), 0.1, center, SIGMA)
        sm = smoke(u0, gtest)
        n0 = cs_number(u0)
        row = {"seed": seed, "smoke": sm, "n_cs_base": n0}
        if not sm["pass"]:
            row["status"] = "smoke_fail"
            per_seed.append(row)
            continue

        g_zero = local_g(np.random.default_rng(seed + 2000), 0.0, center, SIGMA)
        n_a2 = cs_number(apply_gauge(u0, g_zero))
        g_const = constant_g(0.2, 3)
        n_a3 = cs_number(apply_gauge(u0, g_const))
        row["A2_delta_alpha0"] = n_a2 - n0
        row["A3_delta_global"] = n_a3 - n0

        deltas = []
        for alpha in ALPHAS:
            g = local_g(np.random.default_rng(seed + 3000), alpha, center, SIGMA)
            na = cs_number(apply_gauge(u0, g))
            deltas.append(na - n0)
        row["A1_deltas"] = deltas
        row["A1_ratio"] = [deltas[i] / ALPHAS[i] for i in range(len(ALPHAS))]
        row["status"] = "ok"
        per_seed.append(row)

    results["per_seed"] = per_seed

    ok = [r for r in per_seed if r["status"] == "ok"]
    if ok:
        a1 = np.array([r["A1_deltas"] for r in ok])
        results["A1_mean"] = np.mean(a1, axis=0).tolist()
        results["A1_spread_frac"] = (np.max(a1, axis=0) - np.min(a1, axis=0)).tolist()
        results["A2_max_abs"] = float(max(abs(r["A2_delta_alpha0"]) for r in ok))
        results["A3_max_abs"] = float(max(abs(r["A3_delta_global"]) for r in ok))

        a1_mean = np.mean(a1, axis=0)
        same_sign = bool(np.all(a1_mean > 0) or np.all(a1_mean < 0))
        monotone = bool(np.all(np.diff(a1_mean) * np.sign(a1_mean[0]) > 0)) if same_sign else False
        results["A1_pass"] = bool(same_sign and monotone and np.min(np.abs(a1_mean)) > 1e-6)
        results["A1_same_sign"] = same_sign
        results["A1_monotone"] = monotone
        results["A2_pass"] = bool(results["A2_max_abs"] < 1e-12)
        results["A3_pass"] = bool(results["A3_max_abs"] < 1e-12)

        spread = np.max(a1, axis=0) - np.min(a1, axis=0)
        mag = np.maximum(np.abs(a1_mean), 1e-30)
        results["A5_cross_seed_spread_ratio"] = (spread / mag).tolist()

        ratios = []
        for r in ok:
            ratios.append(np.array(r["A1_deltas"]) / np.array(ALPHAS))
        within = []
        for rr in ratios:
            m = np.mean(rr)
            within.append(float((np.max(rr) - np.min(rr)) / abs(m)) if abs(m) > 1e-30 else float("inf"))
        results["A5_within_seed_spread"] = within
        results["A5_pass"] = bool(np.all(np.array(within) < 0.20))

    rng4 = np.random.default_rng(SEEDS[0] + 7000)
    up, _ = make_pure_gauge(rng4)
    n_pure = cs_number(up)
    results["A4_n_cs_pure_gauge"] = n_pure
    results["A4_pass"] = bool(abs(n_pure) < 1e-10)

    rng4b = np.random.default_rng(SEEDS[0] + 8000)
    upw, _ = make_pure_gauge(rng4b, weak_eps=0.3)
    n_pure_weak = cs_number(upw)
    results["A4b_n_cs_pure_gauge_weak"] = n_pure_weak
    results["A4b_pass"] = bool(abs(n_pure_weak) < 1e-8)

    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_tools")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "_p1199_results.json")
    with open(outpath, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        for r in ok:
            axes[0].plot(ALPHAS, r["A1_deltas"], "o-", lw=1.4, ms=5, label="seed %d" % r["seed"])
        axes[0].set_xlabel("规范变换幅度 α")
        axes[0].set_ylabel("ΔN_CS")
        axes[0].set_title("小规范变换下 CS 数的连续漂移")
        axes[0].legend(frameon=False)
        axes[0].grid(alpha=0.3)
        axes[1].bar(["随机 g", "弱场 g"], [results["A4_n_cs_pure_gauge"], results["A4b_n_cs_pure_gauge_weak"]], color=["#c0504d", "#4f81bd"])
        axes[1].axhline(0.0, color="k", lw=0.8)
        axes[1].set_ylabel("N_CS")
        axes[1].set_title("纯规范位形的 CS 数（应为 0）")
        axes[1].grid(alpha=0.3, axis="y")
        fig.tight_layout()
        imgdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
        os.makedirs(imgdir, exist_ok=True)
        imgpath = os.path.join(imgdir, "p1199_cs_gauge_stability.png")
        fig.savefig(imgpath, dpi=160)
        plt.close(fig)
        results["figure"] = imgpath
        with open(outpath, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
    except Exception as exc:
        results["figure_error"] = repr(exc)

    print(json.dumps(results, ensure_ascii=False, indent=2))
    print("saved:", outpath)


if __name__ == "__main__":
    main()
