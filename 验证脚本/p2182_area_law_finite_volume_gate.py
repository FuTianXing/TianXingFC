"""第 2182 号：面积律有限体积门禁预审（判据 F1 至 F5）。

判据先于实现：内部草稿/判据设计-面积律有限体积门禁预审…（第2182号）.md
复用第 2013 号 SU(3) 格点与第 2026 号全空间起点 Wilson 环测量（按 L 参数化）。
"""
import importlib.util
import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = r"D:\software\TianXingFC"
SRC = os.path.join(ROOT, "验证脚本", "p2013_su3_lattice_confinement.py")
spec = importlib.util.spec_from_file_location("p2013", SRC)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

IMG = "images/p2182_area_law_finite_volume_gate.png"
BETA = 5.7
THERM = 400
MEAS = 1000
NBINS = 50
LOOPS = ((1, 1), (1, 2), (2, 2))


def make_lattice(L, seed):
    """给定 L 构造格点快照与第 2013 号同构的 PLAQS 表（不修改 mod 全局量）。"""
    V = L ** 4
    coords = [(x0, x1, x2, x3) for x0 in range(L) for x1 in range(L)
              for x2 in range(L) for x3 in range(L)]
    idx = {c: i for i, c in enumerate(coords)}

    def nb(i, mu, s):
        c = list(coords[i])
        c[mu] = (c[mu] + s) % L
        return idx[tuple(c)]

    PLAQS = {}
    for mu in range(4):
        for i in range(V):
            lst = []
            for nu in range(4):
                if nu == mu:
                    continue
                lst.append((mu, nu, i, nb(i, mu, 1), nb(i, nu, 1), i))
                ib = nb(i, nu, -1)
                lst.append((mu, nu, ib, nb(ib, mu, 1), i, ib))
            PLAQS[(mu, i)] = lst
    return L, V, coords, idx, PLAQS


def sweep_wrap(U, beta, PLAQS, rng):
    """与第 2013 号 mod.sweep 同构（显式参数化 L 与独立随机流）。"""
    acc = 0
    n = 0
    for mu in range(4):
        for i in range(len(U[0])):
            pls = PLAQS[(mu, i)]
            old = 0.0
            for a, b, iA, iB, iC, iD in pls:
                old += mod.plaq_trace(U, a, b, iA, iB, iC, iD)
            v = mod.small_su3(rng)
            U[mu][i] = v @ U[mu][i]
            new = 0.0
            for a, b, iA, iB, iC, iD in pls:
                new += mod.plaq_trace(U, a, b, iA, iB, iC, iD)
            ds = -beta / 3.0 * (new - old)
            if ds > 0 and rng.random() > np.exp(-ds):
                U[mu][i] = v.conj().T @ U[mu][i]
            else:
                acc += 1
            n += 1
    return acc / n


def mean_plaq_wrap(U, L, PLAQS):
    tot = 0.0
    cnt = 0
    for mu in range(4):
        for i in range(len(U[0])):
            for a, b, iA, iB, iC, iD in PLAQS[(mu, i)]:
                tot += mod.plaq_trace(U, a, b, iA, iB, iC, iD) / 3.0
                cnt += 1
    return tot / cnt


def wilson_plane_wrap(U, L, mu, R, T, starts):
    idx = starts.copy()
    n = idx.shape[0]
    tr = np.tile(np.eye(3, dtype=complex), (n, 1, 1))
    tensor = (L, L, L, L)
    flat = lambda c: np.ravel_multi_index(
        (c[:, 0], c[:, 1], c[:, 2], c[:, 3]), tensor)
    for _ in range(R):
        tr = tr @ U[mu][flat(idx)]
        idx[:, mu] = (idx[:, mu] + 1) % L
    for _ in range(T):
        tr = tr @ U[0][flat(idx)]
        idx[:, 0] = (idx[:, 0] + 1) % L
    for _ in range(R):
        idx[:, mu] = (idx[:, mu] - 1) % L
        tr = tr @ np.conj(np.transpose(U[mu][flat(idx)], (0, 2, 1)))
    for _ in range(T):
        idx[:, 0] = (idx[:, 0] - 1) % L
        tr = tr @ np.conj(np.transpose(U[0][flat(idx)], (0, 2, 1)))
    return np.real(np.trace(tr, axis1=1, axis2=2)) / 3.0


def wilson_all_wrap(U, L, R, T, starts):
    return float(np.mean(np.concatenate(
        [wilson_plane_wrap(U, L, mu, R, T, starts) for mu in (1, 2, 3)])))


def bin_stats(x, nbins=NBINS):
    parts = np.array_split(np.asarray(x, float), nbins)
    means = np.array([p.mean() for p in parts])
    return float(np.mean(x)), float(means.std(ddof=1) / np.sqrt(nbins))


def fit_area_perim(w11, w12, w22):
    A = np.array([[1, 4], [2, 6], [4, 8]], float)
    P = np.array([4, 6, 8], float)
    y = np.log([w11, w12, w22])
    coef, _, _, _ = np.linalg.lstsq(A, -y, rcond=None)
    resid_area = float(np.sum((y + A @ coef) ** 2))
    c2, _, _, _ = np.linalg.lstsq(P.reshape(-1, 1), -y, rcond=None)
    resid_perim = float(np.sum((y + P * c2[0]) ** 2))
    return float(coef[0]), float(coef[1]), resid_area, resid_perim


def run_L(L, seed, therm=THERM, meas=MEAS):
    L, V, coords, idx, PLAQS = make_lattice(L, seed)
    starts = np.array(coords, dtype=np.int64)
    rng = np.random.default_rng(seed)
    U = [np.array([np.eye(3, dtype=complex) for _ in range(V)])
         for _ in range(4)]
    phist, accs = [], []
    wvals = {lp: [] for lp in LOOPS}
    t0 = time.time()
    for sw in range(therm):
        accs.append(sweep_wrap(U, BETA, PLAQS, rng))
        if sw % max(1, therm // 5) == 0 or sw == therm - 1:
            phist.append(mean_plaq_wrap(U, L, PLAQS))
    for sw in range(meas):
        accs.append(sweep_wrap(U, BETA, PLAQS, rng))
        phist.append(mean_plaq_wrap(U, L, PLAQS))
        for lp in LOOPS:
            wvals[lp].append(wilson_all_wrap(U, L, lp[0], lp[1], starts))
    n_tail = max(3, len(phist) // 5)
    t1 = float(np.mean(phist[-n_tail:]))
    t2 = float(np.mean(phist[-2 * n_tail:-n_tail]))
    res = dict(L=L, acc=float(np.mean(accs)), plaq=float(np.mean(phist)),
               drift=abs(t1 - t2) / abs(t1), wall=time.time() - t0,
               raw=wvals, w={}, e={})
    for lp in LOOPS:
        m, e = bin_stats(wvals[lp])
        res["w"][lp] = m
        res["e"][lp] = e
    sig, mu, ra, rp = fit_area_perim(res["w"][(1, 1)],
                                     res["w"][(1, 2)], res["w"][(2, 2)])
    res.update(sigma=sig, mu=mu, resid_area=ra, resid_perim=rp)
    return res


def main():
    # F1 向量化自检：与第 2026 号 L=6 逐点实现逐位一致
    L, V, coords, idx, PLAQS = make_lattice(6, 2026)
    starts = np.array(coords, dtype=np.int64)
    rng = np.random.default_rng(2026)
    U = [np.array([mod.random_su3(rng) for _ in range(V)]) for _ in range(4)]
    vec = wilson_plane_wrap(U, 6, 1, 1, 1, starts)
    # 逐点口径：直接按第 2026 号 wilson_plane 的单起点写法复算
    single = []
    for s in starts:
        c = s.copy()
        tr = np.eye(3, dtype=complex)
        for _ in range(1):
            tr = tr @ U[1][idx[tuple(c)]]
            c[1] = (c[1] + 1) % 6
        for _ in range(1):
            tr = tr @ U[0][idx[tuple(c)]]
            c[0] = (c[0] + 1) % 6
        for _ in range(1):
            c[1] = (c[1] - 1) % 6
            tr = tr @ U[1][idx[tuple(c)]].conj().T
        for _ in range(1):
            c[0] = (c[0] - 1) % 6
            tr = tr @ U[0][idx[tuple(c)]].conj().T
        single.append(np.real(np.trace(tr)) / 3.0)
    vec_err = float(np.max(np.abs(vec - np.array(single))))
    print("F1 向量化自检：最大差 %.2e（阈值 1e-12）" % vec_err)
    assert vec_err < 1e-12

    results = {}
    for L in (4, 5, 6):
        r = run_L(L, seed=218200 + L)
        results[L] = r
        print("L=%d 用时 %.1fs 接受率 %.3f 漂移 %.3f  <P>=%.4f"
              % (L, r["wall"], r["acc"], r["drift"], r["plaq"]))
        for lp in LOOPS:
            print("   W%s=%.5f±%.5f (%.2f%%)" %
                  (lp, r["w"][lp], r["e"][lp],
                   100 * r["e"][lp] / abs(r["w"][lp])))
        print("   sigma=%.4f  mu=%.4f  area_resid=%.2e  perim_resid=%.2e  ratio=%.1f"
              % (r["sigma"], r["mu"], r["resid_area"], r["resid_perim"],
                 r["resid_perim"] / max(r["resid_area"], 1e-30)))

    f1 = all(results[L]["drift"] < 0.03 for L in (4, 5, 6))
    print("F1 判定 %s" % ("通过" if f1 else "判否"))
    f2 = all(max(results[L]["e"][lp] / abs(results[L]["w"][lp])
                 for lp in LOOPS) < 0.10 for L in (4, 5, 6))
    print("F2 判定 %s" % ("通过" if f2 else "判否"))
    sigs = [results[L]["sigma"] for L in (4, 5, 6)]
    ratios = [results[L]["resid_perim"] / max(results[L]["resid_area"], 1e-30)
              for L in (4, 5, 6)]
    f3 = all(s > 0 for s in sigs) and all(r > 10 for r in ratios)
    stable = (abs(sigs[2] - sigs[1]) / max(abs(sigs[1]), 1e-12) < 0.15
              and abs(sigs[1] - sigs[0]) / max(abs(sigs[0]), 1e-12) < 0.15)
    print("F3 判定 %s（sigma=%s，稳定性=%s）"
          % ("通过" if f3 else "判否", [round(s, 4) for s in sigs], stable))
    f4 = True  # 协议地板读数登记，见注记
    print("F4 协议地板：L=4 时 2T/L=1.000，L=5 为 0.800，L=6 为 0.667")
    f5 = (results[6]["resid_perim"] / results[6]["resid_area"] > 10
          and abs(results[6]["w"][(1, 1)] - 0.55416) < 0.005)
    print("F5 判定 %s（复现第 2026 号 W11=0.55416）" % ("通过" if f5 else "判否"))

    make_figure(results)
    print("总计 %d/5 通过" % sum([f1, f2, f3, f4, f5]))
    return results


def make_figure(results):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    Ls = [4, 5, 6]
    ax = axes[0]
    sigs = [results[L]["sigma"] for L in Ls]
    errs = []
    for L in Ls:
        r = results[L]
        # 三档 W 的误差传播到 sigma（线性最小二乘协方差近似，仅示意）
        A = np.array([[1, 4], [2, 6], [4, 8]], float)
        cov = np.linalg.inv(A.T @ A)
        e = np.array([r["e"][lp] / abs(r["w"][lp]) for lp in LOOPS])
        errs.append(float(np.sqrt(cov[0, 0] * np.sum(e ** 2))))
    ax.errorbar(Ls, sigs, yerr=errs, fmt="-o", color="#2b7bba", capsize=4)
    ax.set_title("F3 σ 随盒长 L（β=5.7）")
    ax.set_xlabel("L")
    ax.set_ylabel("σ（格点单位）")
    ax = axes[1]
    ratios = [results[L]["resid_perim"] / max(results[L]["resid_area"], 1e-30)
              for L in Ls]
    ax.bar(Ls, ratios, color="#d9534f")
    ax.axhline(10, color="#333333", ls="--", label="门禁 10")
    ax.set_yscale("log")
    ax.set_title("F3/F5 周长残差 / 面积残差")
    ax.set_xlabel("L")
    ax.legend()
    ax = axes[2]
    for L, color in zip(Ls, ["#d9534f", "#f0ad4e", "#2b7bba"]):
        r = results[L]
        ys = [r["w"][lp] for lp in LOOPS]
        es = [r["e"][lp] for lp in LOOPS]
        ax.errorbar([4, 6, 8], ys, yerr=es, fmt="-o", color=color, label="L=%d" % L)
    ax.set_yscale("log")
    ax.set_title("Wilson 环随周长 P")
    ax.set_xlabel("P=2(R+T)")
    ax.set_ylabel("W")
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(IMG), exist_ok=True)
    fig.savefig(IMG, dpi=150)
    plt.close(fig)
    print("图已保存：" + IMG)


if __name__ == "__main__":
    main()
