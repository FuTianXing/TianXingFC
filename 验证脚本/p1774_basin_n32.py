# -*- coding: utf-8 -*-
"""
第 1774 号：三维盆地带的盒漂移曲线（N=16/24/32）

第 1772 号给出 N=16 到 24 的 omega_b 漂移 +1.6081%，宽度与盒半宽同比。
本轮加 N=32 一点，判漂移的走向：趋于有限值、还是趋近平凡支 omega_b -> 1。

装置与 1772 同（kappa=2e-4、g=2000、开放 1/r 核、虚时 split-step、sigma=2.5
单档——初值宽无关已由 1696/1772 验）。三档并行，开放核预计算。

判据：
  C1 三档 omega_b 严格递增（wb16 < wb24 < wb32）
  C2 漂移递减（Delta(24-16) > Delta(32-24)，比值 <= 0.7）
  C3 wid 与盒半宽之比递减（盒填充减弱）
  C4 三点 omega_∞ + a/N + b/N^2 拟合的 omega_∞ 距 1 不超过 1%
  C5 三档残差 <= 1e-7（慢模限制，400 轮）
  C6 三档质心偏（相对网格中心 -0.5）<= 1e-5
"""
import json
import multiprocessing as mp
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

KAPPA = 2.0e-4
G_COUPLING = 2000.0
MU, STEPS, MAX_ITER, TOL, DT = 0.3, 1500, 400, 1e-9, 0.05
OUT_IMG = "images/p1774_basin_n32.png"
OUT_JSON = "_tools/_p1774_results.json"


def build_G(C, chunk=8):
    m = C.shape[0]
    step = max(1, m // chunk)
    blocks = []
    for s in range(0, m, step):
        e = min(m, s + step)
        d = np.sqrt(((C[s:e, None, :] - C[None, :, :]) ** 2).sum(axis=2))
        g = np.where(d > 0.0, 1.0 / np.where(d > 0.0, d, 1.0), 0.0)
        blocks.append((s, e, g))
    return blocks


def poisson_cached(rho3, blocks):
    m = rho3.size
    out = np.zeros(m)
    rf = rho3.ravel()
    for s, e, g in blocks:
        out[s:e] = g @ rf
    return (out * KAPPA).reshape(rho3.shape)


def run_case(N):
    sigma = 2.5
    x = np.arange(N) - N // 2
    k1 = 2.0 * np.pi * np.fft.fftfreq(N)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    C = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1).astype(float)
    nrm = float(N) ** 1.5
    kr = 2.0 * np.pi * np.fft.rfftfreq(N)
    KXr, KYr, KZr = np.meshgrid(k1, k1, kr, indexing="ij")
    OMr = np.sqrt(1.0 + 4.0 * (np.sin(KXr / 2.0) ** 2 + np.sin(KYr / 2.0) ** 2
                              + np.sin(KZr / 2.0) ** 2))
    KXf, KYf, KZf = np.meshgrid(k1, k1, k1, indexing="ij")
    OMf = np.sqrt(1.0 + 4.0 * (np.sin(KXf / 2.0) ** 2 + np.sin(KYf / 2.0) ** 2
                              + np.sin(KZf / 2.0) ** 2))
    blocks = build_G(C, chunk=32 if N >= 32 else 8)

    def ground_state(V, st, init, blk=40):
        psi = init.copy()
        mark = psi.copy()
        nuse = st
        for n in range(st):
            psi = np.exp(-V * DT * 0.5) * psi
            psi = np.fft.irfftn(np.exp(-OMr * DT) * np.fft.rfftn(psi), s=(N, N, N),
                                axes=(0, 1, 2))
            psi = np.exp(-V * DT * 0.5) * psi
            psi = psi / np.sqrt(np.sum(psi * psi))
            if n >= blk and np.linalg.norm(psi - mark) < 1e-9:
                nuse = n
                break
            mark = psi.copy()
        return psi, nuse

    def energy(psi_gs, V_s):
        P = np.fft.fftn(psi_gs)
        kin = float(np.sum(OMf * np.abs(P) ** 2)) / N ** 3
        pot = float(np.sum(V_s * psi_gs * psi_gs))
        wid = float(np.sqrt(np.sum((X * X + Y * Y + Z * Z) * psi_gs * psi_gs)))
        c1 = float((psi_gs * psi_gs * X).sum() / (psi_gs * psi_gs).sum())
        return kin, pot, wid, c1

    Rs = np.sqrt(X * X + Y * Y + Z * Z).astype(float)
    psi = np.exp(-0.5 * (Rs / sigma) ** 2)
    psi = psi / np.sqrt(np.sum(psi * psi))
    hist = []
    res = 1.0
    it = 0
    for n in range(MAX_ITER):
        V = -G_COUPLING * poisson_cached(psi * psi, blocks)
        psi1, _ = ground_state(V, STEPS, psi)
        res = float(np.sqrt(np.sum((psi1 - psi) ** 2)))
        psi = (1.0 - MU) * psi + MU * psi1
        psi = psi / np.sqrt(np.sum(psi * psi))
        it = n + 1
        if n % 50 == 0 or res < TOL:
            hist.append((it, res))
            print(f"[N={N}] it={it} res={res:.3e}", flush=True)
        if res < TOL:
            break
    V_s = -G_COUPLING * poisson_cached(psi * psi, blocks)
    psi_gs, nuse = ground_state(V_s, 1500, psi)
    kin, pot, wid, c1 = energy(psi_gs, V_s)
    return dict(N=N, it=int(it), res=float(res), wb=float(kin + pot), kin=kin, pot=pot,
                wid=wid, c1=c1, nuse=int(nuse), hist=hist)


def fit_inv(Ns, wbs):
    """omega_b = w_inf + a/N + b/N^2 三点恰定（无残差可查）。"""
    Ns = np.asarray(Ns, dtype=float)
    A = np.stack([np.ones(3), 1.0 / Ns, 1.0 / Ns ** 2], axis=1)
    coef, *_ = np.linalg.lstsq(A, np.asarray(wbs, dtype=float), rcond=None)
    pred = A @ coef
    return float(coef[0]), float(coef[1]), float(coef[2]), float(np.max(np.abs(pred - wbs)))


def main():
    Ns = [16, 24, 32]
    with mp.Pool(3) as pool:
        rows = pool.map(run_case, Ns)
    for r in rows:
        print(f"N={r['N']}: it={r['it']} res={r['res']:.2e} wb={r['wb']:.9f} "
              f"kin={r['kin']:.6f} pot={r['pot']:.6f} wid={r['wid']:.3f} "
              f"c1={r['c1']:+.7f} nuse={r['nuse']}")
    wbs = [r["wb"] for r in rows]
    wids = [r["wid"] for r in rows]
    ratios = [w / (N / 2.0) for w, N in zip(wids, Ns)]
    d1 = wbs[1] - wbs[0]
    d2 = wbs[2] - wbs[1]
    w_inf, a, b, fitres = fit_inv(Ns, wbs)
    crit = {}
    crit["C1"] = dict(ok=bool(wbs[0] < wbs[1] < wbs[2]), val=wbs)
    crit["C2"] = dict(ok=bool(d2 < d1 and d2 / d1 <= 0.7), val=[d1, d2, d2 / d1])
    crit["C3"] = dict(ok=bool(ratios[0] > ratios[1] > ratios[2]), val=ratios)
    crit["C4"] = dict(ok=bool(abs(1.0 - w_inf) <= 1e-2), val=[w_inf, a, b, fitres])
    crit["C5"] = dict(ok=all(r["res"] <= 1e-7 for r in rows), val=[r["res"] for r in rows])
    crit["C6"] = dict(ok=all(abs(r["c1"] + 0.5) <= 1e-5 for r in rows),
                      val=[r["c1"] + 0.5 for r in rows])
    print("\n判据表：")
    for k in ["C1", "C2", "C3", "C4", "C5", "C6"]:
        print(f"  {k}: {'PASS' if crit[k]['ok'] else 'FAIL'}  读数={crit[k]['val']}")

    os.makedirs("_tools", exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(dict(rows=rows, crit={k: crit[k]["ok"] for k in crit},
                       ratios=ratios, deltas=[d1, d2],
                       fit=dict(w_inf=w_inf, a=a, b=b, res=fitres)),
                  fh, ensure_ascii=False, indent=1, default=float)
    print(f"读数已保存：{OUT_JSON}")

    try:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
        ax[0].plot(Ns, wbs, "o-", color="steelblue", label=r"$\omega_b(N)$")
        u = np.linspace(1.0 / 40.0, 1.0 / 13.0, 50)
        ax[0].plot(1.0 / u, w_inf + a * u + b * u ** 2, "r--", lw=1,
                   label=r"$1/N$ 二次拟合，$\omega_\infty$=%.4f" % w_inf)
        ax[0].axhline(1.0, color="gray", ls=":", lw=1, label="平凡支 $\\omega_b=1$")
        ax[0].set_xlabel("N")
        ax[0].set_ylabel(r"$\omega_b$")
        ax[0].set_title("(a) $\\omega_b$ 随盒单调上升，趋近平凡支")
        ax[0].legend(fontsize=8)
        ax[0].grid(alpha=0.3)
        ax[1].plot(Ns, ratios, "s-", color="darkorange")
        ax[1].set_xlabel("N")
        ax[1].set_ylabel(r"$\mathrm{wid}/(N/2)$")
        ax[1].set_title("(b) 宽度与盒半宽之比递减：盒填充减弱")
        ax[1].grid(alpha=0.3)
        fig.suptitle("第 1774 号：三维盆地带 $N=16/24/32$ 盒漂移曲线", fontsize=11)
        fig.tight_layout()
        os.makedirs("images", exist_ok=True)
        fig.savefig(OUT_IMG, dpi=160)
        print(f"\n图已保存：{OUT_IMG}")
    except Exception as e:
        print(f"\n画图失败（读数已落盘）：{type(e).__name__}: {e}")
    return crit


if __name__ == "__main__":
    main()
