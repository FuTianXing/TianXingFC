# -*- coding: utf-8 -*-
r"""
第 1807 号：$g_c$ 的两端夹逼（$g=2775$ 与 $2925$，$N=24$ 与 $N=32$）

第 1782 号在 $g=2850$ 读到两盒宽度一致到 $0.06\%$，零交叉 $2849$，
区间由中点线性推得 $(2775,2925)$。本轮在两端的 $g=2775$ 与 $2925$ 各测一次，
把该区间从「中点推」升为「两端夹逼」：$2775$ 的盒依赖应为正、$2925$ 应为负。

初值放盒心 $-0.5$（1781 判明位置慢模与宽度解耦，放盒心可绕开）。

判据：
  H1 四档收敛（res <= 1e-5）
  H2 四档质心在盒心（|c1 + 0.5| <= 1e-6）
  H3 两端夹逼成立：g=2775 的盒依赖 > 0 且 g=2925 < 0
  H4 由两端插值的零交叉落在 (2775,2925) 内，且与 2849 差 <= 75
"""
import json
import multiprocessing as mp
import os
import time
from multiprocessing import shared_memory

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

KAPPA = 2.0e-4
GS = [2775.0, 2925.0]
ROUNDS = 800
MU, STEPS, TOL, DT = 0.3, 1500, 1e-9, 0.05
SIGMA = 2.5
# 已知点（1777、1781、1782 的实测）
KNOWN = {2000.0: (11.092, 14.059), 2400.0: (10.789, 13.103),
         2700.0: (10.503, 11.666), 2850.0: (10.331, 10.325),
         3000.0: (10.132, 8.967)}
X_ZERO_PREV = 2849.0
OUT_IMG = "images/p1807_gc_ends.png"
OUT_JSON = "_tools/_p1807_results.json"


def run_case(args):
    N, g_couple, shm_name = args
    t0 = time.time()
    x = np.arange(N) - N // 2
    k1 = 2.0 * np.pi * np.fft.fftfreq(N)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    C = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1).astype(float)
    m = C.shape[0]
    nrm = float(N) ** 1.5
    kr = 2.0 * np.pi * np.fft.rfftfreq(N)
    KXr, KYr, KZr = np.meshgrid(k1, k1, kr, indexing="ij")
    OMr = np.sqrt(1.0 + 4.0 * (np.sin(KXr / 2.0) ** 2 + np.sin(KYr / 2.0) ** 2
                              + np.sin(KZr / 2.0) ** 2))
    KXf, KYf, KZf = np.meshgrid(k1, k1, k1, indexing="ij")
    OMf = np.sqrt(1.0 + 4.0 * (np.sin(KXf / 2.0) ** 2 + np.sin(KYf / 2.0) ** 2
                              + np.sin(KZf / 2.0) ** 2))

    shm = None
    if shm_name is None:
        step = max(1, m // 8)
        blocks = []
        for s in range(0, m, step):
            e = min(m, s + step)
            d = np.sqrt(((C[s:e, None, :] - C[None, :, :]) ** 2).sum(axis=2))
            g = np.where(d > 0.0, 1.0 / np.where(d > 0.0, d, 1.0), 0.0)
            blocks.append((s, e, g))
    else:
        shm = shared_memory.SharedMemory(name=shm_name)
        G = np.ndarray((m, m), dtype=np.float64, buffer=shm.buf)
        step = max(1, m // 32)
        blocks = [(s, min(m, s + step), G[s:min(m, s + step)]) for s in range(0, m, step)]

    def pois(rho3):
        out = np.zeros(m)
        rf = rho3.ravel()
        for s, e, g in blocks:
            out[s:e] = g @ rf
        return (out * KAPPA).reshape(rho3.shape)

    def gs(V, st, init, blk=40):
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

    Rs = np.sqrt((X + 0.5) ** 2 + Y * Y + Z * Z).astype(float)
    psi = np.exp(-0.5 * (Rs / SIGMA) ** 2)
    psi = psi / np.sqrt(np.sum(psi * psi))
    res = 1.0
    it = 0
    for n in range(ROUNDS):
        V = -g_couple * pois(psi * psi)
        psi1, _ = gs(V, STEPS, psi)
        res = float(np.sqrt(np.sum((psi1 - psi) ** 2)))
        psi = (1.0 - MU) * psi + MU * psi1
        psi = psi / np.sqrt(np.sum(psi * psi))
        it = n + 1
        if n % 200 == 0:
            c = float((psi * psi * X).sum() / (psi * psi).sum())
            print(f"[N={N} g={g_couple:.0f}] it={it} res={res:.3e} c1={c:+.4f} "
                  f"t={time.time() - t0:.0f}s", flush=True)
        if res < TOL:
            break
    V_s = -g_couple * pois(psi * psi)
    psi_gs, nuse = gs(V_s, 1500, psi)
    P = np.fft.fftn(psi_gs)
    kin = float(np.sum(OMf * np.abs(P) ** 2)) / N ** 3
    pot = float(np.sum(V_s * psi_gs * psi_gs))
    wid = float(np.sqrt(np.sum((X * X + Y * Y + Z * Z) * psi_gs * psi_gs)))
    c1 = float((psi_gs * psi_gs * X).sum() / (psi_gs * psi_gs).sum())
    if shm is not None:
        shm.close()
    print(f"N={N} g={g_couple:.0f}: it={it} res={res:.3e} wb={kin + pot:.9f} "
          f"wid={wid:.3f} c1={c1:+.7f} nuse={nuse} sec={time.time() - t0:.0f}", flush=True)
    return dict(N=N, g=g_couple, it=int(it), res=float(res), wb=float(kin + pot),
                kin=kin, pot=pot, wid=wid, c1=c1, nuse=int(nuse), sec=float(time.time() - t0))


def main():
    x = np.arange(32) - 16
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    C32 = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1).astype(float)
    t0 = time.time()
    m = C32.shape[0]
    G = np.empty((m, m), dtype=np.float64)
    step = max(1, m // 32)
    for s in range(0, m, step):
        e = min(m, s + step)
        d = np.sqrt(((C32[s:e, None, :] - C32[None, :, :]) ** 2).sum(axis=2))
        G[s:e] = np.where(d > 0.0, 1.0 / np.where(d > 0.0, d, 1.0), 0.0)
        del d
    print(f"N=32 核构建 {time.time() - t0:.0f}s", flush=True)
    shm = shared_memory.SharedMemory(create=True, size=G.nbytes)
    view = np.ndarray(G.shape, dtype=np.float64, buffer=shm.buf)
    view[:] = G
    del G
    try:
        tasks = ([(24, g, None) for g in GS] + [(32, g, shm.name) for g in GS])
        with mp.Pool(4) as pool:
            rows = pool.map(run_case, tasks)
    finally:
        shm.close()
        shm.unlink()

    by = {(r["N"], r["g"]): r for r in rows}
    deltas = {}
    for g in GS:
        deltas[g] = by[(32, g)]["wid"] / by[(24, g)]["wid"] - 1.0
        print(f"g={g:.0f}: wid24={by[(24, g)]['wid']:.3f} wid32={by[(32, g)]['wid']:.3f} "
              f"delta={deltas[g]:+.2%}")
    d_lo, d_hi = deltas[GS[0]], deltas[GS[1]]
    if abs(d_lo - d_hi) > 1e-12:
        x_zero = GS[0] + (0.0 - d_lo) * (GS[1] - GS[0]) / (d_hi - d_lo)
    else:
        x_zero = float("nan")
    print(f"两端插值零交叉：{x_zero:.0f}（1782 的中点值 {X_ZERO_PREV:.0f}）")

    crit = {}
    crit["H1"] = dict(ok=all(r["res"] <= 1e-5 for r in rows), val=[r["res"] for r in rows])
    crit["H2"] = dict(ok=all(abs(r["c1"] + 0.5) <= 1e-6 for r in rows),
                      val=[r["c1"] + 0.5 for r in rows])
    crit["H3"] = dict(ok=bool(d_lo > 0.0 and d_hi < 0.0), val=[d_lo, d_hi])
    crit["H4"] = dict(ok=bool(GS[0] < x_zero < GS[1] and abs(x_zero - X_ZERO_PREV) <= 75.0),
                      val=[x_zero, X_ZERO_PREV, abs(x_zero - X_ZERO_PREV)])
    print("\n判据表：")
    for k in ["H1", "H2", "H3", "H4"]:
        print(f"  {k}: {'PASS' if crit[k]['ok'] else 'FAIL'}  读数={crit[k]['val']}")

    os.makedirs("_tools", exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(dict(rows=rows, crit={k: crit[k]["ok"] for k in crit},
                       deltas={str(k): v for k, v in deltas.items()}, x_zero=x_zero),
                  fh, ensure_ascii=False, indent=1, default=float)
    print(f"读数已保存：{OUT_JSON}")

    try:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
        pts = [2700.0, 2775.0, 2850.0, 2925.0, 3000.0]
        w24 = [KNOWN[g][0] for g in (2700.0, 2850.0, 3000.0)]
        w32 = [KNOWN[g][1] for g in (2700.0, 2850.0, 3000.0)]
        w24 = [w24[0], by[(24, 2775.0)]["wid"], w24[1], by[(24, 2925.0)]["wid"], w24[2]]
        w32 = [w32[0], by[(32, 2775.0)]["wid"], w32[1], by[(32, 2925.0)]["wid"], w32[2]]
        ax[0].plot(pts, w24, "s-", color="darkorange", label="N=24")
        ax[0].plot(pts, w32, "o-", color="steelblue", label="N=32")
        for g in GS:
            ax[0].axvline(g, color="gray", ls=":", lw=0.8)
        ax[0].set_xlabel("g")
        ax[0].set_ylabel("wid")
        ax[0].set_title("(a) 两端点的宽度")
        ax[0].legend(fontsize=8)
        ax[0].grid(alpha=0.3)
        labs = ["2700", "2775", "2850", "2925", "3000"]
        vals = [11.666 / 10.503 - 1, d_lo, 10.325 / 10.331 - 1, d_hi, 8.967 / 10.132 - 1]
        ax[1].bar(labs, [v * 100 for v in vals],
                  color=["gray", "steelblue", "gray", "steelblue", "gray"], alpha=0.85)
        ax[1].axhline(0.0, color="k", lw=0.8)
        ax[1].set_xlabel("g")
        ax[1].set_ylabel("宽度盒依赖（%）")
        ax[1].set_title("(b) 两端夹逼，零交叉 %.0f" % x_zero)
        ax[1].grid(alpha=0.3, axis="y")
        fig.suptitle("第 1807 号：$g_c$ 的两端夹逼", fontsize=11)
        fig.tight_layout()
        os.makedirs("images", exist_ok=True)
        fig.savefig(OUT_IMG, dpi=160)
        print(f"\n图已保存：{OUT_IMG}")
    except Exception as e:
        print(f"\n画图失败（读数已落盘）：{type(e).__name__}: {e}")
    return crit


if __name__ == "__main__":
    main()
