# -*- coding: utf-8 -*-
"""
第 1782 号：$g_c$ 的零交叉（$g=2850$，$N=24$ 与 $N=32$）

第 1781 号把 $g_c$ 定到 $(2700,3000)$：$g=2700$ 的盒依赖 $+11.07\%$（盒填充侧）、
$g=3000$ 的 $-11.5\%$（内禀侧）。本轮在区间中点取 $g=2850$，判零交叉位置。

若两段线性，$g=2850$ 的盒依赖应为两者平均 $-0.21\%$；实测靠近零即线性成立、
零交叉在 $2850$ 附近，区间由宽 $300$ 收到宽 $150$（$\\pm75$）。

初值放盒心 $-0.5$（1781 判明位置慢模与宽度解耦，放盒心可绕开）。

判据：
  G1 两档收敛（res <= 1e-5）
  G2 两档质心在盒心（|c1 + 0.5| <= 1e-6）
  G3 线性一致：实测盒依赖与两点线性预测的差 <= 5%
  G4 区间收窄到宽 <= 150（$\\pm75$）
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
G_TARGET = 2850.0
ROUNDS = 800
MU, STEPS, TOL, DT = 0.3, 1500, 1e-9, 0.05
SIGMA = 2.5
# 已知点（1777 与 1781 的实测）
KNOWN = {2000.0: (11.092, 14.059), 2400.0: (10.789, 13.103),
         2700.0: (10.503, 11.666), 3000.0: (10.132, 8.967)}
D2700 = 11.666 / 10.503 - 1.0
D3000 = 8.967 / 10.132 - 1.0
DELTA_PRED = 0.5 * (D2700 + D3000)
OUT_IMG = "images/p1782_gc_zero.png"
OUT_JSON = "_tools/_p1782_results.json"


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
        with mp.Pool(2) as pool:
            rows = pool.map(run_case, [(24, G_TARGET, None), (32, G_TARGET, shm.name)])
    finally:
        shm.close()
        shm.unlink()

    by = {r["N"]: r for r in rows}
    w24 = by[24]["wid"]
    w32 = by[32]["wid"]
    delta = w32 / w24 - 1.0
    print(f"g=2850: wid24={w24:.3f} wid32={w32:.3f} delta={delta:+.2%} "
          f"pred={DELTA_PRED:+.2%}")
    x_zero = G_TARGET + (0.0 - delta) * 150.0 / (D3000 - delta)
    print(f"零交叉估计（2850 与 3000 插值）：{x_zero:.0f}")

    crit = {}
    crit["G1"] = dict(ok=all(r["res"] <= 1e-5 for r in rows), val=[r["res"] for r in rows])
    crit["G2"] = dict(ok=all(abs(r["c1"] + 0.5) <= 1e-6 for r in rows),
                      val=[r["c1"] + 0.5 for r in rows])
    crit["G3"] = dict(ok=bool(abs(delta - DELTA_PRED) <= 0.05),
                      val=[delta, DELTA_PRED, abs(delta - DELTA_PRED)])
    if abs(delta) <= 0.03:
        lo, hi = G_TARGET - 75.0, G_TARGET + 75.0
    elif delta > 0:
        lo, hi = G_TARGET, 3000.0
    else:
        lo, hi = 2700.0, G_TARGET
    crit["G4"] = dict(ok=bool(hi - lo <= 150.0), val=[lo, hi, hi - lo])
    print("\n判据表：")
    for k in ["G1", "G2", "G3", "G4"]:
        print(f"  {k}: {'PASS' if crit[k]['ok'] else 'FAIL'}  读数={crit[k]['val']}")

    os.makedirs("_tools", exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(dict(rows=rows, crit={k: crit[k]["ok"] for k in crit},
                       delta=delta, delta_pred=DELTA_PRED, x_zero=x_zero,
                       interval=[lo, hi]),
                  fh, ensure_ascii=False, indent=1, default=float)
    print(f"读数已保存：{OUT_JSON}")

    try:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
        pts = [2000.0, 2400.0, 2700.0, G_TARGET, 3000.0]
        w24s = [KNOWN[g][0] for g in (2000.0, 2400.0, 2700.0)] + [w24] + [KNOWN[3000.0][0]]
        w32s = [KNOWN[g][1] for g in (2000.0, 2400.0, 2700.0)] + [w32] + [KNOWN[3000.0][1]]
        ax[0].plot(pts, w24s, "s-", color="darkorange", label="N=24")
        ax[0].plot(pts, w32s, "o-", color="steelblue", label="N=32")
        ax[0].axvline(G_TARGET, color="gray", ls=":", lw=1)
        ax[0].set_xlabel("g")
        ax[0].set_ylabel("wid")
        ax[0].set_title("(a) $g=2850$ 处的宽度")
        ax[0].legend(fontsize=8)
        ax[0].grid(alpha=0.3)
        labs = ["2000", "2400", "2700", "2850", "3000"]
        vals = [14.059 / 11.092 - 1, 13.103 / 10.789 - 1, D2700, delta, D3000]
        ax[1].bar(labs, [v * 100 for v in vals],
                  color=["gray", "gray", "gray", "steelblue", "gray"], alpha=0.85)
        ax[1].axhline(0.0, color="k", lw=0.8)
        ax[1].set_xlabel("g")
        ax[1].set_ylabel("宽度盒依赖（%）")
        ax[1].set_title("(b) 零交叉约 %.0f" % x_zero)
        ax[1].grid(alpha=0.3, axis="y")
        fig.suptitle("第 1782 号：$g_c$ 的零交叉", fontsize=11)
        fig.tight_layout()
        os.makedirs("images", exist_ok=True)
        fig.savefig(OUT_IMG, dpi=160)
        print(f"\n图已保存：{OUT_IMG}")
    except Exception as e:
        print(f"\n画图失败（读数已落盘）：{type(e).__name__}: {e}")
    return crit


if __name__ == "__main__":
    main()
