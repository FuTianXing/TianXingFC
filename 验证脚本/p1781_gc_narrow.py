# -*- coding: utf-8 -*-
"""
第 1781 号：$g_c$ 区间收窄（$g=2400$ 与 $2700$，$N=24$ 与 $N=32$）

第 1777 号把 $g_c$ 定位到 $(2000,3000)$，判据是「同一 $g$ 下宽度随盒的走向」：
随盒增 = 盒填充侧，随盒减 = 内禀侧。本轮在区间内取两点，各在两个盒上跑，
把归属的区间从宽 1000 收紧。

初值一律放在盒对称中心 $-0.5$（第 1777 号判明位置慢模与宽度解耦，放盒心可绕开）。

判据：
  F1 四档收敛（res <= 1e-5）
  F2 四档质心在盒心（|c1 + 0.5| <= 1e-6）
  F3 两点的归属可判（每点 N=32 相对 N=24 的宽度变化率 |Delta| >= 3%）
  F4 区间收窄（新归属区间宽 <= 300，即两点分居两侧；原为 1000）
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
GS = [2400.0, 2700.0]
ROUNDS = 800
MU, STEPS, TOL, DT = 0.3, 1500, 1e-9, 0.05
SIGMA = 2.5
OUT_IMG = "images/p1781_gc_narrow.png"
OUT_JSON = "_tools/_p1781_results.json"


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
        m2 = C.shape[0]
        step = max(1, m2 // 8)
        blocks = []
        for s in range(0, m2, step):
            e = min(m2, s + step)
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

    # 初值中心放在盒对称中心 -0.5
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
                kin=kin, pot=pot, wid=wid, c1=c1, nuse=int(nuse))


def main():
    rows = []
    # N=24 两档（自建核，1.5 GiB）
    with mp.Pool(2) as pool:
        rows += pool.map(run_case, [(24, g, None) for g in GS])
    # N=32 两档（共享一份 8.6 GiB 核）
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
            rows += pool.map(run_case, [(32, g, shm.name) for g in GS])
    finally:
        shm.close()
        shm.unlink()

    rows.sort(key=lambda r: (r["g"], r["N"]))
    by = {(r["N"], r["g"]): r for r in rows}
    deltas = {}
    for g in GS:
        w24 = by[(24, g)]["wid"]
        w32 = by[(32, g)]["wid"]
        deltas[g] = w32 / w24 - 1.0
        print(f"g={g:.0f}: wid24={w24:.3f} wid32={w32:.3f} delta={deltas[g]:+.2%} "
              f"-> {'盒填充' if deltas[g] > 0 else '内禀'}")

    crit = {}
    crit["F1"] = dict(ok=all(r["res"] <= 1e-5 for r in rows), val=[r["res"] for r in rows])
    crit["F2"] = dict(ok=all(abs(r["c1"] + 0.5) <= 1e-6 for r in rows),
                      val=[r["c1"] + 0.5 for r in rows])
    crit["F3"] = dict(ok=all(abs(v) >= 0.03 for v in deltas.values()),
                      val=list(deltas.values()))
    # 归属：>0 盒填充侧，<0 内禀侧；区间按两点的并集算
    lo, hi = 2000.0, 3000.0
    for g in GS:
        if deltas[g] > 0:
            lo = max(lo, g)      # 盒填充点把下界推高
        else:
            hi = min(hi, g)      # 内禀点把上界压低
    crit["F4"] = dict(ok=bool(hi - lo <= 300.0), val=[lo, hi, hi - lo])
    print("\n判据表：")
    for k in ["F1", "F2", "F3", "F4"]:
        print(f"  {k}: {'PASS' if crit[k]['ok'] else 'FAIL'}  读数={crit[k]['val']}")

    os.makedirs("_tools", exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(dict(rows=rows, crit={k: crit[k]["ok"] for k in crit},
                       deltas={str(k): v for k, v in deltas.items()},
                       interval=[lo, hi]),
                  fh, ensure_ascii=False, indent=1, default=float)
    print(f"读数已保存：{OUT_JSON}")

    try:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
        known = {2000.0: (11.092, 14.059), 2400.0: (None, None), 2700.0: (None, None),
                 3000.0: (10.132, 8.967)}
        for N_, c, mk in [(24, "darkorange", "s"), (32, "steelblue", "o")]:
            gs_, ws_ = [], []
            for g in [2000.0, 2400.0, 2700.0, 3000.0]:
                if g in (2400.0, 2700.0):
                    ws_.append(by[(N_, g)]["wid"])
                else:
                    ws_.append(known[g][0] if N_ == 24 else known[g][1])
                gs_.append(g)
            ax[0].plot(gs_, ws_, mk + "-", color=c, label=f"N={N_}")
        ax[0].set_xlabel("g")
        ax[0].set_ylabel("wid")
        ax[0].set_title("(a) 区间内两点的宽度")
        ax[0].legend(fontsize=8)
        ax[0].grid(alpha=0.3)
        gs_all = [2000.0, 2400.0, 2700.0, 3000.0]
        d_all = [14.059 / 11.092 - 1, deltas[2400.0], deltas[2700.0], 8.967 / 10.132 - 1]
        ax[1].bar([str(int(g)) for g in gs_all], [d * 100 for d in d_all],
                  color=["gray", "steelblue", "steelblue", "gray"], alpha=0.85)
        ax[1].axhline(0.0, color="k", lw=0.8)
        ax[1].set_xlabel("g")
        ax[1].set_ylabel("N=32 相对 N=24 的宽度变化（%）")
        ax[1].set_title("(b) 正=盒填充侧，负=内禀侧")
        ax[1].grid(alpha=0.3, axis="y")
        fig.suptitle("第 1781 号：$g_c$ 区间收窄", fontsize=11)
        fig.tight_layout()
        os.makedirs("images", exist_ok=True)
        fig.savefig(OUT_IMG, dpi=160)
        print(f"\n图已保存：{OUT_IMG}")
    except Exception as e:
        print(f"\n画图失败（读数已落盘）：{type(e).__name__}: {e}")
    return crit


if __name__ == "__main__":
    main()
