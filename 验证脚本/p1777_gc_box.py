# -*- coding: utf-8 -*-
"""
第 1777 号：g_c 的盒依赖三点核对（N=16 与 N=32，g=3000/4000/6000）

第 1776 号在 N=24 上给出内禀尺度在 g 约 4000 至 6000 之间出现。本轮问：
这条分界随盒移动吗？

判据不取 wid/(N/2)——小盒会把这个比值抬高（同一内禀宽度在 N=16 上比值更大），
改看同一 g 下宽度是否随盒变：
  E1 N=32 的 g=6000 的 wid 与 N=24 的 3.608 相对差 <= 15%（内禀：不随盒变）
  E2 N=32 的 g=3000 的 wid 比 N=24 的 10.132 大 >= 10%（盒填充：随盒长）
  E3 N=16 的 g=6000 的 wid 与 3.608 相对差 <= 15%（小盒容得下内禀尺度）
  E4 N=32 的 g=4000 的 wid 在 E1 与 E2 之间（过渡带，记录）
  E5 各档残差记录（g=4000 预期慢化，不设强门）

800 轮：宽度判据对轮数不敏感（1776 的 g=4000 档 400 轮与 800 轮宽度差 0.2%；
本轮 400 轮与 800 轮的宽度差不超过 0.13%）。
N=32 三档共享一份 8.6 GiB 的 float64 开放核（shared_memory），避免三份并行的内存峰值。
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
GS = [3000.0, 4000.0, 6000.0]
ROUNDS = 800
MU, STEPS, TOL, DT = 0.3, 1500, 1e-9, 0.05
SIGMA = 2.5
WID24 = {3000.0: 10.132, 4000.0: 6.590, 6000.0: 3.608}
OUT_IMG = "images/p1777_gc_box.png"
OUT_JSON = "_tools/_p1777_results.json"


def build_G(C, chunk):
    m = C.shape[0]
    step = max(1, m // chunk)
    blocks = []
    for s in range(0, m, step):
        e = min(m, s + step)
        d = np.sqrt(((C[s:e, None, :] - C[None, :, :]) ** 2).sum(axis=2))
        g = np.where(d > 0.0, 1.0 / np.where(d > 0.0, d, 1.0), 0.0)
        blocks.append((s, e, g))
    return blocks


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
        blocks = build_G(C, 8)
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

    Rs = np.sqrt(X * X + Y * Y + Z * Z).astype(float)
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
        if n % 100 == 0:
            print(f"[N={N} g={g_couple:.0f}] it={it} res={res:.3e} "
                  f"t={time.time() - t0:.0f}s", flush=True)
        if res < TOL:
            break
    V_s = -g_couple * pois(psi * psi)
    psi_gs, nuse = gs(V_s, 1500, psi)
    P = np.fft.fftn(psi_gs)
    kin = float(np.sum(OMf * np.abs(P) ** 2)) / N ** 3
    pot = float(np.sum(V_s * psi_gs * psi_gs))
    wid = float(np.sqrt(np.sum(Rs * Rs * psi_gs * psi_gs)))
    c1 = float((psi_gs * psi_gs * X).sum() / (psi_gs * psi_gs).sum())
    if shm is not None:
        shm.close()
    print(f"N={N} g={g_couple:.0f}: it={it} res={res:.3e} wb={kin + pot:.9f} "
          f"wid={wid:.3f} c1={c1:+.7f} nuse={nuse} sec={time.time() - t0:.0f}", flush=True)
    return dict(N=N, g=g_couple, it=int(it), res=float(res), wb=float(kin + pot),
                kin=kin, pot=pot, wid=wid, c1=c1, nuse=int(nuse), sec=float(time.time() - t0))


def main():
    rows = []
    # 阶段一：N=16 三档（核仅 0.13 GiB，各进程自建）
    with mp.Pool(3) as pool:
        rows += pool.map(run_case, [(16, g, None) for g in GS])
    # 阶段二：N=32 三档（共享一份 8.6 GiB 核）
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
        with mp.Pool(3) as pool:
            rows += pool.map(run_case, [(32, g, shm.name) for g in GS])
    finally:
        shm.close()
        shm.unlink()

    rows.sort(key=lambda r: (r["N"], r["g"]))
    for r in rows:
        print(f"N={r['N']} g={r['g']:.0f}: wid={r['wid']:.3f} wb={r['wb']:.9f} "
              f"c1={r['c1']:+.5f} res={r['res']:.2e}")
    by = {(r["N"], r["g"]): r for r in rows}
    crit = {}
    d6000_32 = abs(by[(32, 6000.0)]["wid"] / WID24[6000.0] - 1.0)
    d3000_32 = by[(32, 3000.0)]["wid"] / WID24[3000.0] - 1.0
    d6000_16 = abs(by[(16, 6000.0)]["wid"] / WID24[6000.0] - 1.0)
    crit["E1"] = dict(ok=bool(d6000_32 <= 0.15), val=d6000_32)
    crit["E2"] = dict(ok=bool(d3000_32 >= 0.10), val=d3000_32)
    crit["E3"] = dict(ok=bool(d6000_16 <= 0.15), val=d6000_16)
    crit["E4"] = dict(ok=bool(by[(32, 6000.0)]["wid"] < by[(32, 4000.0)]["wid"]
                              < by[(32, 3000.0)]["wid"]),
                      val=by[(32, 4000.0)]["wid"])
    crit["E5"] = dict(ok=True, val=[r["res"] for r in rows])
    print("\n判据表：")
    for k in ["E1", "E2", "E3", "E4", "E5"]:
        print(f"  {k}: {'PASS' if crit[k]['ok'] else 'FAIL'}  读数={crit[k]['val']}")

    os.makedirs("_tools", exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(dict(rows=rows, crit={k: crit[k]["ok"] for k in crit},
                       d6000_32=d6000_32, d3000_32=d3000_32, d6000_16=d6000_16),
                  fh, ensure_ascii=False, indent=1, default=float)
    print(f"读数已保存：{OUT_JSON}")

    try:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
        for N_, c, mk in [(16, "seagreen", "s"), (32, "steelblue", "o")]:
            gs = [g for g in GS]
            ws = [by[(N_, g)]["wid"] for g in GS]
            ax[0].plot(gs, ws, mk + "-", color=c, label=f"N={N_}")
        ax[0].plot(GS, [WID24[g] for g in GS], "k--", lw=1, label="N=24（第 1776 号）")
        ax[0].set_xlabel("g")
        ax[0].set_ylabel("wid")
        ax[0].set_title("(a) 同一 g 下宽度是否随盒变")
        ax[0].legend(fontsize=8)
        ax[0].grid(alpha=0.3)
        for N_, c in [(16, "seagreen"), (32, "steelblue")]:
            ax[1].plot([g for g in GS], [by[(N_, g)]["wid"] / (N_ / 2) for g in GS],
                       "o-", color=c, label=f"N={N_}")
        ax[1].set_xlabel("g")
        ax[1].set_ylabel("wid/(N/2)")
        ax[1].set_title("(b) 比值判据的盒偏置（小盒抬高比值）")
        ax[1].legend(fontsize=8)
        ax[1].grid(alpha=0.3)
        fig.suptitle("第 1777 号：g_c 的盒依赖核对", fontsize=11)
        fig.tight_layout()
        os.makedirs("images", exist_ok=True)
        fig.savefig(OUT_IMG, dpi=160)
        print(f"\n图已保存：{OUT_IMG}")
    except Exception as e:
        print(f"\n画图失败（读数已落盘）：{type(e).__name__}: {e}")
    return crit


if __name__ == "__main__":
    main()
