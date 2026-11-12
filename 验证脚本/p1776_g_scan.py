# -*- coding: utf-8 -*-
"""
第 1776 号：自撑解的 g 扫描与有限盒性（N=24，g=1000 至 8000 六档）

第 1774 号判明 omega_b 随 N 单调趋近平凡支（g=2000 档），本轮的追问：
增大 g（向 Klein 边界 1.26e4 靠近）能否把解压出内禀尺度、抵消有限盒性。

装置与 1772/1774 同（kappa=2e-4、开放 1/r 核、虚时 split-step、sigma=2.5、
400 轮、tol=1e-9），N=24（六档并行，核内存 6 x 1.5 GiB）。

判据：
  D1 六档收敛（res <= 1e-7；g=4000 档预期临界慢化）
  D2 omega_b 随 g 严格递减（g 越大束缚越深）
  D3 宽度与盒半宽之比随 g 递减（内禀尺度随 g 出现）
  D4 g=8000 的 wid/(N/2) <= 0.85（显著小于盒）
  D5 g=8000 的 omega_b 距 1 不少于 3%（比 g=2000 的 3.3% 不浅）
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
N = 24
GS = [1000.0, 2000.0, 3000.0, 4000.0, 6000.0, 8000.0]
MU, STEPS, MAX_ITER, TOL, DT = 0.3, 1500, 800, 1e-9, 0.05
OUT_IMG = "images/p1776_g_scan.png"
OUT_JSON = "_tools/_p1776_results.json"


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


def run_case(g_couple):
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
    blocks = build_G(C)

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

    Rs = np.sqrt(X * X + Y * Y + Z * Z).astype(float)
    psi = np.exp(-0.5 * (Rs / 2.5) ** 2)
    psi = psi / np.sqrt(np.sum(psi * psi))
    res = 1.0
    it = 0
    for n in range(MAX_ITER):
        V = -g_couple * poisson_cached(psi * psi, blocks)
        psi1, _ = ground_state(V, STEPS, psi)
        res = float(np.sqrt(np.sum((psi1 - psi) ** 2)))
        psi = (1.0 - MU) * psi + MU * psi1
        psi = psi / np.sqrt(np.sum(psi * psi))
        it = n + 1
        if n % 50 == 0 or res < TOL:
            print(f"[g={g_couple:.0f}] it={it} res={res:.3e}", flush=True)
        if res < TOL:
            break
    V_s = -g_couple * poisson_cached(psi * psi, blocks)
    psi_gs, nuse = ground_state(V_s, 1500, psi)
    P = np.fft.fftn(psi_gs)
    kin = float(np.sum(OMf * np.abs(P) ** 2)) / N ** 3
    pot = float(np.sum(V_s * psi_gs * psi_gs))
    wid = float(np.sqrt(np.sum(Rs * Rs * psi_gs * psi_gs)))
    c1 = float((psi_gs * psi_gs * X).sum() / (psi_gs * psi_gs).sum())
    return dict(g=g_couple, it=int(it), res=float(res), wb=float(kin + pot), kin=kin,
                pot=pot, wid=wid, c1=c1, nuse=int(nuse))


def main():
    with mp.Pool(6) as pool:
        rows = pool.map(run_case, GS)
    rows.sort(key=lambda r: r["g"])
    for r in rows:
        print(f"g={r['g']:.0f}: it={r['it']} res={r['res']:.2e} wb={r['wb']:.9f} "
              f"kin={r['kin']:.6f} pot={r['pot']:.6f} wid={r['wid']:.3f} c1={r['c1']:+.7f}")
    wbs = [r["wb"] for r in rows]
    ratios = [r["wid"] / (N / 2.0) for r in rows]
    crit = {}
    crit["D1"] = dict(ok=all(r["res"] <= 1e-7 for r in rows), val=[r["res"] for r in rows])
    crit["D2"] = dict(ok=all(wbs[i] > wbs[i + 1] for i in range(len(wbs) - 1)), val=wbs)
    crit["D3"] = dict(ok=all(ratios[i] > ratios[i + 1] for i in range(len(ratios) - 1)),
                      val=ratios)
    crit["D4"] = dict(ok=bool(ratios[-1] <= 0.85), val=ratios[-1])
    crit["D5"] = dict(ok=bool(1.0 - wbs[-1] >= 0.03), val=1.0 - wbs[-1])
    print("\n判据表：")
    for k in ["D1", "D2", "D3", "D4", "D5"]:
        print(f"  {k}: {'PASS' if crit[k]['ok'] else 'FAIL'}  读数={crit[k]['val']}")

    os.makedirs("_tools", exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(dict(rows=rows, crit={k: crit[k]["ok"] for k in crit}, ratios=ratios),
                  fh, ensure_ascii=False, indent=1, default=float)
    print(f"读数已保存：{OUT_JSON}")

    try:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
        gs = [r["g"] for r in rows]
        ax[0].semilogx(gs, wbs, "o-", color="steelblue")
        ax[0].axhline(1.0, color="gray", ls=":", lw=1, label="平凡支 $\\omega_b=1$")
        ax[0].set_xlabel("g")
        ax[0].set_ylabel("$\\omega_b$")
        ax[0].set_title("(a) 耦合越强，束缚越深")
        ax[0].legend(fontsize=8)
        ax[0].grid(alpha=0.3)
        ax[1].semilogx(gs, ratios, "s-", color="darkorange")
        ax[1].axhline(1.0, color="gray", ls=":", lw=1)
        ax[1].set_xlabel("g")
        ax[1].set_ylabel("wid/(N/2)")
        ax[1].set_title("(b) 宽度与盒半宽之比随 g 下降")
        ax[1].grid(alpha=0.3)
        fig.suptitle("第 1776 号：N=24 的 g 扫描", fontsize=11)
        fig.tight_layout()
        os.makedirs("images", exist_ok=True)
        fig.savefig(OUT_IMG, dpi=160)
        print(f"\n图已保存：{OUT_IMG}")
    except Exception as e:
        print(f"\n画图失败（读数已落盘）：{type(e).__name__}: {e}")

    # 标记诊断：解是否落到 Klein 区（omega_b<=0）
    klein = [r["g"] for r in rows if r["wb"] <= 0.0]
    if klein:
        print(f"\n注意：以下 g 档落入 Klein 区（omega_b<=0）：{klein}")
    return crit


if __name__ == "__main__":
    main()
