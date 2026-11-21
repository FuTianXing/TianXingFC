# -*- coding: utf-8 -*-
r"""
第 1888 号：$N=40$ 上强耦合档的坍塌判定（$g=4000$ 与 $6000$，各 400 轮）

第 1865 号在 $N=40$、$g=2850$ 上读到宽度 8.280，比 $N=32$ 的 10.325 小 19.8%，
把 $g_c=2849$ 改判为盒依赖量。本轮问关键问题：**强耦合档是否也坍塌**？

- 若 $g=6000$ 在 $N=40$ 仍窄（3 至 4 格，与 $N=24/32$ 一致），则内禀尺度在大 $g$ 侧
  仍成立，有限盒现象只限临界区；
- 若 $g=6000$ 也坍塌，则整个「内禀尺度」结论作废，三维自撑解全部是有限盒现象。

判据：
  J1 核自检逐位一致
  J2 两档收敛（res <= 1e-4；N=40 慢模地板在 1e-5 至 1e-4）
  J3 质心在盒心（|c1 + 0.5| <= 1e-6）
  J4 各档相对 N=24 宽度的变化（报告；判归属：宽变=盒量、不变=内禀）

400 轮：第 1865 号证实宽度从第 51 轮饱和、800 轮不变，400 轮足够读数。
"""
import json
import os
import time

import numpy as np

KAPPA = 2.0e-4
GS = [4000.0, 6000.0]
N = 40
MU, STEPS, ROUNDS, TOL, DT = 0.3, 1500, 400, 1e-9, 0.05
SIGMA = 2.5
# N=24 参照宽度（第 1776 号）
WID24 = {4000.0: 6.590, 6000.0: 3.608}
OUT_JSON = "_tools/_p1888_results.json"


def main():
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

    step = max(1, m // 40)
    gc_path = "_tools/_p1888_G.npy"

    def build_G():
        G = np.lib.format.open_memmap(gc_path, mode="w+", dtype=np.float64, shape=(m, m))
        for s in range(0, m, step):
            e = min(m, s + step)
            d = np.sqrt(((C[s:e, None, :] - C[None, :, :]) ** 2).sum(axis=2))
            G[s:e] = np.where(d > 0.0, 1.0 / np.where(d > 0.0, d, 1.0), 0.0)
            del d
        G.flush()
        return G

    tb = time.time()
    if os.path.exists(gc_path):
        G = np.load(gc_path, mmap_mode="r")
        print(f"核从磁盘加载 {time.time()-tb:.0f}s", flush=True)
    else:
        build_G()
        print(f"核构建 {time.time()-tb:.0f}s, size={os.path.getsize(gc_path)/2**30:.1f} GiB",
              flush=True)
        G = np.load(gc_path, mmap_mode="r")

    # 自检（与 1865 同，1600 行块）
    rng = np.random.default_rng(1888)
    rt = rng.random(m)
    ref = np.zeros(m)
    for s in range(0, m, step):
        e = min(m, s + step)
        d = np.sqrt(((C[s:e, None, :] - C[None, :, :]) ** 2).sum(axis=2))
        ref[s:e] = (np.where(d > 0.0, 1.0 / np.where(d > 0.0, d, 1.0), 0.0) @ rt) * KAPPA
        del d
    chk = float(np.max(np.abs((G @ rt) * KAPPA - ref)) / max(np.max(np.abs(ref)), 1e-30))
    del ref, rt
    print(f"核自检相对差={chk:.2e}", flush=True)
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
    rows = []
    for g_couple in GS:
        psi = np.exp(-0.5 * (Rs / SIGMA) ** 2)
        psi = psi / np.sqrt(np.sum(psi * psi))
        res = 1.0
        for n in range(ROUNDS):
            V = -g_couple * pois(psi * psi)
            psi1, _ = gs(V, STEPS, psi)
            res = float(np.sqrt(np.sum((psi1 - psi) ** 2)))
            psi = (1.0 - MU) * psi + MU * psi1
            psi = psi / np.sqrt(np.sum(psi * psi))
            if n % 100 == 0:
                w = float(np.sqrt(np.sum((X * X + Y * Y + Z * Z) * psi * psi)))
                print(f"[g={g_couple:.0f}] it={n+1} res={res:.3e} wid={w:.3f} "
                      f"t={time.time()-t0:.0f}s", flush=True)
            if res < TOL:
                break
        V_s = -g_couple * pois(psi * psi)
        psi_gs, nuse = gs(V_s, 1500, psi)
        P = np.fft.fftn(psi_gs)
        kin = float(np.sum(OMf * np.abs(P) ** 2)) / N ** 3
        pot = float(np.sum(V_s * psi_gs * psi_gs))
        wid = float(np.sqrt(np.sum((X * X + Y * Y + Z * Z) * psi_gs * psi_gs)))
        c1 = float((psi_gs * psi_gs * X).sum() / (psi_gs * psi_gs).sum())
        rel = wid / WID24[g_couple] - 1.0
        rows.append(dict(g=g_couple, it=int(n + 1), res=float(res), wb=float(kin + pot),
                         kin=kin, pot=pot, wid=float(wid), c1=float(c1), nuse=int(nuse),
                         wid24=WID24[g_couple], rel24=float(rel)))
        print(f"g={g_couple:.0f}: wb={kin+pot:.9f} wid={wid:.3f} c1={c1:+.7f} "
              f"nuse={nuse} rel24={rel:+.2%}", flush=True)

    crit = {}
    crit["J1"] = dict(ok=chk <= 1e-12, val=chk)
    crit["J2"] = dict(ok=all(r["res"] <= 1e-4 for r in rows), val=[r["res"] for r in rows])
    crit["J3"] = dict(ok=all(abs(r["c1"] + 0.5) <= 1e-6 for r in rows),
                      val=[r["c1"] + 0.5 for r in rows])
    crit["J4"] = dict(ok=True, val=[r["rel24"] for r in rows])
    print("\n判据表：")
    for k in ["J1", "J2", "J3", "J4"]:
        print(f"  {k}: {'PASS' if crit[k]['ok'] else 'FAIL'}  读数={crit[k]['val']}")

    os.makedirs("_tools", exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(dict(rows=rows, crit={k: crit[k]["ok"] for k in crit}, chk=chk),
                  fh, ensure_ascii=False, indent=1, default=float)
    print(f"读数已保存：{OUT_JSON}")


def make_plot():
    """从已落盘 JSON 出图（不重算）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    d = json.load(open(OUT_JSON, encoding="utf-8"))
    ns = [24, 32, 40]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    w24 = {4000.0: 6.590, 6000.0: 3.608}
    w32 = {4000.0: 5.643, 6000.0: 3.598}
    for r in d["rows"]:
        g = r["g"]
        ws = [w24[g], w32[g], r["wid"]]
        ax[0].plot(ns, ws, "o-", ms=7, label="g=%d" % g)
        for n, w in zip(ns, ws):
            ax[0].annotate("%.3f" % w, (n, w), textcoords="offset points",
                           xytext=(0, 7), ha="center", fontsize=8)
    ax[0].set_xticks(ns)
    ax[0].set_xlabel("N")
    ax[0].set_ylabel(r"$\mathrm{wid}$")
    ax[0].set_title("(a) g=4000 坍塌，g=6000 三盒一致")
    ax[0].legend(fontsize=9)
    ax[0].grid(alpha=0.3)
    wb24 = {4000.0: 0.901866, 6000.0: 0.755873}
    for r in d["rows"]:
        g = r["g"]
        hs = [wb24[g], None, r["wb"]]
        ax[1].plot([24, 40], [hs[0], hs[2]], "s-", ms=7, label="g=%d" % g)
    ax[1].set_xticks(ns)
    ax[1].set_xlabel("N")
    ax[1].set_ylabel(r"$\omega_b$")
    ax[1].set_title(r"(b) $\omega_b$ 同步")
    ax[1].legend(fontsize=9)
    ax[1].grid(alpha=0.3)
    fig.suptitle("第 1888 号：$N=40$ 强耦合档的坍塌判定", fontsize=11)
    fig.tight_layout()
    os.makedirs("images", exist_ok=True)
    fig.savefig("images/p1888_gc_strong_n40.png", dpi=160)
    print("图已保存：images/p1888_gc_strong_n40.png")


if __name__ == "__main__":
    import sys
    if "--plot-only" in sys.argv:
        make_plot()
    else:
        main()
