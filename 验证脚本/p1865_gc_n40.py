# -*- coding: utf-8 -*-
r"""
第 1865 号：$g_c$ 的内禀性判定（$N=40$，$g=2850$，单点）

第 1782/1807 号把宽度判据的 $g_c$ 定到 $2849\pm1$，但所有判据都在 $N=24/32$
两个盒上，$N=16$ 在 $g\ge2400$ 装不下。**无法判 $g_c$ 是否随盒移动**。

本轮在 $N=40$（盒半宽 20）上测 $g=2850$ 单点：
- 若 wid40 与 $N=32$ 的 10.325 一致（内禀尺度 ~10.3），则 $g_c$ 是内禀量；
- 若 wid40 随盒涨到 13 至 14 格，则 $g=2850$ 仍在盒填充侧、$g_c$ 随盒上移，
  整条定位是盒量。

技术：$m=N^3=64000$，开放核 $G$ 为 $64000\times64000$ float64 = 32.8 GiB
（当前可用内存约 120 GiB，可行）。核构建分块、float64、逐源自检。

判据：
  I1 核自检（预计算核 vs 逐轮重算，随机源，逐位一致）
  I2 收敛（res <= 1e-5）
  I3 质心在盒心（|c1 + 0.5| <= 1e-6）
  I4 内禀性：|wid40/10.325 - 1| <= 0.15 -> 内禀；否则盒量（报告）
"""
import json
import os
import time

import numpy as np

KAPPA = 2.0e-4
G_COUPLE = 2850.0
N = 40
MU, STEPS, ROUNDS, TOL, DT = 0.3, 1500, 800, 1e-9, 0.05
SIGMA = 2.5
WID_N24, WID_N32 = 10.331, 10.325
OUT_JSON = "_tools/_p1865_results.json"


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
    print(f"网格就绪 m={m} t={time.time()-t0:.0f}s flops/轮={2*m*m:.2e}", flush=True)

    # 构建开放核 G（float64，约 30.5 GiB）：优先从磁盘 mmap 加载
    step = max(1, m // 40)
    gc_path = "_tools/_p1865_G.npy"
    tb = time.time()
    if os.path.exists(gc_path):
        G = np.load(gc_path, mmap_mode="r")
        print(f"核从磁盘加载 {time.time()-tb:.0f}s, shape={G.shape}", flush=True)
    else:
        G = np.lib.format.open_memmap(gc_path, mode="w+", dtype=np.float64, shape=(m, m))
        for s in range(0, m, step):
            e = min(m, s + step)
            d = np.sqrt(((C[s:e, None, :] - C[None, :, :]) ** 2).sum(axis=2))
            G[s:e] = np.where(d > 0.0, 1.0 / np.where(d > 0.0, d, 1.0), 0.0)
            del d
            if (s // step) % 10 == 0:
                print(f"  核 {s}/{m} t={time.time()-tb:.0f}s", flush=True)
        G.flush()
        print(f"核构建完成 {time.time()-tb:.0f}s, size={G.nbytes/2**30:.1f} GiB", flush=True)
        G = np.load(gc_path, mmap_mode="r")

    # 逐源自检：预计算核 vs 逐轮重算
    rng = np.random.default_rng(1865)
    rt = rng.random(m)
    ref = np.zeros(m)
    step2 = max(1, m // 40)  # 与核构建同块，避免 11.4 GiB 单块分配失败
    for s in range(0, m, step2):
        e = min(m, s + step2)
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
    psi = np.exp(-0.5 * (Rs / SIGMA) ** 2)
    psi = psi / np.sqrt(np.sum(psi * psi))
    res = 1.0
    it = 0
    t1 = time.time()
    for n in range(ROUNDS):
        V = -G_COUPLE * pois(psi * psi)
        psi1, _ = gs(V, STEPS, psi)
        res = float(np.sqrt(np.sum((psi1 - psi) ** 2)))
        psi = (1.0 - MU) * psi + MU * psi1
        psi = psi / np.sqrt(np.sum(psi * psi))
        it = n + 1
        if n % 50 == 0:
            c = float((psi * psi * X).sum() / (psi * psi).sum())
            w = float(np.sqrt(np.sum((X * X + Y * Y + Z * Z) * psi * psi)))
            print(f"it={it} res={res:.3e} wid={w:.3f} c1={c:+.4f} "
                  f"t={time.time()-t1:.0f}s", flush=True)
        if res < TOL:
            break
    V_s = -G_COUPLE * pois(psi * psi)
    psi_gs, nuse = gs(V_s, 1500, psi)
    P = np.fft.fftn(psi_gs)
    kin = float(np.sum(OMf * np.abs(P) ** 2)) / N ** 3
    pot = float(np.sum(V_s * psi_gs * psi_gs))
    wid = float(np.sqrt(np.sum((X * X + Y * Y + Z * Z) * psi_gs * psi_gs)))
    c1 = float((psi_gs * psi_gs * X).sum() / (psi_gs * psi_gs).sum())
    print(f"\nN=40 g=2850: it={it} res={res:.3e} wb={kin+pot:.9f} "
          f"kin={kin:.6f} pot={pot:.6f} wid={wid:.3f} c1={c1:+.7f} nuse={nuse} "
          f"total={time.time()-t0:.0f}s", flush=True)

    rel32 = wid / WID_N32 - 1.0
    intrinsic = abs(rel32) <= 0.15
    print(f"相对 N=32 宽度 10.325：{rel32:+.2%} -> "
          f"{'内禀尺度（gc 是内禀量）' if intrinsic else '盒量（gc 随盒上移）'}", flush=True)

    crit = dict(
        I1=dict(ok=chk <= 1e-12, val=chk),
        I2=dict(ok=bool(res <= 1e-5), val=res),
        I3=dict(ok=bool(abs(c1 + 0.5) <= 1e-6), val=c1 + 0.5),
        I4=dict(ok=bool(intrinsic), val=rel32),
    )
    print("\n判据表：")
    for k in ["I1", "I2", "I3", "I4"]:
        print(f"  {k}: {'PASS' if crit[k]['ok'] else 'FAIL'}  读数={crit[k]['val']}")

    os.makedirs("_tools", exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(dict(N=N, g=G_COUPLE, it=int(it), res=float(res), wb=float(kin + pot),
                       kin=kin, pot=pot, wid=float(wid), c1=float(c1), nuse=int(nuse),
                       chk=chk, rel32=float(rel32), intrinsic=bool(intrinsic),
                       crit={k: crit[k]["ok"] for k in crit}, sec=float(time.time() - t0)),
                  fh, ensure_ascii=False, indent=1, default=float)
    print(f"读数已保存：{OUT_JSON}")


def make_plot():
    """从已落盘 JSON 出图（不重算，N=40 单档约 1 小时）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    d = json.load(open(OUT_JSON, encoding="utf-8"))
    ns = [24, 32, 40]
    ws = [WID_N24, WID_N32, d["wid"]]
    hs = [0.950069, 0.953547, d["wb"]]  # N=24/32 的 g=2850 读自 1782/1807
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    ax[0].plot(ns, ws, "o-", color="steelblue", ms=7)
    for n, w in zip(ns, ws):
        ax[0].annotate("%.3f" % w, (n, w), textcoords="offset points", xytext=(0, 8),
                       ha="center", fontsize=9)
    ax[0].set_xticks(ns)
    ax[0].set_xlabel("N（盒边长）")
    ax[0].set_ylabel(r"$\mathrm{wid}$")
    ax[0].set_title("(a) $g=2850$ 的宽度：$N=24/32$ 平台在 $N=40$ 坍塌")
    ax[0].grid(alpha=0.3)
    ax[1].plot(ns, hs, "s-", color="darkorange", ms=7)
    for n, h in zip(ns, hs):
        ax[1].annotate("%.4f" % h, (n, h), textcoords="offset points", xytext=(0, 8),
                       ha="center", fontsize=9)
    ax[1].set_xticks(ns)
    ax[1].set_xlabel("N（盒边长）")
    ax[1].set_ylabel(r"$\omega_b$")
    ax[1].set_title(r"(b) $\omega_b$ 同步下降：束缚更深")
    ax[1].grid(alpha=0.3)
    fig.suptitle("第 1865 号：$N=40$ 判 $g_c$ 的内禀性", fontsize=11)
    fig.tight_layout()
    os.makedirs("images", exist_ok=True)
    fig.savefig("images/p1865_gc_n40.png", dpi=160)
    print("图已保存：images/p1865_gc_n40.png")


if __name__ == "__main__":
    import sys
    if "--plot-only" in sys.argv:
        make_plot()
    else:
        main()
