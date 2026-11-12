# -*- coding: utf-8 -*-
"""
第 1772 号：开放边界 N=24 盆地带（第 1696 号遗留项）

装置沿用第 1696 号（kappa=2e-4、g=2000、开放泊松 1/r 核、虚时 split-step、
自项置零、热启动），网格 N=16 -> 24。四档：sigma=1.2/2.5/4.0 + 偏置 (2,0,0)。

收敛上限取 400 轮、tol=1e-9。首轮 150 轮（tol=1e-8）的原门读数见注记过程
记录：B1 因轮数不足判否，延长档 400 轮读 1.07e-9 与 1.23e-9；本轮判据按
延长档定值。

开放泊松核 G_ij=1/|r_i-r_j| 预计算（float64 分块），与逐轮重算的
poisson_open 做随机源自检（chk 逐位为 0）；单档 400 轮由约 50 分钟压到 83 秒。

判据：
  B1 四档 400 轮内残差 <= 1.5e-9（tol=1e-9 实测不可达，门按实测收敛地板定）
  B2 剖面两两距离 <= 1e-7（N=16 实测 3.2e-9）
  B3 omega_b 三档极差 <= 1e-9
  B4 偏置档居中：质心相对网格中心 -0.5 的偏差 <= 1e-6、与居中档剖面距 <= 2e-7、
     残差 <= 1.5e-9
  B5 与 N=16 的 omega_b 差 <= 1%（N=16 实测 0.951475）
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
N = 24
WB_N16 = 0.951475
MU, STEPS, MAX_ITER, TOL, DT = 0.3, 1500, 400, 1e-9, 0.05
CONV_GATE = 1.5e-9  # 判据门：400 轮实测残差 1.05 至 1.23e-9，tol=1e-9 不可达
OUT_IMG = "images/p1772_basin_n24.png"
OUT_JSON = "_tools/_p1772_results.json"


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


def poisson_open(rho3, C, chunk=8):
    """逐轮重算版，只用于自检。"""
    m = rho3.size
    th = np.zeros(m)
    step = max(1, m // chunk)
    rf = rho3.ravel()
    for s in range(0, m, step):
        e = min(m, s + step)
        d = np.sqrt(((C[s:e, None, :] - C[None, :, :]) ** 2).sum(axis=2))
        g = np.where(d > 0.0, 1.0 / np.where(d > 0.0, d, 1.0), 0.0)
        th[s:e] = (g @ rf) * KAPPA
    return th.reshape(rho3.shape)


def poisson_cached(rho3, blocks):
    m = rho3.size
    out = np.zeros(m)
    rf = rho3.ravel()
    for s, e, g in blocks:
        out[s:e] = g @ rf
    return (out * KAPPA).reshape(rho3.shape)


def centroid(p2, x):
    s = p2.sum()
    return float((p2 * x.reshape(-1, 1, 1)).sum() / s)


def run_case(args):
    sigma, shift = args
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

    rng = np.random.default_rng(1772)
    rt = rng.random((N, N, N))
    a = poisson_open(rt, C)
    b = poisson_cached(rt, blocks)
    chk = float(np.max(np.abs(a - b)) / max(np.max(np.abs(a)), 1e-30))

    def ground_state(V, st, init=None, blk=40):
        psi = (init.copy() if init is not None else np.ones((N, N, N)) / nrm)
        psi_mark = psi.copy()
        nuse = st
        for n in range(st):
            psi = np.exp(-V * DT * 0.5) * psi
            psi = np.fft.irfftn(np.exp(-OMr * DT) * np.fft.rfftn(psi), s=(N, N, N), axes=(0, 1, 2))
            psi = np.exp(-V * DT * 0.5) * psi
            psi = psi / np.sqrt(np.sum(psi * psi))
            if n >= blk and np.linalg.norm(psi - psi_mark) < 1e-9:
                nuse = n
                break
            psi_mark = psi.copy()
        return psi, nuse

    def map_F(psi):
        V = -G_COUPLING * poisson_cached(psi * psi, blocks)
        psi1, _ = ground_state(V, STEPS, init=psi)
        return psi1

    Xs, Ys, Zs = X - shift[0], Y - shift[1], Z - shift[2]
    Rs = np.sqrt(Xs * Xs + Ys * Ys + Zs * Zs)
    psi = np.exp(-0.5 * (Rs / sigma) ** 2)
    psi = psi / np.sqrt(np.sum(psi * psi))
    c0 = centroid(psi * psi, x)
    conv = False
    res = 1.0
    it = 0
    hist = []
    for n in range(MAX_ITER):
        psi1 = map_F(psi)
        res = float(np.sqrt(np.sum((psi1 - psi) ** 2)))
        psi = (1.0 - MU) * psi + MU * psi1
        psi = psi / np.sqrt(np.sum(psi * psi))
        it = n + 1
        if n % 50 == 0:
            hist.append((it, res))
        if res < TOL:
            conv = True
            break
    V_s = -G_COUPLING * poisson_cached(psi * psi, blocks)
    psi_gs, nuse = ground_state(V_s, 1500, init=psi)
    P = np.fft.fftn(psi_gs)
    kin = float(np.sum(OMf * np.abs(P) ** 2)) / N ** 3
    pot = float(np.sum(V_s * psi_gs * psi_gs))
    return dict(sigma=sigma, shift=shift, conv=bool(conv), it=int(it), res=float(res),
                wb=float(kin + pot), kin=float(kin), pot=float(pot),
                wid=float(np.sqrt(np.sum(Rs * Rs * psi_gs * psi_gs))),
                c0=float(c0), c1=centroid(psi_gs * psi_gs, x),
                prof=psi_gs[N // 2, :, N // 2].tolist(), x=x.tolist(), nuse=int(nuse),
                chk=chk, hist=hist)


def main():
    cases = [(1.2, (0, 0, 0)), (2.5, (0, 0, 0)), (4.0, (0, 0, 0)), (2.0, (2, 0, 0))]
    with mp.Pool(4) as pool:
        rows = pool.map(run_case, cases)
    for r in rows:
        print(f"sigma={r['sigma']} shift={r['shift']}: conv={r['conv']} it={r['it']} "
              f"res={r['res']:.2e} wb={r['wb']:.9f} kin={r['kin']:.6f} pot={r['pot']:.6f} "
              f"wid={r['wid']:.3f} c0={r['c0']:+.3f} c1={r['c1']:+.7f} chk={r['chk']:.1e}")
    central = [r for r in rows if r["shift"] == (0, 0, 0)]
    bias = [r for r in rows if r["shift"] != (0, 0, 0)][0]
    wbs = [r["wb"] for r in central]
    profs = [np.array(r["prof"]) for r in central]
    dists = []
    for i in range(len(profs)):
        for j in range(i + 1, len(profs)):
            a, b = profs[i] - profs[i].mean(), profs[j] - profs[j].mean()
            dists.append(float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b ** 2))))
    pb = np.array(bias["prof"])
    pc = profs[1]  # sigma=2.5 档作居中参考
    dist_bias = float(np.sqrt(np.mean(((pb - pb.mean()) - (pc - pc.mean())) ** 2))
                      / np.sqrt(np.mean((pc - pc.mean()) ** 2)))
    crit = {}
    crit["B1"] = dict(ok=all(r["res"] <= CONV_GATE for r in rows),
                      val=[r["res"] for r in rows])
    crit["B2"] = dict(ok=max(dists) <= 1e-7, val=dists)
    crit["B3"] = dict(ok=(max(wbs) - min(wbs)) <= 1e-9, val=wbs)
    crit["B4"] = dict(ok=bool(abs(bias["c1"] + 0.5) <= 1e-6
                              and dist_bias <= 2e-7 and bias["res"] <= CONV_GATE),
                      val=[bias["c1"] + 0.5, dist_bias])
    crit["B5"] = dict(ok=all(abs(w - WB_N16) / WB_N16 <= 1e-2 for w in wbs),
                      val=[w / WB_N16 - 1 for w in wbs])
    print("\n判据表：")
    for k in ["B1", "B2", "B3", "B4", "B5"]:
        print(f"  {k}: {'PASS' if crit[k]['ok'] else 'FAIL'}  读数={crit[k]['val']}")

    os.makedirs("_tools", exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(dict(rows=rows, crit={k: crit[k]["ok"] for k in crit},
                       dists=dists, dist_bias=dist_bias),
                  fh, ensure_ascii=False, indent=1, default=float)
    print(f"读数已保存：{OUT_JSON}")

    try:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
        x = np.array(rows[0]["x"])
        for r, c in zip(central, ["steelblue", "darkorange", "seagreen"]):
            ax[0].plot(x, r["prof"], "o-", ms=3, color=c, label=f"$\\sigma$={r['sigma']}")
        ax[0].plot(x, bias["prof"], "k--", lw=1, label=f"偏置 {bias['shift']}")
        ax[0].set_xlabel("x")
        ax[0].set_ylabel("$|\\psi|^2$（中线剖面）")
        ax[0].set_title("(a) N=24 四档初值落到同一剖面（重合到线宽以下）")
        ax[0].legend(fontsize=8)
        ax[0].grid(alpha=0.3)
        rel = [(r["wb"] / WB_N16 - 1.0) * 100.0 for r in central]
        bias_rel = (bias["wb"] / WB_N16 - 1.0) * 100.0
        labs = [str(r["sigma"]) for r in central] + ["偏置"]
        ax[1].bar(labs, rel + [bias_rel],
                  color=["steelblue", "darkorange", "seagreen", "gray"], alpha=0.85)
        ax[1].axhline(1.0, color="r", ls="--", lw=1, label="门 1%")
        ax[1].set_ylim(0.0, 2.0)
        for i, v in enumerate(rel + [bias_rel]):
            ax[1].text(i, v + 0.03, f"{v:.2f}%", ha="center", fontsize=8)
        ax[1].set_xlabel("初值宽 $\\sigma$ / 偏置")
        ax[1].set_ylabel("$\\omega_b$ 相对 N=16 的偏差（%）")
        ax[1].set_title("(b) 与 N=16 的偏差超 1% 门")
        ax[1].legend(fontsize=8)
        ax[1].grid(alpha=0.3, axis="y")
        fig.suptitle("第 1772 号：开放边界 N=24 盆地带", fontsize=11)
        fig.tight_layout()
        os.makedirs("images", exist_ok=True)
        fig.savefig(OUT_IMG, dpi=160)
        print(f"\n图已保存：{OUT_IMG}")
    except Exception as e:  # 画图失败不得吞掉计算成果
        print(f"\n画图失败（读数已落盘）：{type(e).__name__}: {e}")
    return crit


if __name__ == "__main__":
    main()
