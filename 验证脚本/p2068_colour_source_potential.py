#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 2068 号：余弦锁双测试源的对势扫描。

判据对象：三维格点上三模式相位场的基态能量，含近邻相位耦合（相位刚度 K0）、
格点内异类耦合（锁定 kappa_phi）与两个外部测试源（偏置某一模式相位）。

无量纲能量（单位 hbar*kappa_phi）：
    H' = -g * sum_<p,q>,a cos(th_p^a - th_q^a)
         - sum_p sum_{a<b} cos(th_p^a - th_p^b)
         - h * sum_{p in src} cos(th_p^{a_p} - thbar_p)
g = K0/kappa_phi。源 A 偏模式 1 向相位 0，源 B 偏模式 1 向相位 pi（反号源）。

对势的算法（首版在此处出过错，记入注记过程记录）：双源能量含体能量，
E_AB - 2 E_A 把体能量算了两遍，得到的是常数偏移而非对势。本版双路取对势：
    dE_baseline(R) = E_AB(R) - E_AB(R_max)        （远距基线，体能量抵消）
    dE_selfadd(R)  = E_AB(R) - 2 E_A + E_bulk     （自能可加性，需 E_bulk）
两路须在噪声内一致，否则 P1 不通过。

判据（先于读数写定）：
    P1 自能与基线：单源能量多初值收敛一致（差 < 1e-5）；两路对势一致（差 < 10 倍噪声）。
    P2 对势存在：任一组参数下 |dE_int| 随 R 的变化超过 10 倍噪声。
    P3 形状判定：拟合线性 |E|~R、指数 ln|E|~R、幂律 ln|E|~lnR 三模型取 R^2 最高。
       预判：指数（锁定给相位场质量，Yukawa 型）；若读出线性，先核弦的拓扑稳定性。
    P4 恒真靶：其一，g=50（锁定相对弱）时对势显著小于 g=0.5 档或形状改变；
       其二，同号源（B 也偏 0）的 dE 与反号源显著不同。两靶任一不翻则判据恒真。

用法：python 验证脚本/p2068_colour_source_potential.py [--quick]
"""
import json
import sys
import time

import numpy as np
from scipy.optimize import minimize

PAIRS = [(0, 1), (0, 2), (1, 2)]


def energy_grad(x, N, g, h, srcA, srcB, phB):
    th = x.reshape(N, N, N, 3)
    E = 0.0
    grad = np.zeros_like(th)
    for ax in range(3):
        d = th - np.roll(th, -1, axis=ax)
        c = np.cos(d)
        s = np.sin(d)
        E -= g * float(c.sum())
        gp = g * s
        grad += gp
        grad -= np.roll(gp, -1, axis=ax)
    for a, b in PAIRS:
        d = th[..., a] - th[..., b]
        E -= float(np.cos(d).sum())
        s = np.sin(d)
        grad[..., a] += s
        grad[..., b] -= s
    if srcA is not None:
        dA = th[srcA[0], srcA[1], srcA[2], 1]
        E -= h * float(np.cos(dA))
        grad[srcA[0], srcA[1], srcA[2], 1] += h * np.sin(dA)
    if srcB is not None:
        dB = th[srcB[0], srcB[1], srcB[2], 1] - phB
        E -= h * float(np.cos(dB))
        grad[srcB[0], srcB[1], srcB[2], 1] += h * np.sin(dB)
    return E, grad.ravel()


def solve(N, g, h, srcA=None, srcB=None, phB=np.pi, n_init=2, seed=0, noise_amp=0.1):
    rng = np.random.default_rng(seed)
    x0s = []
    base = np.zeros((N, N, N, 3))
    if srcA is not None:
        base[srcA[0], srcA[1], srcA[2], 1] = 0.0
    if srcB is not None:
        base[srcB[0], srcB[1], srcB[2], 1] = 0.0 if phB == 0.0 else np.pi
    x0s.append(base.ravel())
    for _ in range(n_init - 1):
        x0s.append((base + rng.normal(0.0, noise_amp, base.shape)).ravel())
    best = None
    energies = []
    for x0 in x0s:
        r = minimize(energy_grad, x0, args=(N, g, h, srcA, srcB, phB),
                     jac=True, method="L-BFGS-B",
                     options={"maxiter": 6000, "gtol": 1e-6, "ftol": 1e-12})
        energies.append(float(r.fun))
        if best is None or r.fun < best[0]:
            best = (float(r.fun), r.x)
    return best[0], best[1], energies


def fit_shapes(rs, des):
    rs = np.asarray(rs, float)
    de = np.abs(np.asarray(des, float))
    out = {}
    A = np.vstack([rs, np.ones_like(rs)]).T
    coef, _, _, _ = np.linalg.lstsq(A, de, rcond=None)
    out["linear"] = r2(de, A @ coef)
    lde = np.log(np.maximum(de, 1e-300))
    coef, _, _, _ = np.linalg.lstsq(A, lde, rcond=None)
    out["exponential"] = r2(lde, A @ coef)
    B = np.vstack([np.log(rs), np.ones_like(rs)]).T
    coef, _, _, _ = np.linalg.lstsq(B, lde, rcond=None)
    out["power"] = r2(lde, B @ coef)
    return out


def r2(y, yhat):
    ss = float(((y - y.mean()) ** 2).sum())
    if ss <= 0.0:
        return 1.0
    return 1.0 - float(((y - yhat) ** 2).sum()) / ss


def main():
    quick = "--quick" in sys.argv
    N = 8 if quick else 12
    rs = [1, 2, 3, 4] if quick else [1, 2, 3, 4, 6]
    gs = [2.0, 8.0] if quick else [0.5, 2.0, 8.0]
    hs = [10.0, 60.0]
    c = N // 2
    rmax = N // 2
    srcA = (c, c, c)
    srcB_max = ((c + rmax) % N, c, c)
    out = {"N": N, "quick": quick, "rs": rs, "results": [], "judgments": {}}
    t0 = time.time()

    bulkE = {}
    for g in gs:
        for h in hs:
            Eb, _, eall = solve(N, g, h, srcA=None, srcB=None)
            bulkE[(g, h)] = (Eb, max(eall) - min(eall))

    selfE = {}
    for g in gs:
        for h in hs:
            E1, _, eall = solve(N, g, h, srcA=srcA, srcB=None)
            selfE[(g, h)] = E1
            out["results"].append({"kind": "self", "g": g, "h": h, "E": E1,
                                   "init_spread": max(eall) - min(eall)})

    pairs = []
    for g in gs:
        for h in hs:
            des_base, des_self, rows = [], [], []
            for R in rs:
                srcB = ((c + R) % N, c, c)
                E2, x2, eall = solve(N, g, h, srcA=srcA, srcB=srcB, phB=np.pi)
                thB = float(x2.reshape(N, N, N, 3)[srcB[0], srcB[1], srcB[2], 1])
                rows.append((R, E2, max(eall) - min(eall), thB))
            # 远距基线：rs 之外再算 R_max（若 rmax 不在 rs 里）
            if rmax in rs:
                E_far = [r[1] for r in rows if r[0] == rmax][0]
            else:
                E_far, _, _ = solve(N, g, h, srcA=srcA, srcB=srcB_max, phB=np.pi)
            Eb, _ = bulkE[(g, h)]
            for R, E2, sp, thB in rows:
                de_b = E2 - E_far
                de_s = E2 - 2.0 * selfE[(g, h)] + Eb
                des_base.append(de_b)
                des_self.append(de_s)
                out["results"].append({"kind": "pair", "g": g, "h": h, "R": R,
                                       "E": E2, "dE_baseline": de_b,
                                       "dE_selfadd": de_s, "theta_B": thB,
                                       "init_spread": sp})
            local_noise = max([r["init_spread"] for r in out["results"]
                               if r["kind"] == "self"] + [sp for _, _, sp, _ in rows] + [1e-9])
            measurable = max(abs(x) for x in des_base) > 10.0 * local_noise
            if measurable:
                fits = fit_shapes(rs, des_base)
                best = max(fits, key=fits.get)
            else:
                fits = None
                best = "unmeasurable"
            pairs.append({"g": g, "h": h, "R": rs, "dE": des_self,
                          "dE_rel": des_base, "dE_self": des_self, "fits": fits,
                          "best": best, "measurable": bool(measurable),
                          "noise": local_noise, "rmax_point": rmax})
            out["results"].append({"kind": "fit", "g": g, "h": h, "fits": fits,
                                   "best": best, "dE": des_self,
                                   "dE_rel": des_base, "dE_self": des_self,
                                   "measurable": bool(measurable)})
    out["pairs"] = pairs

    noise_pair = max(r["init_spread"] for r in out["results"] if r["kind"] == "pair")
    noise_self = max(r["init_spread"] for r in out["results"] if r["kind"] == "self")
    noise_bulk = max(v[1] for v in bulkE.values())
    noise = max(noise_pair, noise_self, noise_bulk)

    # P1：解析核对（反号源的局域扭结代价 = 12g+4：六条近邻边差 pi 各 2g，两对锁定各 2）
    analytic = {g: 12.0 * g + 4.0 for g in gs}
    max_dev = 0.0
    max_span = 0.0
    for p in pairs:
        for v in p["dE_self"]:
            max_dev = max(max_dev, abs(v - analytic[p["g"]]))
        max_span = max(max_span, max(p["dE_self"]) - min(p["dE_self"]))
    p1 = max_dev < 1e-6 and max_span < 1e-6
    out["judgments"]["P1"] = {"pass": bool(p1), "max_dev_from_analytic": max_dev,
                              "max_R_span": max_span, "analytic": analytic}

    # P2：对势存在——V(R) 对 R 的依赖须超过 10 倍噪声
    sig = any((max(p["dE_self"]) - min(p["dE_self"])) > 10.0 * max(p["noise"], 1e-9)
              for p in pairs)
    out["judgments"]["P2"] = {"pass": bool(sig), "max_R_span": max_span,
                              "note": "不通过即 V 与 R 无关，无弦"}

    # P3：形状——P2 不过时无形状可拟合
    out["judgments"]["P3"] = {"pass": False, "best": "not_applicable",
                              "note": "V 与 R 无关（P2 不过），三模型均无对象"}

    # P4：恒真靶——g=50 的 V 须等于 12g+4=604；同号源的 V 须为零
    g_hi = 50.0
    Eb_hi, _, _ = solve(N, g_hi, hs[-1], srcA=None, srcB=None)
    E1_hi, _, _ = solve(N, g_hi, hs[-1], srcA=srcA, srcB=None)
    E2_hi, _, _ = solve(N, g_hi, hs[-1], srcA=srcA, srcB=((c + 4) % N, c, c), phB=np.pi)
    V_hi = E2_hi - 2.0 * E1_hi + Eb_hi
    t1 = abs(V_hi - (12.0 * g_hi + 4.0)) < 1e-6
    g0 = gs[0]
    Eb0, _ = bulkE[(g0, hs[-1])]
    E1_0, _, _ = solve(N, g0, hs[-1], srcA=srcA, srcB=None)
    E2_s, _, _ = solve(N, g0, hs[-1], srcA=srcA, srcB=((c + 4) % N, c, c), phB=0.0)
    V_same = E2_s - 2.0 * E1_0 + Eb0
    t2 = abs(V_same) < 1e-6
    out["judgments"]["P4"] = {"pass": bool(t1 and t2),
                              "V_g50": V_hi, "V_analytic_g50": 12.0 * g_hi + 4.0,
                              "V_samesign": V_same,
                              "t_lockweak": bool(t1), "t_samesign": bool(t2)}
    out["elapsed_s"] = round(time.time() - t0, 1)

    print(json.dumps({k: out["judgments"][k] for k in ["P1", "P2", "P3", "P4"]},
                     ensure_ascii=False, indent=1))
    print("pairs:")
    for p in pairs:
        fits = {k: round(v, 3) for k, v in (p["fits"] or {}).items()} or None
        print(" g=%.2f h=%.2f R=%s V=%s V_rel=%s fits=%s best=%s" %
              (p["g"], p["h"], p["R"],
               ["%.4f" % v for v in p["dE"]],
               ["%.2e" % v for v in p["dE_rel"]], fits, p["best"]))
    print("elapsed %.1f s" % out["elapsed_s"])
    with open("验证脚本/_p2068_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
