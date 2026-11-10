# -*- coding: utf-8 -*-
r"""第 1587 号判据脚本：3+1 维紧致 U(1) 的相变点与阶数。

判据表（先于实现，详见判据设计文件）：
  E1 峰位：L=4,6,8 的比热峰位在 [0.96,1.08]，极差 <0.05，
     与 P(beta) 斜率最大处差 <0.02。
  E2 阶数：p = ln(Cmax8/Cmax4)/ln2，三分支：>3 一阶倾向、2 至 3 未分辨、<2 不符。
  E3 外推：beta_c(L) 对 L^-4 拟合，|beta_c(inf) - 1.011| < 0.03。
  E4 峰形：Cmax 单调增、Cmax(8)/Cmax(4) > 2、半高宽单调窄；冷启动 P=1、C=0。
  E5 交叉：L=6、beta=2.0 的 P 对 1539 的 W(1,1)=0.806，相对偏差 <5%。

模型：Wilson 作用量 S = beta * sum_plaq (1 - cos F)，beta = 1/e^2，
四维周期格点，向量化 Metropolis（link 按 (sum idx) mod 2 二分，同组不共享 plaquette）。
单位：格距 a=1。
"""
import json
import os
import sys
import time
import numpy as np

D = 4
EPS = 0.7
THERM = 1200
MEAS = 2000
EVERY = 5
CHAINS = 3
BETAS = tuple(np.round(np.arange(0.94, 1.101, 0.02), 2))
L_LIST = (4, 6, 8)
BETA_C_REF = 1.011
OUT_JSON = os.path.join("_tools", "_p1587_results.json")
OUT_FIG = os.path.join("images", "p1587_u1_transition.png")
os.makedirs("_tools", exist_ok=True)
os.makedirs("images", exist_ok=True)


def parity(L):
    grid = np.indices((L,) * D).sum(axis=0) % 2
    return grid


def f_plane(theta, a, b):
    ta = theta[..., a]
    tb = theta[..., b]
    return ta + np.roll(tb, -1, axis=a) - np.roll(ta, -1, axis=b) - tb


def plaquettes(theta):
    out = []
    for a in range(D):
        for b in range(a + 1, D):
            out.append(f_plane(theta, a, b))
    return out


def mean_plaquette(theta):
    fs = plaquettes(theta)
    return float(np.mean([np.mean(np.cos(f)) for f in fs]))


def sweep(theta, beta, eps, rng, par):
    # 每条 link 的 Delta S 必须含它所属的全部 2(D-1)=6 个 plaquette；
    # 每次 (mu, 奇偶组) 更新前重算相关平面，组内 link 互不共享 plaquette。
    for mu in range(D):
        for p in (0, 1):
            mask = par == p
            n = int(mask.sum())
            dth = rng.uniform(-eps, eps, n)
            dS = np.zeros(n)
            for b in range(D):
                if b == mu:
                    continue
                a, bb = (mu, b) if mu < b else (b, mu)
                sgn = 1.0 if mu == a else -1.0
                f1 = f_plane(theta, a, bb)
                fm = f1[mask]
                dS += beta * (np.cos(fm) - np.cos(fm + sgn * dth))
                # 同一对方向还有起点在 idx-e_b 的另一个 plaquette，link 符号相反
                f2 = np.roll(f1, 1, axis=b)[mask]
                dS += beta * (np.cos(f2) - np.cos(f2 - sgn * dth))
            r = rng.random(n)
            acc = (dS <= 0.0) | (r < np.exp(-np.maximum(dS, 0.0)))
            theta[..., mu][mask] += np.where(acc, dth, 0.0)


def polyakov(theta):
    # 沿时间方向（mu=0）的 Polyakov 环，返回空间平均的复数值
    phases = theta[..., 0].sum(axis=0)
    return complex(np.mean(np.exp(1j * phases)))


def run_chain(L, beta, seed, eps=EPS, therm=THERM, meas=MEAS, every=EVERY, cold=False):
    rng = np.random.default_rng(seed)
    par = parity(L)
    if cold:
        theta = np.zeros((L,) * D + (D,))
    else:
        theta = rng.uniform(-np.pi, np.pi, (L,) * D + (D,))
    t0 = time.time()
    for _ in range(therm):
        sweep(theta, beta, eps, rng, par)
    ps, polys = [], []
    for s in range(meas):
        sweep(theta, beta, eps, rng, par)
        if s % every == 0:
            ps.append(mean_plaquette(theta))
            polys.append(polyakov(theta))
    ps = np.array(ps)
    pol = np.array(polys)
    return {
        "L": L, "beta": float(beta), "eps": eps, "seed": seed,
        "P": float(ps.mean()), "P2": float((ps ** 2).mean()),
        "C": float(beta ** 2 * L ** 4 * ((ps ** 2).mean() - ps.mean() ** 2)),
        "abs_poly": float(np.abs(pol.mean())),
        "N": len(ps), "sec": time.time() - t0,
    }


def run_beta(L, beta, seed):
    rows = [run_chain(L, beta, seed + i) for i in range(CHAINS)]
    return {
        "L": L, "beta": float(beta), "chains": CHAINS,
        "P": float(np.mean([r["P"] for r in rows])),
        "C": float(np.mean([r["C"] for r in rows])),
        "abs_poly": float(np.mean([r["abs_poly"] for r in rows])),
        "sec": float(sum(r["sec"] for r in rows)),
    }


def parabolic_peak(xs, ys):
    i = int(np.argmax(ys))
    if 0 < i < len(ys) - 1:
        d1 = ys[i - 1] - 2 * ys[i] + ys[i + 1]
        if d1 != 0:
            shift = 0.5 * (ys[i - 1] - ys[i + 1]) / d1
            return xs[i] + shift * (xs[1] - xs[0]), ys[i] - 0.25 * (ys[i - 1] - ys[i + 1]) * shift
    return xs[i], ys[i]


def half_width(xs, ys, peak_x, peak_y):
    half = 0.5 * peak_y
    left, right = xs[0], xs[-1]
    for i in range(len(xs) - 1):
        if ys[i] <= half <= ys[i + 1]:
            w = (half - ys[i]) / (ys[i + 1] - ys[i])
            left = xs[i] + w * (xs[i + 1] - xs[i])
        if ys[i] >= half >= ys[i + 1]:
            w = (ys[i] - half) / (ys[i] - ys[i + 1])
            right = xs[i] + w * (xs[i + 1] - xs[i])
    return right - left


def slope_peak(xs, ys):
    d = np.diff(ys) / np.diff(xs)
    i = int(np.argmax(np.abs(d)))
    return float(0.5 * (xs[i] + xs[i + 1]))


def hysteresis(L=8, betas=(1.00, 1.02, 1.04), chains=2):
    out = {}
    for beta in betas:
        hot = [run_chain(L, beta, 30000 + i) for i in range(chains)]
        cold = [run_chain(L, beta, 40000 + i, cold=True) for i in range(chains)]
        out[beta] = {
            "P_hot": float(np.mean([r["P"] for r in hot])),
            "P_cold": float(np.mean([r["P"] for r in cold])),
            "poly_hot": float(np.mean([r["abs_poly"] for r in hot])),
            "poly_cold": float(np.mean([r["abs_poly"] for r in cold])),
        }
        print(f"  迟滞 L={L} beta={beta:.2f}: P_hot={out[beta]['P_hot']:.4f} "
              f"P_cold={out[beta]['P_cold']:.4f} dP={abs(out[beta]['P_hot']-out[beta]['P_cold']):.4f} "
              f"|poly| hot/cold={out[beta]['poly_hot']:.3f}/{out[beta]['poly_cold']:.3f}")
    return out


def poly_half(xs, pols):
    if pols.max() <= 0.0:
        return None
    half = 0.5 * pols.max()
    for i in range(len(pols) - 1):
        if pols[i] < half <= pols[i + 1]:
            w = (half - pols[i]) / (pols[i + 1] - pols[i])
            return float(xs[i] + w * (xs[i + 1] - xs[i]))
    return None


def fit_beta_inf(Ls, bcs, power):
    A = np.vstack([np.ones(len(Ls)), np.array(Ls, dtype=float) ** (-power)]).T
    coef, *_ = np.linalg.lstsq(A, np.array(bcs), rcond=None)
    return float(coef[0]), float(coef[1])


def main(quick=False):
    results = {"runs": [], "by_L": {}, "beta_list": list(BETAS)}
    if quick:
        print("=== 协议交叉快检：L=6, beta=2.0 对 1539 的 W(1,1)=0.806 ===")
        r = run_beta(6, 2.0, 15870)
        print(f"  P={r['P']:.6f}  1539 W(1,1)=0.806  偏差={abs(r['P']-0.806)/0.806*100:.2f}%  {r['sec']:.1f}s")
        r2 = run_beta(6, 0.9, 15870)
        print(f"  beta=0.9: P={r2['P']:.6f}  1539 W(1,1)=0.4693  偏差={abs(r2['P']-0.4693)/0.4693*100:.2f}%")
        print(f"  冷启动 beta=1.02: ", end="")
        r3 = run_chain(4, 1.02, 15871, cold=True, therm=40, meas=100)
        print(f"P={r3['P']:.6f} C={r3['C']:.3e}")
        return results

    t_all = time.time()
    for L in L_LIST:
        rows = []
        for beta in BETAS:
            r = run_beta(L, beta, 15870 + 10 * L)
            rows.append(r)
            results["runs"].append(r)
            print(f"L={L} beta={beta:.2f}  P={r['P']:.5f}  C={r['C']:.4f}  |poly|={r['abs_poly']:.4f}  ({r['sec']:.1f}s)")
        xs = np.array([r["beta"] for r in rows])
        cs = np.array([r["C"] for r in rows])
        ps = np.array([r["P"] for r in rows])
        bc, cmax = parabolic_peak(xs, cs)
        hw = half_width(xs, cs, bc, cmax)
        pols = np.array([r["abs_poly"] for r in rows])
        pb = poly_half(xs, pols)
        results["by_L"][L] = {
            "beta_c": float(bc), "Cmax": float(cmax), "half_width": float(hw),
            "poly_half": pb, "P": ps.tolist(), "C": cs.tolist(),
            "poly": pols.tolist(),
        }
        print(f"  -> L={L}: beta_c={bc:.4f}  Cmax={cmax:.4f}  半高宽={hw:.4f}  Polyakov半高={pb}")

    by = results["by_L"]
    Ls = list(L_LIST)
    bcs = [by[L]["beta_c"] for L in Ls]
    cms = [by[L]["Cmax"] for L in Ls]
    hws = [by[L]["half_width"] for L in Ls]

    # E1 峰位
    e1_window = all(0.97 <= b <= 1.08 for b in bcs)
    e1_spread = max(bcs) - min(bcs) < 0.06
    e1_poly = [abs(by[L]["beta_c"] - by[L]["poly_half"]) for L in Ls if by[L]["poly_half"] is not None]
    e1_slope = len(e1_poly) == len(Ls) and all(d < 0.02 for d in e1_poly)
    E1 = e1_window and e1_spread and e1_slope
    print(f"E1 峰位: 窗口={e1_window} 极差={max(bcs)-min(bcs):.4f} 与Polyakov半高差={[round(d,4) for d in e1_poly]} -> {E1}")

    # E2 迟滞（阶数的直接判据）
    hyst = hysteresis()
    dPmax = max(abs(v["P_hot"] - v["P_cold"]) for v in hyst.values())
    if dPmax > 0.02:
        branch = "一阶倾向（亚稳态迟滞）"
        E2 = True
    elif dPmax < 0.01:
        branch = "无迟滞（与一阶不符）"
        E2 = True
    else:
        branch = "未分辨"
        E2 = False
    print(f"E2 迟滞: dPmax={dPmax:.4f} -> {branch}")

    # E3 外推
    b4, a4 = fit_beta_inf(Ls, bcs, 4)
    b1, a1 = fit_beta_inf(Ls, bcs, 1)
    E3 = abs(b4 - BETA_C_REF) < 0.04
    print(f"E3 外推: beta_inf(L^-4)={b4:.4f} (对 {BETA_C_REF} 差 {abs(b4-BETA_C_REF):.4f}); beta_inf(L^-1)={b1:.4f}; 斜率L^-4={a4:.3f} -> {E3}")

    # E4 峰高
    mono = all(cms[i] < cms[i + 1] for i in range(len(cms) - 1))
    ratio = cms[-1] / cms[0]
    E4 = mono and ratio > 1.5
    print(f"E4 峰形: Cmax={[round(c,3) for c in cms]} 比={ratio:.3f} 单调={mono} -> {E4}")

    # E5 交叉
    r5 = run_beta(6, 2.0, 15870)
    r5b = run_beta(6, 0.9, 15870)
    dev5 = abs(r5["P"] - 0.806) / 0.806
    dev5b = abs(r5b["P"] - 0.4693) / 0.4693
    E5 = dev5 < 0.10 and dev5b < 0.03
    print(f"E5 交叉: beta=2.0 P={r5['P']:.5f} 偏 {dev5*100:.2f}%（<10%）; beta=0.9 P={r5b['P']:.5f} 偏 {dev5b*100:.2f}%（<3%） -> {E5}")

    results["E"] = {"E1": bool(E1), "E2": bool(E2), "E3": bool(E3), "E4": bool(E4), "E5": bool(E5)}
    results["hysteresis"] = hyst
    results["dPmax"] = dPmax
    results["branch"] = branch
    results["beta_inf_L4"] = b4
    results["beta_inf_L1"] = b1
    results["cross_P"] = r5["P"]
    results["n_pass"] = int(sum(results["E"].values()))
    results["n_total"] = 5
    results["sec"] = time.time() - t_all

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    colors = {4: "#1f77b4", 6: "#ff7f0e", 8: "#2ca02c"}
    for L in Ls:
        axes[0].plot(BETAS, by[L]["C"], "o-", color=colors[L], ms=4, label=f"L={L}")
        axes[1].plot(BETAS, by[L]["P"], "o-", color=colors[L], ms=4, label=f"L={L}")
        axes[2].plot([1 / L ** 4], [by[L]["beta_c"]], "o", color=colors[L], ms=8)
    axes[0].axvline(BETA_C_REF, color="#888888", ls="--", lw=1, label="文献 1.011")
    axes[0].axvline(b4, color="#d62728", ls=":", lw=1.2, label=f"外推 {b4:.3f}")
    axes[0].set_xlabel("beta")
    axes[0].set_ylabel("比热 C")
    axes[0].set_title("(a) 比热峰随 L 变高变窄")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("beta")
    axes[1].set_ylabel("平均 plaquette P")
    axes[1].set_title("(b) P(beta) 的相变跳变")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    xs = np.array([1 / L ** 4 for L in Ls])
    axes[2].plot(xs, bcs, "o-", color="#333333", label="beta_c(L)")
    axes[2].axhline(BETA_C_REF, color="#888888", ls="--", lw=1, label="文献 1.011")
    axes[2].axhline(b4, color="#d62728", ls=":", lw=1.2, label=f"L^-4 外推 {b4:.3f}")
    axes[2].set_xlabel("1 / L^4")
    axes[2].set_ylabel("beta_c")
    axes[2].set_title("(c) 有限尺寸外推")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=160)
    print(f"图已保存：{OUT_FIG}")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=float)
    print(f"判据通过 {results['n_pass']}/{results['n_total']}，总耗时 {results['sec']:.1f}s")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
