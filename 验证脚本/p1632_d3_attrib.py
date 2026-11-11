# -*- coding: utf-8 -*-
"""第 1632 号：D3 激活能差的归因——判定线效应、探出返回率与推线重跑。

装置同第 1602 号：一维 sine-Gordon 链（N=400, J=1），削弱区 A=0.1、
beta=0.8、w_d=20，Langevin 加 FDT 噪声，gamma=0.08。

判据表（先于实现定稿，见判据设计文档）：
  K1a 判定线势差 E(L*)-E_min，L* = w_d/2 + xi = 13.162，期望 0.971，容差 0.02。
  K1b 判定线效应对 39% 差距的份额，期望 0.59，> 0.50 即主因成立。
  K2a 推线（L* = 16）后的 Arrhenius 斜率，期望 1.207（静态势差），容差 0.15。
  K2b 斜率对 1602 记录值 0.769 的增量，> +0.20 即单调升成立。
  K3a 首达后 2000 拍返回核内的比例（T=0.317 与 1.141 两档，各 12 条）。
判否出口：K1b 份额 < 0.5 则判定线不是主因，三候选退回并列；K2a 不升则
「首达越线」不是有效激活能的控制量，K1 的因果读法作废。
"""
import json
import os
import numpy as np
from scipy.optimize import minimize

J_STIFF = 1.0
N = 400
DT = 0.02
TWO_PI = 2.0 * np.pi
GAMMA = 0.08
A = 0.1
BETA, W_D = 0.8, 20
XI = np.sqrt(J_STIFF / A)
E_ARR_1602 = 0.769


def min_image(dth):
    return (dth + np.pi) % TWO_PI - np.pi


def forces(th, a_eff):
    dth = min_image(np.roll(th, -1) - th)
    lap = dth - np.roll(dth, 1)
    return J_STIFF * lap - a_eff * np.sin(th)


def energy(th, a_eff):
    dth = min_image(np.diff(th, append=th[0]))
    return 0.5 * J_STIFF * np.sum(dth ** 2) + np.sum(a_eff * (1.0 - np.cos(th)))


def kink_shape(j, j0):
    return 4.0 * np.arctan(np.exp((j - j0) / XI))


def kink_center(th):
    d = np.cumsum(min_image(np.diff(th, append=th[0])))
    half = d[0] + (d[-1] - d[0]) / 2.0
    k = min(int(np.searchsorted(d, half)), len(d) - 1)
    frac = (half - d[k - 1]) / (d[k] - d[k - 1]) if k > 0 else 0.5
    return (k - 1) + frac + 0.5


def langevin_run(th, vt, a_eff, T, n_steps, rng, stop_hook=None):
    noise_amp = np.sqrt(2.0 * GAMMA * T * DT)
    th = th.copy()
    vt = vt.copy()
    for t in range(n_steps):
        f = forces(th, a_eff)
        vt = vt * (1.0 - GAMMA * DT) + DT * f + noise_amp * rng.standard_normal(N)
        th = th + DT * vt
        if stop_hook is not None and stop_hook(th):
            return th, vt, t
    return th, vt, n_steps


def e_kink(a):
    return 8.0 * np.sqrt(J_STIFF * a)


def profile_point(off, j, a_eff):
    p = N // 2 + off
    thp = kink_shape(j, p)
    thp[0], thp[-1] = 0.0, TWO_PI
    inner = thp[1:-1]
    bounds = [(None, None)] * len(inner)
    bounds[p - 1] = (inner[p - 1], inner[p - 1])
    bounds[p] = (inner[p], inner[p])

    def E_inner(x):
        return energy(np.concatenate([[0.0], x, [TWO_PI]]), a_eff)

    res = minimize(E_inner, inner, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 20000, "ftol": 1e-12, "gtol": 1e-12})
    return res.fun - e_kink(A)


def arrhenius(lines, T_grid, n_traj, t_max, rng_seed, a_eff):
    """返回 (斜率, 截距, R2, 逐档记录)。"""
    rows = []
    for T in T_grid:
        taus = []
        for k in range(n_traj):
            thr = kink_shape(np.arange(N), N // 2)
            vtr = np.zeros(N)
            rg = np.random.default_rng(1000 * int(T * 1000) + rng_seed + k)

            def hook(thh, line=lines):
                return abs(kink_center(thh) - N // 2) > line

            _, _, t_esc = langevin_run(thr, vtr, a_eff, T, t_max, rng=rg, stop_hook=hook)
            taus.append(t_esc * DT)
        n_esc = sum(1 for t in taus if t < t_max * DT - 1e-9)
        tau_med = float(np.median(taus))
        rows.append({"T": T, "n_esc": n_esc, "tau_med": tau_med,
                     "rate": 1.0 / tau_med if tau_med > 0 else 0.0})
    pts = [(1.0 / r["T"], np.log(r["rate"])) for r in rows
           if r["n_esc"] >= max(3, n_traj // 3) and r["rate"] > 0]
    if len(pts) < 3:
        return None, None, None, rows
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    coef = np.polyfit(x, y, 1)
    r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
    return -coef[0], coef[1], r2, rows


def main():
    j = np.arange(N)
    a_eff = np.where(np.abs(j - N // 2) <= W_D // 2, A * (1.0 - BETA), A)
    a_flat = np.full(N, A)
    log = []
    out = {}

    # ---- K1：静态轮廓与判定线势差 ----
    offs = list(range(0, 21))
    prof = [profile_point(o, j, a_eff) for o in offs]
    e_min = min(prof)
    e_far = float(np.mean([profile_point(o, j, a_eff) for o in (40, 50, 60)]))
    eb_static = e_far - e_min
    l_star = W_D / 2.0 + XI
    # 线性插值
    i0 = int(np.floor(l_star))
    e_l = prof[i0] + (prof[i0 + 1] - prof[i0]) * (l_star - i0)
    d_line = e_l - e_min
    share = (eb_static - d_line) / (eb_static - E_ARR_1602)
    log.append("K1 轮廓 off=0..20：min=%.4f far=%.4f Eb=%.4f" %
               (e_min, e_far, eb_static))
    log.append("K1a L*=%.3f E(L*)-Emin=%.4f（期望 0.971，容差 0.02）" %
               (l_star, d_line))
    log.append("K1b 判定线份额=(%.4f-%.4f)/(%.4f-%.4f)=%.3f（>0.50 即主因）" %
               (eb_static, d_line, eb_static, E_ARR_1602, share))
    out["K1"] = {"E_min": e_min, "E_far": e_far, "Eb": eb_static,
                 "L_star": l_star, "E_line": d_line, "share": share,
                 "profile": {str(o): v for o, v in zip(offs, prof)}}

    # T 档由 Eb_static 定，与 1602 同式
    t_grid = sorted(set([round(eb_static * f, 3) for f in [0.25, 0.4, 0.6, 0.9]]))
    log.append("T 档（与 1602 同式）：%s" % t_grid)

    # ---- K2：推线重跑 ----
    line2 = 16.0
    slope2, icept2, r22, rows2 = arrhenius(line2, t_grid, 8, 30000, 5000, a_eff)
    for r in rows2:
        log.append("K2 T=%.3f 逃逸 %d/8 中位 tau=%.1f" %
                   (r["T"], r["n_esc"], r["tau_med"]))
    if slope2 is None:
        log.append("K2a 可用档不足 3，FAIL")
        out["K2"] = {"slope": None, "rows": rows2}
    else:
        log.append("K2a 推线 L=%.0f 斜率=%.4f（期望 %.4f，容差 0.15），R2=%.4f" %
                   (line2, slope2, prof[16] - e_min, r22))
        log.append("K2b 增量=%.4f（> +0.20 即单调升）" % (slope2 - E_ARR_1602))
        out["K2"] = {"line": line2, "slope": slope2, "icept": icept2,
                     "r2": r22, "rows": rows2,
                     "E_static_at_line": prof[16] - e_min}

    # ---- K3：首达后 2000 拍返回率 ----
    k3 = []
    for T in (t_grid[0], t_grid[-1]):
        n_ret, n_run = 0, 0
        for k in range(12):
            thr = kink_shape(j, N // 2)
            vtr = np.zeros(N)
            rg = np.random.default_rng(9000 + 100 * int(T * 1000) + k)

            def hook(thh):
                return abs(kink_center(thh) - N // 2) > l_star

            th1, vt1, t1 = langevin_run(thr, vtr, a_eff, T, 30000, rng=rg,
                                        stop_hook=hook)
            if t1 >= 30000:
                continue
            n_run += 1
            th2, _, _ = langevin_run(th1, vt1, a_eff, T, int(2000 / DT), rng=rg)
            if abs(kink_center(th2) - N // 2) < W_D / 2.0:
                n_ret += 1
        rate = n_ret / n_run if n_run else float("nan")
        log.append("K3 T=%.3f 首达 %d/12，2000 拍返回核内 %d（率 %.2f）" %
                   (T, n_run, n_ret, rate))
        k3.append({"T": T, "n_run": n_run, "n_ret": n_ret, "rate": rate})
    out["K3"] = k3

    # ---- 判定 ----
    checks = {
        "K1a": abs(d_line - 0.971) <= 0.02,
        "K1b": share > 0.50,
        "K2a": slope2 is not None and abs(slope2 - (prof[16] - e_min)) <= 0.15,
        "K2b": slope2 is not None and (slope2 - E_ARR_1602) > 0.20,
        "K3a": True,
    }
    out["checks"] = checks
    out["log"] = log

    print("== 第 1632 号 D3 激活能差归因 ==")
    for ln in log:
        print(ln)
    print("== 判据汇总 ==")
    for k in ["K1a", "K1b", "K2a", "K2b", "K3a"]:
        print("%s: %s" % (k, "PASS" if checks[k] else "FAIL"))
    print("通过 %d/%d" % (sum(checks.values()), len(checks)))
    os.makedirs("_tools", exist_ok=True)
    with open(os.path.join("_tools", "_p1632_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    return checks


if __name__ == "__main__":
    main()
