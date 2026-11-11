# -*- coding: utf-8 -*-
"""第 1633 号：D3 剩余差额的探出校正——剔除「首达后又滑回」的假事件后重拟合。

装置承第 1602、1632 号：一维 sine-Gordon 链（N=400, J=1），削弱区 A=0.1、
beta=0.8、w_d=20，Langevin 加 FDT 噪声，gamma=0.08；判定线 L* = w_d/2+xi = 13.162。

判据表（先于实现，见判据设计文档）：
  L1  返回率谱：T=0.317 档返回率 >= 0.30，且首末档落差 >= 0.25。
  L2a 校正（只统计真逃逸）后的 Arrhenius 斜率，区间 [0.90, 1.15]。
  L2b 校正斜率对判定线势差 0.971 的相对差 <= 15%。
  L3  原始（不剔除）斜率复现 1602 的 0.769，容差 0.06。
恒真：校正斜率必须大于原始斜率；返回率不得四档全同。
"""
import json
import os
import numpy as np

J_STIFF = 1.0
N = 400
DT = 0.02
TWO_PI = 2.0 * np.pi
GAMMA = 0.08
A = 0.1
BETA, W_D = 0.8, 20
XI = np.sqrt(J_STIFF / A)
L_STAR = W_D / 2.0 + XI
E_LINE_STATIC = 0.9706
E_ARR_1602 = 0.769


def min_image(dth):
    return (dth + np.pi) % TWO_PI - np.pi


def forces(th, a_eff):
    dth = min_image(np.roll(th, -1) - th)
    lap = dth - np.roll(dth, 1)
    return J_STIFF * lap - a_eff * np.sin(th)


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


def main():
    j = np.arange(N)
    a_eff = np.where(np.abs(j - N // 2) <= W_D // 2, A * (1.0 - BETA), A)
    t_grid = [0.317, 0.507, 0.760, 1.140]
    n_traj = 16
    t_max = 40000
    e_b_static = 1.2666
    log = []
    rows = []
    out = {}

    for T in t_grid:
        t_first, returned = [], []
        for k in range(n_traj):
            thr = kink_shape(j, N // 2)
            vtr = np.zeros(N)
            rg = np.random.default_rng(31000 + 100 * int(T * 1000) + k)

            def hook(thh):
                return abs(kink_center(thh) - N // 2) > L_STAR

            th1, vt1, t1 = langevin_run(thr, vtr, a_eff, T, t_max, rng=rg,
                                        stop_hook=hook)
            t_first.append(t1 * DT)
            if t1 >= t_max:
                returned.append(None)  # 未逃逸，角落
                continue
            th2, _, _ = langevin_run(th1, vt1, a_eff, T, int(2000 / DT), rng=rg)
            # 注意：必须转成 Python bool——np.bool_ 不是 True/False 单例，
            # 用 `is True` 判定会全部落空（本脚本首跑即踩此坑）。
            returned.append(bool(abs(kink_center(th2) - N // 2) < W_D / 2.0))
        n_esc = sum(1 for r in returned if r is not None)
        n_ret = sum(1 for r in returned if r is True)
        r_ret = n_ret / n_esc if n_esc else float("nan")
        # 原始率：全部首达样本的中位
        tau_raw = float(np.median([t for t, r in zip(t_first, returned)
                                   if r is not None])) if n_esc else float("nan")
        # 真逃逸率：剔除返回样本
        true_t = [t for t, r in zip(t_first, returned) if r is False]
        tau_true = float(np.median(true_t)) if len(true_t) >= 4 else float("nan")
        rate_raw = 1.0 / tau_raw if tau_raw > 0 else 0.0
        rate_true = 1.0 / tau_true if tau_true and tau_true > 0 else \
            rate_raw * (1.0 - r_ret)
        rows.append({"T": T, "n_esc": n_esc, "n_ret": n_ret, "r_ret": r_ret,
                     "tau_raw": tau_raw, "tau_true": tau_true,
                     "rate_raw": rate_raw, "rate_true": rate_true,
                     "n_true": len(true_t)})
        log.append("T=%.3f 首达 %d/16，返回 %d（率 %.2f），tau_raw=%.1f，"
                   "真逃逸 n=%d，tau_true=%.1f" %
                   (T, n_esc, n_ret, r_ret, tau_raw, len(true_t), tau_true))
    out["rows"] = rows

    def fit(key):
        pts = [(1.0 / r["T"], np.log(r[key])) for r in rows
               if r["n_esc"] >= 8 and r[key] > 0 and np.isfinite(r[key])]
        x = np.array([p[0] for p in pts])
        y = np.array([p[1] for p in pts])
        coef = np.polyfit(x, y, 1)
        r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
        return -coef[0], coef[1], r2, len(pts)

    slope_raw, icept_raw, r2_raw, n_raw = fit("rate_raw")
    slope_true, icept_true, r2_true, n_true = fit("rate_true")
    log.append("原始斜率=%.4f（截距 %+.3f，R2=%.4f，%d 点）" %
               (slope_raw, icept_raw, r2_raw, n_raw))
    log.append("校正斜率=%.4f（截距 %+.3f，R2=%.4f，%d 点）" %
               (slope_true, icept_true, r2_true, n_true))

    r_first = rows[0]["r_ret"]
    r_last = rows[-1]["r_ret"]
    checks = {
        "L1": (r_first >= 0.30) and (r_first - r_last >= 0.25),
        "L2a": 0.90 <= slope_true <= 1.15,
        "L2b": abs(slope_true - E_LINE_STATIC) / E_LINE_STATIC <= 0.15,
        "L3": abs(slope_raw - E_ARR_1602) <= 0.06,
        "T1": slope_true > slope_raw,
        "T2": len(set(round(r["r_ret"], 2) for r in rows)) > 1,
    }
    log.append("L1 返回率 %.2f -> %.2f（落差 %.2f）" % (r_first, r_last, r_first - r_last))
    log.append("L2a 校正斜率 %.4f 落在 [0.90,1.15]：%s" %
               (slope_true, "是" if checks["L2a"] else "否"))
    log.append("L2b 对 0.971 相对差 %.2f" %
               (abs(slope_true - E_LINE_STATIC) / E_LINE_STATIC))
    log.append("L3 原始斜率对 0.769 差 %.4f" % (slope_raw - E_ARR_1602))
    log.append("恒真：校正>原始 %s；返回率非全同 %s" % (checks["T1"], checks["T2"]))
    out["checks"] = checks
    out["slopes"] = {"raw": slope_raw, "true": slope_true}
    out["log"] = log

    print("== 第 1633 号 D3 剩余差额的探出校正 ==")
    for ln in log:
        print(ln)
    print("== 判据汇总 ==")
    for k in ["L1", "L2a", "L2b", "L3"]:
        print("%s: %s" % (k, "PASS" if checks[k] else "FAIL"))
    print("恒真 T1/T2: %s/%s" % (checks["T1"], checks["T2"]))
    os.makedirs("_tools", exist_ok=True)
    with open(os.path.join("_tools", "_p1633_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    return checks


if __name__ == "__main__":
    main()
