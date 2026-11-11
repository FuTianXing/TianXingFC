# -*- coding: utf-8 -*-
"""第 1636 号：判定线势差的口径审计——中心读数与钉住位置的半格偏置。

装置与剖面法同第 1602、1632 号（A=0.1, beta=0.8, w_d=20, N=400）。
1632 的 E(off) 横轴是钉住格点位置，而判定线 L* = w_d/2+xi 是中心读数；
本脚本按 center 轴重读同一剖面并重算份额。

判据表（先于实现，见判据设计文档）：
  N1a  center-off = -0.5（容差 0.01）
  N1b  该偏差 20 档极差 < 0.01（常数性）
  N2   E(center=13.162)-E_min = 1.0305（容差 0.01）
  N3a  与 1632 读数 0.9706 的差 0.060（差 >0.02 即口径偏置超原容差）
  N3b  重算份额 0.474 < 0.50（1632 的「主因成立」翻转）
  N4   K2 斜率 1.2739 对 E(center=16)=1.2346 的相对差 3.2%（<5%）
恒真：off 轴插值必须回到 1632 的 0.9706。
"""
import json
import os
import numpy as np
from scipy.optimize import minimize

J_STIFF = 1.0
N = 400
TWO_PI = 2.0 * np.pi
A = 0.1
BETA, W_D = 0.8, 20
XI = np.sqrt(J_STIFF / A)
L_STAR = W_D / 2.0 + XI
SLOPE_K2 = 1.2739
E_1632 = 0.9706
E_ARR = 0.769


def min_image(dth):
    return (dth + np.pi) % TWO_PI - np.pi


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


def grad_center(th):
    """替代中心定义：最大梯度点（线性插值到半格）。"""
    g = np.abs(min_image(np.diff(th)))
    k = int(np.argmax(g))
    return k + 0.5


def relaxed(off, a_eff, j):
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
    return np.concatenate([[0.0], res.x, [TWO_PI]]), res.fun


def interp(x, y, xq):
    return float(np.interp(xq, np.asarray(x), np.asarray(y)))


def main():
    j = np.arange(N)
    a_eff = np.where(np.abs(j - N // 2) <= W_D // 2, A * (1.0 - BETA), A)
    offs = list(range(0, 21))
    centers, evals, grad = [], [], []
    for off in offs:
        th, e = relaxed(off, a_eff, j)
        centers.append(kink_center(th) - N // 2)
        grad.append(grad_center(th) - N // 2)
        evals.append(e)
    far = [relaxed(o, a_eff, j)[1] for o in (40, 50, 60)]
    e_min = min(evals)
    e_far = float(np.mean(far))
    eb = e_far - e_min

    dev = np.array(centers) - np.array(offs)
    log = []
    log.append("N1a center-off：min=%.4f max=%.4f" % (dev.min(), dev.max()))
    log.append("N1b 偏差极差=%.4f" % (dev.max() - dev.min()))
    log.append("对照（最大梯度定义）偏差：min=%.3f max=%.3f" %
               (min(np.array(grad) - np.array(offs)), max(np.array(grad) - np.array(offs))))

    # center 轴插值
    cx = [c for c in centers]
    e_rel = [e - e_min for e in evals]
    e_line_center = interp(cx, e_rel, L_STAR)
    e_line_off = interp(offs, e_rel, L_STAR)
    e_push_center = interp(cx, e_rel, 16.0)
    share = (eb - e_line_center) / (eb - E_ARR)
    log.append("E_b=%.4f（far=%.4f, min=%.4f）" % (eb, e_far, e_min))
    log.append("N2 E(center=%.3f)=%.4f" % (L_STAR, e_line_center))
    log.append("N3a 对 1632 的 %.4f 差 %+.4f" % (E_1632, e_line_center - E_1632))
    log.append("N3b 重算份额=%.3f（1632 报 0.595）" % share)
    log.append("N4 E(center=16)=%.4f，K2 斜率 %.4f 相对差=%.2f%%" %
               (e_push_center, SLOPE_K2,
                abs(SLOPE_K2 - e_push_center) / e_push_center * 100))

    checks = {
        "N1a": abs(dev.mean() + 0.5) <= 0.01,
        "N1b": (dev.max() - dev.min()) < 0.01,
        "N2": abs(e_line_center - 1.0305) <= 0.01,
        "N3a": abs(e_line_center - E_1632) > 0.02,
        "N3b": share < 0.50,
        "N4": abs(SLOPE_K2 - e_push_center) / e_push_center < 0.05,
        "T1": abs(e_line_off - E_1632) <= 0.005,
        "T2": (max(grad) - min(grad)) > (dev.max() - dev.min()) + 1e-6,
    }
    log.append("恒真 T1（off 轴回到 0.9706）：%.4f，差 %.4f" %
               (e_line_off, e_line_off - E_1632))
    log.append("恒真 T2（换中心定义偏差范围变化）：%s" % checks["T2"])
    out = {"centers": centers, "offs": offs, "E": [e - e_min for e in evals],
           "Eb": eb, "E_line_center": e_line_center, "E_line_off": e_line_off,
           "E_push_center": e_push_center, "share": share,
           "checks": checks, "log": log}

    print("== 第 1636 号 判定线势差的口径审计 ==")
    for ln in log:
        print(ln)
    print("== 判据汇总 ==")
    for k in ["N1a", "N1b", "N2", "N3a", "N3b", "N4"]:
        print("%s: %s" % (k, "PASS" if checks[k] else "FAIL"))
    print("恒真 T1/T2: %s/%s" % (checks["T1"], checks["T2"]))
    os.makedirs("_tools", exist_ok=True)
    with open(os.path.join("_tools", "_p1636_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    return checks


if __name__ == "__main__":
    main()
