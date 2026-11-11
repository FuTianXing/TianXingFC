# -*- coding: utf-8 -*-
"""第 1638 号：形状自由度能否降低逃逸势垒——kink 平移的 string method。

装置同第 1602 至 1636 号（A=0.1, beta=0.8, w_d=20, N=400）。
判据：
  P1  鞍点能量 - 判定线势差(1.0305) >= 0（容差 0.02）→ 形状不降低势垒
  P2  鞍点与末态平台的差 < 0.005 → 无内部鞍点
  P3  MEP 与 kink 刚性平移初值路径的最大能量差 < 0.01 → 形状几乎不改路径
恒真：末态 off=60 的末态能量改变；图像数 16→24 鞍点稳定。
"""
import json
import os
import numpy as np

J_STIFF = 1.0
N = 400
TWO_PI = 2.0 * np.pi
A = 0.1
BETA, W_D = 0.8, 20
XI = np.sqrt(J_STIFF / A)
J = np.arange(N)
a_eff = np.where(np.abs(J - N // 2) <= W_D // 2, A * (1.0 - BETA), A)
E_LINE = 1.0305


def min_image(d):
    return (d + np.pi) % TWO_PI - np.pi


def forces(th):
    dth = min_image(np.roll(th, -1) - th)
    lap = dth - np.roll(dth, 1)
    return J_STIFF * lap - a_eff * np.sin(th)


def energy(th):
    dth = min_image(np.diff(th, append=th[0]))
    return 0.5 * J_STIFF * np.sum(dth ** 2) + np.sum(a_eff * (1.0 - np.cos(th)))


def kink_shape(j0):
    return 4.0 * np.arctan(np.exp((J - j0) / XI))


def kink_center(th):
    d = np.cumsum(min_image(np.diff(th, append=th[0])))
    half = d[0] + (d[-1] - d[0]) / 2.0
    k = min(int(np.searchsorted(d, half)), len(d) - 1)
    frac = (half - d[k - 1]) / (d[k] - d[k - 1]) if k > 0 else 0.5
    return (k - 1) + frac + 0.5


def relax(th0, n_iter=20000, dt=0.02):
    th = th0.copy()
    for _ in range(n_iter):
        th[1:-1] += dt * forces(th)[1:-1]
    return th


def arc_length(im):
    s = [0.0]
    for k in range(len(im) - 1):
        s.append(s[-1] + np.sqrt(np.sum((im[k + 1] - im[k]) ** 2)))
    return np.array(s)


def reparam(im):
    s = arc_length(im)
    L = s[-1]
    target = np.linspace(0.0, L, len(im))
    out = [im[0].copy()]
    for k in range(1, len(im) - 1):
        t = target[k]
        i = int(np.searchsorted(s, t)) - 1
        i = min(max(i, 0), len(im) - 2)
        w = (t - s[i]) / (s[i + 1] - s[i]) if s[i + 1] > s[i] else 0.0
        out.append((1 - w) * im[i] + w * im[i + 1])
    out.append(im[-1].copy())
    return out


def mep(off_end=40.0, M=16, dt=0.01, n_sub=2, n_round=1500):
    thA = kink_shape(N // 2)
    thA[0], thA[-1] = 0.0, TWO_PI
    thA = relax(thA)
    images = []
    for t in np.linspace(0.0, 1.0, M):
        im = kink_shape(N // 2 + t * off_end)
        im[0], im[-1] = 0.0, TWO_PI
        images.append(im)
    e0 = energy(thA)  # 基准用弛豫后的初态（预演二口径）
    init_max = max(energy(im) for im in images) - e0
    for r in range(n_round):
        for k in range(1, M - 1):
            for _ in range(n_sub):
                images[k][1:-1] += dt * forces(images[k])[1:-1]
        images = reparam(images)
        images[0] = thA.copy()
    es = np.array([energy(im) for im in images]) - e0
    kmax = int(np.argmax(es))
    return {"Emax": float(es[kmax]), "kmax": kmax, "Eend": float(es[-1]),
            "init_max": float(init_max), "profile": es.tolist(),
            "center_end": float(kink_center(images[-1]) - N // 2)}


def main():
    log = []
    r16 = mep(40.0, 16)
    log.append("P1 主线 M=16：Emax=%.5f vs 判定线 1.0305，差 %+.5f" %
               (r16["Emax"], r16["Emax"] - E_LINE))
    log.append("P2 末态=%.5f，Emax-末态=%.6f" % (r16["Eend"], r16["Emax"] - r16["Eend"]))
    log.append("P3 初值路径最大=%.5f，与 MEP 差 %.6f" %
               (r16["init_max"], abs(r16["init_max"] - r16["Emax"])))
    r60 = mep(60.0, 16)
    r24 = mep(40.0, 24)
    log.append("恒真一 末态 60：Eend=%.5f（末态 40 为 %.5f）" %
               (r60["Eend"], r16["Eend"]))
    log.append("恒真二 M=24：Emax=%.5f（M=16 为 %.5f），鞍点位置 %d" %
               (r24["Emax"], r16["Emax"], r24["kmax"]))
    checks = {
        "P1": (r16["Emax"] - E_LINE) >= -0.02,
        "P2": (r16["Emax"] - r16["Eend"]) < 0.005,
        "P3": abs(r16["init_max"] - r16["Emax"]) < 0.01,
        "T1": abs(r60["center_end"] - r16["center_end"]) > 15.0,
        "T2": abs(r24["Emax"] - r16["Emax"]) < 0.01,
    }
    out = {"main": r16, "end60": r60, "M24": r24, "checks": checks, "log": log}
    print("== 第 1638 号 形状路径鞍点 ==")
    for ln in log:
        print(ln)
    print("== 判据汇总 ==")
    for k in ["P1", "P2", "P3"]:
        print("%s: %s" % (k, "PASS" if checks[k] else "FAIL"))
    print("恒真 T1/T2: %s/%s" % (checks["T1"], checks["T2"]))
    os.makedirs("_tools", exist_ok=True)
    with open(os.path.join("_tools", "_p1638_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    return checks


if __name__ == "__main__":
    main()
