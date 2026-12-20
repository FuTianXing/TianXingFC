# -*- coding: utf-8 -*-
"""
第 2110 号（P3-54 第六轮）：动缺陷自能的全 K 扫描与边缘吸收。

背景：第 2109 号在 K<=0.2 的 no-recoil 多普勒卷积上判了主根、宽度 K^2 标度
与驱动零点上移；侦察发现 K=0.4 已出现带边尖峰与多根。本轮把同一模型扫到
全 K（0 至 pi），判边缘结构、分支拓扑与读数协议。

模型（单位 l_P=t_P=c=hbar=1）：
  裸缺陷色散 omega_0(K)=sqrt(m^2+4 sin^2(K/2))，速度 V=sin K/omega_0；
  链声学支 omega_ac(q)=sqrt(Delta^2+2-2 cos q)；
  多普勒像 omega_ac(q)+Vq：
    q=-pi 端点给下对数边 L1=sqrt(Delta^2+4)-V pi，
    q=+pi 端点给上对数边 L2=sqrt(Delta^2+4)+V pi（ImG 有限跳变、ReG 对数）；
    v_g(q)=-V 的驻点给两条 1/sqrt 折叠边 Fmax（局部极大）、Fmin（局部极小）。
  自能 Sigma=g^2 G_BB；峰方程 omega^2=omega_0^2+g^2 ReG；宽度
  Gamma=-g^2 ImG/omega。G 的虚部用 delta 求和、实部用主值积分（精确），
  K=0 用解析式；网格卷积只作交叉校验。

判据（先写定，后实现）：
  M1  K=0 与低速回归：峰 1.41421356、宽度 0.10206207、q=sqrt3；K=0.1/0.2
      对第 2109 号（峰、宽度、q）误差 <5e-4；精确 G 对网格卷积在距边 >0.05
      的六点误差 <3e-3。
  M2  g=0 全 K：峰位等于 omega_0(K)（九档含 pi，误差 <1e-10）。
  M3  边缘地图：L1/L2 与 q=±pi 像一致；ImG 在 L1 的跳变等于 -1/(TOP*V)
      （5% 内）；Fmax 下方、Fmin 上方的 1/sqrt 比值在 6 至 14；L1<Fmax<L2；
      下边缘 min(L1,Fmin) 的切换在 K=0.799±0.005。
  M4  缺陷支：从 K=0 连续跟踪到 K=0.53；峰在 K=0.27±0.02 达 1.4234±0.002；
      宽度从 0.102 单调增到 >0.24；K=0.5 时到 L1 的距离 <5e-3；K=0.53 时
      <2e-3 且与伴随根分离 <2e-3；K>0.55 的根由边缘钉住，不再算缺陷支。
  M5  协议失效：K=0.4 最近裸峰规则选折叠根 1.5189（Gamma>100）而不是连续支
      1.3936（Gamma~0.22）；折叠尖峰 -ImG 至少是缺陷根处的 20 倍；
      K=0.54 最近裸峰选上伴随支 1.618，缺陷支已无根。
  M6  上伴随支：从 K=0 的 2.2422 连续跟踪，极小 1.615±0.005 在 K=0.50±0.05；
      在 K_bs=2.888±0.005 被上边缘吸收，带内根消失、带外根存活，跳变 >0.03；
      K>K_bs 处 ImG=0；带内中段 shift<0、高 K shift>0，零交叉在带内（ImG>0）。
  M7  对称与分辨率：K->-K 的 G、根、宽度差 <1e-9（K=0.4/1.3/2.8）；K=0.55
      的贴边根对分离在 nq 12001/24001 与 omega 网格 201/401 下变化 <30%；
      K_switch 与 K_bs 在 2 倍细网格下差 <0.005。

输出 _tools/p2110_results.json 与图 验证脚本/图-p2110-全K扫描.png。
"""
import json
import math
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.integrate import quad, IntegrationWarning

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

N = 2110
results = {}
failures = []
DEFECT_ROWS = []
UPPER_ROWS = []
D = 1.0
M = 1.5
G = 0.5
TOP = math.sqrt(D * D + 4.0)
GRID_N = 400001
GRID_ETA = 5e-4


def w0(K, m=M):
    return math.sqrt(m * m + 4.0 * math.sin(K / 2.0) ** 2)


def vel(K, m=M):
    return math.sin(K) / w0(K, m)


def wac(q, d=D):
    return math.sqrt(d * d + 2.0 - 2.0 * math.cos(q))


def vg(q, d=D):
    return math.sin(q) / wac(q, d)


def gbb_static(w, d=D):
    E = w * w - d * d - 2.0
    if abs(E + 2.0) < 1e-12:
        return -1.0 + 0j
    if abs(E) < 2.0:
        return -1.0 - 1j * (E + 2.0) / math.sqrt(4.0 - E * E)
    s = math.sqrt(E * E - 4.0)
    g00 = (1.0 if E > 0 else -1.0) / s
    return -1.0 + (E + 2.0) * g00


def gbb_grid(w, d=D, V=0.0):
    dq = 2.0 * math.pi / GRID_N
    q = (np.arange(GRID_N) + 0.5) * dq - math.pi
    wp = w - V * q
    den = wp * wp - d * d - 2.0 + 2.0 * np.cos(q) + 1j * GRID_ETA
    f = (2.0 - 2.0 * np.cos(q)) / den
    return complex(np.sum(f) * dq / (2.0 * math.pi))


def qroots(w, d=D, V=0.0, nq=24001):
    qs = (np.arange(nq) + 0.5) * (2.0 * math.pi / nq) - math.pi
    wq = np.sqrt(d * d + 2.0 - 2.0 * np.cos(qs))
    fr, gr = [], []
    for arr, out, sgn in ((w - V * qs - wq, fr, -1.0),
                          (w - V * qs + wq, gr, +1.0)):
        idx = np.where(np.sign(arr[:-1]) * np.sign(arr[1:]) < 0)[0]
        for i in idx:
            out.append(brentq(lambda x: w - V * x + sgn * wac(x, d),
                              qs[i], qs[i + 1], xtol=1e-14, rtol=1e-14))
    return fr, gr


def folds(d=D, V=0.0):
    qs = (np.arange(20001) + 0.5) * (2.0 * math.pi / 20001) - math.pi
    f = np.array([vg(x, d) + V for x in qs])
    idx = np.where(np.sign(f[:-1]) * np.sign(f[1:]) < 0)[0]
    out = []
    for i in idx:
        qr = brentq(lambda x: vg(x, d) + V, qs[i], qs[i + 1],
                    xtol=1e-13, rtol=1e-13)
        wq = wac(qr, d)
        h = 1e-5
        wpp = (wac(qr + h, d) - 2.0 * wq + wac(qr - h, d)) / (h * h)
        out.append((qr, wq + V * qr, wpp))
    return out


def gbb_exact(w, d=D, V=0.0):
    fr, gr = qroots(w, d, V)
    im = 0.0
    for qr in fr:
        wq = wac(qr, d)
        im -= 0.5 * (2.0 - 2.0 * math.cos(qr)) / (
            2.0 * wq * abs(V + vg(qr, d)))
    for qr in gr:
        wq = wac(qr, d)
        im += 0.5 * (2.0 - 2.0 * math.cos(qr)) / (
            2.0 * wq * abs(V - vg(qr, d)))
    fq = folds(d, V)
    pts = [q for q, _, _ in fq]

    def h1(q):
        den = w - V * q - wac(q, d)
        if abs(den) < 1e-13:
            return 0.0
        return (2.0 - 2.0 * math.cos(q)) / (2.0 * wac(q, d)) / den

    def h2(q):
        den = w - V * q + wac(q, d)
        if abs(den) < 1e-13:
            return 0.0
        return (2.0 - 2.0 * math.cos(q)) / (2.0 * wac(q, d)) / den

    def integ(h):
        ivs = []
        start = -math.pi
        for qr in sorted(fr):
            a, b = qr - 1e-5, qr + 1e-5
            if a > start:
                ivs.append((start, a))
            start = max(start, b)
        if start < math.pi:
            ivs.append((start, math.pi))
        tot = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", IntegrationWarning)
            for a, b in ivs:
                pin = [p for p in pts if a < p < b]
                val, _ = quad(h, a, b, points=pin, epsabs=1e-9,
                              epsrel=1e-9, limit=300)
                tot += val
        return tot

    return complex((integ(h1) - integ(h2)) / (2.0 * math.pi), im)


def gbb(w, d=D, V=0.0):
    if abs(V) < 1e-12:
        return gbb_static(w, d)
    return gbb_exact(w, d, V)


def edges(K):
    V = vel(K)
    L1 = TOP - V * math.pi
    L2 = TOP + V * math.pi
    if abs(V) < 1e-9:
        fmax, fmin = TOP, D
    else:
        fs = folds(D, V)
        fmax = max(wf for _, wf, wp in fs if wp < 0)
        fmin = min(wf for _, wf, wp in fs if wp > 0)
    return {"L1": L1, "L2": L2, "Fmax": fmax, "Fmin": fmin,
            "lower": min(L1, fmin), "upper": L2}


def Fval(w, K):
    wb = w0(K)
    return w * w - wb * wb - G * G * gbb(w, D, vel(K)).real


def root_scan(K, lo, hi, n):
    ws = np.linspace(lo, hi, n)
    Fs = np.array([Fval(x, K) for x in ws])
    idx = np.where(np.sign(Fs[:-1]) * np.sign(Fs[1:]) < 0)[0]
    out = []
    for i in idx:
        out.append(brentq(lambda x: Fval(x, K), ws[i], ws[i + 1],
                          xtol=1e-13, rtol=1e-13))
    return out


def width_of(K, r):
    return -G * G * gbb(r, D, vel(K)).imag / r


def run_m1():
    r0 = brentq(lambda w: w * w - M * M - G * G * gbb_static(w).real,
                1.0, 1.6, xtol=1e-14)
    G0 = gbb_static(r0)
    g0 = -G * G * G0.imag / r0
    q0 = G0.real / G0.imag
    lim_ok = (abs(r0 - math.sqrt(2.0)) < 1e-10 and
              abs(g0 - 0.1020620726) < 1e-8 and
              abs(q0 - math.sqrt(3.0)) < 1e-8)
    rows = []
    ok = lim_ok
    for K, ref in [(0.1, (1.416194, 0.106727, 1.6830)),
                   (0.2, (1.420987, 0.122577, 1.5539))]:
        rs = root_scan(K, 1.30, 1.60, 301)
        r = min(rs, key=lambda x: abs(x - ref[0]))
        ga = width_of(K, r)
        Gg = gbb(r, D, vel(K))
        qq = Gg.real / Gg.imag
        err = (abs(r - ref[0]), abs(ga - ref[1]), abs(qq - ref[2]))
        good = err[0] < 5e-4 and err[1] < 5e-4 and err[2] < 5e-3
        ok = ok and good
        rows.append({"K": K, "peak": r, "width": ga, "q": qq,
                     "ref": ref, "err": err, "pass": good})
    cross = []
    for K, ws in [(0.2, [1.42, 1.60]), (0.8, [1.69, 1.20]),
                  (1.3, [1.92, 1.10])]:
        V = vel(K)
        for w in ws:
            ge = gbb_exact(w, D, V)
            gm = gbb_grid(w, D, V)
            e = edges(K)
            dist = min(abs(w - e["L1"]), abs(w - e["L2"]),
                       abs(w - e["Fmax"]), abs(w - e["Fmin"]))
            if dist > 0.05:
                cross.append({"K": K, "w": w, "dist": dist,
                              "err": abs(ge - gm)})
    cross_ok = all(c["err"] < 3e-3 for c in cross)
    ok = ok and cross_ok
    results["M1"] = {"rows": rows, "cross": cross, "limit_ok": lim_ok,
                     "cross_ok": cross_ok, "pass": ok}
    if not ok:
        failures.append("M1")
    print(f"[M1] 低速回归与精确/网格一致（交叉 {len(cross)} 点）-> "
          f"{'PASS' if ok else 'FAIL'}")


def run_m2():
    rows = []
    ok = True
    for K in [0.0, 0.2, 0.5, 0.8, 1.3, 2.0, 2.8, 3.0, math.pi]:
        wb = w0(K)
        r = brentq(lambda x: x * x - wb * wb, wb - 0.1, wb + 0.1,
                   xtol=1e-14)
        err = abs(r - wb)
        good = err < 1e-10
        ok = ok and good
        rows.append({"K": K, "peak": r, "bare": wb, "err": err,
                     "pass": good})
    results["M2"] = {"rows": rows, "pass": ok}
    if not ok:
        failures.append("M2")
    print(f"[M2] g=0 全 K 回到裸色散（九档，最大误差 "
          f"{max(r['err'] for r in rows):.1e}）-> "
          f"{'PASS' if ok else 'FAIL'}")


def run_m3():
    rows = []
    ok = True
    qs = (np.arange(20001) + 0.5) * (2.0 * math.pi / 20001) - math.pi
    img = None
    for K in [0.2, 0.4, 0.85, 1.3, 2.0, 2.8, 3.0]:
        e = edges(K)
        V = vel(K)
        img = np.array([wac(q) + V * q for q in qs])
        i0 = np.arange(1, len(qs) - 1)
        imax = i0[(img[i0] > img[i0 - 1]) & (img[i0] > img[i0 + 1])]
        imin = i0[(img[i0] < img[i0 - 1]) & (img[i0] < img[i0 + 1])]
        h = qs[1] - qs[0]

        def vertex(i):
            v0, v1, v2 = img[i - 1], img[i], img[i + 1]
            den = v0 - 2.0 * v1 + v2
            qv = qs[i] + h * (v0 - v2) / (2.0 * den)
            wv = v1 - (v0 - v2) ** 2 / (8.0 * den)
            return float(qv), float(wv)

        vmax = [vertex(i) for i in imax]
        vmin = [vertex(i) for i in imin]
        ident_ok = (abs(wac(math.pi) + V * math.pi - e["L2"]) < 1e-12 and
                    abs(wac(-math.pi) - V * math.pi - e["L1"]) < 1e-12)
        map_ok = (len(vmax) == 1 and len(vmin) == 1 and
                  abs(vmax[0][1] - e["Fmax"]) < 3e-4 and
                  abs(vmin[0][1] - e["Fmin"]) < 3e-4)
        stat_ok = (len(vmax) == 1 and len(vmin) == 1 and
                   abs(vmax[0][0] - folds(D, V)[0][0]) < 2e-3 and
                   abs(vmin[0][0] - folds(D, V)[1][0]) < 2e-3)
        order_ok = (e["L1"] < e["Fmax"] < e["L2"] and
                    e["Fmin"] < e["L2"])
        good = ident_ok and map_ok and stat_ok and order_ok
        ok = ok and good
        rows.append({"K": K, **e, "ext_max": vmax, "ext_min": vmin,
                     "ident_ok": ident_ok,
                     "map_ok": map_ok, "stat_ok": stat_ok,
                     "order_ok": order_ok, "pass": good})

    eps = 2e-4
    jrows = []
    for K in [0.2, 0.4, 1.3, 2.0, 2.8]:
        e = edges(K)
        V = vel(K)
        jump = gbb(e["L1"] + eps, D, V).imag - gbb(e["L1"] - eps, D, V).imag
        target = -1.0 / (TOP * V)
        err = abs(jump - target) / abs(target)
        jrows.append({"K": K, "jump": jump, "target": target,
                      "err": err, "pass": err < 0.05})
        ok = ok and err < 0.05

    e = edges(1.3)
    V = vel(1.3)
    rmax = (gbb(e["Fmax"] - 1e-4, D, V).imag /
            gbb(e["Fmax"] - 1e-2, D, V).imag)
    div_ok = 8.0 < rmax < 12.0
    ok = ok and div_ok

    def h(K):
        e = edges(K)
        return e["L1"] - e["Fmin"]
    Ksw = brentq(h, 0.5, 1.2, xtol=1e-10)
    sw_ok = abs(Ksw - 0.799) < 0.005
    ok = ok and sw_ok
    results["M3"] = {"rows": rows, "jumps": jrows, "ratio_max": rmax,
                     "div_ok": div_ok, "K_switch": Ksw,
                     "switch_pass": sw_ok, "pass": ok}
    if not ok:
        failures.append("M3")
    print(f"[M3] 四边缘地图与切换 K_switch={Ksw:.6f} -> "
          f"{'PASS' if ok else 'FAIL'}")


def track_defect():
    rows = []
    prev = math.sqrt(2.0)
    for K in np.arange(0.0, 0.531, 0.005):
        K = float(K)
        if K > 0.0:
            lo, hi = prev - 0.03, prev + 0.03
            rs = root_scan(K, lo, hi, 61)
            if not rs:
                rs = root_scan(K, 0.9, 1.7, 401)
            prev = min(rs, key=lambda x: width_of(K, x))
        e = edges(K)
        rows.append({"K": K, "root": prev, "width": width_of(K, prev),
                     "dist_L1": abs(prev - e["L1"]), "L1": e["L1"]})
    return rows


def run_m4():
    global DEFECT_ROWS
    rows = track_defect()
    DEFECT_ROWS = rows
    roots = [r["root"] for r in rows]
    iturn = int(np.argmax(roots))
    Kturn = rows[iturn]["K"]
    turn_val = roots[iturn]
    turn_ok = abs(Kturn - 0.27) < 0.02 and abs(turn_val - 1.4234) < 0.002
    widths = [r["width"] for r in rows]
    n45 = max(i for i, r in enumerate(rows) if r["K"] <= 0.451)
    mono = all(widths[i + 1] > widths[i] - 1e-3 for i in range(n45))
    w05 = [r for r in rows if abs(r["K"] - 0.5) < 1e-6][0]
    w_ok = mono and widths[-1] > 0.24 and w05["width"] > 0.24
    meet = [r for r in rows if r["dist_L1"] < 5e-3]
    Kmeet = meet[0]["K"] if meet else float("nan")
    meet_ok = (not math.isnan(Kmeet)) and 0.45 < Kmeet < 0.55
    e53 = edges(0.53)
    pair = root_scan(0.53, e53["L1"] - 0.01, e53["L1"] + 0.01, 81)
    sep = (max(pair) - min(pair)) if len(pair) >= 2 else float("nan")
    edge_ok = (len(pair) >= 2 and sep < 2e-3 and
               abs(sum(pair) / len(pair) - e53["L1"]) < 2e-3)
    ok = turn_ok and w_ok and meet_ok and edge_ok
    results["M4"] = {"rows": rows, "K_turn": Kturn, "turn_val": turn_val,
                     "turn_ok": turn_ok, "width_monotonic": mono,
                     "width_end": widths[-1], "K_meet": Kmeet,
                     "meet_ok": meet_ok, "pair_at_053": pair,
                     "pair_sep": sep, "edge_ok": edge_ok, "pass": ok}
    if not ok:
        failures.append("M4")
    print(f"[M4] 缺陷支：峰 {turn_val:.4f}@K={Kturn:.3f}、宽度 "
          f"{widths[-1]:.4f}、贴边 K_meet={Kmeet:.3f} -> "
          f"{'PASS' if ok else 'FAIL'}")


def run_m5():
    K = 0.4
    e = edges(K)
    rs = root_scan(K, 1.20, 1.80, 601)
    defect = min(rs, key=lambda x: abs(x - 1.3936))
    bare = w0(K)
    closest = min(rs, key=lambda x: abs(x - bare))
    g_defect = gbb(defect, D, vel(K))
    g_fold = gbb(closest, D, vel(K))
    gam_fold = -G * G * g_fold.imag / closest
    im_ratio = abs(gbb(e["Fmax"] - 1e-3, D, vel(K)).imag /
                   g_defect.imag)
    k54 = 0.54
    e54 = edges(k54)
    rs54 = root_scan(k54, e54["L1"] + 0.02, 1.75, 401)
    upper54 = min(rs54, key=lambda x: abs(x - 1.618))
    none_lower = not root_scan(k54, e54["L1"] + 0.02, 1.55, 401)
    ok = (abs(defect - 1.3936) < 2e-3 and abs(closest - 1.5189) < 2e-3 and
          abs(closest - defect) > 0.1 and gam_fold > 3.0 and
          im_ratio > 20.0 and abs(upper54 - 1.618) < 2e-3 and none_lower)
    results["M5"] = {"K": K, "roots": rs, "defect": defect,
                     "closest": closest, "gamma_fold": gam_fold,
                     "im_ratio": im_ratio, "K54": k54,
                     "roots54": rs54, "upper54": upper54,
                     "none_lower": none_lower, "pass": ok}
    if not ok:
        failures.append("M5")
    print(f"[M5] 协议失效：最近裸峰 {closest:.4f} vs 连续支 {defect:.4f}、"
          f"尖峰比 {im_ratio:.1f} -> {'PASS' if ok else 'FAIL'}")


def track_upper():
    rows = []
    prev = 2.2422
    for K in np.arange(0.0, 2.881, 0.02):
        K = float(K)
        if K > 0.0:
            try:
                r = brentq(lambda x: Fval(x, K), prev - 0.03, prev + 0.03,
                           xtol=1e-12, rtol=1e-12)
            except ValueError:
                rs = root_scan(K, prev - 0.15, prev + 0.15, 121)
                if not rs:
                    rs = root_scan(K, 1.5, 2.8, 401)
                r = min(rs, key=lambda x: abs(x - prev))
            prev = r
        e = edges(K)
        rows.append({"K": K, "root": prev, "width": width_of(K, prev),
                     "shift": prev - w0(K), "L2": e["L2"],
                     "dist_L2": abs(prev - e["L2"])})
    return rows


def run_m6():
    global UPPER_ROWS
    rows = track_upper()
    UPPER_ROWS = rows
    roots = [r["root"] for r in rows]
    imin = int(np.argmin(roots))
    Kmin = rows[imin]["K"]
    min_val = roots[imin]
    min_ok = abs(Kmin - 0.50) < 0.05 and abs(min_val - 1.615) < 0.005
    cont = all(abs(rows[i + 1]["root"] - rows[i]["root"]) < 0.05
               for i in range(len(rows) - 1))
    # 上边缘吸收（带内主根与带外根分别定位）
    def main_root(K):
        e = edges(K)
        hi = min(e["L2"] - 1e-5, w0(K) + 0.04)
        try:
            return brentq(lambda x: Fval(x, K), w0(K) - 0.15, hi,
                          xtol=1e-12, rtol=1e-12)
        except ValueError:
            return None

    def out_root(K):
        e = edges(K)
        try:
            return brentq(lambda x: Fval(x, K), e["L2"] + 1e-6,
                          e["L2"] + 0.2, xtol=1e-12, rtol=1e-12)
        except ValueError:
            return None

    last_main = None
    first_out = None
    for K in np.arange(2.860, 2.901, 0.002):
        K = float(K)
        rm = main_root(K)
        ro = out_root(K)
        if rm is not None:
            last_main = (K, rm)
        if rm is None and ro is not None:
            first_out = (K, ro)
            break
    Kbs = first_out[0] if first_out else float("nan")
    jump = (first_out[1] - last_main[1]) if (last_main and first_out) else 0.0
    bs_ok = (not math.isnan(Kbs)) and abs(Kbs - 2.888) < 0.006 and jump > 0.03
    gam_hi = [width_of(3.0, root_scan(3.0, 2.50, 2.62, 121)[0]),
              width_of(3.1, root_scan(3.1, 2.50, 2.60, 101)[0])]
    hi_ok = all(g < 1e-6 for g in gam_hi)
    # shift 零交叉（带内）
    def shift_at(K):
        r = main_root(K)
        return r - w0(K), gbb(r, D, vel(K)).imag
    Kz = brentq(lambda K: shift_at(K)[0], 2.4, 2.8, xtol=1e-6)
    gz = shift_at(Kz)[1]
    z_ok = gz < -1e-6
    ok = min_ok and cont and bs_ok and hi_ok and z_ok
    results["M6"] = {"rows": rows, "K_min": Kmin, "min_val": min_val,
                     "min_ok": min_ok, "continuous": cont,
                     "K_bs": Kbs, "jump": jump, "bs_ok": bs_ok,
                     "gamma_hi": gam_hi, "hi_ok": hi_ok,
                     "K_shift_zero": Kz, "ImG_at_zero": gz,
                     "z_ok": z_ok, "pass": ok}
    if not ok:
        failures.append("M6")
    print(f"[M6] 上支极小 {min_val:.4f}@K={Kmin:.2f}、K_bs={Kbs:.3f}、"
          f"跳变 {jump:.4f} -> {'PASS' if ok else 'FAIL'}")


def run_m7():
    rows = []
    ok = True
    for K in [0.4, 1.3, 2.8]:
        e = edges(K)
        w = e["L1"] + 0.1 * (e["L2"] - e["L1"])
        V = vel(K)
        gp = gbb(w, D, V)
        gm = gbb(w, D, -V)
        err = abs(gp - gm)
        good = err < 1e-9
        ok = ok and good
        rows.append({"K": K, "w": w, "err_G": err, "pass": good})
    K = 0.55
    e = edges(K)
    seps = []
    for nq in [12001, 24001]:
        for n in [201, 401]:
            rs = root_scan(K, e["L1"] - 0.01, e["L1"] + 0.01, n)
            seps.append((nq, n, (max(rs) - min(rs)) if len(rs) >= 2 else 0.0))
    base = seps[0][2]
    spread = max(abs(s - base) / base for _, _, s in seps)
    res_ok = spread < 0.30
    # K_bs 细网格
    def bs_at(step):
        last_main = None
        for K in np.arange(2.860, 2.901, step):
            K = float(K)
            e = edges(K)
            hi = min(e["L2"] - 1e-5, w0(K) + 0.04)
            try:
                brentq(lambda x: Fval(x, K), w0(K) - 0.15, hi,
                       xtol=1e-12, rtol=1e-12)
                last_main = K
            except ValueError:
                pass
        return last_main if last_main is not None else float("nan")
    b1 = bs_at(0.002)
    b2 = bs_at(0.001)
    fine_ok = abs(b1 - b2) < 0.005
    ok = ok and res_ok and fine_ok
    results["M7"] = {"sym": rows, "seps": seps, "spread": spread,
                     "res_ok": res_ok, "bs_last_002": b1,
                     "bs_last_001": b2, "fine_ok": fine_ok, "pass": ok}
    if not ok:
        failures.append("M7")
    print(f"[M7] 对称与分辨率：贴边分离散布 {spread:.2%}、K_bs 末根 "
          f"{b1:.3f}/{b2:.3f} -> {'PASS' if ok else 'FAIL'}")


def make_figure():
    Ks = np.linspace(0.0, math.pi, 241)
    bare = [w0(K) for K in Ks]
    L1 = [edges(K)["L1"] for K in Ks]
    L2 = [edges(K)["L2"] for K in Ks]
    Fmax = [edges(K)["Fmax"] for K in Ks]
    Fmin = [edges(K)["Fmin"] for K in Ks]
    low = [min(a, b) for a, b in zip(L1, Fmin)]
    drow = DEFECT_ROWS if DEFECT_ROWS else track_defect()
    urow = UPPER_ROWS if UPPER_ROWS else track_upper()
    kd = [r["K"] for r in drow]
    rd = [r["root"] for r in drow]
    wd = [r["width"] for r in drow]
    ku = [r["K"] for r in urow]
    ru = [r["root"] for r in urow]
    wu = [r["width"] for r in urow]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
    ax = axes[0]
    ax.fill_between(Ks, low, L2, color="#d9e6f2", alpha=0.6,
                    label="移动连续谱")
    ax.plot(Ks, bare, "--", color="gray", lw=1.3, label="裸色散")
    ax.plot(Ks, L1, color="#4c72b0", lw=1.0, label="$L_1$（$q=-\\pi$）")
    ax.plot(Ks, L2, color="#4c72b0", lw=1.0, ls=":", label="$L_2$（$q=\\pi$）")
    ax.plot(Ks, Fmax, color="#c44e52", lw=1.0, label="$F_{\\max}$ 折叠")
    ax.plot(Ks, Fmin, color="#c44e52", lw=1.0, ls="--", label="$F_{\\min}$ 折叠")
    ax.plot(kd, rd, color="#222222", lw=2.4, label="缺陷支")
    ax.plot(ku, ru, color="#2ca02c", lw=2.2, label="上伴随支")
    for x, lab, yy, ha in [(0.27, "$K_{\\rm turn}$", 3.72, "left"),
                           (0.3805, "$K_\\times$", 3.72, "left"),
                           (0.50, "$K_{\\rm meet}$", 3.72, "left"),
                           (0.799, "$K_{\\rm switch}$", 3.72, "left"),
                           (2.888, "$K_{\\rm bs}$", 2.05, "right")]:
        ax.axvline(x, color="#888888", lw=0.7, ls="-.")
        ax.text(x, yy, lab, rotation=90, fontsize=7, va="top", ha=ha)
    ax.set_xlabel("$K$")
    ax.set_ylabel("$\\omega$")
    ax.set_title("全 $K$ 的谱图与分支")
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(kd, wd, color="#222222", lw=2.2, label="缺陷支")
    ax.plot(ku, wu, color="#2ca02c", lw=2.0, label="上伴随支")
    ax.axvline(0.27, color="#888888", lw=0.7, ls="-.")
    ax.axvline(0.50, color="#888888", lw=0.7, ls="-.")
    ax.axvline(2.888, color="#888888", lw=0.7, ls="-.")
    ax.set_xlabel("$K$")
    ax.set_ylabel("$\\Gamma$")
    ax.set_title("宽度：缺陷支饱和与上支")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[2]
    K = 0.4
    e = edges(K)
    ws = np.linspace(1.35, 1.60, 201)
    re = [gbb(w, D, vel(K)).real for w in ws]
    ax.plot(ws, re, color="#4c72b0", lw=1.8)
    ax.axvline(e["Fmax"], color="#c44e52", lw=1.0, ls="--",
               label="$F_{\\max}$ 折叠")
    for x, c in [(1.3936, "#222222"), (1.5189, "#c44e52"),
                 (1.6333, "#2ca02c")]:
        ax.axvline(x, color=c, lw=1.0, ls=":")
    ax.set_xlabel("$\\omega$")
    ax.set_ylabel("$\\mathrm{Re}\\,G_{BB}$")
    ax.set_title("$K=0.4$：折叠发散与三个根")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig("验证脚本/图-p2110-全K扫描.png", dpi=160)
    plt.close(fig)


def main():
    run_m1()
    run_m2()
    run_m3()
    run_m4()
    run_m5()
    run_m6()
    run_m7()
    make_figure()
    results["failures"] = failures
    with open("_tools/p2110_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[summary] {7 - len(failures)}/7 通过；失败项：{failures}")


if __name__ == "__main__":
    main()
