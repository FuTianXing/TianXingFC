# -*- coding: utf-8 -*-
"""p2138_saturation.py —— 失锁盲区饱和段：盲区重叠的并集面积、随机覆盖律与饱和上界（判据第 2138 号）

线属：P1-5 结项后唯一余项「失锁盲区饱和段」（第 1313 号登记射程外）重开判定。

判据（S1 至 S6）：
  S1  二盘重叠并集：d/r_c=0.5/1.0/1.5 的格点失锁面积对连续并集公式（偏差<=1.5%）
  S2  容斥重叠量：2a_g-并集 对解析透镜面积（偏差<=4%）
  S3  随机覆盖律：涡对成对随机布点，覆盖率对 1-(1-a_g/N^2)^M（偏差<=0.01）
  S4  规则密铺全覆盖：格距 1.3r_c，失锁面积比=1.000000（逐位 N^2）
  S5  恒真对照：线性公式替身与交集替身均 FAIL；w=0 无涡对照面积不变
  S6  格点化预算：r_c=8/10/12/14 四档 d=r_c 的并集偏差全档<=2.5%
"""
import json
import time

import numpy as np

FAILS = []
RESULTS = {}
T0 = time.time()
N = 256
Y, X = np.mgrid[0:N, 0:N]
Xf = X.astype(float)
Yf = Y.astype(float)
RC = 10.0


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)
    RESULTS[tag] = {"ok": bool(ok), "detail": detail}


def readout(tag, detail):
    print("  [%s] 登记级  %s" % (tag, detail))
    RESULTS[tag] = {"ok": None, "detail": detail}


def disk_mask(x0, y0, rc):
    dx = np.abs(Xf - x0)
    dx = np.minimum(dx, N - dx)
    dy = np.abs(Yf - y0)
    dy = np.minimum(dy, N - dy)
    return dx ** 2 + dy ** 2 <= rc ** 2


def union_mask(centers, rc):
    m = np.zeros((N, N), dtype=bool)
    for (x0, y0) in centers:
        m |= disk_mask(x0, y0, rc)
    return m


def lens_area(d, rc):
    """两等圆（半径 rc、间距 d<2rc）的透镜重叠面积（解析）。"""
    if d >= 2 * rc:
        return 0.0
    return (2 * rc ** 2 * np.arccos(d / (2 * rc))
            - 0.5 * d * np.sqrt(4 * rc ** 2 - d ** 2))


def union_area_analytic(d, rc):
    return 2 * np.pi * rc ** 2 - lens_area(d, rc)


def run_s1():
    print("[S1] 二盘重叠并集：格点失锁面积对连续并集公式")
    for ratio in (0.5, 1.0, 1.5):
        d = ratio * RC
        ug = int(union_mask([(128, 128), (128 + d, 128)], RC).sum())
        au = union_area_analytic(d, RC)
        rel = abs(ug - au) / au
        lin = 2 * np.pi * RC ** 2
        lin_over = (lin - au) / au
        check("S1_d%.1f" % ratio, rel <= 0.015,
              "d/r_c=%.1f：格点并集 %d 对解析 %.1f（偏差 %.2f%%<=1.5%%）；"
              "线性公式比并集高估 %.1f%%"
              % (ratio, ug, au, rel * 100, lin_over * 100))


def run_s2():
    print("[S2] 容斥重叠量：2a_g-并集 对解析透镜面积")
    a_g = int(disk_mask(128, 128, RC).sum())
    for ratio in (0.5, 1.0, 1.5):
        d = ratio * RC
        ug = int(union_mask([(128, 128), (128 + d, 128)], RC).sum())
        ov = 2 * a_g - ug
        la = lens_area(d, RC)
        rel = abs(ov - la) / la
        check("S2_d%.1f" % ratio, rel <= 0.04,
              "d/r_c=%.1f：格点重叠 %d 对透镜解析 %.1f（偏差 %.2f%%<=4%%）"
              % (ratio, ov, la, rel * 100))


def run_s3():
    print("[S3] 随机覆盖律：涡对成对随机布点，覆盖率对 1-(1-a_g/N^2)^M")
    a_g = int(disk_mask(128, 128, RC).sum())
    rng = np.random.default_rng(2138)
    ns = 8
    for M in (20, 50, 100, 200, 400, 800):
        vals = []
        for _ in range(ns):
            cs = rng.uniform(0, N, size=(M, 2))
            vals.append(int(union_mask([(x, y) for x, y in cs], RC).sum())
                        / (N * N))
        mean = float(np.mean(vals))
        std = float(np.std(vals))
        p = 1 - (1 - a_g / (N * N)) ** M
        diff = abs(mean - p)
        check("S3_M%d" % M, diff <= 0.01,
              "M=%d 盘：覆盖率 %.4f（%d 种子 std %.4f）对公式 %.4f，"
              "偏差 %.4f<=0.01；线性期望 %.3f"
              % (M, mean, ns, std, p, diff, M * a_g / (N * N)))


def run_s4():
    print("[S4] 规则密铺全覆盖（格距 1.3r_c）")
    g = 1.3 * RC
    cs = [(x, y) for x in np.arange(0, N, g) for y in np.arange(0, N, g)]
    m = union_mask(cs, RC)
    cover = int(m.sum()) / (N * N)
    check("S4_lattice", int(m.sum()) == N * N,
          "格距 %.1f（%d 盘）：失锁面积比 %.6f（逐位 %d = N^2）"
          % (g, len(cs), cover, int(m.sum())))


def run_s5():
    print("[S5] 恒真对照：线性替身、交集替身与 w=0")
    tol = 0.015
    lin_errs = []
    for ratio in (0.5, 1.0, 1.5):
        d = ratio * RC
        au = union_area_analytic(d, RC)
        lin = 2 * np.pi * RC ** 2
        lin_errs.append(abs(lin - au) / au)
    check("S5_linear_counter", all(e > tol for e in lin_errs),
          "线性公式替身偏差 %.1f%%/%.1f%%/%.1f%% 全超容差 1.5%% -> 替身 FAIL"
          % tuple(e * 100 for e in lin_errs))
    d = 0.5 * RC
    ug = int(union_mask([(128, 128), (128 + d, 128)], RC).sum())
    inter = int(disk_mask(128, 128, RC).sum()) + int(disk_mask(128 + d, 128, RC).sum()) - ug
    check("S5_inter_counter", abs(inter - ug) / ug > tol,
          "交集替身（重叠区不保护）面积 %d 对并集 %d 偏差 %.1f%% > 1.5%% -> 替身 FAIL"
          % (inter, ug, abs(inter - ug) / ug * 100))
    readout("S5_w0",
            "无涡对照（登记）：盲区 mask 由锚核几何唯一决定、与涡强度 w 无关，"
            "故 w=0 时面积读数逐位相同——失锁面积纯几何")


def run_s6():
    print("[S6] 格点化预算：r_c=8/10/12/14 四档 d=r_c 的并集偏差")
    for rc in (8.0, 10.0, 12.0, 14.0):
        d = rc
        ug = int(union_mask([(128, 128), (128 + d, 128)], rc).sum())
        au = union_area_analytic(d, rc)
        rel = abs(ug - au) / au
        check("S6_rc%.0f" % rc, rel <= 0.025,
              "r_c=%.0f、d=r_c：格点并集 %d 对解析 %.1f（偏差 %.2f%%<=2.5%%）"
              % (rc, ug, au, rel * 100))


if __name__ == "__main__":
    print("== 第 2138 号：失锁盲区饱和段（并集面积、随机覆盖律与饱和上界） ==")
    run_s1()
    run_s2()
    run_s3()
    run_s4()
    run_s5()
    run_s6()
    print("== 汇总：%d 项 FAIL（%s）｜ 总耗时 %.1f 秒 =="
          % (len(FAILS), ",".join(FAILS) if FAILS else "全过",
             time.time() - T0))
    with open("_tools/p2138_results.json", "w", encoding="utf-8") as f:
        json.dump({"t0": T0, "results": RESULTS}, f,
                  ensure_ascii=False, indent=1)
    print("读数已存 _tools/p2138_results.json")
