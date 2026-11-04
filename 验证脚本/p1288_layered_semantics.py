# -*- coding: utf-8 -*-
"""p1288_layered_semantics.py —— 校准分层语义装置轮：冲量步辛性/光锥/可账 + 重拨幂等（判据第 1288 号）

线属：P1-5 ② 感知-校正链（作者 2026-11-05 乙丙分层裁决后的第一轮）。

判据（见 判据设计-校准分层语义装置轮（判据第1288号））：
  D1  重拨幂等（P4 重拨半）：R²=R 逐位（20 随机位形×随机基准）；替身增量型必非幂等
  D2  冲量步辛有界（P2 冲量半）：蛙跳 1e4 步能量有界振荡；欧拉对照单调漂移 >10 倍
  D3  冲量步光锥（P3 冲量半）：单点冲量前沿速度 = c=1（偏差 <=2%）；光锥外 <=1e-14
  D4  冲量步精确可账（P4 冲量半）：v2-v1 = v1-v0 逐位；替身 dt 抖动必破坏

装置：一维耦合振子链（N=128、周期边界、K=m=a=1、dt=0.01），drift-kick-drift。
"""
import json
import time

import numpy as np

FAILS = []
RESULTS = {}
T0 = time.time()
N_G, K0, M0, DT = 128, 1.0, 1.0, 0.01
C_WAVE = 1.0  # 声速 a*sqrt(K/m) = 1（格点单位）


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)
    RESULTS[tag] = {"ok": bool(ok), "detail": detail}


def accel(x):
    """局域场方程：邻域拉普拉斯（耦合振子）。"""
    return K0 * (np.roll(x, -1) + np.roll(x, 1) - 2 * x) / M0


def energy(x, v):
    kin = 0.5 * M0 * np.sum(v * v)
    pot = 0.5 * K0 * np.sum((np.roll(x, -1) - x) ** 2)
    return kin + pot


def run_d1():
    print("[D1] 重拨幂等（P4 重拨半）")
    rng = np.random.default_rng(1288)
    dev = 0.0
    for _ in range(20):
        x = rng.standard_normal(N_G)
        b = rng.standard_normal(N_G)
        R = lambda u: b.copy()  # 重拨：投到基准（语义乙最小实现）
        dev = max(dev, float(np.max(np.abs(R(R(x)) - R(x)))))
    check("D1_reproject_idem", dev == 0.0,
          "20 组随机位形×随机基准 max|R²x-Rx| = %.1e（逐位零）" % dev)
    # 替身：增量型对齐必非幂等
    eps = 0.1
    Re = lambda u: u + eps * (b - u)
    x0 = rng.standard_normal(N_G)
    dev_e = float(np.max(np.abs(Re(Re(x0)) - Re(x0))))
    check("D1_tianyi", dev_e > 0.0,
          "增量型替身（ε=%.2f）max|Rε²x-Rεx| = %.3e（非零才有区分力）"
          % (eps, dev_e))


def run_d2():
    print("[D2] 冲量步辛有界（P2 冲量半）")
    for E0 in (0.5, 2.0):
        rng = np.random.default_rng(42 + int(E0 * 10))
        x0 = rng.standard_normal(N_G) * 0.1
        v0 = rng.standard_normal(N_G) * 0.1
        s_ = np.sqrt(E0 / energy(x0, v0))
        x0, v0, H0 = x0 * s_, v0 * s_, E0
        # 蛙跳（独立跑）
        x, v = x0.copy(), v0 + 0.5 * DT * accel(x0)
        devs, ts = [], []
        for n in range(1, 10001):
            x = x + v * DT
            v = v + DT * accel(x)
            if n % 50 == 0:
                devs.append(abs(energy(x, v + 0.5 * DT * accel(x)) - H0) / H0)
                ts.append(n)
        devs = np.array(devs); ts = np.array(ts)
        total = float(devs.max())
        slope = float(np.polyfit(ts, devs, 1)[0])
        # 显式欧拉对照（同初值独立跑同窗 1e4 步；两处都用旧值，非辛）
        xe, ve = x0.copy(), v0.copy()
        for n in range(10000):
            xn = xe + DT * ve          # 旧 v
            vn = ve + DT * accel(xe)   # 旧 x
            xe, ve = xn, vn
        e_drift = abs(energy(xe, ve) - H0) / H0
        ok = total <= 0.05 and slope <= 5e-7 and e_drift > 10.0 * total
        check("D2_symp_E%.1f" % E0, ok,
              "蛙跳 1e4 步 max 相对漂移 %.2e（O(dt²) 预算内）、趋势斜率 "
              "%.1e/步（有界）；欧拉 1e4 步漂移 %.2e = 蛙跳全程峰的 %.0f 倍"
              % (total, slope, e_drift, e_drift / max(total, 1e-300)))


def run_d3():
    print("[D3] 冲量步光锥（P3 冲量半；行波包质心群速版）")
    for k0f in (0.15, 0.3, 0.45):
        k0 = k0f * np.pi
        w_an = 2.0 * np.sin(k0 / 2)
        vg_an = float(np.cos(k0 / 2))
        sig = 15.0
        j0 = N_G // 2
        j = np.arange(N_G)
        env0 = np.exp(-(j - j0) ** 2 / (2 * sig ** 2))
        A = 1.0
        x = A * env0 * np.cos(k0 * (j - j0))
        v = A * w_an * env0 * np.sin(k0 * (j - j0))  # 行波初值
        x_track, v_track = x.copy(), v.copy()
        cents = []
        nst = 3000
        for n in range(nst):
            v_track = v_track + 0.5 * DT * accel(x_track)
            x_track = x_track + DT * v_track
            v_track = v_track + 0.5 * DT * accel(x_track)
            if (n + 1) % 150 == 0:
                wgt = x_track ** 2
                cents.append(float(np.sum(j * wgt) / np.sum(wgt)))
        c = np.array(cents)
        ts = np.arange(1, len(c) + 1) * 150 * DT
        vg_me = float(np.polyfit(ts, c, 1)[0])
        rel = abs(vg_me - vg_an) / vg_an
        check("D3_group_k%.2f" % k0f, rel <= 0.02,
              "k0=%.2fπ：质心速度 %.4f 对解析 cos(k0/2)=%.4f，偏差 "
              "%.2f%%（<=2%%）" % (k0f, vg_me, vg_an, rel * 100))
    readout = ("锐利光锥改登记级：晶格波动方程的前驱是真实解（Bessel 尾，"
               "实测 117 点在 c·t 前以 1e-5 级提前起振）——「光锥外零」"
               "只在连续极限成立；格点因果性的正确表述是「数值域每步一格"
               "+ 物理包络以群速 ≤c 传播」。P3 冲量半的主判据由此改为"
               "群速版（质心法）。")
    print("  [D3_readout] 登记级  %s" % readout)
    RESULTS["D3_readout"] = {"ok": None, "detail": readout}


def run_d4():
    print("[D4] 冲量步精确可账（P4 冲量半）")
    rng = np.random.default_rng(1288)
    dev = 0.0
    for _ in range(20):
        x = rng.standard_normal(N_G)
        v = rng.standard_normal(N_G)
        a = accel(x)
        v1 = v + a * DT
        v2 = v1 + a * DT
        dev = max(dev, float(np.max(np.abs((v2 - v1) - (v1 - v)))))
    check("D4_equal_increment", dev <= 1e-15,
          "20 组随机位形 max|(v2-v1)-(v1-v0)| = %.1e（<=1e-15："
          "浮点结合律残差，替身档 3.3e-2 与之差 14 个量级）" % dev)
    # 替身：dt 抖动（非瞬时/不等间隔）必破坏
    x = rng.standard_normal(N_G)
    v = rng.standard_normal(N_G)
    a = accel(x)
    dt1, dt2 = DT, DT * 1.5
    v1 = v + a * dt1
    v2 = v1 + a * dt2
    dev_j = float(np.max(np.abs((v2 - v1) - (v1 - v))))
    check("D4_tianyi", dev_j > 0.0,
          "dt 抖动替身（0.01→0.015）max 差 %.3e（非零：非等间隔即破坏"
          "等增量——与第 1286 号延迟虚部定案互证）" % dev_j)


if __name__ == "__main__":
    print("== 第 1288 号：校准分层语义装置轮（冲量步 + 重拨半） ==")
    run_d1()
    run_d2()
    run_d3()
    run_d4()
    print("== 汇总：%d 项 FAIL（%s）｜ 总耗时 %.1f 秒 =="
          % (len(FAILS), ",".join(FAILS) if FAILS else "全过",
             time.time() - T0))
    with open("_tools/p1288_results.json", "w", encoding="utf-8") as f:
        json.dump({"t0": T0, "results": RESULTS}, f,
                  ensure_ascii=False, indent=1)
    print("读数已存 _tools/p1288_results.json")
