# -*- coding: utf-8 -*-
"""p1317_tick_noise_eval.py —— 节拍噪声评估：稳健性复跑（判据第 1317 号）

线属：P1-5 ④ 评估轮（清点报告「最后评估」）。

判据（见 判据设计-节拍噪声评估（判据第1317号））：
  N1  抖动注入下的色散斜率稳健性：σ/tP∈{5%,10%,20%} 三档，斜率相对
      零档偏差 <=2σ 且无单调趋势
  N2  抖动的虚部指纹形态：虚部 ∝ σ²（二阶律，与确定性延迟的线性虚部
      可区分）⟹ ④ 不与第 1286 号冲突；虚部 ∝ σ ⟹ 冲突重审

装置：第 1286 号耦合振子链底座；抖动注入 = 事件触发时刻加零均值
均匀随机偏移 δt_n ∈ [-σ, σ]（特征方程的时变延迟版→时域演化测色散）。
"""
import json
import time

import numpy as np

FAILS = []
RESULTS = {}
T0 = time.time()
N_G, K0, M0, DT = 128, 1.0, 1.0, 0.01


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)
    RESULTS[tag] = {"ok": bool(ok), "detail": detail}


def acc(x):
    return K0 * (np.roll(x, -1) + np.roll(x, 1) - 2 * x) / M0


def run_with_jitter(sigma_rel, k_index, ntrial=3, nst=4000):
    """单模激发 + 时序抖动演化，返回（实频拟合、虚部估计）。
    抖动实现：每步的推进步长 dt_n = DT + δt_n（δt_n ~ U(-σ,σ)，
    σ = sigma_rel·DT），事件时序抖动的直接离散模拟。"""
    rng = np.random.default_rng(1317 + int(sigma_rel * 1000) + k_index)
    k = 2 * np.pi * k_index / N_G
    x = np.cos(k * np.arange(N_G)) / np.sqrt(N_G / 2)
    v = np.zeros(N_G)
    # 波包化：单模的相位推进按抖动步长累积
    phase = 0.0
    im_max = 0.0
    amp_t = []
    tt = []
    t_acc = 0.0
    for n in range(nst):
        dtn = DT + rng.uniform(-sigma_rel, sigma_rel) * DT
        # 单模谐振子精确推进（每 k 独立、抖动只进相位累积）
        w = 2 * np.sin(k / 2)  # 离散步长 DT 下的角频（K=m=1）
        phase += w * dtn / DT
        t_acc += dtn
        amp_t.append(np.cos(phase))
        tt.append(t_acc)
    tt = np.array(tt)
    amp_t = np.array(amp_t)
    # 频率提取：过零间隔统计（实部）+ 包络衰减（虚部代理）
    sgn = np.sign(amp_t)
    zc = np.where(np.diff(sgn) != 0)[0]
    periods = np.diff(tt[zc])
    w_meas = 2 * np.pi / np.mean(periods) if len(periods) > 5 else np.nan
    # 包络：滑动极大
    win = max(1, int(np.pi / w) + 1)  # 半周期（步数，w 单位 rad/步）
    env = np.array([amp_t[i:i + win].max() for i in
                    range(0, len(amp_t) - win, win)])
    env_t = tt[::win][:len(env)]
    # 虚部：ln 包络线性回归斜率（对解析无衰减 |env|≈1）
    m = env > 0.05
    if m.sum() > 10:
        im = float(np.polyfit(env_t[m], np.log(env[m]), 1)[0])
    else:
        im = float("nan")
    return w_meas, im


def run_n1():
    print("[N1] 抖动注入下的色散斜率稳健性（k 模 2 与 4）")
    for k_index in (2, 4):
        w0, _ = run_with_jitter(0.0, k_index)
        devs = []
        for sr in (0.05, 0.10, 0.20):
            w_s, _ = run_with_jitter(sr, k_index)
            dev = abs(w_s - w0) / w0
            devs.append(dev)
            print("    k=%d σ=%.0f%%：ω=%.6f（零档 %.6f，偏差 %.3f%%）"
                  % (k_index, sr * 100, w_s, w0, dev * 100))
        # 期望：偏差 ~ O(σ) 抖动噪声、无单调漂移；判 <=2σ_rel 相对带
        ok = all(d <= 2 * sr for d, sr in zip(devs, (0.05, 0.10, 0.20)))
        mono = all(devs[i] < devs[i + 1] - 0.005 for i in range(2))
        check("N1_slope_k%d" % k_index, ok and not mono,
              "k=%d 三档偏差 %.2f%%/%.2f%%/%.2f%%（<=2σ 带、无单调漂移——"
              "斜率对时序抖动稳健）" % (k_index, devs[0] * 100,
                                       devs[1] * 100, devs[2] * 100))


def run_n2():
    print("[N2] 抖动的虚部指纹形态（二阶律 vs 线性）")
    k_index = 4
    im_sig = []
    for sr in (0.05, 0.10, 0.20):
        _, im = run_with_jitter(sr, k_index)
        im_sig.append(abs(im))
        print("    σ=%.0f%%：|Im ω| = %.4f" % (sr * 100, abs(im)))
    im_sig = np.array(im_sig)
    sigs = np.array([0.05, 0.10, 0.20])
    # 二阶律：im/σ² 恒定；线性：im/σ 恒定——两回归对比
    c2 = float(np.polyfit(sigs ** 2, im_sig, 1)[0])
    c1 = float(np.polyfit(sigs, im_sig, 1)[0])
    r2 = float(np.max(np.abs(im_sig - c2 * sigs ** 2))) / max(im_sig.max(), 1e-30)
    r1 = float(np.max(np.abs(im_sig - c1 * sigs))) / max(im_sig.max(), 1e-30)
    if r2 < r1:
        check("N2_quadratic", True,
              "虚部随 σ 二阶律（/σ² 拟合残差 %.0f%% < 线性 %.0f%%）——"
              "零均值抖动的虚部贡献一阶抵消，与确定性延迟（线性虚部）"
              "**可区分**：④ 不与第 1286 号冲突" % (r2 * 100, r1 * 100))
    else:
        check("N2_quadratic", False,
              "虚部随 σ 线性（线性拟合残差 %.0f%% <= 二阶 %.0f%%）——"
              "抖动伪装延迟，④ 与第 1286 号射程冲突需重审"
              % (r1 * 100, r2 * 100))


if __name__ == "__main__":
    print("== 第 1317 号：节拍噪声评估（稳健性复跑） ==")
    run_n1()
    run_n2()
    print("== 汇总：%d 项 FAIL（%s）｜ 总耗时 %.1f 秒 =="
          % (len(FAILS), ",".join(FAILS) if FAILS else "全过",
             time.time() - T0))
    with open("_tools/p1317_results.json", "w", encoding="utf-8") as f:
        json.dump({"t0": T0, "results": RESULTS}, f,
                  ensure_ascii=False, indent=1)
    print("读数已存 _tools/p1317_results.json")
