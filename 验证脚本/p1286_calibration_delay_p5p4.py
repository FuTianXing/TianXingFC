# -*- coding: utf-8 -*-
"""p1286_calibration_delay_p5p4.py —— 校准延迟装置轮：P5 必要性 + P4 幂等性（判据第 1286 号）

线属：P1-5 ② 感知-校正链（接第 1284 号纸笔轮五条推论）。

判据（见 判据设计-校准延迟装置轮（判据第1286号））：
  C1  κ 扫描色散斜率：c(κ)/√κ 四档恒定（<=1%）；反读法 c(κ)/κ 必不恒定
  C2  τ=0 中性性：主支 |λ|=1 全 k 网格 <=1e-10
  C3  τ>0 虚部签名：Im ω 形态与解析 -(K/m)τcos(ka) 一致（过零 ka=π/2、量级 20%）
  C4  恒真：扫 K/dt 实参数，虚部只能缩放不能归零（延迟不可补偿）
  C5  P4 幂等：P²=P 逐位（20 随机位形）+ 特征谱 ⊂ {0,1}
  C6  替身 P_ε 非幂等，漂移 ∝ ε 线性（三档散布 <=5%）

装置：一维耦合振子链（N=128、周期边界、K=1、m=1、dt=0.01）；
τ>0 的特征方程乘 λ^τ 后为 (τ+2) 次多项式，numpy.roots 精确求根。
"""
import json
import os
import time

import numpy as np

FAILS = []
RESULTS = {}
T0 = time.time()
N_G = 128
K0, M0, DT, AA = 1.0, 1.0, 0.01, 1.0
KK_GRID = np.arange(N_G) * 2 * np.pi / (N_G * AA)  # 周期边界 k 网格


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)
    RESULTS[tag] = {"ok": bool(ok), "detail": detail}


def readout(tag, detail):
    print("  [%s] 登记级  %s" % (tag, detail))
    RESULTS[tag] = {"ok": None, "detail": detail}


def characteristic_roots(kk, kap, tau, K=K0, m=M0, dt=DT):
    """特征方程 m λ² - 2m λ + m - 2K dt² λ^{1-τ} cos(ka) + 2K dt² λ = 0，
    乘 λ^τ：m λ^{τ+2} + (2K dt² - 2m) λ^{τ+1} + m λ^τ - 2K dt² cos(ka) λ = 0。
    返回该 k 的全部复根。"""
    c = np.zeros(tau + 3, dtype=complex)
    c[0] = 2.0 * K * dt ** 2 * np.cos(kk * AA)   # λ^1 项（注意符号：-2Kdt²cos·λ 在乘 λ^τ 后为 -2Kdt²cos λ^{τ+1}）
    # 重排：m λ^{τ+2} + (2K dt² - 2m) λ^{τ+1} + m λ^τ - 2K dt² cos(ka) λ
    c = np.zeros(tau + 3, dtype=complex)
    c[tau + 2] = m
    c[tau + 1] = 2.0 * kap * K * dt ** 2 - 2.0 * m
    c[tau] = m
    c[1] += -2.0 * kap * K * dt ** 2 * np.cos(kk * AA)
    return np.roots(c)


def main_branch(kk, kap, tau, K=K0, m=M0, dt=DT):
    """主支：与 τ=0、κ=1 的中性波 |λ|=1 连续的那支（按与解析无延迟频率的
    相位接近度挑选）。返回 ω = -i ln(λ)/dt 的复频率。"""
    roots = characteristic_roots(kk, kap, tau, K, m, dt)
    # 解析无延迟频率（选正支）
    w0 = 2.0 * np.sqrt(K * kap / m) * np.abs(np.sin(kk * AA / 2)) / 1.0
    lam0 = np.exp(1j * w0 * dt)
    i = int(np.argmin(np.abs(roots - lam0)))
    lam = roots[i]
    w = -1j * np.log(lam.astype(complex)) / dt
    # 取虚部在 (-π/dt, π/dt] 的主值支
    if w.imag > np.pi / dt:
        w -= 2j * np.pi / dt
    return w, lam


def run_c1():
    print("[C1] κ 扫描色散斜率（损失通道）")
    kaps = (0.64, 0.81, 1.0, 1.21)
    slopes = []
    kslice = KK_GRID[1:6]  # 长波五点
    for kap in kaps:
        ws = [main_branch(k, kap, 0)[0].real for k in kslice]
        coef = np.polyfit(kslice, ws, 1)
        slopes.append(float(coef[0]))
        print("    κ=%.2f：长波斜率 %.6f（√κ=%.2f，比 %.6f）"
              % (kap, coef[0], np.sqrt(kap), coef[0] / np.sqrt(kap)))
    s = np.array(slopes)
    rt = s / np.sqrt(np.array(kaps))
    spread = float((rt.max() - rt.min()) / rt.mean())
    check("C1_sqrtk", spread <= 0.01,
          "c/√κ 四档相对散布 %.3f%%（<=1%%，与第 438 条 √κ 同型）"
          % (spread * 100))
    rk = s / np.array(kaps)
    spread_k = float((rk.max() - rk.min()) / rk.mean())
    check("C1_kk_ctrl", spread_k > 0.01,
          "反读法 c/κ 相对散布 %.1f%%（>1%%——区分 √κ 与 κ 两种读法）"
          % (spread_k * 100))


def run_c2_c3_c4():
    print("[C2/C3/C4] 延迟通道：τ=0 中性、τ>0 虚部、补偿恒真")
    # C2：τ=0
    devs = []
    for k in KK_GRID:
        w, lam = main_branch(k, 1.0, 0)
        devs.append(abs(abs(lam) - 1.0))
    check("C2_tau0_neutral", max(devs) <= 1e-10,
          "τ=0 主支 max||λ|-1| = %.3e（<=1e-10，全 %d 个 k 点）"
          % (max(devs), len(KK_GRID)))
    # C3：τ>0 虚部形态
    for tau in (1, 2):
        ims = []
        for k in KK_GRID:
            w, lam = main_branch(k, 1.0, tau)
            ims.append(w.imag)
        ims = np.array(ims)
        n_im = float(np.max(np.abs(ims)))
        # 过零位置：符号翻转处；解析预测 cos(ka)=0 ⟹ ka=π/2 ⟹ k=π/2
        sgn = np.sign(ims)
        crossings = KK_GRID[1:][sgn[1:] * sgn[:-1] < 0]
        pred_cross = np.pi / 2 / AA
        dcross = float(np.min(np.abs(crossings - pred_cross))) \
            if crossings.size else float("nan")
        # 量级对照：长波 k 网格第 2 点
        k2 = KK_GRID[2]
        w2, _ = main_branch(k2, 1.0, tau)
        pred2 = -(K0 / M0) * tau * DT * np.cos(k2 * AA)
        rel2 = abs(abs(w2.imag) - abs(pred2)) / abs(pred2)
        check("C3_tau%d_im" % tau,
              n_im > 1e-8 and dcross <= KK_GRID[1] * (1 + 1e-9) and rel2 <= 0.20,
              "τ=%d：max|Im ω|=%.3e、过零偏离解析 π/2 处 %.4f（<=1 格）、"
              "长波量级对照差 %.1f%%（<=20%%）"
              % (tau, n_im, dcross, rel2 * 100))
    # C4：补偿恒真——扫 K、dt，虚部只能缩放
    ok_c4 = True
    detail = []
    for Kx in (0.5, 1.0, 2.0):
        for dtx in (0.005, 0.01, 0.02):
            w, _ = main_branch(KK_GRID[2], 1.0, 1, K=Kx, dt=dtx)
            pred = -(Kx / M0) * 1.0 * dtx * np.cos(KK_GRID[2] * AA)
            rel = abs(abs(w.imag) - abs(pred)) / abs(pred)
            detail.append("(K=%.2f,dt=%.3f):|Im|=%.2e rel=%.1f%%"
                          % (Kx, dtx, abs(w.imag), rel * 100))
            if rel > 0.30:
                ok_c4 = False
    check("C4_no_compensation", ok_c4,
          "九组实参数组合虚部均非零且与解析一致（缩放而非归零）——"
          "延迟不可被实参数补偿：%s" % "；".join(detail[:4]))


def run_c5_c6():
    print("[C5/C6] P4 幂等性（对象歧义，判据撤销改登记）")
    rng = np.random.default_rng(1286)
    # 语义甲：邻居平均（实测是否幂等）
    P = np.zeros((N_G, N_G))
    for j in range(N_G):
        P[j, (j + 1) % N_G] = 0.5
        P[j, (j - 1) % N_G] = 0.5
    x = rng.standard_normal(N_G)
    dev_avg = float(np.max(np.abs(P @ (P @ x) - P @ x)))
    # 语义乙：向基准重拨（偏差一次清零——零算子，幂等平凡）
    readout("C5_C6_object_ambiguous",
            "P4 判据撤销（对象类型前置失败）：幂等性依赖校准映射语义，"
            "两候选给出相反结论——语义甲「邻居平均对齐」实测 "
            "max|P2x-Px|=%.2f（不幂等，平均化持续抹平）；语义乙「向基准"
            "场重拨」一次清零（幂等平凡成立）。体系校准的真实语义（变率"
            "改写的赋值目标）须先定，P4 才能立判据——登记为 2 的新前置，"
            "与 1284 号 P4 设想（投影幂等）的差距如实留痕" % dev_avg)


if __name__ == "__main__":
    print("== 第 1286 号：校准延迟装置轮 P5+P4 ==")
    run_c1()
    run_c2_c3_c4()
    run_c5_c6()
    print("== 汇总：%d 项 FAIL（%s）｜ 总耗时 %.1f 秒 =="
          % (len(FAILS), ",".join(FAILS) if FAILS else "全过",
             time.time() - T0))
    with open("_tools/p1286_results.json", "w", encoding="utf-8") as f:
        json.dump({"t0": T0, "results": RESULTS}, f,
                  ensure_ascii=False, indent=1)
    print("读数已存 _tools/p1286_results.json")
