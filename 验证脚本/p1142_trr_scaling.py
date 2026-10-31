# -*- coding: utf-8 -*-
"""第 1142 号：时标律幂律标度正式确认（预言条目一的判据背书）。

S4 起草条目一（辐射反作用时标律 t_rr = E_bind/P_dev ∝ MTOT^{-1/3}）的
幂律指数此前依赖「源模型细节」的降级理由。本轮把标度做成正式判据：
t_rr = MTOT/P_in（E_scale=MTOT 保守口径），P_in 五档标度已逐位
（第 1132 号 V1），三档 t_rr 读数（280.1/211.2/187.5）对手工复核
（预言比 1.326/1.494）逐位命中——本轮装置复跑 + sponge 装置对照，
把幂律钉成判据。

判据：
  T1  t_rr 三档对 MTOT^{-1/3} 标度：散布 <1%（误差预算：P_in 标度
      逐位 + 窗口平均，预算放宽到 1%）
  T2  跨装置咬合：sponge 装置（域 80）MTOT=1 档 t_rr 对 200 域读数
      偏差 <3%（域缩+窗口口径差）
  T3  恒真替身：t_rr/MTOT^{-1} 恒定替身（幂指数 -1）与 t_rr 恒定
      替身（幂指数 0）均显著偏离——-1/3 非邻值
  T4  协议稳定：P_in 双窗口漂移 <5%（1135 号 M5 复测）

运行：python 验证脚本/p1142_trr_scaling.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import importlib.util

spec = importlib.util.spec_from_file_location(
    "p1078", "验证脚本/p1078_inner_boundary_5pt.py")
p1078 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p1078)

A_SRC = p1078.A_SRC
FAIL = []
DT = 0.01
ELL = 2
OM = 1.0
TAU_AVG = np.pi / OM
MTOTS = [0.3, 0.7, 1.0]
WIN = (100.0, 125.0)
W1, W2 = (100.0, 112.5), (112.5, 125.0)
REF_1135 = 185.5      # 第 1135/1136 号 sponge 装置 MTOT=1 档读数


def run_pin(mtot, nr, tmax=150.0, sponge=False):
    """复刻 1132 号循环（无回写）累积 P_in；sponge=True 用域 80 阻尼。"""
    H = 0.1
    p1078.MTOT = mtot
    p1078.OM = OM / 2.0
    p1078.W0 = OM
    r = (np.arange(nr) + 0.5) * H
    geo = ELL * (ELL + 1.0) / r ** 2
    a_k = (mtot / p1078.OM ** 2) ** (1.0 / 3.0)
    Aq = 2 * p1078.MU * a_k ** 2 * p1078.OM ** 2
    W = p1078.shell(r, A_SRC)
    src_amp = 8 * np.pi * Aq * W * r
    gam = np.zeros_like(r)
    if sponge:
        m = r >= 60.0
        gam[m] = 0.5 * ((r[m] - 60.0) / (nr * H - 60.0)) ** 2
    nsteps = int(tmax / DT)
    P_in_t = np.zeros(nsteps)
    v0 = np.zeros(nr)
    v1 = np.zeros(nr)
    for k in range(nsteps):
        tk = (k + 1) * DT
        src = src_amp * np.sin(OM * tk)
        rhs = p1078.lap5(v1, ELL) - geo * v1 + src
        v2 = (2 * v1 - v0 + DT ** 2 * rhs + gam * DT * v0) / (1 + gam * DT)
        v0, v1 = v1, v2
        ut = (v2 - v0) / (2 * DT)
        P_in_t[k] = np.sum(src * ut) * H
    t = (np.arange(nsteps) + 1) * DT
    return t, P_in_t


def main():
    print("=" * 78)
    print("第 1142 号：时标律幂律标度正式确认")
    print("=" * 78)
    print("  口径：t_rr = MTOT / P_in（E_scale=MTOT 保守口径，G=1）")
    print("  预言：t_rr ∝ MTOT^{-1/3}（P_in ∝ MTOT^{4/3}，第 1132 号 V1 逐位）")

    # ---------------- T1 标度 ----------------
    print("\n[T1] 三档 t_rr 对 MTOT^{-1/3} 标度（200 域，窗口 [100,125]）")
    trrs = []
    for mtot in MTOTS:
        t, pin = run_pin(mtot, 2000)
        msk = (t >= WIN[0]) & (t <= WIN[1])
        pin_m = float(np.mean(pin[msk]))
        trr = mtot / pin_m
        trrs.append(trr)
        print("  MTOT=%.1f: P_in=%.4e  t_rr=%.1f" % (mtot, pin_m, trr))
    ms = np.array(MTOTS, dtype=float)
    sc = np.array(trrs) * ms ** (1.0 / 3.0)
    d1 = max(sc) / min(sc) - 1.0
    t1 = d1 < 0.01
    for m, tr, s in zip(MTOTS, trrs, sc):
        print("  MTOT=%.1f: t_rr·MTOT^{1/3}=%.2f" % (m, s))
    print("  标度散布 %.5f（限 0.01）" % d1)
    print("  [T1] %s" % ("PASS" if t1 else "FAIL"))
    if not t1:
        FAIL.append("T1")

    # ---------------- T2 跨装置咬合 ----------------
    print("\n[T2] 跨装置咬合：sponge 装置（域 80）MTOT=1 档")
    t, pin = run_pin(1.0, 800, sponge=True)
    msk = (t >= WIN[0]) & (t <= WIN[1])
    pin_s = float(np.mean(pin[msk]))
    trr_s = 1.0 / pin_s
    dev = abs(trr_s / trrs[-1] - 1.0)
    dev_ref = abs(trr_s / REF_1135 - 1.0)
    t2 = dev < 0.03
    print("  t_rr(sponge)=%.1f  对 200 域 %.1f 偏差 %.2f%%（限 3%%）"
          % (trr_s, trrs[-1], dev * 100))
    print("  对第 1135/1136 号登记值 185.5 偏差 %.2f%%" % (dev_ref * 100))
    print("  [T2] %s" % ("PASS" if t2 else "FAIL"))
    if not t2:
        FAIL.append("T2")

    # ---------------- T3 恒真替身 ----------------
    print("\n[T3] 恒真替身：幂指数 -1 与 0 的邻值判别")
    f_m1 = max(np.array(trrs) * np.array(MTOTS)) / min(np.array(trrs)
                                                       * np.array(MTOTS)) - 1.0
    f_0 = max(trrs) / min(trrs) - 1.0
    t3 = f_m1 > 0.10 and f_0 > 0.10
    print("  替身一（t_rr∝MTOT^{-1}）：t_rr·MTOT 散布 %.4f（须 >0.10）" % f_m1)
    print("  替身二（t_rr 恒定）：散布 %.4f（须 >0.10）" % f_0)
    print("  [T3] %s  ——-1/3 幂指数非邻值可替" % ("PASS" if t3 else "FAIL"))
    if not t3:
        FAIL.append("T3")

    # ---------------- T4 协议稳定 ----------------
    print("\n[T4] P_in 双窗口稳定（MTOT=1，200 域）")
    t, pin = run_pin(1.0, 2000)
    p1 = float(np.mean(pin[(t >= W1[0]) & (t <= W1[1])]))
    p2 = float(np.mean(pin[(t >= W2[0]) & (t <= W2[1])]))
    dev4 = abs(p2 / p1 - 1.0)
    t4 = dev4 < 0.05
    print("  P_in=%.4e vs %.4e，漂移 %.5f（限 0.05）" % (p1, p2, dev4))
    print("  [T4] %s" % ("PASS" if t4 else "FAIL"))
    if not t4:
        FAIL.append("T4")

    print("\n判据 %d/4" % (4 - len(FAIL))
          + ("，FAIL: %s" % FAIL if FAIL else ""))
    if FAIL:
        sys.exit(1)
    print("第 1142 号：检验执行完成——时标律幂律指数钉死，条目一定级支撑增强。")


if __name__ == "__main__":
    main()
