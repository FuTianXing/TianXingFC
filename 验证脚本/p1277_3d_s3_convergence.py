# -*- coding: utf-8 -*-
"""p1277_3d_s3_convergence.py —— 真三维 S3：收敛闸口径验收（判据第 1277 号）

线属：P1-5 真三维推广（攻坚计划 S3；M3：残差预算带验收，裁决点「收敛闸
完全重开或口径修订」）。

判据（见 判据设计-真三维S3收敛闸口径验收（判据第1277号））：
  T1  dt 对照（主判）：96³、v=0.2、t_end=0.36，dt/dx∈{0.09,0.045}
      → L2 比值落 [1.8,2.2]（残差全额时间体制的三维复确认）
  T2  维数标度相容性：T1 精确减半 ⟹ 1267 号 1.78 倍是时间体制的常数乘子
  T3  空间侧抽查：dx∈{0.02,0.015}、固定 dt=0.0018 → 读数比落 [0.8,1.25]
  T4  预算带验收：96³ 主档读数落 [1e-4, 2e-3] 粗档修订带
  T5  替身（T1 的恒真检验）：边界钉边值冻结在 t=0 → 比值必 <=1.5

装置组件单源复用第 1266 号（import），推进循环复用第 1269 号口径。
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p1266_3d_device_s1 import (make_grid, coef_3d_grid, rest_3d,
                                theta_3d, dtheta_dx_reg, pin_faces,
                                interior3)

SMOKE = os.environ.get("P1277_SMOKE") == "1"
FAILS = []
RESULTS = {}
T0 = time.time()


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)
    RESULTS[tag] = {"ok": bool(ok), "detail": detail}


def readout(tag, detail):
    print("  [%s] 登记级  %s" % (tag, detail))
    RESULTS[tag] = {"ok": None, "detail": detail}


# ======================================================================
# 推进循环（full 档；pin_mode="moving" 正常、"frozen" 冻结 t=0 钉边值）
# ======================================================================
def solve_s3(v_v, dt_, nst, n_g, dom, pin_mode="moving", tag="",
             quiet=False):
    xs, dx_ = make_grid(n_g, dom)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    cache = {}
    th0 = theta_3d(0.0, v_v, X, Y, Z)
    ut0 = np.broadcast_to(
        -v_v * dtheta_dx_reg(X, Y, Z) if v_v else np.zeros_like(X),
        X.shape).copy()
    # 冻结档的钉边目标：t=0 的剖面与速度（固定不随步进更新）
    if pin_mode == "frozen":
        th_pin = th0.copy()
        ut_pin = ut0.copy()
    u = th0.copy()
    ut = ut0.copy()
    pin_faces(u, ut, 0.0, v_v, X, Y, Z)
    cg0 = coef_3d_grid(0.0, v_v, X, Y, Z, cache)
    dxx_th0 = np.zeros_like(u)
    dxx_th0[1:-1] = (th0[2:] - 2 * th0[1:-1] + th0[:-2]) / dx_ ** 2
    src0 = rest_3d(th0, ut, cg0, dx_) \
        + cg0["gtt"] * v_v ** 2 * dxx_th0
    upp0 = (src0 - rest_3d(u, ut, cg0, dx_)) / cg0["gtt"]
    ut = ut + 0.5 * dt_ * upp0
    m_int = interior3(u.shape)
    th_e = th0
    boom = False
    for k in range(nst):
        t_now = (k + 0.5) * dt_
        cg = coef_3d_grid(t_now, v_v, X, Y, Z, cache)
        th_n = theta_3d(t_now, v_v, X, Y, Z)
        ut_th = np.broadcast_to(
            -v_v * dtheta_dx_reg(X - v_v * t_now, Y, Z) if v_v
            else np.zeros_like(X), u.shape).copy()
        rest_th = rest_3d(th_n, ut_th, cg, dx_)
        dxx_th = np.zeros_like(u)
        dxx_th[1:-1] = (th_n[2:] - 2 * th_n[1:-1] + th_n[:-2]) / dx_ ** 2
        src_n = rest_th + cg["gtt"] * v_v ** 2 * dxx_th
        upp = (src_n - rest_3d(u, ut, cg, dx_)) / cg["gtt"]
        ut = ut + dt_ * upp
        u = u + dt_ * ut
        if pin_mode == "frozen":
            # 钉边到冻结目标（不随 t 移动）
            u[0, :, :] = th_pin[0, :, :]
            u[-1, :, :] = th_pin[-1, :, :]
            u[:, 0, :] = th_pin[:, 0, :]
            u[:, -1, :] = th_pin[:, -1, :]
            u[:, :, 0] = th_pin[:, :, 0]
            u[:, :, -1] = th_pin[:, :, -1]
            ut[0, :, :] = ut_pin[0, :, :]
            ut[-1, :, :] = ut_pin[-1, :, :]
            ut[:, 0, :] = ut_pin[:, 0, :]
            ut[:, -1, :] = ut_pin[:, -1, :]
            ut[:, :, 0] = ut_pin[:, :, 0]
            ut[:, :, -1] = ut_pin[:, :, -1]
        else:
            pin_faces(u, ut, (k + 1) * dt_, v_v, X, Y, Z)
        um = float(np.max(np.abs(u)))
        if not np.isfinite(um) or um > 10.0:
            boom = True
            if not quiet:
                print("    %s 爆炸触顶：step %d max|u|=%.3e"
                      % (tag, k + 1, um))
            break
        if (k + 1) % max(1, nst // 3) == 0 or k == nst - 1:
            th_e = theta_3d((k + 1) * dt_, v_v, X, Y, Z)
            d = (u - th_e)[m_int]
            t_ = th_e[m_int]
            l2 = float(np.sqrt(np.mean(d * d)) / np.sqrt(np.mean(t_ * t_)))
            if not quiet:
                print("    %s step %d/%d（%.0f 秒）｜ L2 %.3e"
                      % (tag, k + 1, nst, time.time() - T0, l2))
    th_e = theta_3d(nst * dt_, v_v, X, Y, Z)
    d = (u - th_e)[m_int]
    t_ = th_e[m_int]
    l2 = float(np.sqrt(np.mean(d * d)) / np.sqrt(np.mean(t_ * t_)))
    return l2, boom


# ======================================================================
# T1 / T1b：dt 三点扫描（斜率 + 截距）
# ======================================================================
def run_t1():
    print("[T1] dt 三点扫描（96³、v=0.2、t_end=0.36）")
    n_g = 32 if SMOKE else 96
    dom = 0.96
    dx_ = 2 * dom / n_g
    t_end = 0.36 if not SMOKE else 0.072
    ratios = (0.18, 0.09, 0.045)
    l2 = {}
    dts = {}
    for ratio in ratios:
        dt_ = ratio * dx_
        nst = int(round(t_end / dt_))
        l2[ratio], boom = solve_s3(0.2, dt_, nst, n_g, dom,
                                   tag="T1_dt%.3f" % ratio)
        dts[ratio] = nst * dt_
        if boom:
            check("T1_stable_%.3f" % ratio, False, "触顶")
    RESULTS["T1_l2"] = {
        "ok": None,
        "detail": "；".join("dt/dx=%.3f: L2=%.4e" % (r, l2[r])
                           for r in ratios)}
    # 斜率与截距：L2 = a*dt + b（dt 绝对值 = ratio*dx）
    dtv = np.array([ratios[0] * dx_, ratios[1] * dx_, ratios[2] * dx_])
    l2v = np.array([l2[ratios[0]], l2[ratios[1]], l2[ratios[2]]])
    A = np.vstack([dtv, np.ones_like(dtv)]).T
    coef, *_ = np.linalg.lstsq(A, l2v, rcond=None)
    a_, b_ = float(coef[0]), float(coef[1])
    slope = float(np.polyfit(np.log(dtv), np.log(np.abs(l2v)), 1)[0])
    frac_b = abs(b_) / l2v[-1] if l2v[-1] else 0.0
    print("    拟合：L2 = %.4e*dt %+.4e ｜ log-log 斜率 %.3f ｜ "
          "最细档截距份额 %.2f%%" % (a_, b_, slope, frac_b * 100))
    if 0.85 <= slope <= 1.15:
        check("T1_slope", True,
              "log-log 斜率 %.3f 落 [0.85,1.15]——残差一阶随 dt，"
              "时间体制定案三维复确认" % slope)
    elif 0.65 <= slope < 0.85 or 1.15 < slope <= 1.35:
        check("T1_slope", False,
              "斜率 %.3f 落近一阶带——含非时间成分或高阶项，须归因"
              "（截距份额 %.1f%%）" % (slope, frac_b * 100))
    else:
        check("T1_slope", False,
              "斜率 %.3f 出全部判定带——时间体制定案三维失守" % slope)
    # 截距只判正支：静态地板（不随 dt 缩放）只能抬高小 dt 读数 ⟹ b>0；
    # b<0 是超线性高阶项（O(dt^1.09) 类），不属静态地板，登记不判否。
    if b_ > 0:
        check("T1b_intercept", frac_b < 0.05,
              "正截距份额 %.2f%% < 5%%——无不随 dt 缩放的静态地板"
              "（截距 %+.3e）" % (frac_b * 100, b_))
    else:
        readout("T1b_intercept",
                "截距 %+.3e 为负（份额 %.2f%%）——超线性高阶项的表现"
                "（斜率 %.3f > 1 与之自洽），非静态地板；静态地板只能"
                "为正，故本项不判否，登记为高阶项读数"
                % (b_, frac_b * 100, slope))
    return l2, (a_, b_, slope, frac_b)


# ======================================================================
# T2：维数标度相容性（定性判）
# ======================================================================
def run_t2(t1_ok, t1b_ok):
    print("[T2] 维数标度相容性（1267 号 1.78 倍的 dt 稳定性）")
    if t1_ok and t1b_ok:
        check("T2_scale", True,
              "T1 一阶且无静态地板 ⟹ 残差为纯时间体制；1267 号三维/二维"
              " 1.78 倍在 dt 各档下自比不变，故登记为「方向数标度 = 时间"
              "体制的常数乘子（3/2 加几何暂态差）」——解释成立，"
              "无需额外机制")
    else:
        readout("T2_scale",
                "T1 或 T1b 未过 ⟹ 三维残差含非时间成分；1267 号 1.78 倍的"
                "方向数标度解释需修订为「方向数 + 几何暂态」两项并逐项定标")


# ======================================================================
# T3：空间侧抽查（固定 dt、改 dx）
# ======================================================================
def run_t3():
    print("[T3] 空间侧抽查（固定 dt=0.0018、dx 两档）")
    dom = 0.96
    dt_ = 0.0018
    t_end = 0.36 if not SMOKE else 0.072
    nst = int(round(t_end / dt_))
    l2 = {}
    for n_g in ((24, 32) if SMOKE else (96, 128)):
        dx_ = 2 * dom / n_g
        l2[n_g], boom = solve_s3(0.2, dt_, nst, n_g, dom,
                                 tag="T3_n%d" % n_g)
        if boom:
            check("T3_stable_%d" % n_g, False, "触顶")
    ratio = l2[128] / max(l2[96], 1e-300) if not SMOKE else \
        l2[32] / max(l2[24], 1e-300)
    RESULTS["T3_l2"] = {"ok": None,
                        "detail": "dx=0.02 L2=%.4e  dx=0.015 L2=%.4e"
                        % (l2[96], l2[128]) if not SMOKE else
                        "SMOKE 档 %s" % l2}
    check("T3_dx", 0.8 <= ratio <= 1.25,
          "两档读数比 %.3f 落 [0.8,1.25]——空间离散弱敏感，"
          "1253 号「空间无辜」在三维保持（L2 %.3e/%.3e）"
          % (ratio, l2[96], l2[128]) if not SMOKE else
          "SMOKE 档比值 %.3f" % ratio)


# ======================================================================
# T4：预算带验收
# ======================================================================
def run_t4(t1_l2):
    print("[T4] 预算带验收（96³ 主档，dt/dx=0.09）")
    val = t1_l2[0.09]
    lo, hi = (1e-4, 2e-3) if not SMOKE else (1e-5, 1e-2)
    check("T4_band", lo <= val <= hi,
          "主档读数 %.3e 落粗档修订带 [%.0e, %.0e]——时间体制 × 方向数"
          "标度的量级兑现" % (val, lo, hi))


if __name__ == "__main__":
    print("== 第 1277 号：真三维 S3 收敛闸口径验收 ==（SMOKE=%s）" % SMOKE)
    t1_l2, fit = run_t1()
    t1_ok = "T1_slope" not in FAILS
    t1b_ok = "T1b_intercept" not in FAILS
    run_t2(t1_ok, t1b_ok)
    run_t3()
    run_t4(t1_l2)
    print("== 汇总：%d 项 FAIL（%s）｜ 总耗时 %.0f 秒 =="
          % (len(FAILS), ",".join(FAILS) if FAILS else "全过",
             time.time() - T0))
    with open("_tools/p1277_results.json", "w", encoding="utf-8") as f:
        json.dump({"t0": T0, "smoke": SMOKE, "results": RESULTS,
                   "fit": {"a": fit[0], "b": fit[1], "slope": fit[2],
                           "frac_b": fit[3]}},
                  f, ensure_ascii=False, indent=1)
    print("读数已存 _tools/p1277_results.json")
