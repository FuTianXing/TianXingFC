# -*- coding: utf-8 -*-
"""p1269_3d_sustain_s2.py —— 真三维 S2：三维维持判据（判据第 1269 号）

线属：P1-5 真三维推广（攻坚计划 S2；M2：维持区分度过阈，超阈即停读归因）。

判据（见 判据设计-真三维S2三维维持判据（判据第1269号））：
  P1  稳定界补测：64³、v=0.2，dt/dx∈{0.15,0.20,0.25} 各 400 步，登记实测界区间
  P2  合成平流三维版结构核算（解析结论，方向对照 P1）
  V1  三维维持区分度（主判）：128³、t_end=1.5，full vs under，区分比 >=10
  V2  full 档读数落带初判（<=5e-3，超带停读归因）

装置组件单源复用第 1266 号（import，不复制）。
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p1266_3d_device_s1 import (MM_W, EPS_R, _RGRID, make_grid,
                                coef_3d_grid, rest_3d, theta_3d,
                                dtheta_dx_reg, pin_faces, interior3,
                                theta_of)

SMOKE = os.environ.get("P1269_SMOKE") == "1"
FAILS = []
RESULTS = {}
T0 = time.time()


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)
    RESULTS[tag] = {"ok": bool(ok), "detail": detail}


# ======================================================================
# 推进循环（src_mode 参数化；组件复用 1266 正本）
# ======================================================================
def solve_s2(v_v, dt_, nst, n_g, dom, src_mode, tag="", quiet=False):
    xs, dx_ = make_grid(n_g, dom)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    cache = {}
    th0 = theta_3d(0.0, v_v, X, Y, Z)
    ut0 = -v_v * dtheta_dx_reg(X, Y, Z) if v_v else np.zeros_like(X)
    u = th0.copy()
    ut = np.broadcast_to(ut0, X.shape).copy()
    pin_faces(u, ut, 0.0, v_v, X, Y, Z)
    cg0 = coef_3d_grid(0.0, v_v, X, Y, Z, cache)
    dxx_th0 = np.zeros_like(u)
    dxx_th0[1:-1] = (th0[2:] - 2 * th0[1:-1] + th0[:-2]) / dx_ ** 2
    rest0 = rest_3d(th0, ut, cg0, dx_)
    if src_mode == "free":
        src0 = np.zeros_like(u)
    elif src_mode == "full":
        src0 = rest0 + cg0["gtt"] * v_v ** 2 * dxx_th0
    else:
        src0 = rest0
    upp0 = (src0 - rest_3d(u, ut, cg0, dx_)) / cg0["gtt"]
    ut = ut + 0.5 * dt_ * upp0
    m_int = interior3(u.shape)
    hist = {"l2": [], "boom": False}
    th_e = th0
    for k in range(nst):
        t_now = (k + 0.5) * dt_
        cg = coef_3d_grid(t_now, v_v, X, Y, Z, cache)
        th_n = theta_3d(t_now, v_v, X, Y, Z)
        ut_th = -v_v * dtheta_dx_reg(X - v_v * t_now, Y, Z) if v_v \
            else np.zeros_like(X)
        rest_th = rest_3d(th_n, np.broadcast_to(ut_th, u.shape).copy(),
                          cg, dx_)
        dxx_th = np.zeros_like(u)
        dxx_th[1:-1] = (th_n[2:] - 2 * th_n[1:-1] + th_n[:-2]) / dx_ ** 2
        if src_mode == "free":
            src_n = np.zeros_like(u)
        elif src_mode == "full":
            src_n = rest_th + cg["gtt"] * v_v ** 2 * dxx_th
        else:
            src_n = rest_th
        rest_u = rest_3d(u, ut, cg, dx_)
        upp = (src_n - rest_u) / cg["gtt"]
        ut = ut + dt_ * upp
        u = u + dt_ * ut
        pin_faces(u, ut, (k + 1) * dt_, v_v, X, Y, Z)
        um = float(np.max(np.abs(u)))
        if not np.isfinite(um) or um > 10.0:
            hist["boom"] = True
            if not quiet:
                print("    %s 爆炸触顶：step %d  max|u| = %.3e"
                      % (tag, k + 1, um))
            break
        if (k + 1) % max(1, nst // 4) == 0 or k == nst - 1:
            t_edge = (k + 1) * dt_
            th_e = theta_3d(t_edge, v_v, X, Y, Z)
            d = (u - th_e)[m_int]
            t_ = th_e[m_int]
            hist["l2"].append(float(np.sqrt(np.mean(d * d))
                                    / np.sqrt(np.mean(t_ * t_))))
            if not quiet:
                print("    %s step %d/%d（%.0f 秒）｜ L2 %.3e"
                      % (tag, k + 1, nst, time.time() - T0,
                         hist["l2"][-1]))
    return u, th_e, hist


def run_p1():
    print("[P1] 稳定界补测（64³、v=0.2 带井、各 400 步）")
    n_g = 32 if SMOKE else 64
    nst = 60 if SMOKE else 400
    dom = 0.96
    dx_ = 2 * dom / n_g
    seq = []
    for r in ((0.15, 0.20, 0.25) if not SMOKE else (0.15,)):
        dt_ = r * dx_
        u, th_e, h = solve_s2(0.2, dt_, nst, n_g, dom, "full",
                              tag="P1_dt%.2f" % r)
        fin = bool(np.isfinite(u).all())
        growth = (len(h["l2"]) > 1
                  and h["l2"][-1] > h["l2"][0] * 10)
        stable = fin and not h["boom"] and not growth
        seq.append((r, "稳定" if stable else "界外"))
        print("    dt/dx=%.2f：%s（L2 末 %.3e）"
              % (r, "稳定" if stable else "界外",
                 h["l2"][-1] if h["l2"] else -1))
        if r == 0.15:
            check("P1_015stable", stable,
                  "1266 号 0.15 档结论复确认（400 步稳定期望）")
    RESULTS["P1_band_readout"] = {
        "ok": None, "detail": "登记级：实测界区间——稳定档 %s、界外档 %s；"
        "0.102 为预算口径非实测界（%s）"
        % ([r for r, s in seq if s == "稳定"],
           [r for r, s in seq if s == "界外"],
           "区间已定" if any(s != "稳定" for _, s in seq)
           else "界高于最高测试档，精确界留 S3")}
    print("  [P1_band_readout] 登记级  %s"
          % RESULTS["P1_band_readout"]["detail"])


# ======================================================================
# V1 / V2：三维维持区分度
# ======================================================================
def run_v1():
    print("[V1] 三维维持区分度（128³、v=0.2、t_end=1.5、dt/dx=0.09）")
    n_g = 32 if SMOKE else 128
    dom = 0.96
    nst = 60 if SMOKE else 1111
    dt_ = 0.09 * (2 * dom / n_g)
    l2s = {}
    for mode in ("full", "under", "free"):
        u, th_e, h = solve_s2(0.2, dt_, nst, n_g, dom, mode,
                              tag="V1_%s" % mode)
        l2s[mode] = h["l2"][-1] if h["l2"] else float("nan")
    ratio = l2s["under"] / max(l2s["full"], 1e-300)
    check("V1_ratio", ratio >= 10.0,
          "full %.3e ｜ under %.3e ｜ 区分比 %.1f（>=10；2D 量级 184）"
          % (l2s["full"], l2s["under"], ratio))
    free_ratio = l2s["free"] / max(l2s["full"], 1e-300)
    RESULTS["V1_free_readout"] = {
        "ok": None,
        "detail": "报告级：free 档 %.3e（free/full %.1f）——区分力对照"
                  % (l2s["free"], free_ratio)}
    print("  [V1_free_readout] 登记级  %s"
          % RESULTS["V1_free_readout"]["detail"])
    # V2：full 档落带初判
    check("V2_band", l2s["full"] <= 5e-3,
          "full 档 %.3e <= 5e-3 初判带（粗档三通道余量；与预注册 "
          "2.96e-5 的定量对照归 S3 dt 对照）" % l2s["full"])


if __name__ == "__main__":
    print("== 第 1269 号：真三维 S2 三维维持判据 ==（SMOKE=%s）" % SMOKE)
    run_p1()
    run_v1()
    print("== 汇总：%d 项 FAIL（%s）｜ 总耗时 %.0f 秒 =="
          % (len(FAILS), ",".join(FAILS) if FAILS else "全过",
             time.time() - T0))
    out = {"t0": T0, "smoke": SMOKE, "results": RESULTS}
    with open("_tools/p1269_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("读数已存 _tools/p1269_results.json")
