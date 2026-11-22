#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第1943号：P1-7 第三步——代数荷与拓扑荷的互化判据。

判据先于实现写定（详见注记 §二）：
  装置：S^3 = {(z,w): |z|^2+|w|^2=1}；T^3 本征态 |0>=(0,1)（T^3=-1/2）、
        |1>=(1,0)（T^3=+1/2）；候选绕数映射 Phi_theta = arg(z cos theta + w sin theta)。
  J1 端点奇异性   theta=0 时 Phi 在 |0> 奇异、在 |1> 取值 0；theta=pi/2 反之
                  期望：每个本征态恰在 theta 的一端奇异
  J2 中间不区分   0<theta<pi/2 时 Phi(|0>) = Phi(|1>) = 0（两态取值相同）
                  期望：差值 = 0
  J3 二分不存在   theta 扫描：不存在同时「两态良定义」且「两态取值不同」的 theta
                  期望：扫描确认
  J4 S^1 对照     S^1 上 arg 处处良定义（|z|=1 无奇点），绕数全局可定义
                  期望：对角线与 S^3 成对
  J5 族稳定       换族 Phi_lambda = arg(z + lambda w)（lambda>0）与 lambda 扫描
                  期望：同样二分（两态值相同；lambda=0/无穷才区分但奇异）

物理判读：区分 T^3 本征值的映射必在一个本征态上奇异，覆盖两本征态的映射必不区分
本征值——代数荷与拓扑绕数不能唯一互化。
"""
import json

import numpy as np

TOL = 1e-12


def phi_value(theta, z, w):
    """Phi_theta(z,w) = z cos(theta) + w sin(theta)，返回复数值。"""
    return z * np.cos(theta) + w * np.sin(theta)


def endpoint_scan(n_theta=11):
    """对 Phi_theta 在两本征态处扫描 theta，记录模与相位。"""
    rows = []
    for theta in np.linspace(0.0, np.pi / 2.0, n_theta):
        v0 = phi_value(theta, 0.0, 1.0)   # |0>
        v1 = phi_value(theta, 1.0, 0.0)   # |1>
        m0, m1 = abs(v0), abs(v1)
        sing0 = m0 < TOL
        sing1 = m1 < TOL
        rows.append({
            "theta": float(theta),
            "mod0": float(m0), "mod1": float(m1),
            "sing0": bool(sing0), "sing1": bool(sing1),
            "val0": None if sing0 else float(np.angle(v0)),
            "val1": None if sing1 else float(np.angle(v1)),
        })
    return rows


def discriminate(rows):
    """是否存在同时「两态良定义」且「两态取值不同」的 theta。"""
    hits = []
    for r in rows:
        if not r["sing0"] and not r["sing1"]:
            diff = abs(r["val1"] - r["val0"])
            if diff > TOL:
                hits.append((r["theta"], diff))
    return hits


def lambda_scan(n_lambda=7):
    """族 Phi_lambda = arg(z + lambda w)，lambda>0。"""
    rows = []
    for lam in np.linspace(0.05, 20.0, n_lambda):
        v0 = 0.0 + lam * 1.0   # |0>：z=0, w=1
        v1 = 1.0 + lam * 0.0   # |1>：z=1, w=0
        rows.append({
            "lambda": float(lam),
            "mod0": float(abs(v0)), "mod1": float(abs(v1)),
            "val0": float(np.angle(v0)), "val1": float(np.angle(v1)),
            "discriminates": bool(abs(np.angle(v1) - np.angle(v0)) > TOL),
        })
    return rows


def s1_control():
    """S^1 上 arg 处处良定义：|z|=1 的采样点模恒 1。"""
    phis = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
    z = np.exp(1j * phis)
    return {
        "min_mod": float(np.min(np.abs(z))),
        "max_mod": float(np.max(np.abs(z))),
        "arg_well_defined": bool(np.all(np.abs(z) > TOL)),
    }


def main():
    print("=== J1/J2/J3：Phi_theta 双本征态扫描 ===")
    rows = endpoint_scan()
    for r in rows:
        print("  theta=%.3f | |0>: mod=%.3f %s | |1>: mod=%.3f %s"
              % (r["theta"], r["mod0"], "奇异" if r["sing0"] else "值=%.3f" % r["val0"],
                 r["mod1"], "奇异" if r["sing1"] else "值=%.3f" % r["val1"]))
    hits = discriminate(rows)
    print("  同时良定义且取值不同的 theta 数：%d %s"
          % (len(hits), hits if hits else "（二分成立）"))

    print("\n=== J5：族 Phi_lambda = arg(z + lambda w) ===")
    lam_rows = lambda_scan()
    for r in lam_rows:
        print("  lambda=%.2f | |0> 值=%.3f |1> 值=%.3f 区分=%s"
              % (r["lambda"], r["val0"], r["val1"], r["discriminates"]))

    print("\n=== J4：S^1 对照 ===")
    s1 = s1_control()
    print("  |z| 范围 [%.3e, %.3e]，arg 处处良定义=%s"
          % (s1["min_mod"], s1["max_mod"], s1["arg_well_defined"]))

    verdict = {
        "J1": bool(rows[0]["sing0"] and not rows[0]["sing1"]
                   and rows[-1]["sing1"] and not rows[-1]["sing0"]),
        "J2": all(r["sing0"] or r["sing1"] or abs(r["val1"] - r["val0"]) < TOL
                  for r in rows),
        "J3": len(hits) == 0,
        "J4": bool(s1["arg_well_defined"] and abs(s1["min_mod"] - 1.0) < TOL),
        "J5": all(not r["discriminates"] for r in lam_rows),
    }
    print("\n=== 判定汇总 ===")
    for k in ("J1", "J2", "J3", "J4", "J5"):
        print("  %s: %s" % (k, "PASS" if verdict[k] else "FAIL"))

    result = {
        "theta_scan": rows, "discriminating": hits,
        "lambda_scan": lam_rows, "s1_control": s1, "verdict": verdict,
    }
    with open("_tools/_p1943_results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2, default=str)
    return result


if __name__ == "__main__":
    main()
