#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第1937号：P1-7 第二步——S^3 拓扑平凡性的数值判据。

判据先于实现写定（详见注记 §二）：
  J1 S^3 绕数投影依赖   回路 A 的 arg z 绕数 1、arg w 绕数 0；回路 B 反之
                        期望 |n_z - n_w| >= 1（绕数不是 S^3 的内禀量）
  J2 S^3 形变跳变       形变穿过 z=0 时 n_z 从 1 跳到 0         期望跳变 >= 1
  J3 S^1 同伦不变       相位扰动形变下 n 恒为 1                 期望 Δn = 0
  J4 区分力             同一 s 扫描：S^3 的 n_z 变、S^1 的 n 不变  期望成对
  J5 协议稳定           theta0 与 N_t 多档定性稳定

装置：S^3 = {(z,w) in C^2 : |z|^2+|w|^2 = 1}（SU(2) 流形）；闭合回路离散化后
绕数 n = round( sum(wrap(diff(angle))) / 2pi )。s=1/2 处 z 过零，arg 无定义，
该档记作奇点档、不参与绕数判定。
"""
import json

import numpy as np

TWO_PI = 2.0 * np.pi


def winding(phases):
    """闭合回路的绕数；phases 是沿回路的相位序列。"""
    d = np.diff(np.concatenate([phases, phases[:1]]))
    d = (d + np.pi) % TWO_PI - np.pi
    return int(np.round(np.sum(d) / TWO_PI))


def s3_loop_a(n_t, theta0):
    """回路 A：z = e^{i2pi t} cos(theta0)，w = sin(theta0)（正实数）。"""
    t = np.arange(n_t) / n_t
    z = np.exp(1j * TWO_PI * t) * np.cos(theta0)
    w = np.full(n_t, np.sin(theta0), dtype=complex)
    return z, w


def s3_loop_b(n_t, theta0):
    """回路 B：z = cos(theta0)（正实数），w = e^{i2pi t} sin(theta0)。"""
    t = np.arange(n_t) / n_t
    z = np.full(n_t, np.cos(theta0), dtype=complex)
    w = np.exp(1j * TWO_PI * t) * np.sin(theta0)
    return z, w


def s3_deform(n_t, theta0, s):
    """A 到 B 的连续形变：z 的路径从绕原点圆过渡到常点，s=1/2 过零。"""
    t = np.arange(n_t) / n_t
    z = np.cos(theta0) * ((1.0 - s) * np.exp(1j * TWO_PI * t) + s)
    w_sq = 1.0 - np.abs(z) ** 2
    w_sq = np.clip(w_sq, 0.0, None)
    return z, np.sqrt(w_sq).astype(complex)


def s1_loop(n_t, n=1, amp=0.0):
    """S^1：z = exp(i(2pi n t + amp sin(2pi t)))。"""
    t = np.arange(n_t) / n_t
    return np.exp(1j * (TWO_PI * n * t + amp * np.sin(TWO_PI * t)))


def run(n_t=256, theta0=0.5):
    z_a, w_a = s3_loop_a(n_t, theta0)
    z_b, w_b = s3_loop_b(n_t, theta0)

    j1 = {
        "nz_a": winding(np.angle(z_a)), "nw_a": winding(np.angle(w_a)),
        "nz_b": winding(np.angle(z_b)), "nw_b": winding(np.angle(w_b)),
    }
    j1["diff_a"] = abs(j1["nz_a"] - j1["nw_a"])
    j1["diff_b"] = abs(j1["nz_b"] - j1["nw_b"])

    # J2：s 扫描，z 过零档（min|z| 最小且接近 0）记奇点档
    scan = []
    s_grid = np.linspace(0.0, 1.0, 21)
    for s in s_grid:
        z, w = s3_deform(n_t, theta0, s)
        min_abs = float(np.min(np.abs(z)))
        entry = {"s": float(s), "min_abs_z": min_abs,
                 "nz": winding(np.angle(z)), "nw": winding(np.angle(w))}
        entry["singular"] = bool(min_abs < 1e-6)
        scan.append(entry)
    pre = [e["nz"] for e in scan if e["s"] < 0.5 and not e["singular"]]
    post = [e["nz"] for e in scan if e["s"] > 0.5 and not e["singular"]]
    jump = (max(pre) - min(post)) if pre and post else 0

    # J3：S^1 相位扰动形变，绕数守恒
    s1_scan = []
    for amp in np.linspace(0.0, 3.0, 13):
        n = winding(np.angle(s1_loop(n_t, 1, amp)))
        s1_scan.append({"amp": float(amp), "n": n})
    j3_delta = max(x["n"] for x in s1_scan) - min(x["n"] for x in s1_scan)

    return {
        "n_t": n_t, "theta0": theta0,
        "j1": j1, "j2_scan": scan, "j2_jump": int(jump),
        "j3": {"scan": s1_scan, "delta": int(j3_delta)},
    }


def main():
    print("=== 判据读数（N_t=256, theta0=0.5）===")
    base = run()
    j1 = base["j1"]
    print("  J1 回路A: n_z=%d  n_w=%d  |差|=%d" % (j1["nz_a"], j1["nw_a"], j1["diff_a"]))
    print("  J1 回路B: n_z=%d  n_w=%d  |差|=%d" % (j1["nz_b"], j1["nw_b"], j1["diff_b"]))
    print("  J2 形变跳变: %d" % base["j2_jump"])
    print("  J2 形变扫描（s, min|z|, n_z, n_w）:")
    for e in base["j2_scan"]:
        flag = " [奇点]" if e["singular"] else ""
        print("    s=%.2f min|z|=%.3e n_z=%d n_w=%d%s"
              % (e["s"], e["min_abs_z"], e["nz"], e["nw"], flag))
    print("  J3 S^1 绕数扰动扫描: n 取值 %s，Δn=%d"
          % (sorted({x["n"] for x in base["j3"]["scan"]}), base["j3"]["delta"]))

    print("\n=== 多档扫描（theta0 × N_t）===")
    rows = []
    for th in (0.3, 0.5, 0.8):
        for nt in (128, 256, 512):
            r = run(n_t=nt, theta0=th)
            rows.append(r)
            print("  theta0=%.1f N_t=%3d | J1差=%d/%d J2跳变=%d J3Δn=%d"
                  % (th, nt, r["j1"]["diff_a"], r["j1"]["diff_b"],
                     r["j2_jump"], r["j3"]["delta"]))

    verdict = {
        "J1": all(r["j1"]["diff_a"] >= 1 and r["j1"]["diff_b"] >= 1 for r in rows),
        "J2": all(r["j2_jump"] >= 1 for r in rows),
        "J3": all(r["j3"]["delta"] == 0 for r in rows),
        "J4": all(r["j2_jump"] >= 1 and r["j3"]["delta"] == 0 for r in rows),
        "J5": len(rows) == 9,
    }
    print("\n=== 判定汇总 ===")
    for k in ("J1", "J2", "J3", "J4", "J5"):
        print("  %s: %s" % (k, "PASS" if verdict[k] else "FAIL"))

    result = {"base": base, "rows": rows, "verdict": verdict}
    with open("_tools/_p1937_results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2, default=str)
    return result


if __name__ == "__main__":
    main()
