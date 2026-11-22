#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第1924号：Q2 接口判据轮——位置/动量投影与局域重拨的对易结构。

判据先于实现写定（详见注记 §二）：
  J1 位置投影与局域重拨对易    ||[Pi_S, U_loc]|| = 0（都是对角）      期望 0
  J2 动量投影与局域重拨不对易  ||[Pi_T, U_loc]|| / ||A|| > 0（显著）   期望非零
  J3 两投影不同一             ||[Pi_S, Pi_T]|| > 0                    期望非零
  J4 全局重拨对两者都对易      ||[Pi, e^{i a0} I]|| = 0                期望 0
  J5 泄漏量对重拨幅度线性      ||(1-Pi_T) U Pi_T|| ∝ a，截距≈0          期望线性

历史读数对照：P4-40 R1（采样算子核维数 = 基维数 - 采样点数）。
恒真对照：J3 在全空间投影 Pi_S=I 时须给零（同一投影无接口）。
"""
import json

import numpy as np

TOL = 1e-12
M_DEFAULT = 64
STRIDE_DEFAULT = 2
ALPHA_DEFAULT = 0.3


def dft_matrix(m):
    return np.fft.fft(np.eye(m)) / np.sqrt(m)


def position_projector(m, stride):
    idx = np.arange(0, m, stride)
    pi = np.zeros((m, m), dtype=complex)
    pi[idx, idx] = 1.0
    return pi, len(idx)


def momentum_projector(m, n_modes):
    f = dft_matrix(m)
    sel = np.zeros(m)
    sel[1:n_modes + 1] = 1.0
    return f.conj().T @ np.diag(sel) @ f


def local_dressing(m, a):
    n = np.arange(m)
    alpha = a * np.sin(2.0 * np.pi * n / m)
    return np.diag(np.exp(1j * alpha)), np.diag(alpha)


def commutator_norm(a, b):
    return float(np.linalg.norm(a @ b - b @ a, "fro"))


def leak(pi, u):
    i = np.eye(pi.shape[0])
    return float(np.linalg.norm((i - pi) @ u @ pi, "fro"))


def run(m=M_DEFAULT, stride=STRIDE_DEFAULT, a=ALPHA_DEFAULT):
    pi_s, n_pos = position_projector(m, stride)
    n_t = m // 2
    pi_t = momentum_projector(m, n_t)
    u_loc, a_diag = local_dressing(m, a)
    u_glob = np.exp(1j * 0.3) * np.eye(m, dtype=complex)

    smoke = {
        "pi_s_idempotent": float(np.linalg.norm(pi_s @ pi_s - pi_s, "fro")),
        "pi_t_idempotent": float(np.linalg.norm(pi_t @ pi_t - pi_t, "fro")),
        "pi_s_herm": float(np.linalg.norm(pi_s - pi_s.conj().T, "fro")),
        "pi_t_herm": float(np.linalg.norm(pi_t - pi_t.conj().T, "fro")),
        "rank_s": float(np.trace(pi_s).real),
        "rank_t": float(np.trace(pi_t).real),
        "kernel_s": float(m - np.trace(pi_s).real),
    }

    j1 = commutator_norm(pi_s, u_loc)
    j2 = commutator_norm(pi_t, u_loc)
    j2_rel = j2 / float(np.linalg.norm(a_diag, "fro"))
    j3 = commutator_norm(pi_s, pi_t)
    j4 = max(commutator_norm(pi_s, u_glob), commutator_norm(pi_t, u_glob))

    # J3 恒真对照：全空间位置投影与 Pi_T 对易（同一投影无接口）
    pi_full = np.eye(m, dtype=complex)
    j3_control = commutator_norm(pi_full, pi_t)

    return {
        "m": m, "stride": stride, "a": a,
        "smoke": smoke,
        "j1": j1, "j2": j2, "j2_rel": j2_rel, "j3": j3, "j4": j4,
        "j3_control": j3_control,
        "leak_s": leak(pi_s, u_loc),
        "leak_t": leak(pi_t, u_loc),
        "kernel_match_p440": abs(smoke["kernel_s"] - (m - n_pos)),
    }


def j5_linearity(m=M_DEFAULT, stride=STRIDE_DEFAULT,
                 alphas=(0.1, 0.2, 0.4)):
    pi_t = momentum_projector(m, m // 2)
    vals = []
    for a in alphas:
        u, _ = local_dressing(m, a)
        vals.append(leak(pi_t, u))
    x = np.array(alphas)
    y = np.array(vals)
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return {
        "alphas": list(alphas), "leaks": vals,
        "slope": float(slope), "intercept": float(intercept),
        "r2": r2, "intercept_rel": float(abs(intercept) / abs(slope)),
    }


def main():
    print("=== 冒烟检查（M=64）===")
    base = run()
    for key, val in base["smoke"].items():
        print("  %s = %.3e" % (key, val))

    print("\n=== 判据读数（M=64, stride=2, a=0.3）===")
    print("  J1 位置投影-局域重拨对易子      = %.3e（期望 0）" % base["j1"])
    print("  J2 动量投影-局域重拨对易子      = %.3e（归一 %.3e，期望非零）"
          % (base["j2"], base["j2_rel"]))
    print("  J3 两投影对易子                 = %.3e（期望非零）" % base["j3"])
    print("  J3 恒真对照（全空间投影）        = %.3e（期望 0）" % base["j3_control"])
    print("  J4 全局重拨对易子               = %.3e（期望 0）" % base["j4"])
    print("  泄漏量 S/T                      = %.3e / %.3e" % (base["leak_s"], base["leak_t"]))
    print("  P4-40 核维数对照                = %.3e（期望 0）" % base["kernel_match_p440"])

    print("\n=== J5 线性响应 ===")
    j5 = j5_linearity()
    print("  alpha=%s" % j5["alphas"])
    print("  leak =%s" % ["%.3e" % v for v in j5["leaks"]])
    print("  斜率=%.3e 截距=%.3e R2=%.6f 截距/斜率=%.3e"
          % (j5["slope"], j5["intercept"], j5["r2"], j5["intercept_rel"]))

    print("\n=== 多档扫描（M × stride × a）===")
    rows = []
    for m in (32, 64, 128):
        for stride in (2, 4):
            for a in (0.1, 0.3, 0.6):
                r = run(m=m, stride=stride, a=a)
                rows.append(r)
                print("  M=%3d stride=%d a=%.1f | J1=%.2e J2rel=%.3f J3=%.3f J4=%.2e 泄漏S/T=%.2e/%.2e"
                      % (m, stride, a, r["j1"], r["j2_rel"], r["j3"], r["j4"],
                         r["leak_s"], r["leak_t"]))

    verdict = {
        "J1": all(r["j1"] < TOL for r in rows),
        "J2": all(r["j2_rel"] > 1e-3 for r in rows),
        "J3": all(r["j3"] > 1e-2 for r in rows),
        "J4": all(r["j4"] < TOL for r in rows),
        "J5": bool(j5["r2"] > 0.999 and j5["intercept_rel"] < 1e-2),
        "J3_control": all(r["j3_control"] < TOL for r in rows),
        "P4_40": all(r["kernel_match_p440"] < TOL for r in rows),
        "smoke": all(v < TOL for k, v in base["smoke"].items()
                     if k in ("pi_s_idempotent", "pi_t_idempotent", "pi_s_herm", "pi_t_herm")),
    }
    print("\n=== 判定汇总 ===")
    for key in ("J1", "J2", "J3", "J4", "J5", "J3_control", "P4_40", "smoke"):
        print("  %s: %s" % (key, "PASS" if verdict[key] else "FAIL"))

    result = {
        "base": base, "j5": j5, "rows": rows, "verdict": verdict,
    }
    with open("_tools/_p1924_results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    return result


if __name__ == "__main__":
    main()
