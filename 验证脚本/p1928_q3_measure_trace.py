#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第1928号：Q3 判据轮——测度因子与截断迹的等式。

判据先于实现写定（详见注记 §二）：
  J1 对称非平凡  A=A_T（动量对角、子空间内为 eps*k）：
                 |det U_TT| = 1；ln det = i tr(Pi_T A)（模 2pi i）；tr/eps = N(N+1)/2
                 复现第1683号 K2 的单边截断迹      期望 PASS
  J2 破缺泄漏    A=A_diag（位置对角，与 Pi_T 不对易）：
                 |det U_TT| < 1（显著泄漏）；tr(Pi_T A) 非零可算   期望 PASS
  J3 全局平凡    A=a I：|det|=1；ln det = i a N（整体相位）        期望 PASS
  J4 一阶响应    小 a 下 ln det 与 i tr 的偏离 ∝ a^2（偏离/a → 0）  期望 PASS
  J5 协议稳定    M 与 a 多档定性稳定                              期望 PASS

区分力：J1 与 J2 成对（同一装置，换生成元，|det| 从 1 掉到 <1）；
J3 与 J1 成对（全局生成元给整体相位、无泄漏）。
"""
import json

import numpy as np

TOL_DET = 1e-12
TOL_LN = 1e-10
M_DEFAULT = 64
EPS = 0.01


def dft_matrix(m):
    return np.fft.fft(np.eye(m)) / np.sqrt(m)


def setup(m, n_modes):
    f = dft_matrix(m)
    idx = np.arange(1, n_modes + 1)
    sel = np.zeros(m)
    sel[idx] = 1.0
    pi_t = f.conj().T @ np.diag(sel) @ f
    basis = f.conj().T[:, idx]          # M x N，动量基矢
    return f, pi_t, basis, idx


def gen_sym(m, idx, eps=EPS):
    """A_T：动量对角，子空间内为 eps*k，子空间外为 0。"""
    f = dft_matrix(m)
    diag = np.zeros(m)
    diag[idx] = eps * np.asarray(idx, dtype=float)
    return f.conj().T @ np.diag(diag) @ f


def gen_diag(m, a):
    """A_diag：位置对角，平滑局域重拨。"""
    n = np.arange(m)
    return np.diag(a * np.sin(2.0 * np.pi * n / m))


def gen_diag_random(m, a, seed=1928):
    """A_rand：位置对角，随机局域重拨（强破缺对照）。"""
    rng = np.random.default_rng(seed)
    return np.diag(a * rng.uniform(-1.0, 1.0, m))


def gen_glob(m, a):
    return a * np.eye(m, dtype=complex)


def expm_herm(a_mat):
    """厄米矩阵的矩阵指数 e^{iA}（A 厄米 → e^{iA} 幺正）。"""
    w, v = np.linalg.eigh(a_mat)
    return (v * np.exp(1j * w)) @ v.conj().T


def logdet_vs_trace(pi_t, basis, a_mat):
    u = expm_herm(a_mat)
    u_tt = basis.conj().T @ u @ basis
    det = np.linalg.det(u_tt)
    logdet = np.log(det)
    tr_term = 1j * np.trace(pi_t @ a_mat)
    resid = np.exp(logdet - tr_term) - 1.0
    return {
        "det_abs": float(abs(det)),
        "logdet": complex(logdet),
        "tr_term": complex(tr_term),
        "resid_mod": float(abs(resid)),
        "leak": float(1.0 - abs(det) ** 2),
    }


def run(m=M_DEFAULT, eps=EPS, a=0.1):
    n_t = m // 2
    f, pi_t, basis, idx = setup(m, n_t)

    smoke = {
        "pi_idempotent": float(np.linalg.norm(pi_t @ pi_t - pi_t, "fro")),
        "pi_herm": float(np.linalg.norm(pi_t - pi_t.conj().T, "fro")),
        "rank": float(np.trace(pi_t).real),
    }

    a_sym = gen_sym(m, idx, eps)
    a_diag = gen_diag(m, a)
    a_rand = gen_diag_random(m, a)
    a_glob = gen_glob(m, a)

    j1 = logdet_vs_trace(pi_t, basis, a_sym)
    j2 = logdet_vs_trace(pi_t, basis, a_diag)
    j2b = logdet_vs_trace(pi_t, basis, a_rand)
    j3 = logdet_vs_trace(pi_t, basis, a_glob)

    trace_k2 = float(np.real(np.trace(pi_t @ a_sym)) / eps) if eps != 0 else 0.0
    n = n_t
    k2_formula = n * (n + 1) / 2.0

    return {
        "m": m, "n": n, "eps": eps, "a": a,
        "smoke": smoke,
        "j1": j1, "j2": j2, "j2b": j2b, "j3": j3,
        "trace_k2": trace_k2, "k2_formula": k2_formula,
        "k2_match": abs(trace_k2 - k2_formula),
    }


def j4_scaling(m=M_DEFAULT):
    n_t = m // 2
    f, pi_t, basis, idx = setup(m, n_t)
    rows = []
    for a in (0.01, 0.02, 0.04):
        a_diag = gen_diag(m, a)
        r = logdet_vs_trace(pi_t, basis, a_diag)
        rows.append({"a": a, "resid_mod": r["resid_mod"],
                     "resid_over_a": r["resid_mod"] / a})
    ratios = [rows[i]["resid_mod"] / rows[i - 1]["resid_mod"]
              for i in range(1, len(rows))]
    return {"rows": rows, "ratios": ratios}


def main():
    print("=== 冒烟（M=64）===")
    base = run()
    for k, v in base["smoke"].items():
        print("  %s = %.3e" % (k, v))

    print("\n=== 判据读数（M=64, N=32, eps=0.01, a=0.1）===")
    print("  J1 对称: |det|=%.12f 泄漏=%.2e  ln-det 残差=%.3e"
          % (base["j1"]["det_abs"], base["j1"]["leak"], base["j1"]["resid_mod"]))
    print("  J2 破缺(平滑): |det|=%.9f 泄漏=%.3e  ln-det 残差=%.3e"
          % (base["j2"]["det_abs"], base["j2"]["leak"], base["j2"]["resid_mod"]))
    print("  J2b 破缺(随机): |det|=%.9f 泄漏=%.3e  ln-det 残差=%.3e"
          % (base["j2b"]["det_abs"], base["j2b"]["leak"], base["j2b"]["resid_mod"]))
    print("  J3 全局: |det|=%.12f 泄漏=%.2e  ln-det 残差=%.3e"
          % (base["j3"]["det_abs"], base["j3"]["leak"], base["j3"]["resid_mod"]))
    print("  K2 对照: tr/eps=%.6f 公式 N(N+1)/2=%.1f 偏差=%.2e"
          % (base["trace_k2"], base["k2_formula"], base["k2_match"]))

    print("\n=== J4 一阶响应（破缺生成元，a=0.01/0.02/0.04）===")
    j4 = j4_scaling()
    for r in j4["rows"]:
        print("  a=%.2f 残差=%.3e 残差/a=%.3e"
              % (r["a"], r["resid_mod"], r["resid_over_a"]))
    print("  相邻档比值=%s（期望约 4，即偏离 O(a^2)）"
          % ["%.3f" % x for x in j4["ratios"]])

    print("\n=== 多档扫描 ===")
    rows = []
    for m in (32, 64, 128):
        for a in (0.05, 0.1, 0.2):
            r = run(m=m, a=a)
            rows.append(r)
            print("  M=%3d a=%.2f | J1|det|=%.9f J2|det|=%.4f J3|det|=%.9f K2偏差=%.1e"
                  % (m, a, r["j1"]["det_abs"], r["j2"]["det_abs"],
                     r["j3"]["det_abs"], r["k2_match"]))

    verdict = {
        "J1": all(abs(r["j1"]["det_abs"] - 1.0) < TOL_DET and
                  r["j1"]["resid_mod"] < TOL_LN for r in rows),
        "J2": all(r["j2"]["leak"] > 1e-6 for r in rows),
        "J2b": all(r["j2b"]["leak"] > 3.0 * r["j2"]["leak"] for r in rows),
        "J3": all(abs(r["j3"]["det_abs"] - 1.0) < TOL_DET and
                  r["j3"]["resid_mod"] < TOL_LN for r in rows),
        "J4": bool(j4["ratios"][0] > 3.5 and j4["ratios"][1] > 3.5),
        "J5": all(r["k2_match"] < 1e-8 for r in rows),
        "smoke": all(v < TOL_DET for k, v in base["smoke"].items()
                     if k in ("pi_idempotent", "pi_herm")),
    }
    print("\n=== 判定汇总 ===")
    for k in ("J1", "J2", "J2b", "J3", "J4", "J5", "smoke"):
        print("  %s: %s" % (k, "PASS" if verdict[k] else "FAIL"))

    result = {"base": base, "j4": j4, "rows": rows, "verdict": verdict}
    with open("_tools/_p1928_results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2, default=str)
    return result


if __name__ == "__main__":
    main()
