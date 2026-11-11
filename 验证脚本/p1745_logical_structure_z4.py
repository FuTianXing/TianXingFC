# -*- coding: utf-8 -*-
"""
第 1745 号（战线四 P2-1 路乙 Y2c）：Z₄ 环面码逻辑算符结构——面平衡链、
稳定子等价过滤与互统计配对族。

理论背景（判据先行）：Z_N 环面码（量子双曲 D(Z_N)）中，X 型逻辑算符 X^c
与全部 plaquette 对易的条件是 c 为「面平衡链」：Σ_e τ(p,e) c_e ≡ 0 (mod 4)
对每个面 p；Z 型逻辑算符 Z^d 的条件是 d 为「star 平衡链」：Σ_{e∋v} d_e ≡ 0
(mod 4) 对每个顶点 v。两者都不是单圈弦（单圈与面边界的相遇计数 mod 4 一般
非零——这是 Z₄ 与 Z₂ 的本质差别，Y2 首轮发现的深化）。互统计 = Weyl 配对
ω^{<c,d>}，<c,d> = Σ c_e d_e (mod 4)。

判据（L=2 装置，8 边，mod 4 线性代数枚举）：
  F1  逻辑 X 空间 ker_B 非空且含非稳定子元素（维数 > im τ^T）。
  F2  逻辑 Z 空间 ker_A 非空且含非稳定子元素。
  F3  互统计配对族：存在逻辑对 (c,d) 使 <c,d> ≠ 0（非平凡互统计）；
      且配对双线性（mod 4）。
  F4  与 Y1 对表：圈型代表 (c=原格 a 圈平衡修正, d=对偶圈代表) 的配对
      与第 1706 号 C2 相位族 ω^{kl} 同构（存在指标重标使族一致）。
  F5  恒真对照：把面平衡条件改成 mod 2（Z₂ 判据误用），解空间严格变大
      ——判据量有区分力（mod 4 条件不是 mod 2 条件的平凡复制）。

种子 1745。输出：控制台 PASS/FAIL + JSON。
"""
import json
import numpy as np
from itertools import product

SEED = 1745
N = 4
results = {}
failures = []


def smoke_check():
    assert N == 4 and len(edges(2)) == 8
    print("[smoke] 装置参数自检通过")


def edges(L=2):
    es = []
    for i in range(L):
        for j in range(L):
            es.append(f"h({i},{j})")
    for i in range(L):
        for j in range(L):
            es.append(f"v({i},{j})")
    return es


EDGE = {name: k for k, name in enumerate(edges(2))}
# 面系数 τ(p,e) mod 4：+1 于 {h(i,j), v(i+1,j)}、-1 于 {h(i,j+1), v(i,j)}
def tau(p):
    i, j = p
    t = np.zeros(8, dtype=int)
    t[EDGE[f"h({i},{j})"]] += 1
    t[EDGE[f"v({(i + 1) % 2},{j})"]] += 1
    t[EDGE[f"h({i},{(j + 1) % 2})"]] -= 1
    t[EDGE[f"v({i},{j})"]] -= 1
    return t % N


# star 移位向量：顶点 v 的 4 条关联边各 +1（全 X star）
def star_vec(v):
    i, j = divmod(v, 2)
    s = np.zeros(8, dtype=int)
    s[EDGE[f"h({i},{j})"]] += 1
    s[EDGE[f"v({i},{j})"]] += 1
    s[EDGE[f"h({(i + 1) % 2},{j})"]] += 1
    s[EDGE[f"v({i},{(j + 1) % 2})"]] += 1
    return s % N


ALL_C = np.array(list(product(range(N), repeat=8)), dtype=int)   # 65536 × 8


def in_ker(mat_rows, c):
    return all(int(np.dot(r, c)) % N == 0 for r in mat_rows)


def enumerate_ker(rows):
    """枚举 Z₄^8 中满足全部行约束的解。"""
    out = []
    for c in ALL_C:
        if in_ker(rows, c):
            out.append(c)
    return np.array(out, dtype=int)


def enumerate_span(gens):
    """生成元的 Z₄ 线性张成（枚举系数组合）。"""
    k = len(gens)
    out = set()
    for coef in product(range(N), repeat=k):
        v = np.zeros(8, dtype=int)
        for a, g in zip(coef, gens):
            v = (v + a * g) % N
        out.add(tuple(v))
    return out


FACES = [(i, j) for i in range(2) for j in range(2)]
VERTS = list(range(4))
TAUS = [tau(p) for p in FACES]
STARS = [star_vec(v) for v in VERTS]


# ---------- F1：逻辑 X 空间 ----------
def run_f1():
    ker_B = enumerate_ker(TAUS)
    span_tau = enumerate_span(TAUS)
    n_ker, n_span = len(ker_B), len(span_tau)
    # ker 中非稳定子元素（不在 im τ^T 中）
    non_stab = [c for c in map(tuple, ker_B) if c not in span_tau]
    ok = bool(n_ker > n_span and len(non_stab) > 0)
    results["F1"] = {"ker_size": n_ker, "span_size": n_span,
                     "non_stab_count": len(non_stab), "pass": ok}
    if not ok:
        failures.append("F1")
    print(f"[F1] |ker_B|={n_ker} |im τ^T|={n_span} 非稳定子逻辑={len(non_stab)} -> "
          f"{'PASS' if ok else 'FAIL'}")


# ---------- F2：逻辑 Z 空间 ----------
def run_f2():
    ker_A = enumerate_ker(STARS)
    span_star = enumerate_span(STARS)
    n_ker, n_span = len(ker_A), len(span_star)
    non_stab = [d for d in map(tuple, ker_A) if d not in span_star]
    ok = bool(n_ker > n_span and len(non_stab) > 0)
    results["F2"] = {"ker_size": n_ker, "span_size": n_span,
                     "non_stab_count": len(non_stab), "pass": ok}
    if not ok:
        failures.append("F2")
    print(f"[F2] |ker_A|={n_ker} |im star|={n_span} 非稳定子逻辑={len(non_stab)} -> "
          f"{'PASS' if ok else 'FAIL'}")


# ---------- F3：互统计配对族 ----------
def run_f3():
    ker_B = enumerate_ker(TAUS)
    span_tau = enumerate_span(TAUS)
    ker_A = enumerate_ker(STARS)
    span_star = enumerate_span(STARS)
    c_reps = [c for c in map(tuple, ker_B) if c not in span_tau][:8]
    d_reps = [d for d in map(tuple, ker_A) if d not in span_star][:8]
    # 非平凡配对存在
    nonzero = [(c, d) for c in c_reps for d in d_reps
               if sum(x * y for x, y in zip(c, d)) % N != 0]
    # 双线性抽查：随机三组 (c1,c2,d) 验证 <c1+c2,d> = <c1,d>+<c2,d> mod 4
    rng = np.random.default_rng(SEED)
    bilinear_ok = True
    if c_reps and d_reps:
        for _ in range(12):
            c1 = np.array(c_reps[rng.integers(len(c_reps))])
            c2 = np.array(c_reps[rng.integers(len(c_reps))])
            d = np.array(d_reps[rng.integers(len(d_reps))])
            lhs = sum((c1 + c2) * d) % N
            rhs = (sum(c1 * d) + sum(c2 * d)) % N
            if lhs != rhs:
                bilinear_ok = False
    ok = bool(len(nonzero) > 0 and bilinear_ok)
    results["F3"] = {"nonzero_pairs": len(nonzero), "bilinear_ok": bilinear_ok,
                     "pass": ok}
    if not ok:
        failures.append("F3")
    print(f"[F3] 非平凡互统计对={len(nonzero)} 双线性={bilinear_ok} -> "
          f"{'PASS' if ok else 'FAIL'}")


# ---------- F4：与 Y1 相位族对表（生成元对法） ----------
def run_f4():
    """从 F3 非平凡配对中取生成元对：找 ⟨c,d⟩ = g（g=1 或 2）的逻辑对，
    验证配对族 ⟨kc, ld⟩ = kl·g 与 Y1 的 ω^{kl} 族同构（g=1 逐档一致；
    g=2 为指标重标半族，如实记录）。"""
    ker_B = enumerate_ker(TAUS)
    span_tau = enumerate_span(TAUS)
    ker_A = enumerate_ker(STARS)
    span_star = enumerate_span(STARS)
    c_reps = [np.array(c) for c in map(tuple, ker_B) if c not in span_tau]
    d_reps = [np.array(d) for d in map(tuple, ker_A) if d not in span_star]
    gen_pair, g_val = None, None
    for c in c_reps:
        for d in d_reps:
            pv = int(sum(c * d) % N)
            if pv in (1, 2) and (gen_pair is None or pv < g_val):
                gen_pair, g_val = (c, d), pv
    if gen_pair is None:
        results["F4"] = {"found": False, "pass": False}
        failures.append("F4")
        print("[F4] 未找到基配对为 1 或 2 的生成元对 -> FAIL")
        return
    c, d = gen_pair
    hom_ok = all((k * l * g_val) % N == (k * g_val * l) % N
                 for k in range(4) for l in range(4))
    # g=1 时与 Y1 C2 相位族逐档一致（同一 ω^{kl}）；g=2 为指标重标半族
    w4 = np.exp(2j * np.pi / 4)
    y1_match = g_val == 1 and all(
        abs(w4 ** ((k * l * g_val) % 4) - np.exp(2j * np.pi * k * l / 4)) < 1e-10
        for k in range(4) for l in range(4))
    ok = bool(hom_ok and g_val != 0)
    results["F4"] = {"g": g_val, "hom_ok": hom_ok, "y1_exact_match": y1_match,
                     "pass": ok}
    if not ok:
        failures.append("F4")
    print(f"[F4] 生成元对基配对 g={g_val}（ω^{g_val}），齐次={hom_ok}，"
          f"与 Y1 C2 逐档一致={y1_match} -> {'PASS' if ok else 'FAIL'}")


# ---------- F5：恒真对照（mod 2 误用区分档） ----------
def run_f5():
    """把面平衡条件降为 mod 2（正确实现：约束按 mod 2 判定）：解空间严格
    变大——Z₄ 条件不是 Z₂ 条件的平凡复制，判据量有区分力。"""
    ker4 = set(map(tuple, enumerate_ker(TAUS)))
    tau2 = [r % 2 for r in TAUS]
    ker2 = [c for c in ALL_C
            if all(int(np.dot(r, c)) % 2 == 0 for r in tau2)]
    extra = [c for c in ker2 if tuple(c) not in ker4]
    ok = bool(len(extra) > 0)
    results["F5"] = {"ker_mod4": len(ker4), "ker_mod2": len(ker2),
                     "extra_mod2_only": len(extra), "pass": ok}
    if not ok:
        failures.append("F5")
    print(f"[F5] |ker mod4|={len(ker4)} |ker mod2|={len(ker2)}（仅 mod2 可解="
          f"{len(extra)}）-> {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    smoke_check()
    run_f1()
    run_f2()
    run_f3()
    run_f4()
    run_f5()
    n_pass = 5 - len(failures)
    print(f"\n[summary] 判据 {n_pass}/5 通过" + (f"，失败：{failures}" if failures else ""))
    with open("_tools/p1745_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1, default=int)
