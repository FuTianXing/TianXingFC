# -*- coding: utf-8 -*-
"""
第 2104 号（战线四 P2-1 路乙 Y2d）：Z4 环面码的符号约定订正与 L=3 逻辑类计数。

背景：第 1745 号（Y2c）在 L=2 上用「全 +1 star」条件（每顶点四条关联边系数
全取 +1）与带符号面边界配对，并把 X 逻辑空间模 face 稳定子、Z 逻辑空间模
star 稳定子。L=2 的环面是二分图，全 +1 与带符号两种 star 条件经由顶点符号
变换等价，故 5/5 读数未暴露问题；L=3 的环面含奇环，两种约定分道。

本轮的判据先写定，再实现：
  H1  模型合法性：带符号 star 与带符号面边界的对易矩阵 As B^T 在 L=2..5
      全为零；全 +1 star 的对易矩阵非零（L=2 已含相位 2）。
  H2  历史读数复现：L=2 全 +1 口径下 |ker B|=1024、|ker Ap|=1024、
      |span tau|=|span Ap|=64、非稳定子各 1008、切片非平凡对 40、g=1。
  H3  稳定子类型订正（L=2）：X 逻辑商 ker B / span star、Z 逻辑商
      ker As / span tau；两稳定子跨度各 64 且均含于对应核，商各 16，
      非稳定子各 960（1008 是错类型加 L=2 病理的合成数）；16x16 配对谱
      {0:88,1:48,2:72,3:48}，g=1，族成立。
  H4  L=3 核计数（双方法）：|ker B|=|ker As|=4^10=1048576；面平衡核与
      带符号 star 核各给 10 条显式基，基矩阵 SNF 全 1，张成 4^10。
  H5  L=3 稳定子与商：star 跨度与 tau 跨度各 4^8=65536 且含于对应核；
      商各 16；非稳定子各 1048576-65536=983040。
  H6  L=3 互统计：16x16 配对谱 {0:88,1:48,2:72,3:48}，非零 168；
      存在生成元对 g=1，<kc,ld>=kl 逐档；配对在稳定子等价下不变。
  H7  多档奇偶分道（恒真对照）：L=2..5，|ker B|=|ker As|=4^(L^2+1)；
      |ker Ap| 偶档同值、奇档为 2*4^(L^2) 且 SNF 含一个 gcd=2 的不变因子；
      Ap B^T 全档非零。

种子 2104。输出 _tools/p2104_results.json 与控制台 PASS/FAIL。
"""
import json
from itertools import product
from math import gcd

import numpy as np
from sympy import Matrix, ZZ
from sympy.matrices.normalforms import smith_normal_form

N = 4
SEED = 2104
results = {}
failures = []


def edges(L):
    es = [("h", i, j) for i in range(L) for j in range(L)]
    es += [("v", i, j) for i in range(L) for j in range(L)]
    return es


def build(L):
    es = edges(L)
    idx = {e: k for k, e in enumerate(es)}
    n = len(es)

    def tau(p):
        i, j = p
        t = np.zeros(n, dtype=int)
        t[idx[("h", i, j)]] += 1
        t[idx[("v", (i + 1) % L, j)]] += 1
        t[idx[("h", i, (j + 1) % L)]] -= 1
        t[idx[("v", i, j)]] -= 1
        return t % N

    def star_signed(v):
        i, j = divmod(v, L)
        s = np.zeros(n, dtype=int)
        s[idx[("h", i, j)]] += 1
        s[idx[("h", (i - 1) % L, j)]] -= 1
        s[idx[("v", i, j)]] += 1
        s[idx[("v", i, (j - 1) % L)]] -= 1
        return s % N

    def star_plus(v):
        i, j = divmod(v, L)
        s = np.zeros(n, dtype=int)
        s[idx[("h", i, j)]] += 1
        s[idx[("h", (i - 1) % L, j)]] += 1
        s[idx[("v", i, j)]] += 1
        s[idx[("v", i, (j - 1) % L)]] += 1
        return s % N

    faces = [(i, j) for i in range(L) for j in range(L)]
    taus = [tau(p) for p in faces]
    stars = [star_signed(v) for v in range(L * L)]
    stars_plus = [star_plus(v) for v in range(L * L)]
    B = np.array(taus, dtype=int)
    As = np.array(stars, dtype=int)
    Ap = np.array(stars_plus, dtype=int)
    H = np.zeros(n, dtype=int)
    V = np.zeros(n, dtype=int)
    for i in range(L):
        H[idx[("h", i, 0)]] = 1
    for j in range(L):
        V[idx[("v", 0, j)]] = 1
    return {
        "L": L, "edges": es, "idx": idx, "n": n,
        "B": B, "As": As, "Ap": Ap,
        "taus": taus, "stars": stars, "stars_plus": stars_plus,
        "H": H % N, "V": V % N,
    }


def span_set(gens):
    A = np.array(gens, dtype=np.int32) % N
    co = np.array(list(product(range(N), repeat=len(gens))), dtype=np.int32)
    return {tuple(int(x) for x in row) for row in (co @ A % N)}


def combos(gens):
    A = np.array(gens, dtype=np.int32) % N
    co = np.array(list(product(range(N), repeat=len(gens))), dtype=np.int32)
    return [tuple(int(x) for x in row) for row in (co @ A % N)]


def snf_invariants(M):
    D = smith_normal_form(Matrix(np.array(M, dtype=int).tolist()), domain=ZZ)
    diag = [abs(int(D[i, i])) for i in range(min(D.shape))]
    return [d for d in diag if d != 0]


def ker_count_snf(M):
    nz = snf_invariants(M)
    n = M.shape[1]
    cnt = N ** (n - len(nz))
    for d in nz:
        cnt *= gcd(d, N)
    return cnt, nz


def enum_ker(M):
    n = M.shape[1]
    ALL = np.array(list(product(range(N), repeat=n)), dtype=np.int32)
    return [tuple(int(x) for x in c) for c in ALL if not (M @ c % N).any()]


def canonical_reps(ker_list, stab_set):
    seen = {}
    out = []
    for c in ker_list:
        cc = np.array(c, dtype=int)
        cand = [tuple(int(x) for x in ((cc + np.array(s, dtype=int)) % N))
                for s in stab_set]
        key = min(cand)
        if key not in seen:
            seen[key] = c
            out.append(c)
    return out


def basis_face_balance(L):
    """面平衡核的显式基：h 的等行和族 (L^2-L+1 条) 加 v(0,j) 族 (L 条)。"""
    d = build(L)
    idx, n = d["idx"], d["n"]

    def mk(h, v0):
        v = np.zeros((L, L), dtype=int)
        for j in range(L):
            v[0, j] = v0[j]
        for i in range(L - 1):
            for j in range(L):
                v[i + 1, j] = (v[i, j] + h[i, (j + 1) % L] - h[i, j]) % N
        for j in range(L):
            lhs = (v[L - 1, j] + h[L - 1, (j + 1) % L] - h[L - 1, j]) % N
            assert lhs == v[0, j] % N, ("wrap", L, j)
        c = np.zeros(n, dtype=int)
        for i in range(L):
            for j in range(L):
                c[idx[("h", i, j)]] = h[i, j] % N
                c[idx[("v", i, j)]] = v[i, j] % N
        return c

    gens = []
    h = np.ones((L, L), dtype=int)
    gens.append(mk(h, [0] * L))
    for i in range(1, L):
        for j in range(L):
            h = np.zeros((L, L), dtype=int)
            h[i, j] = 1
            h[0, j] = -1
            gens.append(mk(h, [0] * L))
    for j in range(L):
        gens.append(mk(np.zeros((L, L), dtype=int),
                       [1 if k == j else 0 for k in range(L)]))
    return [g % N for g in gens]


def basis_cycle(L):
    d = build(L)
    return [d["taus"][k] for k in range(1, L * L)] + [d["H"], d["V"]]


def nonzero_pair_matrix(cs, ds):
    return np.array([[sum(x * y for x, y in zip(c, d)) % N for d in ds]
                     for c in cs], dtype=int)


def spectrum(M):
    vals, counts = np.unique(M, return_counts=True)
    return {int(v): int(c) for v, c in zip(vals, counts)}


def family_ok(c, d, g):
    for k in range(N):
        for l in range(N):
            lhs = sum((k * np.array(c) % N) * (l * np.array(d) % N)) % N
            if lhs != (k * l * g) % N:
                return False
    return True


def smoke_check():
    d = build(2)
    assert d["n"] == 8 and d["B"].shape == (4, 8)
    assert not (d["B"].sum(axis=0) % N).any()
    assert not (d["As"].sum(axis=0) % N).any()
    assert not (d["B"].sum(axis=1) % N).any()
    assert not (d["As"].sum(axis=1) % N).any()
    assert not (d["Ap"].sum(axis=1) % N).any()
    for e in range(d["n"]):
        col = d["B"][:, e]
        assert sorted(col.tolist()) == [0, 0, 1, 3], ("face incidence", e)
        col = d["As"][:, e]
        assert sorted(col.tolist()) == [0, 0, 1, 3], ("star incidence", e)
        col = d["Ap"][:, e]
        assert sorted(col.tolist()) == [0, 0, 1, 1], ("plus incidence", e)
    bad = d["As"].copy()
    bad[0, 0] = (bad[0, 0] + 2) % N
    assert (bad @ d["B"].T % N).any(), "known-wrong sign flip not detected"
    print("[smoke] 装置维度、行和、边关联与错号对照通过")


def run_h1():
    rows = []
    ok = True
    for L in [2, 3, 4, 5]:
        d = build(L)
        signed_zero = not (d["As"] @ d["B"].T % N).any()
        plus_zero = not (d["Ap"] @ d["B"].T % N).any()
        rows.append({"L": L, "signed_commutes": signed_zero,
                     "plus_commutes": plus_zero})
        ok = ok and signed_zero and not plus_zero
    results["H1"] = {"rows": rows, "pass": ok}
    if not ok:
        failures.append("H1")
    print(f"[H1] 对易性：signed 全零={all(r['signed_commutes'] for r in rows)}，"
          f"plus 全非零={all(not r['plus_commutes'] for r in rows)} -> "
          f"{'PASS' if ok else 'FAIL'}")


def run_h2():
    d = build(2)
    B, Ap = d["B"], d["Ap"]
    ker_B = enum_ker(B)
    ker_Ap = enum_ker(Ap)
    span_tau = span_set(d["taus"])
    span_ap = span_set(d["stars_plus"])
    nonstab_B = [c for c in ker_B if c not in span_tau]
    nonstab_Ap = [c for c in ker_Ap if c not in span_ap]
    cr = nonstab_B[:8]
    dr = nonstab_Ap[:8]
    nz = [(c, dd) for c in cr for dd in dr
          if sum(x * y for x, y in zip(c, dd)) % N != 0]
    gen_pair, g_val = None, None
    for c in cr:
        for dd in dr:
            pv = sum(x * y for x, y in zip(c, dd)) % N
            if pv in (1, 2) and (gen_pair is None or pv < g_val):
                gen_pair, g_val = (c, dd), pv
    fam = bool(gen_pair is not None and family_ok(gen_pair[0], gen_pair[1], g_val))
    ok = (len(ker_B) == 1024 and len(ker_Ap) == 1024 and
          len(span_tau) == 64 and len(span_ap) == 64 and
          len(nonstab_B) == 1008 and len(nonstab_Ap) == 1008 and
          len(nz) == 40 and g_val == 1 and fam)
    results["H2"] = {
        "ker_B": len(ker_B), "ker_Ap": len(ker_Ap),
        "span_tau": len(span_tau), "span_ap": len(span_ap),
        "nonstab_B": len(nonstab_B), "nonstab_Ap": len(nonstab_Ap),
        "slice_nonzero_pairs": len(nz), "g": g_val, "family": fam,
        "pass": ok,
    }
    if not ok:
        failures.append("H2")
    print(f"[H2] 全 +1 口径复现：ker={len(ker_B)}/{len(ker_Ap)}，"
          f"span={len(span_tau)}/{len(span_ap)}，非稳定子="
          f"{len(nonstab_B)}/{len(nonstab_Ap)}，切片非平凡对={len(nz)}，"
          f"g={g_val} -> {'PASS' if ok else 'FAIL'}")


def run_h3():
    d = build(2)
    B, As = d["B"], d["As"]
    ker_B = enum_ker(B)
    ker_As = enum_ker(As)
    span_star = span_set(d["stars"])
    span_tau = span_set(d["taus"])
    set_B, set_As = set(ker_B), set(ker_As)
    contain_star = sum(1 for s in span_star if s in set_B)
    contain_tau = sum(1 for t in span_tau if t in set_As)
    nonstab_X = len(ker_B) - len(span_star)
    nonstab_Z = len(ker_As) - len(span_tau)
    reps_X = canonical_reps(ker_B, span_star)
    reps_Z = canonical_reps(ker_As, span_tau)
    M = nonzero_pair_matrix(reps_X, reps_Z)
    spec = spectrum(M)
    g_found = None
    for c in reps_X:
        for dd in reps_Z:
            if sum(x * y for x, y in zip(c, dd)) % N == 1:
                g_found = (c, dd)
                break
        if g_found:
            break
    fam = bool(g_found is not None and family_ok(g_found[0], g_found[1], 1))
    expected_spec = {0: 88, 1: 48, 2: 72, 3: 48}
    ok = (contain_star == 64 and contain_tau == 64 and
          nonstab_X == 960 and nonstab_Z == 960 and
          len(reps_X) == 16 and len(reps_Z) == 16 and
          spec == expected_spec and g_found is not None and fam)
    results["H3"] = {
        "contain_star_in_kerB": contain_star,
        "contain_tau_in_kerAs": contain_tau,
        "nonstab_X": nonstab_X, "nonstab_Z": nonstab_Z,
        "quotient_X": len(reps_X), "quotient_Z": len(reps_Z),
        "spectrum": spec, "g1": g_found is not None, "family": fam,
        "pass": ok,
    }
    if not ok:
        failures.append("H3")
    print(f"[H3] L=2 订正：star 含于 kerB {contain_star}/64，"
          f"tau 含于 kerAs {contain_tau}/64，非稳定子 {nonstab_X}/{nonstab_Z}，"
          f"商 {len(reps_X)}/{len(reps_Z)}，谱 {spec}，g1={g_found is not None} -> "
          f"{'PASS' if ok else 'FAIL'}")


def run_h4():
    d = build(3)
    B, As = d["B"], d["As"]
    cnt_B, nz_B = ker_count_snf(B)
    cnt_As, nz_As = ker_count_snf(As)
    GB = basis_face_balance(3)
    GC = basis_cycle(3)
    in_B = all(not (B @ g % N).any() for g in GB)
    in_As = all(not (As @ g % N).any() for g in GC)
    inv_B = snf_invariants(np.array(GB, dtype=int).T)
    inv_C = snf_invariants(np.array(GC, dtype=int).T)
    ok = (cnt_B == 4 ** 10 and cnt_As == 4 ** 10 and
          len(GB) == 10 and len(GC) == 10 and in_B and in_As and
          inv_B == [1] * 10 and inv_C == [1] * 10)
    results["H4"] = {
        "ker_B": cnt_B, "ker_As": cnt_As,
        "ker_B_invariants": nz_B, "ker_As_invariants": nz_As,
        "basis_B_len": len(GB), "basis_C_len": len(GC),
        "basis_B_invariants": inv_B, "basis_C_invariants": inv_C,
        "basis_B_in_kernel": in_B, "basis_C_in_kernel": in_As,
        "pass": ok,
    }
    if not ok:
        failures.append("H4")
    print(f"[H4] L=3 核：kerB={cnt_B} kerAs={cnt_As}；"
          f"显式基 {len(GB)}/{len(GC)} 条，SNF 全 1="
          f"{inv_B == [1] * 10 and inv_C == [1] * 10} -> "
          f"{'PASS' if ok else 'FAIL'}")


def run_h5():
    d = build(3)
    B, As = d["B"], d["As"]
    span_star = span_set(d["stars"][:8])
    span_tau = span_set(d["taus"][:8])
    stars_in = all(not (B @ s % N).any() for s in d["stars"])
    taus_in = all(not (As @ t % N).any() for t in d["taus"])
    ninth_star = tuple(int(x) for x in (-sum(d["stars"][:8]) % N))
    ninth_tau = tuple(int(x) for x in (-sum(d["taus"][:8]) % N))
    ninth_ok = (ninth_star == tuple(int(x) for x in d["stars"][8]) and
                ninth_tau == tuple(int(x) for x in d["taus"][8]))
    cnt_B, _ = ker_count_snf(B)
    cnt_As, _ = ker_count_snf(As)
    q_B = cnt_B // len(span_star) if cnt_B % len(span_star) == 0 else None
    q_As = cnt_As // len(span_tau) if cnt_As % len(span_tau) == 0 else None
    nonstab = cnt_B - len(span_star)
    ok = (len(span_star) == 4 ** 8 and len(span_tau) == 4 ** 8 and
          stars_in and taus_in and ninth_ok and
          q_B == 16 and q_As == 16 and nonstab == 983040)
    results["H5"] = {
        "span_star": len(span_star), "span_tau": len(span_tau),
        "stars_in_kerB": stars_in, "taus_in_kerAs": taus_in,
        "ninth_relation": ninth_ok,
        "quotient_X": q_B, "quotient_Z": q_As,
        "nonstab": nonstab, "pass": ok,
    }
    if not ok:
        failures.append("H5")
    print(f"[H5] L=3 稳定子：span star/tau={len(span_star)}/{len(span_tau)}，"
          f"商={q_B}/{q_As}，非稳定子={nonstab}，九条关系={ninth_ok} -> "
          f"{'PASS' if ok else 'FAIL'}")


def run_h6():
    d = build(3)
    B = d["B"]
    GB = basis_face_balance(3)
    span_star = span_set(d["stars"][:8])
    span_tau = span_set(d["taus"][:8])
    set_star = set(span_star)
    selected = []
    for g in GB:
        cand = selected + [g]
        cs = combos(cand)
        if len(cs) == 4 ** len(cand) and len(set(cs)) == len(cs):
            good = True
            for i in range(len(cs)):
                for j in range(i):
                    diff = tuple(int(x) for x in ((np.array(cs[i]) - np.array(cs[j])) % N))
                    if diff in set_star:
                        good = False
                        break
                if not good:
                    break
            if good:
                selected.append(g)
        if len(selected) >= 2:
            break
    rX = combos(selected)
    rZ = combos([d["H"], d["V"]])
    set_tau = set(span_tau)
    distinct_X = all(
        tuple(int(x) for x in ((np.array(rX[i]) - np.array(rX[j])) % N)) not in set_star
        for i in range(len(rX)) for j in range(i))
    distinct_Z = all(
        tuple(int(x) for x in ((np.array(rZ[i]) - np.array(rZ[j])) % N)) not in set_tau
        for i in range(len(rZ)) for j in range(i))
    M = nonzero_pair_matrix(rX, rZ)
    spec = spectrum(M)
    expected_spec = {0: 88, 1: 48, 2: 72, 3: 48}
    g_found = None
    for c in rX:
        for dd in rZ:
            if sum(x * y for x, y in zip(c, dd)) % N == 1:
                g_found = (c, dd)
                break
        if g_found:
            break
    fam = bool(g_found is not None and family_ok(g_found[0], g_found[1], 1))
    rng = np.random.default_rng(SEED)
    stars_list = list(span_star)
    taus_list = list(span_tau)
    well_defined = True
    for _ in range(20):
        c = np.array(rX[int(rng.integers(len(rX)))], dtype=int)
        dd = np.array(rZ[int(rng.integers(len(rZ)))], dtype=int)
        s = np.array(stars_list[int(rng.integers(len(stars_list)))], dtype=int)
        t = np.array(taus_list[int(rng.integers(len(taus_list)))], dtype=int)
        base = sum(c * dd) % N
        if sum(((c + s) % N) * dd) % N != base:
            well_defined = False
        if sum(c * ((dd + t) % N)) % N != base:
            well_defined = False
    ok = (len(selected) == 2 and len(rX) == 16 and len(rZ) == 16 and
          distinct_X and distinct_Z and spec == expected_spec and
          g_found is not None and fam and well_defined)
    results["H6"] = {
        "selected_generators": len(selected),
        "reps_X": len(rX), "reps_Z": len(rZ),
        "distinct_X": distinct_X, "distinct_Z": distinct_Z,
        "spectrum": spec, "nonzero_pairs": int(sum(v for k, v in spec.items() if k != 0)),
        "g1": g_found is not None, "family": fam,
        "well_defined": well_defined, "pass": ok,
    }
    if not ok:
        failures.append("H6")
    print(f"[H6] L=3 互统计：生成元 {len(selected)}，商 {len(rX)}x{len(rZ)}，"
          f"谱 {spec}，g1={g_found is not None}，稳定子不变={well_defined} -> "
          f"{'PASS' if ok else 'FAIL'}")


def run_h7():
    rows = []
    ok = True
    for L in [2, 3, 4, 5]:
        d = build(L)
        cB, nzB = ker_count_snf(d["B"])
        cAs, nzAs = ker_count_snf(d["As"])
        cAp, nzAp = ker_count_snf(d["Ap"])
        exp = 4 ** (L * L + 1)
        exp_ap = exp if L % 2 == 0 else 2 * 4 ** (L * L)
        g2 = sum(1 for x in nzAp if gcd(x, N) == 2)
        plus_comm = not (d["Ap"] @ d["B"].T % N).any()
        row_ok = (cB == exp and cAs == exp and cAp == exp_ap and
                  (g2 == 0 if L % 2 == 0 else g2 == 1) and not plus_comm)
        ok = ok and row_ok
        rows.append({
            "L": L, "ker_B": cB, "ker_As": cAs, "ker_Ap": cAp,
            "expected": exp, "expected_Ap": exp_ap,
            "Ap_gcd2_factors": g2, "Ap_commutes": plus_comm,
            "pass": row_ok,
        })
    results["H7"] = {"rows": rows, "pass": ok}
    if not ok:
        failures.append("H7")
    for r in rows:
        print(f"[H7] L={r['L']} kerB={r['ker_B']} kerAs={r['ker_As']} "
              f"kerAp={r['ker_Ap']} (期望 {r['expected_Ap']}) "
              f"gcd2={r['Ap_gcd2_factors']} -> {'PASS' if r['pass'] else 'FAIL'}")
    print(f"[H7] 奇偶分道总判 -> {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    print(f"第 2104 号 Y2d：Z4 环面码符号约定订正与 L=3 逻辑类计数")
    smoke_check()
    run_h1()
    run_h2()
    run_h3()
    run_h4()
    run_h5()
    run_h6()
    run_h7()
    n_pass = 7 - len(failures)
    print(f"\n[summary] 判据 {n_pass}/7 通过" +
          (f"，失败：{failures}" if failures else ""))
    with open("_tools/p2104_results.json", "w", encoding="utf-8") as f:
        json.dump({"seed": SEED, "results": results, "failures": failures,
                   "n_pass": n_pass}, f, ensure_ascii=False, indent=1, default=int)
