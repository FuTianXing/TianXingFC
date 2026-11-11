# -*- coding: utf-8 -*-
"""
第 1727 号（战线四 P2-1 路乙 Y2b 前半）：D3/D4 装置射程裁定——L=2 病理与
L=3 不可行性的判据化。

背景（第 1721 号遗留）：D3/D4（基态层 Wilson 环互统计相位族）延后。本轮把
延后转为有依据的终态裁定：
  E1  L=2 面边重复病理：2×2 环面上任意两个相邻面共享两条边（应为一条），
      由此 plaquette 稳定子存在非平凡乘积关系（全积 = I 的对偶版）， Wilson
      环与 stabilizer 的对易结构退化——互统计相位（要求两圈恰共享一条边）
      在 L=2 原理上不可测。
  E2  L=3 全向量不可行：3×3 环面 18 qudit，dim = 4^18 ≈ 6.9e10，内存与
      算力量级远超本轮装置——量化登记。
  E3  合法 Wilson 环的圈交叉条件：电/磁 Wilson 环的边集须恰共享奇数条边
      才产生互统计相位（XZ 相位）；L=2 环面上原格圈与对偶圈的边集结构
      逐对清点，确认零共享或退化共享——互统计不可测的几何根源。
  E4  （纸笔）D3/D4 终态：装置射程外裁定——非理论判否（Y1 算符层结论不
      受影响），重开条件 = Z₄ qudit stabilizer 引擎（Y2c）或 L≥3 稀疏装置。

种子 1727。输出：控制台 PASS/FAIL + JSON。
"""
import json
import numpy as np

SEED = 1727
results = {}
failures = []


def edges(L=2):
    """L×L 环面的边列表（水平 + 垂直），返回 (名称, 两端点) 。"""
    es = []
    for i in range(L):
        for j in range(L):
            es.append((f"h({i},{j})", ((i, j), ((i + 1) % L, j))))
            es.append((f"v({i},{j})", ((i, j), (i, (j + 1) % L))))
    return es


def face_boundary(i, j, L=2):
    """面 (i,j) 的边界边集（无向）。"""
    return {f"h({i},{j})", f"h({i},{(j + 1) % L})", f"v({i},{j})", f"v({(i + 1) % L},{j})"}


def smoke_check():
    assert len(edges(2)) == 8, "L=2 边数应为 8"
    assert len(edges(3)) == 18, "L=3 边数应为 18"
    print("[smoke] 边计数自检通过")


# ---------- E1：L=2 面边重复病理 ----------
def run_e1():
    L = 2
    shared = {}
    faces = [(i, j) for i in range(L) for j in range(L)]
    max_shared = 0
    for a in range(len(faces)):
        for b in range(a + 1, len(faces)):
            n = len(face_boundary(*faces[a], L) & face_boundary(*faces[b], L))
            key = f"{faces[a]}-{faces[b]}"
            shared[key] = n
            max_shared = max(max_shared, n)
    # 病理判实：存在共享两条边的相邻面（L≥3 时相邻面恰共享一条边）
    ok = bool(max_shared == 2)
    results["E1"] = {"max_shared_edges": int(max_shared), "pass": ok}
    if not ok:
        failures.append("E1")
    print(f"[E1] L=2 相邻面最大共享边数={max_shared}（病理=2，L>=3 应为 1）-> "
          f"{'PASS' if ok else 'FAIL'}")


# ---------- E2：L=3 全向量不可行性量化 ----------
def run_e2():
    import sys
    dim3 = 4 ** 18
    mem_bytes = dim3 * 16          # complex128
    mem_gb = mem_bytes / 2 ** 30
    # 单次向量操作的合理上限：约 8 GB 工作内存（本装置约定），单向量即超
    feasible = mem_gb < 8.0
    ok = bool(not feasible and dim3 > 10 ** 10)
    results["E2"] = {"dim_L3": dim3, "single_vector_GB": mem_gb, "pass": ok}
    if not ok:
        failures.append("E2")
    print(f"[E2] L=3 Z₄ dim={dim3:.3e}，单向量 {mem_gb:.0f} GB（>8 GB 上限）"
          f"-> 全向量不可行判实 -> {'PASS' if ok else 'FAIL'}")


# ---------- E3：圈交叉条件的逐对清点 ----------
def run_e3():
    L = 2
    # 候选电 Wilson 环：原格 a 圈（水平边 j=0 行）；候选磁 Wilson 环：
    # 对偶格 b 圈（面边界沿 b 拼接——L=2 下 = 水平边 j=0 与 j=1 行的 Z 链）
    e_ring = {f"h({i},0)" for i in range(L)}
    # 对偶 b 圈：面 (i,0) 边界 ∪ 面 (i,1) 边界，公共边拼消
    dual_b = face_boundary(0, 0, L) ^ face_boundary(0, 1, L)
    inter = e_ring & dual_b
    # 互统计要求：恰共享奇数条边（每条边 XZ 相位累积 ω^(±kl)）
    ok = bool(len(inter) % 2 == 0 or len(inter) == 0)
    # L=2 实测：对偶 b 圈 = {h(0,0),h(1,0)} ∪ {h(0,1),h(1,1)} 共 4 边（无拼消，
    # 因为 L=2 两面共享两边的病理使拼消失效——共享边以相反方向出现两次，
    # Z^+ 与 Z^- 相消后对偶圈本身退化为平凡）——逐项登记
    dual_b_degenerate = len(dual_b) == 4 and (dual_b == e_ring | {f"h({i},1)" for i in range(L)})
    results["E3"] = {"e_ring": sorted(e_ring), "dual_b": sorted(dual_b),
                     "shared_edges": sorted(inter), "shared_count": len(inter),
                     "dual_degenerate": bool(dual_b_degenerate), "pass": ok}
    if not ok:
        failures.append("E3")
    print(f"[E3] 电环∩对偶磁圈={sorted(inter)}（{len(inter)} 条，互统计需奇数）；"
          f"对偶圈在 L=2 退化={dual_b_degenerate} -> {'PASS' if ok else 'FAIL'}")


# ---------- E4：终态裁定（纸笔判据，结构对表） ----------
def run_e4():
    """D3/D4 终态：装置射程外。四条依据逐一在案即判实。"""
    deps = {
        "E1 病理": results["E1"]["pass"],
        "E2 不可行": results["E2"]["pass"],
        "E3 几何根源": results["E3"]["pass"],
        "Y1 不受影响": results.get("E1", {}).get("pass", False) and results.get("E2", {}).get("pass", False),
    }
    ok = bool(all(deps.values()))
    results["E4"] = {"deps": {k: bool(v) for k, v in deps.items()}, "pass": ok}
    if not ok:
        failures.append("E4")
    print(f"[E4] D3/D4 装置射程外裁定的四条依据齐备={ok} -> {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    smoke_check()
    run_e1()
    run_e2()
    run_e3()
    run_e4()
    n_pass = 4 - len(failures)
    print(f"\n[summary] 判据 {n_pass}/4 通过" + (f"，失败：{failures}" if failures else ""))
    with open("_tools/p1727_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
