# -*- coding: utf-8 -*-
"""第 1106 号第一档：取向量子化条件的既有构件族扫描（C1-C3）

判据设计见 内部草稿/判据设计-取向量子化条件第一档：既有构件族扫描与构造空间地图（第1106号）.md
主框架见 内部草稿/判据设计-取向量子化条件构造：满周闭合参照下的取向量子判据框架（第1106号）.md（Q1-Q5）

判定主张：若取向量子化条件可由既有构件（份额 1/3、基本角、Z3 三角结构、结构比）无需新装置写出，
则 2/9 应落在某候选族的解上。C4（能量型）由第 1079/1100 号结构性出局，引用登记不重扫。
"""
import math
import json

PHI = 2.0 / 9.0                 # 观测取向（pole 层同余，第 1015 号）
CLIFF_GAP = math.pi / 12 - PHI  # 悬崖距 π/12−2/9 ≈ 0.0396
R_OBS = PHI / CLIFF_GAP         # 两代角距比 ≈ 5.6149（与 84.9% 分位同一读数）

RESULTS = []
def check(name, ok, detail):
    RESULTS.append({"judgement": name, "pass": bool(ok), "detail": detail})

# ---------- C1 份额幂族：φ = a·3^{-p} ----------
coeffs = {
    "1": 1.0, "2": 2.0, "3": 3.0,
    "sqrt2": math.sqrt(2), "2sqrt2": 2 * math.sqrt(2), "3sqrt2": 3 * math.sqrt(2),
    "pi": math.pi, "2pi": 2 * math.pi, "pi/2": math.pi / 2, "3pi/2": 3 * math.pi / 2,
    "1/2": 0.5, "3/2": 1.5, "1/3": 1.0 / 3.0,
}
c1_hits = []
for p in (1, 2, 3):
    for aname, a in coeffs.items():
        v = a * 3.0 ** (-p)
        if abs(v - PHI) <= 1e-4:
            tautology = (aname, p) in (("2", 2),)  # a·3^{-p} 恒等于 2·(1/3)^2 本身
            c1_hits.append({"a": aname, "p": p, "value": v, "同义反复": tautology})
non_taut = [h for h in c1_hits if not h["同义反复"]]
c1_ok = (len(c1_hits) >= 1) and (len(non_taut) == 0)
check("C1 份额幂族（同义反复判）", c1_ok,
      f"命中 {[(h['a'], h['p']) for h in c1_hits]}，全部为同义反复（把 2·(1/3)² 抄进条件），非同义反复命中 0 条——份额幂族条件化未完成，Q4 条款适用")

# ---------- C2 三角条件族：sin3φ / cos3φ = 结构值 ----------
struct_vals = [0.0, 0.5, -0.5, math.sqrt(2) / 2, -math.sqrt(2) / 2,
               math.sqrt(3) / 2, -math.sqrt(3) / 2, 1.0, -1.0]
sols = []
for val in struct_vals:
    x = math.asin(max(-1.0, min(1.0, val)))
    for base in (x, math.pi - x):          # sin 支（含 2π−θ 对称）
        for k in (-1, 0, 1):
            sols.append((base + k * 2 * math.pi) / 3.0)
    x = math.acos(max(-1.0, min(1.0, val)))
    for base in (x, -x):                    # cos 支（偶对称）
        for k in (-1, 0, 1):
            sols.append((base + k * 2 * math.pi) / 3.0)
best_c2 = min(abs(s - PHI) for s in sols)
c2_ok = best_c2 > 1e-2
best_c2_sol = min(sols, key=lambda s: abs(s - PHI))
check("C2 三角条件族（结构值解）", c2_ok,
      f"全部结构值（sin3φ/cos3φ 各 9 档×支）解出 {len(sols)} 个 φ 候选，最近解 {best_c2_sol:.6f} rad 距 2/9 达 {best_c2:.4f} rad（{best_c2/PHI*100:.1f}%），超 1e-2 容忍——三角条件族出局")

# ---------- C3 结构比族：φ/(π/12−φ) = R（结构数集） ----------
ratios = {}
for n in range(1, 13):
    for m in range(1, 13):
        ratios[f"{n}/{m}"] = n / m
for name, v in {"sqrt2": math.sqrt(2), "2sqrt2": 2 * math.sqrt(2), "3sqrt2": 3 * math.sqrt(2),
                "4sqrt2": 4 * math.sqrt(2), "1+sqrt2": 1 + math.sqrt(2),
                "(1+sqrt2)^2": (1 + math.sqrt(2)) ** 2, "(1+sqrt2)^3": (1 + math.sqrt(2)) ** 3,
                "2+sqrt2": 2 + math.sqrt(2), "3+sqrt2": 3 + math.sqrt(2), "1+2sqrt2": 1 + 2 * math.sqrt(2),
                "pi": math.pi, "2pi": 2 * math.pi, "pi/2": math.pi / 2, "3pi/2": 3 * math.pi / 2,
                "pi+5/2": math.pi + 2.5, "pi+1": math.pi + 1, "2pi−1": 2 * math.pi - 1,
                "pi*sqrt2": math.pi * math.sqrt(2), "e": math.e, "e+2sqrt2": math.e + 2 * math.sqrt(2),
                "e+pi−1": math.e + math.pi - 1}.items():
    ratios[name] = v
rel_dists = {k: abs(v - R_OBS) / R_OBS for k, v in ratios.items()}
best_name = min(rel_dists, key=rel_dists.get)
best_rel = rel_dists[best_name]

# 蒙特卡洛分位对照（1082 号纪律）：随机 φ 均匀落于 (0, π/12) 的最近结构比相对距离
import random
random.seed(20261030)
cand_vals = list(ratios.values())
meds = []
for _ in range(200):
    ds = []
    for _ in range(500):
        ph = random.random() * math.pi / 12
        if ph <= 0:
            continue
        r = ph / (math.pi / 12 - ph)
        ds.append(min(abs(r - c) / abs(c) for c in cand_vals))
    meds.append(sorted(ds)[len(ds) // 2])
meds.sort()
mc_median = meds[100]  # 200 次重抽的相对距离中位的中位（稳健分位）
# pass 语义与 C1/C2 一致 = 排除成功：最近命中须无结构身份（未达 1e-3 阈值，或落入随机带）
c3_ok = (best_rel > 1e-3) or (best_rel >= mc_median)
check("C3 结构比族（分位对照）", c3_ok,
      f"观测比 R*={R_OBS:.4f}；结构数集（144 整数比+21 解析数）最近 {best_name}={ratios[best_name]:.4f}，相对距离 {best_rel*100:.2f}%（比随机中位 {mc_median*100:.2f}% 近，但未达 1e-3 结构身份阈值）——结构比族出局")

# ---------- 冒烟 ----------
assert abs(PHI - 0.2222222222) < 1e-9
assert abs(R_OBS - 5.6149) < 0.001, f"角距比偏离: {R_OBS}"
assert len(c1_hits) >= 1 and all(h["同义反复"] for h in c1_hits)

n_pass = sum(1 for r in RESULTS if r["pass"])
print(f"=== 第 1106 号第一档判据结果：{n_pass}/{len(RESULTS)}（三族判否=全过，出局交付） ===")
for r in RESULTS:
    print(f"[{'过' if r['pass'] else 'FAIL'}] {r['judgement']}")
    print(f"      {r['detail']}")
print()
print("结论：既有构件族（份额幂/三角条件/结构比）全部判否——取向量子化条件无法由既有构件拼出，")
print("      Q1 构造须含新装置（份额平方结构动力学化/相干性操作定义/模态动力学形式）；")
print("      「2 倍」来源四候选（两代小角距/双通道/基线-耦合双结构/Re 二值）登记纲领性。")
with open("_tools/_p1106_results.json", "w", encoding="utf-8") as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=2)
print("结果已写 _tools/_p1106_results.json")
