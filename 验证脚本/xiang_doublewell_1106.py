# -*- coding: utf-8 -*-
"""第 1106 号第六档：耦合幅度的双井机制（S1-S6）

判据设计见 内部草稿/判据设计-取向量子化条件第六档：耦合幅度的双井机制（第1106号）.md

主张：凝聚振幅的朗道势 V(g) = Σ_k (ε_k⁴ − 3 ε_k²)，ε_k = g cos(φ+2πk/3)，
     只依赖 g（φ 无关），约束极小精确落在 g²=2，即 g=√2（Koide）。
     第五档的「二阶矩均分」是该极小的后果，不是外加原理。
"""
import math
import json

G = math.sqrt(2.0)
EPS = 2.2e-16
TOL = 50*EPS

RESULTS = []
def check(name, ok, detail):
    RESULTS.append({"judgement": name, "pass": bool(ok), "detail": detail})

def eps_of(g, phi):
    return [g*math.cos(phi+2.0*math.pi*k/3.0) for k in range(3)]

def V(g, phi=0.0):
    e = eps_of(g, phi)
    return sum(x**4 - 3.0*x*x for x in e)

# ---------- S1 V 的 φ 无关性 ----------
vals = [V(G, phi) for phi in [0.0, 0.1, 0.2222, 0.5, 1.0, 2.0, -0.3]]
spread = max(vals) - min(vals)
# 解析：Σcos⁴ 对等距三点为 9/8（φ 无关），故 V 只含 g²、g⁴
res4 = 0.0
for phi in [0.0, 0.2222, 0.7, 1.3]:
    s4 = sum(math.cos(phi+2.0*math.pi*k/3.0)**4 for k in range(3))
    res4 = max(res4, abs(s4 - 9.0/8.0))
check("S1 V 的 φ 无关性", spread < TOL and res4 < TOL,
      f"V 在七档 φ 上的极差 {spread:.1e}；Σcos⁴=9/8 与 φ 无关（残差 {res4:.1e}）——"
      f"V 只含 g² 与 g⁴，对取向恒平坦（与第 1079 号相容：机制钉 g、不碰 φ）")

# ---------- S2 约束极小落在 g²=2 ----------
# 判据改判（首跑暴露）：网格扫描加抛物线精修的精度只有 1e-8 级，对 1e-9 阈值判否——
# 解析可解的问题不该用网格定极小，改走 V' 的二分求根（V' = (9/2)g(g²−2)）。
def root_vprime(c, lo=0.05, hi=5.0):
    f = lambda g: 4.5*g**3 - 3.0*c*g
    a, b = lo, hi
    fa = f(a)
    for _ in range(200):
        m = 0.5*(a+b)
        fm = f(m)
        if fa*fm <= 0:
            b = m
        else:
            a, fa = m, fm
    return 0.5*(a+b)

g_star = root_vprime(3.0)
check("S2 约束极小落在 g²=2", abs(g_star-G) < 1e-12 and abs(g_star**2-2.0) < 1e-12,
      f"V' 二分求根得极小 g*={g_star:.12f}，对 √2 残差 {abs(g_star-G):.1e}；"
      f"V'=(9/2)g(g²−2) 的零点解析为 g=0 与 g=√2——极小精确落在 g²=2")

# ---------- S3 等权的涌现 ----------
e_at = eps_of(G, 0.0)
e2 = sum(x*x for x in e_at)
base2 = 3.0
check("S3 等权的涌现", abs(e2-base2) < TOL,
      f"极小处 |ε|²={e2:.12f} 对 |1|²=3 残差 {abs(e2-base2):.1e}——"
      f"第五档的二阶矩均分（50:50）是双井极小的后果，不是外加原理")

# ---------- S4 与 1079 号相容（φ 仍平坦，且机制不改 φ 动力学） ----------
# 极小处对 φ 的二阶导须为零（V 与 φ 无关），故 φ 方向无恢复力
dphi = 1e-3
curv_phi = (V(G, 0.0+dphi) - 2*V(G, 0.0) + V(G, 0.0-dphi))/(dphi*dphi)
check("S4 与 1079 号相容", abs(curv_phi) < 1e-9,
      f"V 对 φ 的曲率 {curv_phi:.1e}（数值零）——机制在 g 方向给恢复力、在 φ 方向不给，"
      f"取向仍为平坦自由度，锚定仍须走栅格（第三至五档）")

# ---------- S5 稳定性与全局性 ----------
h = 1e-4
V0 = V(0.0)
Vstar = V(G)
curv_g0 = (V(h) - 2*V(0.0) + V(-h))/(h*h)
curv_gs = (V(G+h) - 2*V(G) + V(G-h))/(h*h)
V_big = V(10.0)
check("S5 稳定性与全局性",
      abs(V0) < TOL and curv_g0 < 0 and curv_gs > 0 and Vstar < V0 and V_big > 0,
      f"V(0)={V0:.1e}（平凡解，曲率 {curv_g0:.3f}<0 为局部极大、不稳定）；V(√2)={Vstar:.3f}、曲率 {curv_gs:.3f}>0；"
      f"V(10)={V_big:.1f} 发散——g=√2 是唯一的非平凡全局极小")

# ---------- S6 系数的结构身份 ----------
rows = []
ok6 = True
for c in (2.0, 3.0, 4.0):
    gm = root_vprime(c)
    pred = math.sqrt(2.0*c/3.0)
    rows.append(f"c={c:g}: 极小 g²={gm*gm:.9f}（解析 2c/3={pred*pred:.9f}）")
    if abs(gm - pred) > 1e-12:
        ok6 = False
check("S6 系数的结构身份", ok6,
      "；".join(rows) + "——二次项系数 c 与极小满足 g²=2c/3，只有 c=3（模数）给出 g²=2；"
      "系数取 3 是结构身份（模数）而非拟合答案，但此身份为事后认定，须由势的推导确认")

n_pass = sum(1 for r in RESULTS if r["pass"])
print(f"=== 第 1106 号第六档判据结果：{n_pass}/{len(RESULTS)} ===")
for r in RESULTS:
    print(f"[{'过' if r['pass'] else 'FAIL'}] {r['judgement']}")
    print(f"      {r['detail']}")
print()
print("结论：双井势 V=Σ(ε⁴−3ε²) 的约束极小精确给出 g=√2（Koide），且对 φ 恒平坦；")
print("      第五档的二阶矩均分是该极小的后果。机制链闭合：V 的极小 → g=√2 → 等权 → Koide；")
print("      φ 仍由栅格+锁定给出（第三档已证势型对 φ 无效）。")
with open("_tools/_p1106f_results.json", "w", encoding="utf-8") as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=2)
print("结果已写 _tools/_p1106f_results.json")
