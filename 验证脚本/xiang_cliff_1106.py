# -*- coding: utf-8 -*-
"""第 1106 号第七档：悬崖距的结构解释与 Q5 收口（X1-X6）

判据设计见 内部草稿/判据设计-取向量子化条件第七档：悬崖距的结构解释与Q5收口（第1106号）.md

主张：悬崖（某代投影归零）的条件是 cos θ_k = −1/g（单模基线与耦合精确抵消）。
第六档已导出 g=√2，故悬崖角 = arccos(−1/√2) = 3π/4，正性界 = 3π/4 − 2π/3 = π/12。
于是「悬崖距 π/12−2/9」不再需要独立解释：它是「导出的界 + 栅格的 n=2」的复合量，
镜像比值 5.61 与分位 84.88% 同为复合读数，不是独立结构。
"""
import math
import json

G = math.sqrt(2.0)
EPS = 2.2e-16
TOL = 50*EPS
PI12 = math.pi/12.0
PHI = 2.0/9.0

RESULTS = []
def check(name, ok, detail):
    RESULTS.append({"judgement": name, "pass": bool(ok), "detail": detail})

def r_of(phi, g=G):
    return [1.0+g*math.cos(phi+2.0*math.pi*k/3.0) for k in range(3)]

# ---------- X1 悬崖条件：单模基线与耦合抵消 ----------
# r_k = 1 + g cos θ_k = 0  ⟺  cos θ_k = −1/g
g_tests = [1.2, math.sqrt(2.0), 1.6]
rows = []
ok1 = True
for g in g_tests:
    theta = math.acos(-1.0/g)                 # 悬崖角（该模的相位）
    phi_cliff = theta - 2.0*math.pi/3.0       # 取 k=1 支（θ = φ + 2π/3）
    rr = r_of(phi_cliff, g)
    rows.append(f"g={g:.6f}: θ_cliff={theta:.9f}、φ_cliff={phi_cliff:.9f}、min r={min(rr):+.2e}")
    if abs(min(rr)) > 1e-12:
        ok1 = False
check("X1 悬崖条件（单模抵消）", ok1,
      "；".join(rows) + "——r_k=0 的条件是 cos θ_k=−1/g，即该模的耦合贡献精确抵消基线（1 与 g·cos 等量反向）")

# ---------- X2 悬崖角与正性界 ----------
theta_c = math.acos(-1.0/G)
bound = theta_c - 2.0*math.pi/3.0
check("X2 悬崖角与正性界", abs(theta_c-3.0*math.pi/4.0) < TOL and abs(bound-PI12) < TOL,
      f"g=√2 给 θ_cliff=arccos(−1/√2)={theta_c:.15f}=3π/4（残差 {abs(theta_c-3*math.pi/4):.1e}）；"
      f"正性界 = θ_cliff−2π/3 = {bound:.15f} = π/12（残差 {abs(bound-PI12):.1e}）")

# ---------- X3 界的 g 依赖性（g 导出后界才导出） ----------
bounds = {g: math.acos(-1.0/g)-2.0*math.pi/3.0 for g in (1.2, G, 1.6)}
ok3 = abs(bounds[G]-PI12) < TOL and abs(bounds[1.2]-PI12) > 1e-3 and abs(bounds[1.6]-PI12) > 1e-3
check("X3 界的 g 依赖性", ok3,
      f"界(g=1.2)={bounds[1.2]:.6f}、界(√2)={bounds[G]:.6f}、界(1.6)={bounds[1.6]:.6f}——"
      f"π/12 不是普适常数，而是 g=√2 处的取值；第六档导出 g=√2 后，该界才成为导出量而非设定量")

# ---------- X4 悬崖距是复合量 ----------
gap = PI12 - PHI
gap_expr = (math.acos(-1.0/G) - 2.0*math.pi/3.0) - 2.0/9.0
check("X4 悬崖距是复合量", abs(gap-gap_expr) < TOL and abs(gap-0.0395774) < 1e-6,
      f"悬崖距 = π/12−2/9 = {gap:.9f}；用导出的界与栅格值重写 = arccos(−1/√2)−2π/3−2/9 = {gap_expr:.9f}——"
      f"两端都已有来源（界由 g=√2、2/9 由栅格 n=2），故该距是复合量，无独立结构可解释")

# ---------- X5 镜像比值是算术后果 ----------
ratio = PHI/gap
check("X5 镜像比值是算术后果", abs(ratio-5.6149) < 1e-3,
      f"τ 角距/悬崖距 = (2/9)/(π/12−2/9) = {ratio:.6f}（第 1082 号读数 5.61 复现）——"
      f"两角距各有来源，其比值是算术后果，降格为复合读数而非独立结构对照")

# ---------- X6 分位的精确表达式 ----------
quant = PHI/PI12
check("X6 分位的精确表达式", abs(quant-8.0/(3.0*math.pi)) < TOL,
      f"分位 = (2/9)/(π/12) = {quant:.12f} = 8/(3π)（残差 {abs(quant-8/(3*math.pi)):.1e}）——"
      f"84.88% 的精确值是 8/(3π)，由「栅格 n=2 ÷ 导出界」复合给出")

n_pass = sum(1 for r in RESULTS if r["pass"])
print(f"=== 第 1106 号第七档判据结果：{n_pass}/{len(RESULTS)} ===")
for r in RESULTS:
    print(f"[{'过' if r['pass'] else 'FAIL'}] {r['judgement']}")
    print(f"      {r['detail']}")
print()
print("结论：悬崖 = 单模基线与耦合抵消处（cos θ=−1/g）；g=√2 导出后悬崖角=3π/4、正性界=π/12 均为导出量；")
print("      悬崖距、镜像比值 5.61、分位 8/(3π) 三者都是复合读数，Q5 以「复合解释」收口。")
with open("_tools/_p1106g_results.json", "w", encoding="utf-8") as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=2)
print("结果已写 _tools/_p1106g_results.json")
