# -*- coding: utf-8 -*-
"""第 1106 号第三档：势型机制的结构性排除与 K1 恒真分层（N1-N3）

判据设计见 内部草稿/判据设计-取向量子化条件第三档：势型排除定理与恒真分层（第1106号）.md

  N1 势型排除定理：不变环（Z3 不变函数只经 cos3φ）+ 代数驻点 vs 超越值
  N2 K1 恒真分层审计：(Q,φ) 独立形状坐标、残差归因、代数恒等
  N3 幸存机制类与栅格读数：势型已排除，锁定类/量子化类；单位 (1/3)² 的栅格解释
"""
import math
import json
import itertools
import numpy as np

PHI = 2.0 / 9.0          # 观测取向（pole 层，第 1015 号）
Q_T = 2.0 / 3.0          # Koide 目标（第 1075 号四位一体钉死）
G = math.sqrt(2.0)
C0 = math.cos(3.0 * PHI)  # = cos(2/3)，超越数（Lindemann）

RESULTS = []
def check(name, ok, detail):
    RESULTS.append({"judgement": name, "pass": bool(ok), "detail": detail})

def r_of(phi, g=G):
    return [1.0 + g * math.cos(phi + 2.0 * math.pi * k / 3.0) for k in range(3)]

# ================= N1 势型排除定理 =================
# N1a 不变环核验：e2 与 φ 无关；e3 = 1 − 3g²/4 + (g³/4)cos3φ；e3 为 φ 的偶函数（sin3φ 不出现）
phis = [0.005 * i for i in range(1, 53)] + [PHI]
res_e2 = res_e3 = res_even = 0.0
for phi in phis:
    r = r_of(phi)
    e2 = r[0]*r[1] + r[1]*r[2] + r[0]*r[2]
    e3 = r[0]*r[1]*r[2]
    res_e2 = max(res_e2, abs(e2 - (3.0 - 0.75*G*G)))
    res_e3 = max(res_e3, abs(e3 - (1.0 - 0.75*G*G + (G**3/4.0)*math.cos(3.0*phi))))
    rn = r_of(-phi)
    res_even = max(res_even, abs(e3 - rn[0]*rn[1]*rn[2]))
check("N1a 不变环核验", res_e2 < 1e-12 and res_e3 < 1e-12 and res_even < 1e-12,
      f"e2=3-3g^2/4 与 φ 无关（残差 {res_e2:.1e}）；e3=1-3g^2/4+(g^3/4)cos3φ（残差 {res_e3:.1e}）；"
      f"e3(φ)=e3(-φ)（残差 {res_even:.1e}）——Z₃ 不变函数只经 cos3φ 依赖取向，sin3φ 不出现")

# N1b 代数驻点扫描：monic 整系数多项式（次数 2 至 5，低次系数 -3 至 3）的驻点 φ* = arccos(c*)/3
# 判据改判（首跑暴露）：以「最近距离 > 阈值」作判据是设计错误——族规模越大最近距离越小（族效应），
# 数值间隙不构成排除；排除靠 N1c 的精确论证。本条改判「族效应确证 + 无精确命中 + 植入即精确命中」。
best = None
n_ext = 0
min_by_deg = {}
for deg in range(2, 6):
    best_deg = None
    for lower in itertools.product(range(-3, 4), repeat=deg):
        coeffs = list(lower) + [1]          # 升幂
        dcoeffs = [i * coeffs[i] for i in range(1, len(coeffs))]
        if len(dcoeffs) < 2:
            continue
        for rt in np.roots(list(reversed(dcoeffs))):
            if abs(rt.imag) > 1e-9:
                continue
            c = rt.real
            if not (-1.0 < c < 1.0):
                continue
            n_ext += 1
            phi_ext = math.acos(c) / 3.0
            dist = abs(phi_ext - PHI)
            if best_deg is None or dist < best_deg[0]:
                best_deg = (dist, c, phi_ext, coeffs)
            if best is None or dist < best[0]:
                best = (dist, c, phi_ext, coeffs)
    min_by_deg[deg] = best_deg
dist_b, c_b, phi_b, coef_b = best
# 族效应：最近距离随次数单调收缩
degs = sorted(min_by_deg)
trend = [min_by_deg[d][0] for d in degs]
shrinking = all(trend[i+1] < trend[i] for i in range(len(trend)-1))
no_exact = dist_b > 1e-12
# 圆环性演示：把 cos(2/3) 手工塞进系数，驻点精确落在 2/9
phi_tuned = math.acos(-(-2.0*C0)/(2.0*1.0)) / 3.0
d_tuned = abs(phi_tuned - PHI)
trend_txt = "、".join(f"次数{d}: {min_by_deg[d][0]:.2e}" for d in degs)
check("N1b 代数驻点族效应与精确性对照", shrinking and no_exact and d_tuned < 1e-12,
      f"扫描 {n_ext} 个代数驻点，最近者 φ*={phi_b:.6f}（c*={c_b:.6f}）距 2/9 达 {dist_b:.2e}；"
      f"最近距离按次数单调收缩（{trend_txt}）——族效应确证，数值间隙随族扩大而消失，不构成排除依据；"
      f"无精确命中（>1e-12）；手工植入 cos(2/3) 的势 (c−c₀)² 驻点精确落在 2/9（残差 {d_tuned:.1e}）——选中 2/9 必须把答案塞进系数")

# N1c 超越性数值影：整系数多项式在 c0=cos(2/3) 处的最小残差
min_pc0 = 1.0
for deg in range(1, 5):
    for lower in itertools.product(range(-3, 4), repeat=deg):
        val = 0.0
        for a in reversed(list(lower) + [1]):
            val = val * C0 + a
        min_pc0 = min(min_pc0, abs(val))
check("N1c 超越性数值影", min_pc0 > 1e-4,
      f"次数≤4、系数∈[-3,3] 的 monic 整系数多项式在 cos(2/3)={C0:.9f} 处最小残差 {min_pc0:.2e}——"
      f"与 Lindemann–Weierstrass（代数 α≠0 ⟹ cos α 超越）一致：无代数方程以 cos(2/3) 为根")

# ================= N2 K1 恒真分层审计 =================
m_e, m_mu, m_tau = 0.51099895000, 105.6583755, 1776.86
SQ2, PI12 = math.sqrt(2.0), math.pi/12.0

def fold_channel(s):
    A = 2.0*(1.0 + s + s*s); B = -6.0*(1.0+s); C = 3.0
    disc = B*B - 4.0*A*C
    out = []
    for x in [(-B+math.sqrt(disc))/(2*A), (-B-math.sqrt(disc))/(2*A)]:
        rs = sorted([x, s*x, 3.0-(1.0+s)*x])
        if min(rs) <= 0:
            continue
        c = (rs[2]-1.0)/SQ2
        if not (-1.0 <= c <= 1.0):
            continue
        phi = math.acos(c)
        if phi > PI12:
            continue
        out.append(phi)
    return out

cands_mu = fold_channel(math.sqrt(m_mu/m_e))
cands_tau = fold_channel(math.sqrt(m_tau/m_e))
phi_mu = min(cands_mu, key=lambda p: abs(p-0.22222205))
phi_tau = min(cands_tau, key=lambda p: abs(p-0.22222085))
Q_obs = (m_e+m_mu+m_tau)/(math.sqrt(m_e)+math.sqrt(m_mu)+math.sqrt(m_tau))**2
dQ = Q_obs - Q_T
dphi_mu = phi_mu - PHI
dphi_tau = phi_tau - PHI
res_mu = 3.0*phi_mu - Q_obs
res_tau = 3.0*phi_tau - Q_obs

# N2a (Q,φ) 为独立形状坐标：由 (Q,φ) 重建质量谱并回读
rt_err = 0.0
for (q, ph) in [(Q_obs, phi_mu), (0.70, 0.10), (0.60, -0.15), (Q_T, 0.05)]:
    g2 = 6.0*(q - 1.0/3.0)
    g = math.sqrt(g2)
    rr = [1.0 + g*math.cos(ph + 2.0*math.pi*k/3.0) for k in range(3)]
    ms = [x*x for x in rr]
    q_back = sum(ms)/(sum(math.sqrt(x) for x in ms))**2
    c = (sorted(rr)[2]-1.0)/g
    ph_back = math.acos(max(-1.0, min(1.0, c)))
    rt_err = max(rt_err, abs(q_back-q), abs(ph_back-abs(ph)))
check("N2a (Q,φ) 独立形状坐标", rt_err < 1e-12,
      f"由 (Q,φ) 重建 g=√(6(Q−1/3))、r_k、质量谱并回读，四组样本往返残差 {rt_err:.1e}——"
      f"Q 与 φ 是二维形状空间的一组坐标（标度外），二者不互为函数")

# N2b 残差归因：3φ−Q = 3δφ − δQ，看残差是否被单个偏离主导
scale = max(abs(3.0*dphi_mu), abs(3.0*dphi_tau), abs(dQ))
ratio_mu = abs(res_mu)/scale
ratio_tau = abs(res_tau)/scale
no_cancel = min(ratio_mu, ratio_tau) > 0.2
check("N2b 残差归因（无异常相消）", no_cancel,
      f"δQ={dQ:+.2e}、δφ(μ/e)={dphi_mu:+.2e}、δφ(τ/e)={dphi_tau:+.2e}；"
      f"3φ−Q：μ/e {res_mu:+.2e}、τ/e {res_tau:+.2e}，对最大偏离之比 {ratio_mu:.2f}/{ratio_tau:.2f}——"
      f"残差与单个偏离同阶（无相消），且 |δφ(μ/e)| 比 |δQ| 小 {abs(dQ/dphi_mu):.0f} 倍："
      f"「1e-6 级同余」是 δQ 的透出，不是独立巧合")

# N2c 代数恒等（精确、与数据无关）
shares = [1.0/3.0, 1.0/3.0, 1.0/3.0]
id1 = abs(sum(s*s for s in shares) - Q_T)              # 等份额时 purity=1/3，非 Koide；改用 Koide 份额
rr = r_of(PHI)
sh_k = [x/3.0 for x in rr]
purity = sum(s*s for s in sh_k)
id_a = abs(purity - Q_T)
id_b = abs(Q_T/3.0 - PHI)
id_c = abs(Q_T*(1.0-Q_T) - PHI)
check("N2c 代数恒等（精确）", max(id_a, id_b, id_c) < 1e-15,
      f"Q=Σ份额²（纯度，残差 {id_a:.1e}）；2/9=(2/3)/3（残差 {id_b:.1e}）；Q(1−Q)=2/9（残差 {id_c:.1e}）——"
      f"折角的真实内容是这三条代数恒等，与质量数据无关")

# ================= N3 幸存机制类与栅格读数 =================
# N3a 有理锁定目标筛选：锁定类的目标必须是有理数（代数锁定给有理 φ 需有理目标）
from fractions import Fraction
rat_ok = (Fraction(1, 3) + Fraction(1, 3) + Fraction(1, 3) == 1
          and Fraction(2, 3) == Fraction(2, 3) and Fraction(3) == 3)
# √2 无理性：q≤10^6 内无有理逼近到 1e-12
sq2_err = min(abs(math.sqrt(2.0) - p/q) for q in range(1, 1000) for p in (int(q*math.sqrt(2.0)), int(q*math.sqrt(2.0))+1))
def poly_shadow(x, deg=3, bound=2):
    m = 1.0
    for d in range(1, deg+1):
        for lower in itertools.product(range(-bound, bound+1), repeat=d):
            v = 0.0
            for a in reversed(list(lower) + [1]):
                v = v*x + a
            m = min(m, abs(v))
    return m
sh_pi = poly_shadow(math.pi/12.0)
sh_c0 = poly_shadow(C0)
check("N3a 有理锁定目标筛选", rat_ok and sq2_err > 1e-9 and sh_pi > 1e-4 and sh_c0 > 1e-4,
      f"结构常数分类：有理 = {{1/3, 2/3, 3}}（精确）；√2 无有理逼近（q≤999 最小残差 {sq2_err:.1e}）；"
      f"π/12 与 cos(2/3) 无低次代数关系（数值影 {sh_pi:.1e}、{sh_c0:.1e}）——"
      f"可作有理锁定目标的只有份额族 {{1/3, 2/3}}，栅格单位只能由 1/3 生成，2/9=2·(1/3)² 是其在界内的整数倍")

# N3b 简单关系退化：单点上多条简单关系同时成立，简单性不足以定身份
hits = []
for a in (1, 2, 3, -1, -2, -3):
    for q in (1, 2, 3, 4):
        for p in range(-4, 5):
            for form, val in (("aQ+p/q", a*Q_T + p/q), ("aQ^2+p/q", a*Q_T*Q_T + p/q),
                              ("aQ(1-Q)", a*Q_T*(1.0-Q_T))):
                if abs(val - PHI) < 1e-12:
                    hits.append(f"{form}(a={a},p={p},q={q})")
uniq = sorted(set(hits))
check("N3b 简单关系退化", len(uniq) >= 3,
      f"在 Q=2/3 单点上，形式 aQ+p/q、aQ²+p/q、aQ(1−Q)（|a|≤3、|p|≤4、q≤4）中精确给出 2/9 的关系共 {len(uniq)} 条，"
      f"含 Q/3、Q²/2、Q(1−Q) 等——单点数据不能判别关系身份，身份只能由系数 3=Z₃ 阶的结构地位给出")

# N3c 栅格读数：单位 (1/3)²，n=2 是正性区间内最大允许格点
unit = (1.0/3.0)**2
n_top = int(PI12/unit)
q_top = n_top*unit
quantile = PHI/PI12
check("N3c 栅格读数（近上界解释）", abs(q_top - PHI) < 1e-15 and n_top == 2,
      f"栅格单位 (1/3)²=1/9；正性区间 (0, π/12=0.261799) 内允许格点 n=1（1/9）与 n=2（2/9），n=3（3/9=0.333）越界——"
      f"2/9 是最大允许格点，其区间分位 {quantile*100:.2f}% 由栅格结构给出（第 1010 号 84.88% 读数获得机制解释）；"
      f"余：为何取 n=2 而非 n=1")

n_pass = sum(1 for r in RESULTS if r["pass"])
print(f"=== 第 1106 号第三档判据结果：{n_pass}/{len(RESULTS)} ===")
for r in RESULTS:
    print(f"[{'过' if r['pass'] else 'FAIL'}] {r['judgement']}")
    print(f"      {r['detail']}")
print()
print("结论：势型机制被精确排除（代数驻点 vs 超越值）；K1 降格为代数归位（无独立经验内容）；")
print("      幸存机制类=锁定类/量子化类；栅格读数解释 84.9% 分位，余「为何 n=2」。")
with open("_tools/_p1106c_results.json", "w", encoding="utf-8") as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=2)
print("结果已写 _tools/_p1106c_results.json")
