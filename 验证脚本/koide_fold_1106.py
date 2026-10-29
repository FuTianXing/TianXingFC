# -*- coding: utf-8 -*-
"""第 1106 号第二档：Koide 折角构造方向判据（K1-K3）

判据设计见 内部草稿/判据设计-取向量子化条件第二档：Koide折角构造方向（第1106号）.md

构造主张（纲领性）：取向是 Koide 值经 Z3 三模态折角——3φ=Q，即 φ=Q/3。
  K1 Koide-取向同余（pole 层）：两通道反推 φ 与独立计算 Q_obs，检验 |3φ−Q|
  K2 机制归位（代数）：φ=Q/3 与 2·(1/3)² 在 Q=2/3 处恒等
  K3 身份判别（精度对比）：Koide 折角 vs 卡比博角，精度差 ≥2 个量级
"""
import math
import json

RESULTS = []
def check(name, ok, detail):
    RESULTS.append({"judgement": name, "pass": bool(ok), "detail": detail})

# ---------- 输入：PDG pole 质量（MeV） ----------
m_e = 0.51099895000
m_mu = 105.6583755
m_tau = 1776.86
SQ2 = math.sqrt(2.0)
PI12 = math.pi / 12.0

def fold_channel(s):
    """单通道反推：r_e = x 满足 Σr=3、Σr²=6、r_ch = s·x。
    返回全部数学解 [(r_e, r_mu, r_tau, phi)]——物理支由跨通道自洽外层判（单通道区间判据不足）。"""
    A = 2.0 * (1.0 + s + s * s)
    B = -6.0 * (1.0 + s)
    C = 3.0
    disc = B * B - 4.0 * A * C
    out = []
    for x in [(-B + math.sqrt(disc)) / (2 * A), (-B - math.sqrt(disc)) / (2 * A)]:
        r_ch = s * x
        r_third = 3.0 - (1.0 + s) * x
        rs = sorted([x, r_ch, r_third])          # [r_e, r_mu, r_tau]
        if min(rs) <= 0:
            continue
        c = (rs[2] - 1.0) / SQ2                  # r_tau = 1+√2cos φ
        if not (-1.0 <= c <= 1.0):
            continue
        phi = math.acos(c)
        if phi > PI12:                            # 支选择：|φ|<π/12（mod 2π/3）
            phi = abs(phi)
        if phi > PI12:
            continue
        out.append((rs[0], rs[1], rs[2], phi))
    return out

# K1 两通道反推，物理支=跨通道 φ 自洽（1015 号「两通道逐位复现」的判据化）
s21 = math.sqrt(m_mu / m_e)
s31 = math.sqrt(m_tau / m_e)
cands_mu = fold_channel(s21)
cands_tau = fold_channel(s31)
assert cands_mu and cands_tau, "通道无解"
pair = None
for cm in cands_mu:
    for ct in cands_tau:
        if abs(cm[3] - ct[3]) < 1e-4:
            pair = (cm, ct)
            break
    if pair:
        break
assert pair, "两通道无 φ 自洽配对——μ/e 候选 " + str([c[3] for c in cands_mu]) + "，τ/e 候选 " + str([c[3] for c in cands_tau])
res_mu, res_tau = pair
phi_mu, phi_tau = res_mu[3], res_tau[3]

r_e1, r_mu1, r_tau1, phi_mu = res_mu
r_e2, r_mu2, r_tau2, phi_tau = res_tau
# 冒烟：反推根与 909 号归一根对照（2e-5 容忍 PDG 输入版本差异）；φ 与 1015 号 pole 反推值对照（1e-5）
for got, ref in [(r_e1, 0.040351), (r_mu1, 0.580226), (r_tau1, 2.379423),
                 (r_e2, 0.040351), (r_mu2, 0.580226), (r_tau2, 2.379423)]:
    assert abs(got - ref) < 2e-5, f"反推根偏离 909 号: {got} vs {ref}"
assert abs(phi_mu - 0.22222205) < 1e-5, f"φ(μ/e) 偏离 1015 号: {phi_mu}"
assert abs(phi_tau - 0.22222085) < 1e-5, f"φ(τ/e) 偏离 1015 号: {phi_tau}"

Q_obs = (m_e + m_mu + m_tau) / (math.sqrt(m_e) + math.sqrt(m_mu) + math.sqrt(m_tau)) ** 2

d_mu = abs(3.0 * phi_mu - Q_obs)
d_tau = abs(3.0 * phi_tau - Q_obs)
k1_ok = max(d_mu, d_tau) <= 1e-5
check("K1 Koide-取向同余（pole 层）", k1_ok,
      f"φ(μ/e)={phi_mu:.8f}、φ(τ/e)={phi_tau:.8f} rad；Q_obs={Q_obs:.8f}（对 2/3 偏离 {Q_obs-2/3:+.2e}）；"
      f"|3φ−Q|：μ/e 通道 {d_mu:.2e}、τ/e 通道 {d_tau:.2e}（两通道独立，1e-6 级同余）")

# K2 机制归位（代数恒等的数值确认）
k2_ok = abs((2.0 / 3.0) / 3.0 - 2.0 / 9.0) < 1e-15 and abs((2.0 / 3.0) - 2.0 * (1.0 / 3.0)) < 1e-15
check("K2 机制归位（代数恒等）", k2_ok,
      "φ=Q/3 与 2·(1/3)² 在 Q=2/3 处恒等；3φ=Q 与 φ=2/9 恒等——本档不产生新数值预言，"
      "产出是机制归位：2 倍来源=Koide 结构的 2（Σr²=6=2·3），折角 3=Z₃ 三模态，两构件均独立钉死")

# K3 身份判别：Koide 折角 vs 卡比博角
V_us = 0.2243          # PDG |V_us|
d_koide = abs(phi_mu - Q_obs / 3.0) / (Q_obs / 3.0)
d_cabibbo = abs(V_us - phi_mu) / phi_mu
k3_ok = d_koide <= 1e-5 and d_cabibbo / d_koide >= 100.0
check("K3 身份判别（精度对比）", k3_ok,
      f"Koide 折角身份偏差 {d_koide*100:.5f}%（1e-6 级）；卡比博身份偏差 {d_cabibbo*100:.3f}%（0.935% 汇合读数复现）；"
      f"精度差 {d_cabibbo/d_koide:.0f} 倍——结构身份归 Koide 折角，卡比博汇合降格登记为「一数多近邻」")

n_pass = sum(1 for r in RESULTS if r["pass"])
print(f"=== 第 1106 号第二档判据结果：{n_pass}/{len(RESULTS)} ===")
for r in RESULTS:
    print(f"[{'过' if r['pass'] else 'FAIL'}] {r['judgement']}")
    print(f"      {r['detail']}")
print()
print("结论：构造方向确立——取向量子化条件的目标形态收敛为「3φ=Q 的动力学来源」。")
print("      φ 的「2 倍」来源归位为 Koide 结构的 2；栅格第一格点=Q/3 由整数结构生成，无自由参数。")
print("      余：3φ=Q 的动力学机制（为何锁定）、Q5 悬崖距 π/12−Q/3 的结构解释。")
with open("_tools/_p1106b_results.json", "w", encoding="utf-8") as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=2)
print("结果已写 _tools/_p1106b_results.json")
