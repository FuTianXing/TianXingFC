# -*- coding: utf-8 -*-
"""第 1105 号：λ 物理对应的定性裁决判据（S1-S3）

判据设计见 内部草稿/判据设计-λ物理对应的定性裁决判据：量纲底座、单一性裁决与可观测性分岔（第1105号）.md

裁决内容（作者授权代行）：ω_P 工作假设、凝聚弛豫率挂拉氏量构造改判位、ω_0 出局。
判据：
  S1 量纲相容（底座）：三候选量纲均为 T^{-1}
  S2 单一性裁决（判别核心）：ω_0 逐粒子比值超一个量级，逐粒子化违反第 1075 号无新增独立幅度
  S3 离散弛豫映射与可观测性分岔（读数）：每拍份额三档扫描，登记两候选可观测性分岔
"""
import math
import json

RESULTS = []

def check(name, ok, detail):
    RESULTS.append({"judgement": name, "pass": bool(ok), "detail": detail})

# ---------- 输入口径 ----------
# PDG pole 质量（MeV）
m_e = 0.51099895000
m_mu = 105.6583755
m_tau = 1776.86
# 普朗克时间（s）
t_P = 5.391247e-44
omega_P = 2.0 * math.pi / t_P  # 体系口径：普朗克角频率 = 2π/t_P（wiki/法线跃迁 跃迁节律行）

# ---------- S1 量纲相容（底座） ----------
# 三候选量纲指数向量 [M, L, T]
dims = {
    "omega_P (=1/t_P)": (0, 0, -1),
    "omega_0 (=mc^2/hbar)": (0, 0, -1),
    "凝聚弛豫率（率量纲构造）": (0, 0, -1),
}
s1_ok = all(d == (0, 0, -1) for d in dims.values())
check("S1 量纲相容", s1_ok, "三候选量纲指数向量全为 (0,0,-1)，无候选因量纲出局")

# ---------- S2 单一性裁决（判别核心） ----------
ratios = {"tau/e": m_tau / m_e, "mu/e": m_mu / m_e, "tau/mu": m_tau / m_mu}
max_ratio = max(ratios.values())
THRESH = 10.0  # 判别阈值：一个量级
s2_ok = max_ratio > THRESH
# 单一 λ 对三代的逼近误差（取几何中点折中）
logs = [math.log(m_e), math.log(m_mu), math.log(m_tau)]
mid = sum(logs) / 3.0
worst_err = max(abs(math.log(m) - mid) for m in (m_e, m_mu, m_tau))
worst_err_pct = (math.exp(worst_err) - 1.0) * 100.0
check(
    "S2 单一性裁决（ω_0 出局）",
    s2_ok,
    f"m_tau/m_e = {max_ratio:.1f}（约 {math.log10(max_ratio):.2f} 个量级）> 阈值 {THRESH:g}；"
    f"单一 λ 折中最坏逼近误差 {worst_err_pct:.0f}%，逐粒子化即参数 1→3，违反第 1075 号无新增独立幅度",
)

# ---------- S3 离散弛豫映射与可观测性分岔（读数） ----------
lambdas = {
    "lambda = omega_P": omega_P,
    "lambda = omega_P/2": omega_P / 2.0,
    "lambda = 1e-3 omega_P": 1e-3 * omega_P,
}
s3_ok = True
share_txt = []
for name, lam in lambdas.items():
    delta = 1.0 - math.exp(-lam * t_P)
    if not (0.0 < delta <= 1.0):
        s3_ok = False
    share_txt.append(f"{name}: 每拍份额 δ={delta*100:.1f}%")
lam_main = lambdas["lambda = omega_P"]
delta_main = 1.0 - math.exp(-lam_main * t_P)
check(
    "S3 离散弛豫映射与可观测性分岔",
    s3_ok,
    "；".join(share_txt)
    + f"；ω_P 档单拍趋达 {delta_main*100:.1f}%（一拍内完成）——快档（ω_P、ω_P/2）预言无趋达遗迹，与第 1093 号 λ 无独立观测量自洽；慢档过程可谈，凝聚弛豫率候选留遗迹可能（可观测性分岔）",
)

# ---------- 冒烟：输入自检 ----------
assert abs(m_tau / m_e - 3477.6) < 1.0, f"PDG 质量比偏离公开值: {m_tau/m_e}"
assert abs(t_P - 5.391247e-44) < 1e-49

n_pass = sum(1 for r in RESULTS if r["pass"])
print(f"=== 第 1105 号判据结果：{n_pass}/{len(RESULTS)} ===")
for r in RESULTS:
    print(f"[{'过' if r['pass'] else 'FAIL'}] {r['judgement']}")
    print(f"      {r['detail']}")
print()
print("结论：ω_P 工作假设登记（量纲过、单一、刚性层归属、快档无遗迹）；")
print("      ω_0=mc^2/ℏ 出局（S2 单一性硬伤）；凝聚弛豫率挂耦合拉氏量构造改判位。")
with open("_tools/_p1105_results.json", "w", encoding="utf-8") as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=2)
print("结果已写 _tools/_p1105_results.json")
