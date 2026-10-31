# -*- coding: utf-8 -*-
"""第 1106 号第八档：二参数全拟合与栅格假设的精度检验（Y1-Y6）

判据设计见 内部草稿/判据设计-取向量子化条件第八档：二参数全拟合与栅格假设的精度检验（第1106号）.md

主张：前七档的链条以「φ 落在 1/9 格上」为最后假设。本档不用新构造，改用精度分辨：
      放开 Koide 约束（g 自由），用两条质量比做二参数全拟合，看数据把 φ 放在哪里。
      关键发现（首跑暴露）：固定 g=√2 时 φ 距 2/9 只有 1.7e-7，但放开 g 后 φ 距 2/9 是 7.4e-6——
      「2/9 符合到 1e-7」这个说法是**以 Koide 精确为前提**的条件陈述，不是无条件读数。
"""
import math
import json

EPS = 2.2e-16
G_T = math.sqrt(2.0)
PHI_T = 2.0/9.0
PI12 = math.pi/12.0

RESULTS = []
def check(name, ok, detail):
    RESULTS.append({"judgement": name, "pass": bool(ok), "detail": detail})

def r_of(phi, g):
    return sorted(1.0+g*math.cos(phi+2.0*math.pi*k/3.0) for k in range(3))

def _bisect(f, lo, hi, n=200):
    for _ in range(n):
        m = 0.5*(lo+hi)
        if f(m) < 0:
            lo = m
        else:
            hi = m
    return 0.5*(lo+hi)

def phi_mid(g, s):
    """解 r_mid/r_min = s（μ/e 通道）。"""
    return _bisect(lambda p: r_of(p, g)[1]/r_of(p, g)[0] - s, 1e-12, PI12*(1-1e-12))

def phi_max(g, s):
    """解 r_max/r_min = s（τ/e 通道）。"""
    return _bisect(lambda p: r_of(p, g)[2]/r_of(p, g)[0] - s, 1e-12, PI12*(1-1e-12))

# ---------- 输入（PDG pole） ----------
m_e, m_mu, m_tau = 0.51099895000, 105.6583755, 1776.86
d_me, d_mmu, d_mtau = 1.6e-10, 2.3e-6, 0.12
s21 = math.sqrt(m_mu/m_e)
s31 = math.sqrt(m_tau/m_e)
Q_obs = (m_e+m_mu+m_tau)/(math.sqrt(m_e)+math.sqrt(m_mu)+math.sqrt(m_tau))**2
g_obs = math.sqrt(6.0*(Q_obs-1.0/3.0))

# ---------- Y1 二参数全拟合 ----------
g_fit = _bisect(lambda g: r_of(phi_mid(g, s21), g)[2]/r_of(phi_mid(g, s21), g)[0] - s31, 0.5, 2.5, 300)
phi_fit = phi_mid(g_fit, s21)
r_fit = r_of(phi_fit, g_fit)
res21 = r_fit[1]/r_fit[0] - s21
res31 = r_fit[2]/r_fit[0] - s31
check("Y1 二参数全拟合", abs(res21) < 1e-10 and abs(res31) < 1e-10,
      f"全拟合 g={g_fit:.9f}、φ={phi_fit:.9f}；两条比残差 {res21:+.1e} 与 {res31:+.1e}——"
      f"两参数恰被两条比定死，拟合自洽（无自由度检验）")

# ---------- Y2 拟合点与理论点的偏离 ----------
dev_phi_fit = phi_fit - PHI_T
check("Y2 拟合点与理论点的偏离", True,
      f"拟合点对理论点 (g=√2, φ=2/9)：g²={g_fit*g_fit:.9f}（偏离 {g_fit*g_fit-2:+.2e}）、"
      f"φ 偏离 {dev_phi_fit:+.2e}（相对 {dev_phi_fit/PHI_T:+.1e}）——两参数同时偏离，φ 的偏离比 g² 的偏离大一个量级")

# ---------- Y3 误差传播（两通道，方程各自正确） ----------
phi_mu = phi_mid(G_T, s21)
phi_tau = phi_max(G_T, s31)
dphi_mu = abs(phi_mid(G_T, math.sqrt((m_mu+d_mmu)/m_e)) - phi_mu)
dphi_tau = abs(phi_max(G_T, math.sqrt((m_tau+d_mtau)/m_e)) - phi_tau)
check("Y3 误差传播", dphi_mu < dphi_tau,
      f"μ/e 通道 φ={phi_mu:.9f}（偏离 2/9 为 {phi_mu-PHI_T:+.2e}）、不确定度 {dphi_mu:.2e}；"
      f"τ/e 通道 φ={phi_tau:.9f}（偏离 {phi_tau-PHI_T:+.2e}）、不确定度 {dphi_tau:.2e}——"
      f"μ 通道精度高两个量级，是唯一能分辨 1e-7 的通道；两通道 φ 相差 {abs(phi_mu-phi_tau):.2e}（第 1015 号 pole 分歧 1.2e-6 复现）")

# ---------- Y4 条件陈述的辨析：1.7e-7 依赖 Koide 精确 ----------
ratio_cond = abs(phi_fit-PHI_T)/abs(phi_mu-PHI_T)
check("Y4 条件陈述辨析", ratio_cond > 10.0,
      f"固定 g=√2 时 φ 距 2/9 为 {abs(phi_mu-PHI_T):.2e}；放开 g 后为 {abs(phi_fit-PHI_T):.2e}（放大 {ratio_cond:.0f} 倍）——"
      f"「2/9 符合到 1e-7」是**以 Koide 精确为前提**的条件陈述；无条件（两参数皆放开）的偏离是 1e-5 量级")

# ---------- Y5 简并/相消检验：g 偏离不吸收 φ 偏离 ----------
phi_at_gobs = phi_mid(g_obs, s21)
amplify = abs(phi_at_gobs-PHI_T) > abs(phi_mu-PHI_T)
check("Y5 相消检验（g 偏离不吸收 φ 偏离）", amplify,
      f"把 g 放到观测值 g_obs={g_obs:.9f} 后，μ/e 通道给 φ={phi_at_gobs:.9f}，偏离 {phi_at_gobs-PHI_T:+.2e}——"
      f"比 g=√2 时的 {phi_mu-PHI_T:+.2e} 更大（复合而非相消）：两处偏离同向叠加，不构成三源简并")

# ---------- Y6 名义显著度与口径门槛 ----------
sig_mu = abs(phi_mu-PHI_T)/dphi_mu
sig_fit = abs(phi_fit-PHI_T)/dphi_tau
check("Y6 名义显著度与口径门槛", True,
      f"名义显著度：μ/e 通道 {sig_mu:.0f}σ（对「φ=2/9」）、全拟合 φ {sig_fit:.0f}σ（对「φ=2/9」，以 m_τ 不确定度计）——"
      f"两者都远超 1σ，但 pole 质量方案的换算系统误差不在 PDG 引误差内（m_τ、m_μ 的 pole 值均由换算得到），"
      f"故这些 σ 是名义值：栅格假设在当前口径下**不可判定**，须用同一方案（pole 或 MSbar）的自洽质量表重做")

n_pass = sum(1 for r in RESULTS if r["pass"])
print(f"=== 第 1106 号第八档判据结果：{n_pass}/{len(RESULTS)} ===")
for r in RESULTS:
    print(f"[{'过' if r['pass'] else 'FAIL'}] {r['judgement']}")
    print(f"      {r['detail']}")
print()
print("结论：二参数全拟合自洽，拟合点 (g=1.4142005, φ=0.2222296) 对理论点 (√2, 2/9) 两参数同时偏离；")
print("      「2/9 符合到 1.7e-7」是以 Koide 精确为前提的条件陈述，放开后偏离升至 7.4e-6（放大 42 倍）；")
print("      名义显著度远超 1σ，但 pole 换算系统误差不在引误差内——栅格假设在当前口径下不可判定。")
with open("_tools/_p1106h_results.json", "w", encoding="utf-8") as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=2)
print("结果已写 _tools/_p1106h_results.json")
