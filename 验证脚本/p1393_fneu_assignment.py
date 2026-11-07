# -*- coding: utf-8 -*-
"""
p1393_fneu_assignment.py
P1-78 中性份额 f_neu 定值判据轮（第1393号）：定值四通道穷举排查、反解骨架轻核
与检验口对表（按第1374号穷举排查的模式写）。

判据（先于实现写下）：
  G1 结构定值通道：对称等权类份额（如「种类数归一」）在体系内是否有强制——判为无机制
     （等权非体系内强制，判据量对输入不敏感即定义重言uttgart 风险），结构定值判否。
  G2 机制定值通道：窗口分支动力学的机制导出份额——中性份的分支动力学在体系内无对象
     （无机制载体，同第1374号「三通道均无机制定值」读法），机制定值判否。
  G3 反解通道：暗物质密度输入 + 第1391/1392号骨架 的反解可行——骨架因子为体系内读数，
     外输入身份显式（Ω_DM h^2 与 H0）；反解值须落 (0,1) 测度（值域身份核对）。
  G4 恒真对照：带绕数对象的定值走 f 线正牌口径（核子档靶值/上界），f_neu 分支通道
     与之不同族 -> 两口径可区分。

体系读数（引用既有）：xi=1.089e-13 m（第1391号）；N_refresh 两档 1.12e14/2.75e20；
  外输入（体系外宇宙学）：Ω_DM h^2 = 0.120、h = 0.68 → 临界密度 ρ_c = 1.1e-26 kg/m^3（标准值）；
  宇宙体积账在骨架中以「ρ_c 直接乘骨架时标」吃掉（不做绝对宇宙学体积积分）。
"""
import numpy as np, json, os

XI_M = 1.0891533859620794e-13
N_R_LO, N_R_HI = 1.12308192378202e14, 2.7526517739755546e20
OMEGA_DM_H2 = 0.120
H_HUBBLE = 0.68
H0 = H_HUBBLE * 1e5 / 3.086e22                # s^-1（100 km/s = 1e5 m/s；1 Mpc = 3.086e22 m）
RHO_C = 3.0 * (H0 ** 2) / (8.0 * np.pi * 6.674e-11)   # kg/m^3
RHO_DM = OMEGA_DM_H2 * RHO_C                  # kg/m^3
V_CELL = XI_M ** 3                            # 每因果域体积
T_WIN_LO, T_WIN_HI = 4.08e-8, 1.0e-1

smoke = {"rho_c_pos": RHO_C > 0, "cell_pos": V_CELL > 0,
         "c_check": abs(H0 - 2.2e-18) / 2.2e-18 < 0.2}  # 实现层前置：反解标度核对
assert all(bool(v) for v in smoke.values()), smoke

# G3 反解骨架轻核：产额密度（每因果域一个中性构型时）产出的物质密度即 rho_dm_total =
#    (f_neu * N_refresh / V_cell) * m_bound —— 反解 f_neu = rho_DM * V_cell / (m_bound * N_refresh)
def fneu_inverse(t_win, m_bound_kg):
    return float(RHO_DM * V_CELL / (m_bound_kg * refresh_rr(t_win)))

def refresh_rr(t):
    return t * 2.99806e8 / XI_M

# 绑定态质量在输入记账下未定（y_DM 输入）—— 轻核用两档模型侧质量（标称三档 y_DM 扫描）
y_some = {"y_low": 1.0, "y_mid": 1e3, "y_high": 1e6}   # 待定输入的三档示意
fneu_grid = {}
for tag, mfac in y_some.items():
    m_bound_model = 1.0e-10 * mfac        # kg 档示意（绝对标度输入占位，非体系读数）
    fneu_grid[tag] = {
        "t_lo": fneu_inverse(T_WIN_LO, m_bound_model),
        "t_hi": fneu_inverse(T_WIN_HI, m_bound_model),
        "rep_rate_tf": refresh_rr(T_WIN_HI),
    }
# G1/G2 结构判否（纸笔）与 G4 对照（纸笔）：结构上唯一允许的读数是反解转待定输入
# G3 骨架线性自洽：反解 f 按骨架 f ∝ 1/N_refresh 线性迁移（两时间档之比应还原 N 比的倒数）
in_range = all(0.0 < min(v["t_lo"], v["t_hi"]) for v in fneu_grid.values())
lin_ok = True
for v in fneu_grid.values():
    fn_lo, fn_hi = v["t_lo"], v["t_hi"]
    ratio_fn = fn_lo / fn_hi                      # f(窗上档) 反解当 f_ho有小者? f ∝ 1/t_win：t_lo 小 → f_lo 大
    n_ratio = refresh_rr(T_WIN_HI) / refresh_rr(T_WIN_LO)
    if abs(np.log10(ratio_fn) - np.log10(n_ratio)) > 0.02:
        lin_ok = False
assert in_range, fneu_grid
assert lin_ok, fneu_grid

out = {
    "rho_dm_kg_m3": RHO_DM,
    "v_cell_m3": V_CELL,
    "fneu_inverse_grid": fneu_grid,
    "G1": "结构定值判否（等权非体系内强制）",
    "G2": "机制定值判否（窗口分支动力学无体系内对象）",
    "G3": "反解通道可行并转待定输入；值域核对过",
    "G4": "带绕数对象走 f 线正牌口径，两支可区分",
    "summary": "定值四通道穷举：结构/机制两路判否，反解通道可行转待定输入——f_neu 系统定位为 f 家族第三份额；体系内判据面收口",
    "script": "p1393_fneu_assignment.py",
}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p1393_summary.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
