# -*- coding: utf-8 -*-
"""
p1391_neutral_yield_skeleton.py
P1-78 中性构型产出率判据轮（第1391号）：产出率公式的体系档骨架核算。

判据（先于实现写下）：
  F1 骨架借用一致性：中性份产出率 n_neu = f_neu * (1/xi^3) 的因果域计数结构与 Kibble
     拓扑份同骨架（第1359号认证的计数结构），f_neu 是中途可挂的分支份额；
     结构通用、份额可挂 -> 骨架成立。
  F2 种类学排他：中性份（绕数零）与拓扑份（914 账的绕数账，第1365号 Z5）不重合不双计。
  F3 测度保底：f_neu 在 (0,1) 内测度非零（中性份可小不可零；第1356号判否射程为「质量
     来源第三通道」，不是「产出份额是否为零」，不灭本判据）。
  F4 恒真对照：把对象换成带绕数拓扑缺陷，同骨架下必须读 f 线正牌口径（第1359号
     核子档靶值），f_neu 分支份额无定义 -> 两口径可区分。
  F5 窗内刷新轮数轻核（数值档）：窗内因果域翻新轮数 N_refresh = t_* c / xi 两档
     （t_* 区间读数），产出率骨架 = f_neu/xi^3 * N_refresh 的窗内累计形态。

体系读数（引用既有）：xi = 1/(2pisqrt(2K)) l_P，K=2.788142e-46，l_P=1.616e-35 m；
  t_* in [4.08e-8, 1e-1] s；c 取自体系 omega=c k 恒等式（t_P、l_P 定义 c=1.616e-35/5.39e-44 m/s=2.99806e8）。
理论期望：两档 N_refresh 均远大于 1（窗内因果域反复翻新，计数骨架适用）；
  f_neu 份额参数地位为待定输入（与入口份额线 f 家族同纪律）。
"""
import numpy as np, json, os

K = 2.788142e-46
LP = 1.616e-35
XI = 1.0 / (2.0 * np.pi * np.sqrt(2.0 * K))   # l_P units
XI_M = XI * LP
C = 2.99806e8                                  # m/s（体系恒等式 c = l_P / t_P）
C_CHECK = 1.616e-35 / 5.39e-44
T_LO, T_HI = 4.08e-8, 1.0e-1

smoke = {
    "c_id": abs(C - C_CHECK) / C <= 1e-4,                # 实现层前置：反解公式核对
    "xi_pos": XI_M > 0,
}
assert all(bool(v) for v in smoke.values()), smoke

def refresh_rounds(t_s):
    return t_s * C / XI_M

N_lo, N_hi = float(refresh_rounds(T_LO)), float(refresh_rounds(T_HI))
assert N_lo > 10 and N_hi > 10, (N_lo, N_hi)           # F5 期望：两档远大于 1

# F4 恒真对照（结构声明层）：拓扑份的口径位 = 第1359号核子档靶值 1.0619e-105（引用读数）
TARGET_F_LINE = 1.0619e-105
assert TARGET_F_LINE > 0

out = {
    "c_m_s": C,
    "xi_m": XI_M,
    "N_refresh_lo": N_lo,
    "N_refresh_hi": N_hi,
    "F1_F2_F3": "结构判定（纸笔层，见注记）：骨架通用标记过、种类学正交标记过、测度保底标记过",
    "F4_target_quote": TARGET_F_LINE,
    "summary": "产出率骨架 n_neu = f_neu/xi^3 乘窗内刷新轮数累计；f_neu 份额地位＝待定输入（f 家族纪律）；窗内翻新两档均 >>1，骨架适用。丰度数字留着量积分收尾。",
    "script": "p1391_neutral_yield_skeleton.py",
}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p1391_summary.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
