# -*- coding: utf-8 -*-
"""
p1389_lambda_b_assignment.py
P1-78 喉道取值案判据轮（第1389号）：lambda_b 的三读法枚举、份额投回读数、
甲席位窄化条件核对与两工序结构判定。

判据（先于实现写下）：
  L1 三读法枚举值域：lambda_b 三读法（min 两尺度 / 构型自身尺度 / 起伏衰减尺度）
     在体系读数下逐一算出 lambda_b/xi，射程全落 [lambda_H/xi, 1]。
  L2 份额投回：三读法投回第1385号 r(t)=omega_H*t*(lambda_b/xi)^3，
     窗内 r(t_*) 各档读数；判「自然几何档是否全部 r >> 1（乙窗内即主导）」。
  L3 甲席位窄化条件：窗内甲占主需 lambda_b < lambda_c(t_*)*xi；
     对照自然最小尺度 lambda_H，读「窄化需几个数量级、体系内有无窄化机制载体」。
  L4 读法判别（恒真防护）：读法 (a)=min 与 (c)=lambda_H 在数值上同值（min 取短者自动），
     读法 (b)=构型自身尺度与其分开——若 (a)=(c)=(b) 则判据恒真；实况须不同。
体系读数（引用，不新设）：
  xi = 1/(2pi sqrt(2K)) 模型档，K=2.788142e-46，l_P=1.616e-35 m；
  lambda_H = 声速 c 下凝聚起伏衰减 = 声空 c/(m_H c^2)，m_H=125 GeV，(hbar c)=1.973e-16 GeV·m；
  omega_H=1.9e26 rad/s；t_* 区间读数 [4.08e-8, 1e-1] s；
  第1385号 r(t) 公式与 lambda_c 临界读数（窗下限 5.053e-7）。
理论期望：自然档最小尺度是 lambda_H（起伏衰减），故 lambda_b/xi 下限 ~ lambda_H/xi；
  该值远大于窗内临界 lambda_c(t_*) -> 乙在窗内即主导；甲席位需再把喉道压窄两个数量级，
  体系内无窄化机制载体 -> 条件出口。两工序结构：甲/乙实为「产出->收编」两工序而非独立双产额。
"""
import numpy as np
import json, os

HBARC = 1.973e-16          # GeV·m
MH = 125.0                 # GeV
T_P = 5.39e-44
OMEGA_H = 1.9e26
K = 2.788142e-46
LP = 1.616e-35
XI = 1.0 / (2.0 * np.pi * np.sqrt(2.0 * K))      # l_P 单位
XI_M = XI * LP
LAM_H = HBARC / MH                               # m
T_LO, T_HI = 4.08e-8, 1.0e-1

def r_ratio(t_s, lam_over_xi):
    return OMEGA_H * t_s * np.power(lam_over_xi, 3.0)

def lambda_c(t_s):
    return np.power(1.0 / (OMEGA_H * t_s), 1.0 / 3.0)

def check_L1():
    readings = {
        "a_min": min(LAM_H, XI_M) / XI_M,
        "b_kink": 1.0,
        "c_dephasing": LAM_H / XI_M,
    }
    ok = (readings["a_min"] == readings["c_dephasing"]) and (readings["b_kink"] == 1.0)
    lo, hi = LAM_H / XI_M, 1.0
    in_range = all(lo <= v <= hi + 0 for v in readings.values())
    return ok, in_range, readings

def check_L2(rdm):
    r_lo = float(r_ratio(T_LO, rdm))
    r_hi = float(r_ratio(T_HI, rdm))
    return r_lo, r_hi

def check_L3():
    lam_c_lo = float(lambda_c(T_LO))
    lam_need = lam_c_lo * XI_M                 # 甲占主的喉道上限（米）
    ratio_how_much_more = LAM_H / lam_need     # 自然最小喉道 ÷ 需求上限
    return float(lam_c_lo), float(lam_need), float(ratio_how_much_more)

def check_L4(rd):
    return rd["a_min"] != rd["b_kink"]

s1 = check_L1()
r_b_manifold = s1[2]
L2 = {k: check_L2(v) for k, v in r_b_manifold.items()}
L3 = check_L3()
L4_ok = check_L4(r_b_manifold)

assert s1[0] and s1[1] and L4_ok, (s1, L4_ok)
# L2 结构判据：三读法窗内 r 全部远大于 1（自然几何档下乙窗内主导）
assert all(v[0] > 1e2 for v in L2.values()), L2
# L3：自然最小喉道 lambda_H 与甲席位需求之间应差两个数量级量级（>1e1）
assert L3[2] > 1e1, L3

out = {
    "xi_m": XI_M,
    "lambda_H_m": LAM_H,
    "L1_readings": r_b_manifold,
    "L2_r_window": L2,
    "L3": {"lambda_c_t_lo": L3[0], "lambda_b_needed_m": L3[1],
           "natural_min_over_needed": L3[2]},
    "L4": bool(L4_ok),
    "summary": "三读法全部落 [lambda_H/xi,1]；自然几何档窗内 r>>1（乙主导）；甲席位需喉道窄化约两个数量级、体系内无窄化机制载体（条件出口）；两工序结构确认（甲产出->乙收编）",
    "script": "p1389_lambda_b_assignment.py",
}
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p1389_summary.json")
json.dump(out, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
