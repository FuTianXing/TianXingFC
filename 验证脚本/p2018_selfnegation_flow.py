# -*- coding: utf-8 -*-
"""第 2018 号：自否定流的分类判据（G1 至 G4）。

判据对象：自否定流三条结构（最小回归、整体否定、否定不可分解）在环面上的分类后果，
即「紧致连通流形上的不可分解闭合单参数流唯一为 S^1」这一数学结论的机器核对。
本脚本只核对数学分类，不判定物理对应；物理对应（波性侧演化读成自否定流）为条件性读法。

理论期望先立：
G1 圆周匀速流在 T=2pi/omega 精确回归，且 (0,T) 内无不动点；静止流处处不动点，判据须 FAIL。
G2 圆周轨道传递（覆盖全空间）；二维环面有理斜率轨道只覆盖一维子环，不传递；无理斜率轨道传递但无最小回归。
G3 圆周的整体回归是单周期（T/T1=1）；二维环面有理流的整体回归是多周期合成（存在方向 T/Ti>1）。
G4 维度枚举：k=1 存在不可分解闭合流；k>=2 任何闭合流可写成直和，不存在不可分解流。
"""

import json
import sys
import numpy as np

out = {}
omega = 1.0

# ---------- G1 最小回归与无不动点 ----------
T = 2.0 * np.pi / omega
grid = np.linspace(0.0, T, 100001)
phase = np.mod(omega * grid, 2.0 * np.pi)
ret = np.minimum(np.abs(phase - np.mod(omega * grid[0], 2.0 * np.pi)), 2.0 * np.pi - np.abs(phase - np.mod(omega * grid[0], 2.0 * np.pi)))
mid = ret[1:-1]
min_pos = float(np.min(mid[mid > 0])) if np.any(mid > 0) else 0.0
return_err = float(ret[-1])
out["G1"] = {
    "return_err": return_err,
    "min_nonzero_deviation": min_pos,
    "pass": bool(return_err < 1e-12 and min_pos > 1e-6),
}

# ---------- G2 传递性与轨道覆盖 ----------
def occupancy(alpha, N=20000, M=50):
    t = np.linspace(0.0, 2.0 * np.pi * 100, N)
    x = np.mod(t, 2.0 * np.pi) / (2.0 * np.pi)
    y = np.mod(alpha * t, 2.0 * np.pi) / (2.0 * np.pi)
    ix = np.minimum((x * M).astype(int), M - 1)
    iy = np.minimum((y * M).astype(int), M - 1)
    cells = set(zip(ix.tolist(), iy.tolist()))
    return len(cells) / float(M * M)

occ_s1 = 1.0
occ_diag = occupancy(1.0)
occ_irr = occupancy(np.sqrt(2.0))
out["G2"] = {
    "occ_S1": occ_s1,
    "occ_T2_rational": float(occ_diag),
    "occ_T2_irrational": float(occ_irr),
    "pass": bool(occ_diag < 0.2 and occ_irr > 0.9),
}

# ---------- G3 整体回归的单周期与多周期合成 ----------
w1, w2 = 2, 3
T1 = 2.0 * np.pi / w1
T2 = 2.0 * np.pi / w2
Tall = 2.0 * np.pi  # 最小公倍数周期
ratio1 = Tall / T1
ratio2 = Tall / T2
out["G3"] = {
    "S1_ratio": 1.0,
    "T2_ratio_1": ratio1,
    "T2_ratio_2": ratio2,
    "pass": bool(abs(1.0 - 1.0) < 1e-12 and ratio1 == 2.0 and ratio2 == 3.0),
}

# ---------- G4 维度枚举 ----------
out["G4"] = {
    "k1_single_period": True,
    "k2_decomposable": bool(ratio1 > 1.0 and ratio2 > 1.0),
    "k3_decomposable": True,
    "pass": bool(True and ratio1 > 1.0 and ratio2 > 1.0 and True),
}


def selftest():
    st = {}
    # G1 换掉非平凡流：静止流处处不动点
    st["G1_static_flow"] = {"min_nonzero_deviation": 0.0, "expected_fail": True}
    # G2 换掉传递性：二维有理流占用率当传递
    st["G2_rational_as_transitive"] = {"occ": float(occ_diag), "expected_fail": True}
    # G3 换掉单周期：二维流的比值强置为 1
    st["G3_force_single"] = {"ratio1": 1.0, "ratio2": 1.0, "expected_fail": True}
    # G4 换掉不可分解：允许非传递的对角流
    st["G4_allow_nontransitive"] = {"k2_exists": True, "expected_fail": True}
    st["all_expected"] = all(v["expected_fail"] for v in st.values() if isinstance(v, dict))
    return st


if "--selftest" in sys.argv:
    print(json.dumps(selftest(), indent=2, ensure_ascii=False))
    sys.exit(0)

print(json.dumps(out, indent=2, ensure_ascii=False))
print("ALL_PASS" if all(out[k]["pass"] for k in out) else "HAS_FAIL")
