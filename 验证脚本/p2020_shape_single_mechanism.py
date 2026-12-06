# -*- coding: utf-8 -*-
"""第 2020 号：形状层单机制收束的枚举判据（H1 至 H4）。

判据对象：把紧致并入自否定流后，形状层三命题（连续、紧致、一维）是否由同一机制给出，
以及候选状态空间（S1、R、T2、T3）中是否唯一 S1 同时满足三性质。
本脚本只核对枚举与唯一性；同一性降格为哲学读法的论证是纸笔判据，写在注记。

理论期望先立：
H1 候选枚举：S1 三项全过；R 在最小回归上失败；T2、T3 在不可分解上失败；唯一 S1 全过。
H2 同一性降格（纸笔）：最小回归承担同一性在形状层的职能，同一性不再独立承重。
H3 三命题归一（纸笔）：连续对流的连续性、紧致对最小回归、一维对不可分解。
H4 恒真检验：去掉最小回归，R 也全过；去掉不可分解，T2 也全过；唯一性判据须 FAIL。
"""

import json
import sys
import numpy as np

out = {}

# ---------- H1 候选空间枚举 ----------
# 连续：四个候选都承载连续流
# 最小回归：S1 回归误差 0；R 无回归；T2、T3 有理流回归误差 0
# 不可分解：S1 比值 1；R 一维平移不可分解；T2 比值 2、3；T3 比值 2、3、5
T = 2.0 * np.pi
s1_return_err = abs(np.mod(T, 2.0 * np.pi))
r_return_err = None
t2_ratios = [2.0, 3.0]
t3_ratios = [2.0, 3.0, 5.0]

candidates = {
    "S1": {"continuous": True, "return_err": s1_return_err, "ratios": [1.0]},
    "R": {"continuous": True, "return_err": r_return_err, "ratios": [1.0]},
    "T2": {"continuous": True, "return_err": 0.0, "ratios": t2_ratios},
    "T3": {"continuous": True, "return_err": 0.0, "ratios": t3_ratios},
}

table = {}
for name, v in candidates.items():
    ret_ok = v["return_err"] is not None and v["return_err"] < 1e-12
    indecomp_ok = all(abs(r - 1.0) < 1e-12 for r in v["ratios"])
    all_ok = v["continuous"] and ret_ok and indecomp_ok
    table[name] = {
        "continuous": v["continuous"],
        "return_ok": bool(ret_ok),
        "indecomposable": bool(indecomp_ok),
        "all_ok": bool(all_ok),
    }

passers = [k for k, v in table.items() if v["all_ok"]]
out["H1"] = {
    "table": table,
    "passers": passers,
    "pass": bool(passers == ["S1"]),
}

# ---------- H4 恒真检验 ----------
def selftest():
    st = {}
    # 去掉最小回归：R 也全过
    passers_no_return = [k for k, v in table.items() if v["continuous"] and v["indecomposable"]]
    st["H4_drop_return"] = {"passers": passers_no_return, "expected_fail": len(passers_no_return) >= 2}
    # 去掉不可分解：T2、T3 也全过
    passers_no_indecomp = [k for k, v in table.items() if v["continuous"] and v["return_ok"]]
    st["H4_drop_indecomposable"] = {"passers": passers_no_indecomp, "expected_fail": len(passers_no_indecomp) >= 2}
    st["all_expected"] = all(v["expected_fail"] for v in st.values() if isinstance(v, dict))
    return st


if "--selftest" in sys.argv:
    print(json.dumps(selftest(), indent=2, ensure_ascii=False))
    sys.exit(0)

print(json.dumps(out, indent=2, ensure_ascii=False))
print("ALL_PASS" if all(out[k]["pass"] for k in out) else "HAS_FAIL")
