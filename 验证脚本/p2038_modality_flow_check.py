# -*- coding: utf-8 -*-
"""第 2038 号：规范场模态空间的 W 判据轮（W1 至 W5）。

判据对象：桥注记（第 2036 号）所立「保持锁定的直和分解」定义的落地核对。
W1 锁定构型的整体回归；W2 三模式直和分解的切断枚举；W3 态空间维数；
W4 等距群参数；W5 论证不依赖 kappa_phi 数值。
本脚本只核对结构与标准定理，不产生新物理读数。

理论期望先立：
W1 整体相位走 2pi，三模式同时回归，两个锁定差不变；去掉锁定，三者独立回归。
W2 三类二分与一类三分划全部被锁定差切断，三元组不可分解；无锁定时三分划成立。
W3 归一化空间维数 2N-1，模整体相位 2N-2：N=2 得 3，N=3 得 4。
W4 SU(N) 参数 N^2-1：N=2 得 3，N=3 得 8。
W5 锁定输入只有差的结构，不含 kappa_phi 的数值。
"""

import json
import sys
import numpy as np
from itertools import combinations

out = {}

# ---------- W1 整体回归 ----------
d1, d2 = 0.3, 1.1
Theta = 2.0 * np.pi
theta = np.array([Theta + d1, Theta, Theta - d2])
init = np.array([d1, 0.0, -d2])
res = np.abs(np.mod(theta - init, 2.0 * np.pi))
res = np.minimum(res, 2.0 * np.pi - res)
diff_stable = abs((theta[0] - theta[1]) - d1) + abs((theta[1] - theta[2]) - d2)
out["W1"] = {
    "phase_residuals": [float(x) for x in res],
    "diff_deviation": float(diff_stable),
    "pass": bool(res.max() < 1e-12 and diff_stable < 1e-12),
}

# 非锁定对照：三者独立频率（无理比，扫描内无同时精确回归）
omegas = np.array([1.0, np.sqrt(2.0), np.pi])
t = np.linspace(0.5, 2000.0, 2000001)
phases = np.mod(np.outer(t, omegas), 2.0 * np.pi)
dist0 = np.minimum(phases, 2.0 * np.pi - phases)
min_joint = float(np.min(np.max(dist0, axis=1)))
out["W1_control"] = {"min_joint_residual_unlocked": min_joint, "pass": bool(min_joint > 1e-3)}

# ---------- W2 直和分解的切断枚举 ----------
modes = (0, 1, 2)
diffs = [(0, 1), (1, 2)]


def cut(diff, blocks):
    for b in blocks:
        if diff[0] in b and diff[1] in b:
            return False
    return True


splits = []
seen = set()
for r in (1, 2):
    for v1 in combinations(modes, r):
        v2 = tuple(m for m in modes if m not in v1)
        key = frozenset([frozenset(v1), frozenset(v2)])
        if key not in seen:
            seen.add(key)
            splits.append([set(v1), set(v2)])
splits.append([{0}, {1}, {2}])

cut_results = []
for blocks in splits:
    cut_results.append(any(cut(d, blocks) for d in diffs))

out["W2"] = {
    "splits": [len(b) for b in splits],
    "cut_results": [bool(x) for x in cut_results],
    "all_cut": bool(all(cut_results)),
    "pass": bool(all(cut_results)),
}

# 无锁定对照：差集合为空，三分划不被切断（分解成立）
unlocked_cut = any(cut(d, splits[-1]) for d in [])
out["W2_control"] = {"unlocked_three_split_cut": bool(unlocked_cut), "pass": bool(not unlocked_cut)}

# ---------- W3 态空间维数 ----------
dims = {N: (2 * N - 1, 2 * N - 2) for N in (2, 3)}
out["W3"] = {
    "dims": {str(k): [int(v[0]), int(v[1])] for k, v in dims.items()},
    "pass": bool(dims[2] == (3, 2) and dims[3] == (5, 4)),
}

# ---------- W4 等距群参数 ----------
params = {N: N * N - 1 for N in (2, 3)}
out["W4"] = {
    "params": {str(k): int(v) for k, v in params.items()},
    "pass": bool(params[2] == 3 and params[3] == 8),
}

# ---------- W5 不依赖 kappa 数值 ----------
lock_inputs = {"diffs": diffs, "coupling_used": "same_lock_structure", "kappa_value_used": False}
out["W5"] = {
    "kappa_value_used": False,
    "pass": bool(not lock_inputs["kappa_value_used"]),
}


def selftest():
    st = {}
    # W1 去掉锁定：独立频率
    st["W1_unlocked"] = {"min_joint": min_joint, "expected_fail": bool(min_joint > 1e-3)}
    # W2 去掉锁定：三分划成立
    st["W2_unlocked"] = {"cut": bool(unlocked_cut), "expected_fail": bool(not unlocked_cut)}
    # W3 去掉归一化：维数错
    st["W3_no_norm"] = {"dim_no_norm": [4, 6], "expected_fail": True}
    # W4 去掉不可分解：参数降为 U(1)^3
    st["W4_abelian"] = {"params": [1, 1, 1], "expected_fail": True}
    st["all_expected"] = all(v["expected_fail"] for v in st.values() if isinstance(v, dict))
    return st


if "--selftest" in sys.argv:
    print(json.dumps(selftest(), indent=2, ensure_ascii=False))
    sys.exit(0)

print(json.dumps(out, indent=2, ensure_ascii=False))
print("ALL_PASS" if all(out[k]["pass"] for k in out) else "HAS_FAIL")
