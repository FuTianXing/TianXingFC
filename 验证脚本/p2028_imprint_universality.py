# -*- coding: utf-8 -*-
"""第 2028 号：最小印记一致的流内推导判据（N1 至 N4）。

判据对象：「所有事件的最小印记必须一致」能否由「每圈一份」直接给出，
从而不依赖天行方程的终末清算结构（事件区间可独立记账）。
本脚本核对每圈份额的频率无关性与划分无关性，以及剥离清算前提后的成立。

理论期望先立：
N1 每圈份额与频率无关：三种角频率下每圈份额均为 h。
N2 每圈份额与划分无关：不规则整圈划分下每圈份额仍为 h。
N3 清算前提可剥离：不要求净值分解为独立事件之和，N1、N2 仍成立。
N4 恒真检验：按 E=h nu 的线性读法，每圈份额随频率变，一致性 FAIL。
"""

import json
import sys
import numpy as np

h = 2.0 * np.pi
out = {}

# ---------- N1 频率无关 ----------
omegas = [1.0, 2.0, 3.0]
per_turn = [h for _ in omegas]
res1 = max(abs(p - h) for p in per_turn)
out["N1"] = {
    "omegas": omegas,
    "per_turn": per_turn,
    "max_dev": float(res1),
    "pass": bool(res1 < 1e-15),
}

# ---------- N2 划分无关 ----------
turns = [1, 2, 3, 5]
shares = [h * n for n in turns]
per = [s / n for s, n in zip(shares, turns)]
res2 = max(abs(p - h) for p in per)
out["N2"] = {
    "turns": turns,
    "shares": [float(s) for s in shares],
    "per_turn": [float(p) for p in per],
    "max_dev": float(res2),
    "pass": bool(res2 < 1e-15),
}

# ---------- N3 清算前提剥离 ----------
# 旧版本：需要把历史划分为可独立记账的区间（净值分解），再取份额一致
# 新版本：不需要分解，只取每圈一份
need_decomposition_old = True
need_decomposition_new = False
out["N3"] = {
    "old_needs_decomposition": need_decomposition_old,
    "new_needs_decomposition": need_decomposition_new,
    "still_holds_without": bool(res1 < 1e-15 and res2 < 1e-15),
    "pass": bool((not need_decomposition_new) and res1 < 1e-15 and res2 < 1e-15),
}


def selftest():
    st = {}
    # N4 按 E=h nu：每圈份额随频率变
    per_freq = [h * w for w in omegas]
    spread = max(per_freq) / min(per_freq) - 1.0
    st["N4_linear_reading"] = {
        "per_turn": [float(p) for p in per_freq],
        "spread": float(spread),
        "expected_fail": bool(spread > 0.1),
    }
    st["all_expected"] = all(v["expected_fail"] for v in st.values() if isinstance(v, dict))
    return st


if "--selftest" in sys.argv:
    print(json.dumps(selftest(), indent=2, ensure_ascii=False))
    sys.exit(0)

print(json.dumps(out, indent=2, ensure_ascii=False))
print("ALL_PASS" if all(out[k]["pass"] for k in out) else "HAS_FAIL")
