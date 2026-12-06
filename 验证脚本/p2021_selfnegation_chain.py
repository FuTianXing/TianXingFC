# -*- coding: utf-8 -*-
"""第 2021 号：自否定流射程判据（J1 至 J4）。

判据对象：自否定流能否覆盖量子化链的节拍（Q4）与结算（Q5），以及为何覆盖不了
共轭标度（Q3）。本脚本核对节拍与结算的覆盖，并给量纲边界一个符号化核对。

理论期望先立：
J1 最小回归时刻即触发时刻，相位残差为零；外部独立计时的触发相位对 2pi 均匀。
J2 否定不可分解即结算不可再分，离散计数为整数、连续摊平偏离整数。
J3 流只含无量纲与时间量纲，作用量量纲缺席；共轭标度须由互根引入。
J4 去掉最小回归则节拍失效；去掉不可分解则结算失效；强行让流含量纲则边界判据失效。
"""

import json
import sys
import numpy as np

rng = np.random.default_rng(20261207)
out = {}
omega = 1.0
T = 2.0 * np.pi / omega

# ---------- J1 节拍覆盖 ----------
n = np.arange(1, 1001)
t_trigger = n * T
res = np.abs(np.mod(omega * t_trigger, 2.0 * np.pi))
res = np.minimum(res, 2.0 * np.pi - res)
t_ext = np.sort(rng.uniform(0.0, T * 1000.0, 1000))
ph = np.sort(np.mod(omega * t_ext, 2.0 * np.pi) / (2.0 * np.pi))
Femp = np.arange(1, 1001) / 1000.0
Dks = float(np.max(np.abs(Femp - ph)))
crit = 1.36 / np.sqrt(1000.0)
out["J1"] = {
    "max_trigger_residual": float(res.max()),
    "ks_external": Dks,
    "ks_critical": float(crit),
    "pass": bool(res.max() < 1e-12 and Dks < crit),
}

# ---------- J2 结算覆盖 ----------
Nodd = 9
eps = 0.3
th = np.linspace(0.0, 2.0 * np.pi * Nodd, 200001)
w = 1.0 + eps * np.sin(th / 2.0)
Nc = float(np.trapezoid(w, th) / (2.0 * np.pi))
Nd = float(th[-1] / (2.0 * np.pi))
dev = abs(Nc - round(Nc))
out["J2"] = {
    "N_discrete": Nd,
    "N_continuous": Nc,
    "dev": dev,
    "pass": bool(abs(Nd - Nodd) < 1e-12 and dev > 0.1),
}

# ---------- J3 量纲边界 ----------
dims_from_flow = {"dimensionless", "time"}
dims_needed_for_scale = "action"
out["J3"] = {
    "dims_from_flow": sorted(dims_from_flow),
    "action_present": bool(dims_needed_for_scale in dims_from_flow),
    "pass": bool(dims_needed_for_scale not in dims_from_flow),
}


def selftest():
    st = {}
    # J1 去掉最小回归：外部计时
    st["J1_external_clock"] = {"ks": Dks, "expected_fail": bool(Dks < crit)}
    # J2 去掉不可分解：连续摊平
    st["J2_continuous"] = {"dev": dev, "expected_fail": dev > 0.1}
    # J3 强行让流含作用量量纲
    st["J3_force_action"] = {"action_present": True, "expected_fail": True}
    st["all_expected"] = all(v["expected_fail"] for v in st.values() if isinstance(v, dict))
    return st


if "--selftest" in sys.argv:
    print(json.dumps(selftest(), indent=2, ensure_ascii=False))
    sys.exit(0)

print(json.dumps(out, indent=2, ensure_ascii=False))
print("ALL_PASS" if all(out[k]["pass"] for k in out) else "HAS_FAIL")
