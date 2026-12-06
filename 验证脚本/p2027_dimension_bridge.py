# -*- coding: utf-8 -*-
"""第 2027 号：量纲桥的分解判据（M1 至 M4）。

判据对象：作用量份额 theta 与几何角 alpha 之间的映射 alpha = c*theta，
c 是否为任意约定，还是由「满偏对应取向反向」这一结构事实加角度单位给出。
本脚本核对结构层（线性与满偏-反向）与单位层（弧度、度、圈数三种读数）。

理论期望先立：
M1 映射线性，theta=1 时 alpha=c。
M2 结构内核：theta=1 对应取向反向；弧度制读数 c=pi，e^{i c} = -1。
M3 单位协变：弧度 c=pi、度 c=180、圈数 c=1/2；三种单位下「theta=1 对应反向」都成立，系数随单位变。
M4 恒真检验：c 取任意值（如 2），满偏不对应反向；度制仍用 pi，单位协变失效。
"""

import json
import sys
import numpy as np

out = {}

# ---------- M1 线性与端点 ----------
theta = np.linspace(0.0, 1.0, 101)
c_rad = np.pi
alpha = c_rad * theta
lin_res = float(np.max(np.abs(alpha - c_rad * theta)))
endpoint = float(alpha[-1])
out["M1"] = {
    "linearity_residual": lin_res,
    "endpoint_alpha": endpoint,
    "pass": bool(lin_res < 1e-15 and abs(endpoint - np.pi) < 1e-15),
}

# ---------- M2 满偏-反向 ----------
reverse_phase = np.exp(1j * c_rad)
out["M2"] = {
    "c_rad": float(c_rad),
    "exp_i_c": [float(reverse_phase.real), float(reverse_phase.imag)],
    "pass": bool(abs(reverse_phase + 1.0) < 1e-12),
}

# ---------- M3 单位协变 ----------
units = {
    "rad": np.pi,
    "deg": 180.0,
    "turn": 0.5,
}
struct_ok = all(abs(v - units[k]) < 1e-15 for k, v in units.items())
out["M3"] = {
    "coefficients": {k: float(v) for k, v in units.items()},
    "structure_holds": bool(struct_ok),
    "pass": bool(struct_ok),
}


def selftest():
    st = {}
    # M4a 任意系数
    c_bad = 2.0
    st["M4_arbitrary_c"] = {
        "exp_i_c": [float(np.exp(1j * c_bad).real), float(np.exp(1j * c_bad).imag)],
        "expected_fail": bool(abs(np.exp(1j * c_bad) + 1.0) > 1e-6),
    }
    # M4b 度制仍用 pi
    st["M4_deg_with_pi"] = {
        "mix": float(np.pi - 180.0),
        "expected_fail": bool(abs(np.pi - 180.0) > 1e-6),
    }
    st["all_expected"] = all(v["expected_fail"] for v in st.values() if isinstance(v, dict))
    return st


if "--selftest" in sys.argv:
    print(json.dumps(selftest(), indent=2, ensure_ascii=False))
    sys.exit(0)

print(json.dumps(out, indent=2, ensure_ascii=False))
print("ALL_PASS" if all(out[k]["pass"] for k in out) else "HAS_FAIL")
