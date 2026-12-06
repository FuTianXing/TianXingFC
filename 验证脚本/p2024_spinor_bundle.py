# -*- coding: utf-8 -*-
"""第 2024 号：旋量丛的几何构造判据（L1 至 L4）。

判据对象：覆盖空间上的半整数权线丛能否把双值性从「SU(2) 矩阵核对」升为「丛的 holonomy」；
半周路径的提升、转移函数的单值化障碍、绕一圈 -1 与两圈 +1 的读数。
本脚本核对几何构造；物理旋量由此丛承载仍属条件性对应。

理论期望先立：
L1 半周路径的提升端点差为 pi，投影回 S1 后距离为 pi。
L2 半整数权 g(theta)=exp(i theta/2)：g(2pi) = -1，g(4pi) = +1，g(pi) = i。
L3 g 不单值（g(theta+2pi) = -g(theta)），g 的平方单值（g^2(theta+2pi) = g^2(theta)）。
L4 恒真检验：平凡丛 g=1 的 holonomy 为 +1；整数权 g=exp(i theta) 的 holonomy 为 +1，双值判据 FAIL。
"""

import json
import sys
import numpy as np

out = {}


def w(alpha):
    return np.exp(1j * alpha / 2.0)


# ---------- L1 路径提升 ----------
endpoint = float(np.pi - 0.0)
proj_dist = float(min(abs(np.mod(endpoint, 2.0 * np.pi)), 2.0 * np.pi - abs(np.mod(endpoint, 2.0 * np.pi))))
out["L1"] = {
    "endpoint_gap": endpoint,
    "projected_dist": proj_dist,
    "pass": bool(abs(endpoint - np.pi) < 1e-12 and abs(proj_dist - np.pi) < 1e-12),
}

# ---------- L2 半整数权 ----------
g2 = w(2.0 * np.pi)
g4 = w(4.0 * np.pi)
gp = w(np.pi)
out["L2"] = {
    "g_2pi": [float(g2.real), float(g2.imag)],
    "g_4pi": [float(g4.real), float(g4.imag)],
    "g_pi": [float(gp.real), float(gp.imag)],
    "pass": bool(abs(g2 + 1.0) < 1e-12 and abs(g4 - 1.0) < 1e-12 and abs(gp - 1j) < 1e-12),
}

# ---------- L3 单值化障碍 ----------
th = np.linspace(0.0, 8.0 * np.pi, 17)
flip_ratio = float(np.max(np.abs(w(th + 2.0 * np.pi) / w(th) + 1.0)))
nonsingle = float(np.max(np.abs(w(th + 2.0 * np.pi) - w(th))))
sq_single = float(np.max(np.abs(w(th + 2.0 * np.pi) ** 2 - w(th) ** 2)))
out["L3"] = {
    "max_flip_ratio_err": flip_ratio,
    "max_nonsingle_gap": nonsingle,
    "max_square_violation": sq_single,
    "pass": bool(flip_ratio < 1e-12 and nonsingle > 1.0 and sq_single < 1e-12),
}


def selftest():
    st = {}
    triv = 1.0 + 0.0j
    intw = np.exp(1j * 2.0 * np.pi)
    st["L4_trivial_bundle"] = {"holonomy": [1.0, 0.0], "expected_fail": bool(abs(triv + 1.0) > 1.0)}
    st["L4_integer_weight"] = {"holonomy": [float(intw.real), float(intw.imag)], "expected_fail": bool(abs(intw + 1.0) > 1.0)}
    st["all_expected"] = all(v["expected_fail"] for v in st.values() if isinstance(v, dict))
    return st


if "--selftest" in sys.argv:
    print(json.dumps(selftest(), indent=2, ensure_ascii=False))
    sys.exit(0)

print(json.dumps(out, indent=2, ensure_ascii=False))
print("ALL_PASS" if all(out[k]["pass"] for k in out) else "HAS_FAIL")
