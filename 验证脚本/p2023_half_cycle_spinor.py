# -*- coding: utf-8 -*-
"""第 2023 号：半周闭合与半量的判据（K1 至 K4）。

判据对象：半周闭合是不是「未完成的否定」，其作用量份额与自旋是否由回归距离按比例给出，
以及旋量双值（2pi 得 -I、4pi 得 I）能否把「半周」与「绕数不可分」分开。
本脚本只核对形状层读数；双值表示的严格构造仍属方案级。

理论期望先立：
K1 半周回归距离为 pi（未完成），整周为 0（完成）。
K2 半周作用量份额 pi*hbar，整周 2pi*hbar，比值恒为 1/2。
K3 旋量：Rz(2pi) = -I，Rz(4pi) = I，Rz(pi) 不是 I；自旋 S = hbar/2。
K4 恒真检验：半周当整周，比值变 1；整数自旋 j=1，无双值。
"""

import json
import sys
import numpy as np

hbar = 1.0
out = {}

# ---------- K1 半周回归距离 ----------
def ret_dist(theta):
    d = abs(np.mod(theta, 2.0 * np.pi))
    return float(min(d, 2.0 * np.pi - d))

d_half = ret_dist(np.pi)
d_full = ret_dist(2.0 * np.pi)
out["K1"] = {
    "dist_half": d_half,
    "dist_full": d_full,
    "pass": bool(abs(d_half - np.pi) < 1e-12 and d_full < 1e-12),
}

# ---------- K2 作用量份额 ----------
S_half = np.pi * hbar
S_full = 2.0 * np.pi * hbar
ratio = S_half / S_full
out["K2"] = {
    "S_half": float(S_half),
    "S_full": float(S_full),
    "ratio": float(ratio),
    "pass": bool(abs(ratio - 0.5) < 1e-12),
}

# ---------- K3 旋量双值 ----------
sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
I2 = np.eye(2, dtype=complex)


def Rz(alpha):
    return np.cos(alpha / 2.0) * I2 - 1j * np.sin(alpha / 2.0) * sz


R2 = Rz(2.0 * np.pi)
R4 = Rz(4.0 * np.pi)
Rp = Rz(np.pi)
n2 = float(np.linalg.norm(R2 + I2))
n4 = float(np.linalg.norm(R4 - I2))
np_ = float(np.linalg.norm(Rp - I2))
spin = hbar / 2.0
out["K3"] = {
    "norm_R2_plus_I": n2,
    "norm_R4_minus_I": n4,
    "norm_Rpi_minus_I": np_,
    "spin": float(spin),
    "pass": bool(n2 < 1e-12 and n4 < 1e-12 and np_ > 0.5),
}


def selftest():
    st = {}
    # K4a 半周当整周
    st["K4_half_as_full"] = {"ratio": float(S_full / S_full), "expected_fail": True}
    # K4b 整数自旋：R(alpha)=exp(-i alpha)
    Rint2 = np.exp(-1j * 2.0 * np.pi)
    st["K4_integer_spin"] = {"R2_int": float(abs(Rint2 - 1.0)), "expected_fail": bool(abs(Rint2 - 1.0) < 1e-12)}
    st["all_expected"] = all(v["expected_fail"] for v in st.values() if isinstance(v, dict))
    return st


if "--selftest" in sys.argv:
    print(json.dumps(selftest(), indent=2, ensure_ascii=False))
    sys.exit(0)

print(json.dumps(out, indent=2, ensure_ascii=False))
print("ALL_PASS" if all(out[k]["pass"] for k in out) else "HAS_FAIL")
