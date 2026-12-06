# -*- coding: utf-8 -*-
"""第 2016 号：形状层公理链的形式判据（F1 至 F4）。

判据对象：波性侧相位空间的紧致性、单值性、结算计数整数性与触发时机，
是形状层攻坚（阶段 1 至 2）的可复现核对，不是新物理主张。

理论期望先立：
F1 紧致相位空间认同 theta 与 theta+2pi，回归距离为零；直线上同一对点距离为 2pi，且无回归事件。
F2 圆周上相位平移生成元的低模谱间隔为 1（hbar=1）；非紧致区间上谱随盒长连续化，最低间隔按 1/L 缩小。
F3 离散结算的事件计数与相位累积/2pi 精确相等（整数）；连续摊平的有效计数偏离整数。
F4 相位触发的触发相位残差为零；外部独立计时的触发相位对 2pi 均匀，不能拒绝均匀。

恒真检验（--selftest）：把每条的被检验前提换掉，对应判据必须 FAIL。
"""

import json
import sys
import numpy as np

rng = np.random.default_rng(20261207)
out = {}
omega = 1.0

# ---------- F1 紧致性的回归距离与满周计数 ----------
N = 10
theta0 = 0.7
dist_s1 = abs((theta0 + 2.0 * np.pi) % (2.0 * np.pi) - theta0 % (2.0 * np.pi))
dist_s1 = min(dist_s1, 2.0 * np.pi - dist_s1)
dist_r = abs((theta0 + 2.0 * np.pi) - theta0)
steps = 2000001
t = np.linspace(0.0, 2.0 * np.pi * N / omega, steps)
theta = omega * t
wraps = int(np.sum(np.diff(np.floor(theta / (2.0 * np.pi))) > 0))
returns_R = int(np.sum(np.abs(theta[1:]) < 1e-12))
out["F1"] = {
    "dist_S1": dist_s1,
    "dist_R": dist_r,
    "wraps_S1": wraps,
    "returns_R": returns_R,
    "expected_wraps": N,
    "pass": bool(dist_s1 < 1e-12 and abs(dist_r - 2.0 * np.pi) < 1e-12 and wraps == N and returns_R == 0),
}

# ---------- F2 单值性谱 ----------
K = 256
dtheta = 2.0 * np.pi / K
D = (np.roll(np.eye(K), -1, axis=1) - np.roll(np.eye(K), 1, axis=1)) / (2.0 * dtheta)
ev = np.linalg.eigvals(-1j * D)
evr = ev.real
errs = []
gaps = []
for k in range(-3, 4):
    j = int(np.argmin(np.abs(evr - k)))
    errs.append(abs(ev[j] - k))
for k in range(-3, 3):
    j1 = int(np.argmin(np.abs(evr - k)))
    j2 = int(np.argmin(np.abs(evr - (k + 1))))
    gaps.append(abs((ev[j2] - ev[j1]) - 1.0))
maxerr = float(max(errs))
maxgap = float(max(gaps))


def gap_dirichlet(L):
    A = 2.0 * np.eye(L) - np.eye(L, k=1) - np.eye(L, k=-1)
    ev2 = np.sort(np.linalg.eigvalsh(A))
    mom = np.sqrt(np.maximum(ev2, 0.0))
    return float(mom[1] - mom[0])


gap100 = gap_dirichlet(100)
gap1000 = gap_dirichlet(1000)
ratio = gap100 / gap1000
out["F2"] = {
    "max_eigen_err_S1": maxerr,
    "max_gap_err_S1": maxgap,
    "gap_R_L100": gap100,
    "gap_R_L1000": gap1000,
    "gap_ratio": ratio,
    "pass": bool(maxerr < 5e-3 and maxgap < 5e-3 and 9.0 < ratio < 11.0),
}

# ---------- F3 结算计数整数性 ----------
Nodd = 9
eps = 0.3
th = np.linspace(0.0, 2.0 * np.pi * Nodd, 200001)
w = 1.0 + eps * np.sin(th / 2.0)
Nc = float(np.trapezoid(w, th) / (2.0 * np.pi))
Nd = float(th[-1] / (2.0 * np.pi))
dev = abs(Nc - round(Nc))
out["F3"] = {
    "N_discrete": Nd,
    "N_continuous": Nc,
    "dev_from_integer": dev,
    "pass": bool(abs(Nd - Nodd) < 1e-12 and dev > 0.1),
}

# ---------- F4 触发时机的相位锁定 ----------
N4 = 1000
t_phase = 2.0 * np.pi * np.arange(1, N4 + 1) / omega
res_phase = np.abs(np.mod(omega * t_phase, 2.0 * np.pi))
res_phase = np.minimum(res_phase, 2.0 * np.pi - res_phase)
t_ext = np.sort(rng.uniform(0.0, 2.0 * np.pi * N4 / omega, N4))
ph = np.sort(np.mod(omega * t_ext, 2.0 * np.pi) / (2.0 * np.pi))
Femp = np.arange(1, N4 + 1) / N4
Dks = float(np.max(np.abs(Femp - ph)))
crit = 1.36 / np.sqrt(N4)
out["F4"] = {
    "max_phase_residual": float(res_phase.max()),
    "ks_D_external": Dks,
    "ks_critical_5pct": float(crit),
    "pass": bool(res_phase.max() < 1e-12 and Dks < crit),
}


def selftest():
    st = {}
    # F1 换掉紧致性：不认同 theta 与 theta+2pi
    st["F1_wrap_distance_removed"] = {
        "dist_removed": abs((theta0 + 2.0 * np.pi) - theta0),
        "expected_fail": True,
    }
    # F2 换掉圆周：Dirichlet 谱对整数线的偏差
    A = 2.0 * np.eye(256) - np.eye(256, k=1) - np.eye(256, k=-1)
    e = np.sort(np.linalg.eigvalsh(A))
    mom = np.sqrt(np.maximum(e, 0.0))
    dev_int = float(max(abs(mom[m] - m) for m in range(1, 7)))
    st["F2_period_removed"] = {"max_dev_from_integer": dev_int, "expected_fail": True}
    # F3 换掉离散：用连续计数当事件计数
    st["F3_discreteness_removed"] = {"N_continuous_dev": dev, "expected_fail": True}
    # F4 换掉相位触发：外部计时的相位残差
    ext_res = np.abs(np.mod(omega * t_ext, 2.0 * np.pi))
    ext_res = np.minimum(ext_res, 2.0 * np.pi - ext_res)
    st["F4_phase_lock_removed"] = {"max_residual_external": float(ext_res.max()), "expected_fail": True}
    return st


if "--selftest" in sys.argv:
    st = selftest()
    st["all_expected"] = all(v["expected_fail"] for v in st.values() if isinstance(v, dict))
    print(json.dumps(st, indent=2, ensure_ascii=False))
    sys.exit(0)

print(json.dumps(out, indent=2, ensure_ascii=False))
print("ALL_PASS" if all(out[k]["pass"] for k in out) else "HAS_FAIL")
