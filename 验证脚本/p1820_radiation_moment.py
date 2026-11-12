# -*- coding: utf-8 -*-
"""P3-36 动态辐射矩的源候选裁决（第 1820 号）。

链路：1818（静态源矩裁决：纯能量密度胜出）-> 本轮动态版。
记录场动态方程（条件性命题级，公式总览 132 行）：
  (d2/dt2 - nabla^2) theta + gamma * dtheta/dt = 4 pi G * E / c^2
格点单位 c=1、gamma=0 主轮（膨胀阻尼项留边界）。远场多极展开：
  theta_rad ~ G/(2 c^2 r) * Q̈_ij(t - r/c) * n_i n_j，Q_ij = ∫(3 x_i x_j - r^2 δ_ij) E
两个候选源矩：甲（纯 E，1818 静态裁决的延伸）、乙（Tolman 型 2*grad2）。

判据先于实现（多极截断预算 (ωσ)^4/24 ~ 10%、推迟一阶 σ/r ~ 2%，容差 0.25）：
R1 远场辐射对表（甲）：y_meas 振荡部分与 y_pred 的时空 RMS 残差比 < 0.25
R2 候选区分：乙候选残差比 > 3 倍甲（或 > 0.6 绝对）
R3 装置自检：phi 场总能量漂移 < 1%（线性区守恒）
R4 推迟灵敏度：无推迟残差 / 有推迟残差 > 1.2（判据测的是推迟相位）
"""
import json

import numpy as np
from scipy.ndimage import map_coordinates

G = 1.0
KS = 1.0
OMEGA0 = 0.3
K_POT = OMEGA0 ** 2 / (4.0 * np.pi ** 2)
AMP = 0.001
N = 128
DT = 0.05
STEPS = 1800
SAMPLE_EVERY = 3
SIG = (3.0, 2.5, 2.0)
RADII = (15.0, 18.0)


def space_axis(n):
    return np.fft.fftfreq(n, d=1.0) * n


def freq_axis(n):
    return np.fft.fftfreq(n, d=1.0) * 2.0 * np.pi


def lap3d(f):
    return sum(np.roll(f, s, axis=ax) for ax in range(3) for s in (1, -1)) - 6.0 * f


def acc_field(u):
    return KS * lap3d(u) - 2.0 * np.pi * K_POT * np.sin(2.0 * np.pi * u)


def energy_density(u):
    grad2 = 0.0
    for ax in range(3):
        du_p = np.roll(u, -1, axis=ax) - u
        du_m = u - np.roll(u, 1, axis=ax)
        grad2 = grad2 + 0.25 * KS * (du_p ** 2 + du_m ** 2)
    V = K_POT * (1.0 - np.cos(2.0 * np.pi * u))
    return grad2 + V, grad2


def static_solution(rho):
    kx, ky, kz = np.meshgrid(freq_axis(N), freq_axis(N), freq_axis(N), indexing="ij")
    s2 = 4.0 * np.sin(kx / 2.0) ** 2 + 4.0 * np.sin(ky / 2.0) ** 2 + 4.0 * np.sin(kz / 2.0) ** 2
    s2[0, 0, 0] = 1.0
    th = 4.0 * np.pi * G * np.fft.fftn(rho) / s2
    th[0, 0, 0] = 0.0
    return np.fft.ifftn(th).real


def sphere_dirs(ntheta=24, nphi=48):
    xs, ws = np.polynomial.legendre.leggauss(ntheta)
    th = np.arccos(xs)
    ph = np.linspace(0.0, 2.0 * np.pi, nphi, endpoint=False)
    dirs, weights = [], []
    for w, t in zip(ws, th):
        for p in ph:
            dirs.append((np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)))
            weights.append(w)
    weights = np.asarray(weights)
    weights /= weights.sum()
    return np.asarray(dirs), weights


def moment_tensor(weight, x, y, z, r2):
    q = np.zeros((3, 3))
    comps = (x, y, z)
    for i in range(3):
        for j in range(3):
            t = 3.0 * comps[i] * comps[j] - (r2 if i == j else 0.0)
            q[i, j] = np.sum(weight * t)
    return q


def main():
    ax = space_axis(N)
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    r2 = x ** 2 + y ** 2 + z ** 2
    g = np.exp(-0.5 * ((x / SIG[0]) ** 2 + (y / SIG[1]) ** 2 + (z / SIG[2]) ** 2))
    u = AMP * g
    up = u + 0.5 * DT * DT * acc_field(u)

    dirs, ws = sphere_dirs()
    pts = {r: dirs * r for r in RADII}
    coords = {r: np.vstack([p[:, 0], p[:, 1], p[:, 2]]) for r, p in pts.items()}

    E0, _ = energy_density(u)
    theta = static_solution(E0)
    theta_p = theta.copy()
    m_bar = float(E0.sum())

    ts, y_meas = {r: [] for r in RADII}, {r: [] for r in RADII}
    q_alpha_seq, q_beta_seq, en_seq = [], [], []
    e_first = None

    for s in range(STEPS):
        un = 2.0 * u - up + DT * DT * acc_field(u)
        E_now, grad2_now = energy_density(u)
        thn = 2.0 * theta - theta_p + DT * DT * (lap3d(theta) + 4.0 * np.pi * G * E_now)
        if s % SAMPLE_EVERY == 0:
            ts_s = s * DT
            ts.setdefault("t", []).append(ts_s)
            v_now = (un - up) / (2.0 * DT)
            en = float((0.5 * v_now ** 2 + E_now).sum())
            en_seq.append(en)
            if e_first is None:
                e_first = en
            q_alpha_seq.append(moment_tensor(E_now, x, y, z, r2))
            q_beta_seq.append(moment_tensor(2.0 * grad2_now, x, y, z, r2))
            for r in RADII:
                prof = map_coordinates(theta, coords[r], order=3, mode="wrap")
                y_meas[r].append(prof * r / (G * m_bar) - 1.0)
        up, u = u, un
        theta_p, theta = theta, thn

    # 时间序列后处理：Q̈ 中心差分、推迟插值、残差比
    t_arr = np.array(ts["t"])
    dts = t_arr[1] - t_arr[0]
    q_a = np.array(q_alpha_seq)
    q_b = np.array(q_beta_seq)
    q_a_dd = (np.roll(q_a, -1, axis=0) - 2 * q_a + np.roll(q_a, 1, axis=0)) / dts ** 2
    q_b_dd = (np.roll(q_b, -1, axis=0) - 2 * q_b + np.roll(q_b, 1, axis=0)) / dts ** 2
    for seq in (q_a_dd, q_b_dd):
        seq[0] = seq[1]
        seq[-1] = seq[-2]

    def predict(qdd, r, delay):
        """时空辐射预测场 y(t, n) = sum_ij Q̈_ij(t-delay) n_i n_j / (2 M̄)。"""
        idx = (t_arr - delay) / dts
        idx = np.clip(idx, 1, len(t_arr) - 2)
        i0 = idx.astype(int)
        frac = idx - i0
        qd = (1 - frac)[:, None, None] * qdd[i0] + frac[:, None, None] * qdd[i0 + 1]
        ni = pts[r] / r
        y = np.einsum("tij,di,dj->td", qd, ni, ni) / (2.0 * m_bar)
        return y - y.mean(axis=0)

    def osc2d(v):
        v = np.asarray(v)
        return v - v.mean(axis=0)

    crit = {}
    resid = {}
    for r in RADII:
        ym = osc2d(y_meas[r])
        pa = predict(q_a_dd, r, r / 1.0)
        pb = predict(q_b_dd, r, r / 1.0)
        pan = predict(q_a_dd, r, 0.0)
        ra = float(np.sqrt(np.mean((ym - pa) ** 2)) / np.sqrt(np.mean(ym ** 2)))
        rb = float(np.sqrt(np.mean((ym - pb) ** 2)) / np.sqrt(np.mean(ym ** 2)))
        rn = float(np.sqrt(np.mean((ym - pan) ** 2)) / np.sqrt(np.mean((ym - pa) ** 2)))
        resid[r] = {"alpha": ra, "beta": rb, "no_delay_ratio": rn}

    r0 = RADII[0]
    crit["R1_radiation_match"] = {
        "resid_by_r": resid,
        "primary": resid[r0]["alpha"],
        "threshold": 0.25,
        "pass": bool(resid[r0]["alpha"] < 0.25),
    }
    crit["R2_candidate_decision"] = {
        "beta_over_alpha": resid[r0]["beta"] / max(resid[r0]["alpha"], 1e-9),
        "threshold_ratio": 3.0,
        "threshold_abs": 0.6,
        "pass": bool(resid[r0]["beta"] > 3.0 * resid[r0]["alpha"]
                     or resid[r0]["beta"] > 0.6),
    }
    drift = float(abs(en_seq[-1] - e_first) / abs(e_first))
    crit["R3_energy_conservation"] = {
        "drift": drift,
        "threshold": 0.01,
        "pass": bool(drift < 0.01),
    }
    crit["R4_delay_sensitivity"] = {
        "no_delay_ratio": resid[r0]["no_delay_ratio"],
        "threshold": 1.2,
        "pass": bool(resid[r0]["no_delay_ratio"] > 1.2),
    }
    out = {"criteria": crit, "resid": {str(k): v for k, v in resid.items()},
           "m_bar": m_bar, "energy_first": e_first, "energy_last": en_seq[-1],
           "all_pass": bool(all(v["pass"] for v in crit.values()))}
    y_rms_by_r = {str(r): np.sqrt(np.mean(osc2d(np.asarray(y_meas[r])) ** 2, axis=1)).tolist()
                  for r in RADII}
    out["series"] = {"t": t_arr.tolist(), "y_rms": y_rms_by_r,
                     "q_alpha_trace": np.trace(q_a[::20], axis1=1, axis2=2).tolist()}

    with open("验证脚本/p1820_radiation_moment_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(2, 1, figsize=(6.4, 6.0), sharex=True)
        r0 = RADII[0]
        ym = osc2d(y_meas[r0])
        pa = predict(q_a_dd, r0, r0)
        pb = predict(q_b_dd, r0, r0)
        iaxis = int(np.argmax(dirs[:, 2]))
        axs[0].plot(t_arr, ym[:, iaxis], lw=1.2, label="measured (r=%g, z-axis)" % r0)
        axs[0].plot(t_arr, pa[:, iaxis], "--", lw=1.0, label="pred alpha (E)")
        axs[0].plot(t_arr, pb[:, iaxis], ":", lw=1.0, label="pred beta (E+trT)")
        axs[0].legend(fontsize=8)
        axs[0].set_ylabel("osc part of y")
        axs[1].plot(t_arr, ym - pa, lw=1.0, label="resid alpha")
        axs[1].plot(t_arr, ym - pb, lw=1.0, label="resid beta")
        axs[1].legend(fontsize=8)
        axs[1].set_xlabel("t")
        axs[1].set_ylabel("residual")
        fig.tight_layout()
        fig.savefig("images/p1820_radiation_moment.png", dpi=150)
    except Exception as exc:  # pragma: no cover
        out["plot_error"] = str(exc)

    print(json.dumps({"criteria": crit, "all_pass": out["all_pass"]},
                     ensure_ascii=False, indent=2,
                     default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
