# -*- coding: utf-8 -*-
"""P3-36 射程外第一项：非球对称源的多极展开（第 1789 号）。

对象：3D 周期格点上三轴不等高斯源的泊松解远场。
方法：球面采样加 l=2 基拟合，格点 l=4 各向异性由 cubic 基吸收；
四极系数与源四极矩的解析值比对。
"""
import json

import numpy as np
from scipy.ndimage import map_coordinates

N = 128
G = 1.0


def space_axis():
    return np.fft.fftfreq(N, d=1.0) * N


def freq_axis():
    return np.fft.fftfreq(N, d=1.0) * 2.0 * np.pi


def source(sx, sy, sz, x, y, z):
    rho = np.exp(-0.5 * ((x / sx) ** 2 + (y / sy) ** 2 + (z / sz) ** 2))
    rho /= rho.sum()
    return rho


def poisson(rho):
    kx, ky, kz = np.meshgrid(freq_axis(), freq_axis(), freq_axis(), indexing="ij")
    s2 = 4.0 * np.sin(kx / 2.0) ** 2 + 4.0 * np.sin(ky / 2.0) ** 2 + 4.0 * np.sin(kz / 2.0) ** 2
    s2[0, 0, 0] = 1.0
    theta_hat = 4.0 * np.pi * G * np.fft.fftn(rho) / s2
    theta_hat[0, 0, 0] = 0.0
    return np.fft.ifftn(theta_hat).real


def quadrupole(rho, x, y, z):
    m = rho.sum()
    r2 = x**2 + y**2 + z**2
    q = np.zeros((3, 3))
    axes = (x, y, z)
    for i in range(3):
        for j in range(3):
            q[i, j] = np.sum(rho * (3.0 * axes[i] * axes[j] - (r2 if i == j else 0.0)))
    return q, m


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


def sample_sphere(theta, r, dirs):
    pts = dirs * r
    coords = np.vstack([pts[:, 0], pts[:, 1], pts[:, 2]])
    return map_coordinates(theta, coords, order=3, mode="wrap")


def design(dirs):
    x, y, z = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    return np.column_stack(
        [
            np.ones_like(x),
            3.0 * z**2 - 1.0,
            x**2 - y**2,
            x * y,
            x * z,
            y * z,
            x**4 + y**4 + z**4 - 3.0 / 5.0,
        ]
    )


def fit_coeffs(y, a, w=None):
    if w is None:
        c, *_ = np.linalg.lstsq(a, y, rcond=None)
    else:
        sw = np.sqrt(w)
        c, *_ = np.linalg.lstsq(a * sw[:, None], y * sw, rcond=None)
    return c


def theory_coeffs(q, dirs, m, r, w=None):
    x, y, z = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    quad = (
        q[0, 0] * x**2 + q[1, 1] * y**2 + q[2, 2] * z**2
        + 2.0 * q[0, 1] * x * y + 2.0 * q[0, 2] * x * z + 2.0 * q[1, 2] * y * z
    ) / (2.0 * m * r**2)
    return fit_coeffs(quad, design(dirs), w)


def main():
    x, y, z = np.meshgrid(space_axis(), space_axis(), space_axis(), indexing="ij")
    dirs, weights = sphere_dirs()
    radii = np.array([8.0, 10.0, 12.0])
    out = {"criteria": {}}

    # 球对称档：l=2 系数应为零
    rho_s = source(3.0, 3.0, 3.0, x, y, z)
    th_s = poisson(rho_s)
    q_s, m_s = quadrupole(rho_s, x, y, z)
    quad_norm_s = 0.0
    for r in radii:
        c = fit_coeffs(sample_sphere(th_s, r, dirs) * r / (G * m_s) - 1.0, design(dirs), weights)
        quad_norm_s = max(quad_norm_s, float(np.linalg.norm(c[1:6])))
    out["criteria"]["M1_spherical_quadrupole_zero"] = {
        "quad_norm": quad_norm_s,
        "threshold": 2e-3,
        "pass": quad_norm_s < 2e-3,
    }

    # 非球对称档：l=2 系数与解析值比对
    rho_a = source(6.0, 4.0, 3.0, x, y, z)
    th_a = poisson(rho_a)
    q_a, m_a = quadrupole(rho_a, x, y, z)

    rels, corrs = [], []
    for r in radii:
        yv = sample_sphere(th_a, r, dirs) * r / (G * m_a) - 1.0
        c_fit = fit_coeffs(yv, design(dirs), weights)
        c_th = theory_coeffs(q_a, dirs, m_a, r, weights)
        rels.append(float(np.linalg.norm(c_fit[1:6] - c_th[1:6]) / np.linalg.norm(c_th[1:6])))
        corrs.append(float(np.corrcoef(c_fit[1:6], c_th[1:6])[0, 1]))
    rel_max = max(rels)
    corr_min = min(corrs)
    out["criteria"]["M2_quadrupole_coeffs"] = {
        "rel_diff_per_r": rels,
        "max_rel_diff": rel_max,
        "corr_per_r": corrs,
        "corr_min": corr_min,
        "threshold_rel": 0.12,
        "pass": rel_max < 0.12 and corr_min > 0.99,
    }

    # 由 l=2 系数反解 Q，与源 Q 比对
    r_q = 10.0
    c_fit = fit_coeffs(sample_sphere(th_a, r_q, dirs) * r_q / (G * m_a) - 1.0, design(dirs), weights)
    scale = 2.0 * m_a * r_q**2
    q_rec = np.array(
        [
            [(-c_fit[1] + c_fit[2]) * scale, c_fit[3] / 2.0 * scale, c_fit[4] / 2.0 * scale],
            [c_fit[3] / 2.0 * scale, (-c_fit[1] - c_fit[2]) * scale, c_fit[5] / 2.0 * scale],
            [c_fit[4] / 2.0 * scale, c_fit[5] / 2.0 * scale, 2.0 * c_fit[1] * scale],
        ]
    )
    rel_q = float(np.linalg.norm(q_rec - q_a) / np.linalg.norm(q_a))
    out["criteria"]["M3_quadrupole_tensor"] = {
        "Qxx_source": float(q_a[0, 0]),
        "Qxx_recovered": float(q_rec[0, 0]),
        "rel_norm_diff": rel_q,
        "threshold": 0.12,
        "pass": rel_q < 0.12,
    }

    # 四极系数范数随 r 按 r^-2 衰减
    norms = []
    r_scan = np.array([7.0, 9.0, 11.0, 13.0, 15.0])
    for r in r_scan:
        c = fit_coeffs(sample_sphere(th_a, r, dirs) * r / (G * m_a) - 1.0, design(dirs), weights)
        norms.append(float(np.linalg.norm(c[1:6])))
    slope = float(np.polyfit(np.log(r_scan), np.log(norms), 1)[0])
    out["criteria"]["M4_residual_power"] = {
        "slope": slope,
        "target": -2.0,
        "tol": 0.3,
        "pass": abs(slope + 2.0) < 0.3,
    }

    # 轴交换：Qxx 与 Qzz 互换
    rho_b = source(3.0, 4.0, 6.0, x, y, z)
    q_b, m_b = quadrupole(rho_b, x, y, z)
    sign_flip = np.sign(q_a[0, 0]) != np.sign(q_b[0, 0])
    swap_rel = abs(q_b[0, 0] - q_a[2, 2]) / max(abs(q_a[2, 2]), 1e-12)
    out["criteria"]["M5_axis_swap_sign"] = {
        "Qxx_original": float(q_a[0, 0]),
        "Qxx_swapped": float(q_b[0, 0]),
        "sign_flip": bool(sign_flip),
        "swap_identity_rel": float(swap_rel),
        "pass": bool(sign_flip and swap_rel < 0.05),
    }

    # 恒真检验：单体截断下 l=2 系数应远大于阈值
    out["criteria"]["M6_monopole_truncation_fails"] = {
        "quad_norm": float(np.linalg.norm(c_fit[1:6])),
        "threshold": 1e-3,
        "pass": float(np.linalg.norm(c_fit[1:6])) > 1e-3,
    }

    # 极角扫描（phi=0），r=10，与解析四极比对
    ang = np.linspace(0.02, np.pi - 0.02, 120)
    r_s = 10.0
    th0 = map_coordinates(th_a, np.vstack([[0.0], [0.0], [0.0]]), order=1, mode="wrap")[0]
    curve_meas, curve_pred = [], []
    for a in ang:
        d = np.array([[np.sin(a), 0.0, np.cos(a)]])
        v = map_coordinates(th_a, (d * r_s).T, order=1, mode="wrap")[0]
        curve_meas.append((v - th0) * r_s / (G * m_a))
        curve_pred.append(
            (
                q_a[0, 0] * d[0, 0] ** 2 + q_a[2, 2] * d[0, 2] ** 2
                + 2.0 * q_a[0, 2] * d[0, 0] * d[0, 2]
            ) / (2.0 * m_a * r_s**2)
        )
    out["scan"] = {
        "theta": ang.tolist(),
        "measured": curve_meas,
        "predicted": curve_pred,
    }
    out["all_pass"] = all(bool(v.get("pass", False)) for v in out["criteria"].values())

    with open("验证脚本/p1789_multipole_3d_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.plot(ang, curve_meas, label="grid solution", lw=1.6)
        ax.plot(ang, curve_pred, "--", label="quadrupole prediction", lw=1.2)
        ax.set_xlabel("polar angle")
        ax.set_ylabel("theta*r/(G M) - const")
        ax.set_title("p1789: off-spherical source, r=10")
        ax.legend()
        fig.tight_layout()
        fig.savefig("images/p1789_multipole_3d.png", dpi=150)
    except Exception as exc:  # pragma: no cover
        out["plot_error"] = str(exc)

    print(json.dumps(out["criteria"], ensure_ascii=False, indent=2,
                     default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("all_pass:", out["all_pass"])


if __name__ == "__main__":
    main()
