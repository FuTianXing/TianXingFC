# -*- coding: utf-8 -*-
"""P3-36 射程外第一项续轮：非球对称多极展开的格距收敛外推（第 1793 号）。

判据先于实现（第 1789 号首轮判据 2/6，归因未定；本轮把归因做成可判读数）：

E1 球对称档 l=2 范数跨档按 4 倍递减（a 每档减半），比值落在 [2.6, 5.4]
E2 球对称档外推 a->0 的截距 < 2e-3（连续极限零点）
E3 非球对称 l=2 系数相对差外推截距 < 12%（相关 > 0.99 同判）
E4 四极张量重建相对差外推截距 < 12%
E5 球对称档 l=2 范数对 r 的 log 斜率落在 -0.5 至 0.5（污染对 r 无关，
   这是「源离散化型」扣除模型的前提；若显著为负则为 (a/r)^2 型，模型要改）
E6 恒真检验：最粗档（N=64）球对称读数 > 2e-3（判据有区分力）
E3b（追加）corr 的协议归属：外推截距 < 12% 且最细档 corr > 0.99
E5b（追加）E5 判否揭示的替代机制：球对称档斜率落在 -2+-0.3（有效四极矩型）
S0 冒烟：用第 1789 号的同配置（N=128，sigma=3，r=8/10/12，7 基）
   复现登记读数 1.38e-2（容差 +-50%）；同解换 9 基（加 l=6 cubic）
   看泄漏成分占比

三档固定物理尺度：格距 a 每档减半（scale=N/64，sigma 与 r 的格数按 scale 放大），
因此 sigma_phys、r_phys 三档相同，a_phys ∝ 1/scale。
"""
import json

import numpy as np
from scipy.ndimage import map_coordinates

G = 1.0
LEVELS = [
    {"n": 64, "scale": 1.0},
    {"n": 128, "scale": 2.0},
    {"n": 256, "scale": 4.0},
]
R_FACTORS = (4.0, 5.0, 6.0)


def space_axis(n):
    return np.fft.fftfreq(n, d=1.0) * n


def freq_axis(n):
    return np.fft.fftfreq(n, d=1.0) * 2.0 * np.pi


def poisson(rho):
    n = rho.shape[0]
    kx, ky, kz = np.meshgrid(freq_axis(n), freq_axis(n), freq_axis(n), indexing="ij")
    s2 = 4.0 * np.sin(kx / 2.0) ** 2 + 4.0 * np.sin(ky / 2.0) ** 2 + 4.0 * np.sin(kz / 2.0) ** 2
    s2[0, 0, 0] = 1.0
    theta_hat = 4.0 * np.pi * G * np.fft.fftn(rho) / s2
    theta_hat[0, 0, 0] = 0.0
    return np.fft.ifftn(theta_hat).real


def gaussian_source(n, sig):
    ax = space_axis(n)
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    rho = np.exp(-0.5 * ((x / sig[0]) ** 2 + (y / sig[1]) ** 2 + (z / sig[2]) ** 2))
    rho /= rho.sum()
    r2 = x**2 + y**2 + z**2
    q = np.zeros((3, 3))
    axes = (x, y, z)
    for i in range(3):
        for j in range(3):
            q[i, j] = np.sum(rho * (3.0 * axes[i] * axes[j] - (r2 if i == j else 0.0)))
    return rho, q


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


def design(dirs, order=6):
    x, y, z = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    cols = [
        np.ones_like(x),
        3.0 * z**2 - 1.0,
        x**2 - y**2,
        x * y,
        x * z,
        y * z,
        x**4 + y**4 + z**4 - 3.0 / 5.0,
    ]
    if order >= 6:
        cols += [
            x**6 + y**6 + z**6 - 3.0 / 7.0,
            x**2 * y**2 + y**2 * z**2 + z**2 * x**2 - 1.0 / 5.0,
        ]
    return np.column_stack(cols)


def fit_coeffs(y, a, w):
    sw = np.sqrt(w)
    c, *_ = np.linalg.lstsq(a * sw[:, None], y * sw, rcond=None)
    return c


def sample_sphere(theta, r, dirs):
    pts = dirs * r
    return map_coordinates(theta, np.vstack([pts[:, 0], pts[:, 1], pts[:, 2]]), order=3, mode="wrap")


def read_l2(theta, r, dirs, w, m, order=6):
    y = sample_sphere(theta, r, dirs) * r / (G * m) - 1.0
    c = fit_coeffs(y, design(dirs, order), w)
    return c


def theory_coeffs(q, dirs, w, m, r):
    x, y, z = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    quad = (
        q[0, 0] * x**2 + q[1, 1] * y**2 + q[2, 2] * z**2
        + 2.0 * q[0, 1] * x * y + 2.0 * q[0, 2] * x * z + 2.0 * q[1, 2] * y * z
    ) / (2.0 * m * r**2)
    return fit_coeffs(quad, design(dirs, 6), w)


def recover_q(c_fit, m, r):
    scale = 2.0 * m * r**2
    return np.array(
        [
            [(-c_fit[1] + c_fit[2]) * scale, c_fit[3] / 2.0 * scale, c_fit[4] / 2.0 * scale],
            [c_fit[3] / 2.0 * scale, (-c_fit[1] - c_fit[2]) * scale, c_fit[5] / 2.0 * scale],
            [c_fit[4] / 2.0 * scale, c_fit[5] / 2.0 * scale, 2.0 * c_fit[1] * scale],
        ]
    )


def smoke():
    """S0：复现第 1789 号 M1 读数，并做 7 基与 9 基的泄漏对照。"""
    n, sig = 128, (3.0, 3.0, 3.0)
    rho, q = gaussian_source(n, sig)
    th = poisson(rho)
    dirs, w = sphere_dirs()
    out = {"seven_basis": [], "nine_basis": []}
    for r in (8.0, 10.0, 12.0):
        c7 = read_l2(th, r, dirs, w, 1.0, order=4)
        c9 = read_l2(th, r, dirs, w, 1.0, order=6)
        out["seven_basis"].append(float(np.linalg.norm(c7[1:6])))
        out["nine_basis"].append(float(np.linalg.norm(c9[1:6])))
    out["repro_1789"] = max(out["seven_basis"])
    out["pass_1789_range"] = bool(0.5 * 1.38e-2 < out["repro_1789"] < 1.5 * 1.38e-2)
    out["pass"] = out["pass_1789_range"]
    return out


def run_level(level):
    n, scale = level["n"], level["scale"]
    sig_sph = (1.5 * scale,) * 3
    sig_a = (3.0 * scale, 2.0 * scale, 1.5 * scale)
    radii = [f * sig_a[0] for f in R_FACTORS]
    dirs, w = sphere_dirs()
    out = {"n": n, "scale": float(scale), "radii": radii, "sph": [], "asph": []}
    rho, q = gaussian_source(n, sig_sph)
    th = poisson(rho)
    for r in radii:
        c = read_l2(th, r, dirs, w, 1.0)
        out["sph"].append({"r": r, "c_l2": float(np.linalg.norm(c[1:6]))})
    rho, q = gaussian_source(n, sig_a)
    th = poisson(rho)
    q_norm = float(np.linalg.norm(q))
    for r in radii:
        c = read_l2(th, r, dirs, w, 1.0)
        c_th = theory_coeffs(q, dirs, w, 1.0, r)
        rel = float(np.linalg.norm(c[1:6] - c_th[1:6]) / np.linalg.norm(c_th[1:6]))
        out["asph"].append(
            {
                "r": r,
                "rel_diff": rel,
                "corr": float(np.corrcoef(c[1:6], c_th[1:6])[0, 1]),
                "c_l2": float(np.linalg.norm(c[1:6])),
            }
        )
    r_mid = radii[1]
    c = read_l2(th, r_mid, dirs, w, 1.0)
    q_rec = recover_q(c, 1.0, r_mid)
    out["q_rebuild"] = {
        "rel": float(np.linalg.norm(q_rec - q) / q_norm),
        "r": r_mid,
    }
    # 反解公式自检：解析系数反解应回到源 Q（机器精度）
    c_th_mid = theory_coeffs(q, dirs, w, 1.0, r_mid)
    q_back = recover_q(c_th_mid, 1.0, r_mid)
    out["recover_selfcheck"] = float(np.linalg.norm(q_back - q) / q_norm)
    return out


def extrapolate(levels, key, idx, field):
    """跨档对同一 r/sigma 点按 x=1/scale^2 线性外推，返回截距与斜率。"""
    xs = np.array([1.0 / lv["scale"] ** 2 for lv in levels])
    ys = np.array([lv[key][idx][field] for lv in levels])
    a1, a0 = np.polyfit(xs, ys, 1)
    return float(a0), float(a1)


def main():
    out = {"smoke": smoke(), "levels": []}
    for level in LEVELS:
        out["levels"].append(run_level(level))
    lv = out["levels"]
    crit = {}

    # E1：跨档 4 倍递减（取球对称档三个 r 点，用相邻档比值）
    ratios = []
    for idx in range(3):
        c = [lv[k]["sph"][idx]["c_l2"] for k in range(3)]
        ratios.append(float(c[0] / c[1]))
        ratios.append(float(c[1] / c[2]))
    crit["E1_scale_law"] = {
        "ratios_64_over_128": ratios[0::2],
        "ratios_128_over_256": ratios[1::2],
        "target": 4.0,
        "pass": bool(all(2.6 < r < 5.4 for r in ratios)),
    }

    # E2：球对称档外推截距
    sph_intercepts = [extrapolate(lv, "sph", idx, "c_l2")[0] for idx in range(3)]
    crit["E2_sph_intercept"] = {
        "intercepts": sph_intercepts,
        "max_abs": float(max(abs(v) for v in sph_intercepts)),
        "threshold": 2e-3,
        "pass": bool(max(abs(v) for v in sph_intercepts) < 2e-3),
    }

    # E3：非球对称 l=2 相对差外推
    asph_rows = [[lv[k]["asph"][idx] for k in range(3)] for idx in range(3)]
    d_intercepts, corr_min = [], 1.0
    for idx in range(3):
        xs = np.array([1.0 / lv[k]["scale"] ** 2 for k in range(3)])
        ys = np.array([asph_rows[idx][k]["rel_diff"] for k in range(3)])
        a1, a0 = np.polyfit(xs, ys, 1)
        d_intercepts.append(float(a0))
        corr_min = min(corr_min, min(asph_rows[idx][k]["corr"] for k in range(3)))
    crit["E3_asph_intercept"] = {
        "intercepts": d_intercepts,
        "max": float(max(d_intercepts)),
        "corr_min": float(corr_min),
        "threshold": 0.12,
        "pass": bool(max(d_intercepts) < 0.12 and corr_min > 0.99),
    }

    # E4：四极张量重建外推
    xs = np.array([1.0 / lv[k]["scale"] ** 2 for k in range(3)])
    ys = np.array([lv[k]["q_rebuild"]["rel"] for k in range(3)])
    a1, a0 = np.polyfit(xs, ys, 1)
    crit["E4_q_rebuild"] = {
        "raw": ys.tolist(),
        "intercept": float(a0),
        "threshold": 0.12,
        "pass": bool(a0 < 0.12),
    }

    # E5：球对称档 l=2 范数对 r 的 log 斜率（三档各自）
    slopes = []
    for k in range(3):
        rs = np.array([row["r"] for row in lv[k]["sph"]])
        cs = np.array([row["c_l2"] for row in lv[k]["sph"]])
        slopes.append(float(np.polyfit(np.log(rs), np.log(cs), 1)[0]))
    crit["E5_r_independence"] = {
        "slopes": slopes,
        "pass": bool(all(abs(s) <= 0.5 for s in slopes)),
    }

    # E6：恒真检验
    coarse = [row["c_l2"] for row in lv[0]["sph"]]
    crit["E6_signal_at_coarse"] = {
        "coarse_c_l2": coarse,
        "min": float(min(coarse)),
        "threshold": 2e-3,
        "pass": bool(min(coarse) > 2e-3),
    }

    # E3b（追加判据）：corr 的协议归属——粗档 corr 未收敛（0.980），
    # 外推后的连续极限判据取最细档 corr 与截距最大者
    fine_corrs = [row["corr"] for row in lv[2]["asph"]]
    crit["E3b_fine_corr"] = {
        "corr_min_fine": float(min(fine_corrs)),
        "intercept_max": float(max(d_intercepts)),
        "pass": bool(min(fine_corrs) > 0.99 and max(d_intercepts) < 0.12),
    }

    # E5b（追加判据）：E5 判否揭示的替代机制——污染是有效四极矩型（r^-2）
    crit["E5b_effective_quadrupole"] = {
        "slopes": slopes,
        "target": -2.0,
        "tol": 0.3,
        "pass": bool(all(abs(s + 2.0) < 0.3 for s in slopes)),
    }

    out["criteria"] = crit
    out["all_pass"] = bool(all(v.get("pass", False) for v in crit.values())) and out["smoke"]["pass"]

    with open("验证脚本/p1793_multipole_extrap_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for k, lv in enumerate(lv):
            xs = [1.0 / lv["scale"] ** 2] * 3
            ax.plot(xs, [row["c_l2"] for row in lv["sph"]], "o", label="sph N=%d" % lv["n"])
            ax.plot(xs, [row["rel_diff"] for row in lv["asph"]], "s", label="asph N=%d" % lv["n"])
        ax.set_xlabel("(a / sigma)^2 proxy = 1/scale^2")
        ax.set_ylabel("l=2 coefficient")
        ax.set_title("p1793: multipole convergence")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig("images/p1793_multipole_extrap.png", dpi=150)
    except Exception as exc:  # pragma: no cover
        out["plot_error"] = str(exc)

    print(json.dumps({"smoke": out["smoke"], "criteria": crit, "all_pass": out["all_pass"]},
                     ensure_ascii=False, indent=2,
                     default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
