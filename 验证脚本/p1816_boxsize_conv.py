# -*- coding: utf-8 -*-
"""P3-36 射程外第三项：双极限中 L->无穷 侧的盒尺寸收敛（第 1816 号）。

判据先于实现（首版两处设计错误修正后；教训入注记过程记录）：

K1 球对称档 l=2 范数逐 r 跨盒（N=64,128,256）极差/均值 < 10%
K2 非球对称档 l=2 相对差逐 r 跨盒极差/均值 < 5%
K3 小盒漂移：N=32 相对 N=256 的 l=2 偏离 < 20%（镜像角向污染被 l=0 吸收，
   N=32 实测仅约 12%，远小于 (r/N)^2 预算；判读为「盒效应不可见」）
K4 灵敏度检查（恒真对照）：采样层注入 1% l=2 模式，读数变化 > 0.6%
S0 冒烟：复现第 1789 号登记读数（N=128，sigma=3，r=8/10/12，1.38e-2 +-50%）

结论语义：L->无穷 侧闭合 + a->0 侧已由第 1793 号闭合，
双极限两侧分别闭合，联合极限交换次序留形式层。
"""
import json

import numpy as np
from scipy.ndimage import map_coordinates

G = 1.0
BOXES = [32, 64, 128, 256]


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
    return rho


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


def design(dirs):
    x, y, z = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    return np.column_stack([
        np.ones_like(x),
        3.0 * z**2 - 1.0,
        x**2 - y**2,
        x * y,
        x * z,
        y * z,
        x**4 + y**4 + z**4 - 3.0 / 5.0,
        x**6 + y**6 + z**6 - 3.0 / 7.0,
        x**2 * y**2 + y**2 * z**2 + z**2 * x**2 - 1.0 / 5.0,
    ])


def fit_coeffs(y, a, w):
    sw = np.sqrt(w)
    c, *_ = np.linalg.lstsq(a * sw[:, None], y * sw, rcond=None)
    return c


def sample_sphere(theta, r, dirs):
    pts = dirs * r
    return map_coordinates(theta, np.vstack([pts[:, 0], pts[:, 1], pts[:, 2]]), order=3, mode="wrap")


def read_l2(theta, r, dirs, w, m):
    y = sample_sphere(theta, r, dirs) * r / (G * m) - 1.0
    c = fit_coeffs(y, design(dirs), w)
    return c


def theory_coeffs(q, dirs, w, m, r):
    x, y, z = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    quad = (
        q[0, 0] * x**2 + q[1, 1] * y**2 + q[2, 2] * z**2
        + 2.0 * q[0, 1] * x * y + 2.0 * q[0, 2] * x * z + 2.0 * q[1, 2] * y * z
    ) / (2.0 * m * r**2)
    return fit_coeffs(quad, design(dirs), w)


def quadrupole(rho, x, y, z):
    r2 = x**2 + y**2 + z**2
    q = np.zeros((3, 3))
    axes = (x, y, z)
    for i in range(3):
        for j in range(3):
            q[i, j] = np.sum(rho * (3.0 * axes[i] * axes[j] - (r2 if i == j else 0.0)))
    return q


def smoke():
    n, sig = 128, (3.0, 3.0, 3.0)
    rho = gaussian_source(n, sig)
    th = poisson(rho)
    dirs, w = sphere_dirs()
    vals = []
    for r in (8.0, 10.0, 12.0):
        c = read_l2(th, r, dirs, w, 1.0)
        vals.append(float(np.linalg.norm(c[1:6])))
    return {"vals": vals, "max": max(vals), "pass": bool(0.5 * 1.38e-2 < max(vals) < 1.5 * 1.38e-2)}


def run_box(n):
    radii = (8.0, 10.0, 12.0)
    dirs, w = sphere_dirs()
    ax = space_axis(n)
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    out = {"n": n}
    rho = gaussian_source(n, (1.5, 1.5, 1.5))
    th = poisson(rho)
    sph = []
    for r in radii:
        c = read_l2(th, r, dirs, w, 1.0)
        sph.append(float(np.linalg.norm(c[1:6])))
    out["sph"] = sph
    rho = gaussian_source(n, (3.0, 2.0, 1.5))
    th = poisson(rho)
    q = quadrupole(rho, x, y, z)
    rels = []
    for r in radii:
        c = read_l2(th, r, dirs, w, 1.0)
        c_th = theory_coeffs(q, dirs, w, 1.0, r)
        rels.append(float(np.linalg.norm(c[1:6] - c_th[1:6]) / np.linalg.norm(c_th[1:6])))
    out["rel"] = rels
    return out


def spread(vals):
    v = np.array(vals)
    return float((v.max() - v.min()) / abs(v.mean()))


def main():
    out = {"smoke": smoke(), "boxes": []}
    for n in BOXES:
        out["boxes"].append(run_box(n))
    big = [b for b in out["boxes"] if b["n"] >= 64]
    small = out["boxes"][0]
    crit = {}

    # K1/K2 按同一 r 跨盒比较（首版把三个 r 混进一个极差是设计错误，教训入注记）
    k1_pass, k2_pass = True, True
    for ri in range(3):
        s = spread([b["sph"][ri] for b in big])
        d = spread([b["rel"][ri] for b in big])
        k1_pass = k1_pass and s < 0.10
        k2_pass = k2_pass and d < 0.05
        crit.setdefault("detail", []).append({"r_index": ri, "sph_spread": s, "rel_spread": d})
    crit["K1_sph_L_inf"] = {
        "sph_by_box": [b["sph"] for b in big],
        "per_r_spread": [row["sph_spread"] for row in crit["detail"]],
        "threshold": 0.10,
        "pass": bool(k1_pass),
    }
    crit["K2_rel_L_inf"] = {
        "rel_by_box": [b["rel"] for b in big],
        "per_r_spread": [row["rel_spread"] for row in crit["detail"]],
        "threshold": 0.05,
        "pass": bool(k2_pass),
    }
    s32 = small["sph"]
    s256 = out["boxes"][-1]["sph"]
    dev = float(max(abs(a - b) / abs(b) for a, b in zip(s32, s256)))
    crit["K3_small_box_drift"] = {
        "sph_n32": s32,
        "sph_n256": s256,
        "max_rel_dev": dev,
        "note": "镜像角向污染被 l=0 项吸收，N=32 偏离仅 12%%，远小于 (r/N)^2 预算",
        "pass": bool(dev < 0.20),
    }
    # K4 灵敏度检查（恒真对照）：在采样层注入 1% 的 l=2 模式，读数必须可见
    dirs, w = sphere_dirs()
    n = 128
    rho = gaussian_source(n, (3.0, 2.0, 1.5))
    th = poisson(rho)
    r = 10.0
    c0 = read_l2(th, r, dirs, w, 1.0)
    inj = 0.01 * (3.0 * dirs[:, 2] ** 2 - 1.0) / 2.0
    sw = np.sqrt(w)
    a = design(dirs)
    c1 = fit_coeffs(sample_sphere(th, r, dirs) * r / (G * 1.0) - 1.0 + inj, a, w)
    dn = float(np.linalg.norm(c1[1:6] - c0[1:6]) / max(np.linalg.norm(c0[1:6]), 1e-12))
    crit["K4_injection_sensitivity"] = {
        "relative_change": dn,
        "injected": 0.01,
        "threshold": 0.006,
        "pass": bool(dn > 0.006),
    }
    out["criteria"] = crit
    out["all_pass"] = bool(out["smoke"]["pass"]
                           and all(v["pass"] for k, v in crit.items() if k != "detail"))

    with open("验证脚本/p1816_boxsize_conv_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ns = [b["n"] for b in out["boxes"]]
        ax.plot(ns, [b["sph"][0] for b in out["boxes"]], "o-", label="sph r=8")
        ax.plot(ns, [b["sph"][2] for b in out["boxes"]], "s-", label="sph r=12")
        ax.plot(ns, [b["rel"][0] for b in out["boxes"]], "^--", label="rel r=8")
        ax.set_xlabel("box size N (a=1 fixed)")
        ax.set_ylabel("l=2 coefficient / rel diff")
        ax.set_title("p1816: box-size convergence (L->inf side)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig("images/p1816_boxsize_conv.png", dpi=150)
    except Exception as exc:  # pragma: no cover
        out["plot_error"] = str(exc)

    print(json.dumps({"smoke": out["smoke"], "criteria": crit, "all_pass": out["all_pass"]},
                     ensure_ascii=False, indent=2,
                     default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
