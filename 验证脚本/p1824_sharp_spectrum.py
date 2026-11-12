# -*- coding: utf-8 -*-
"""P3-36 动态辐射矩裁决：锐谱源装置（第 1824 号）。

1821 号教训：宽谱拍频主导、单形态辐射预测必失效。本轮锐谱方案：
谱薄壳叠加（|k| ∈ k0±dk，dk=0.01，壳内频差二阶小，拍周期≈336≫窗口 50），
双向对称（cos 展开自带 ±k）保证驻波不漂移，kz>0 锥形权重保证四极非零。
E(x,t) 主频 2ω≈1.68 单频（差频交叉项与和频项同幅但随机相位 ~√N 增长，
主频相干 ~N 增长，纯度由 U5 判）。λ=8，读数球 r=30、36（3.75λ、4.5λ 辐射区）。

判据先于实现（预算：σ/r 一阶 0.1、帧插值 0.4%、Q̈ 差分 0.9%、非线性 0.004%）：
U0 源矩单频纯度：Q̈ 序列 rfft 主频±1 bin 幅占比 > 0.9（装置有效性前置）
U1 甲候选（纯 E 矩）残差比 < 0.25
U2 乙候选（Tolman 型 2·grad2）残差 > 3×甲
U3 无推迟残差比 > 2（推迟 30≈8 个 2ω 周期，错相位必大）
U4 两档球残差比 ∈ [0.6, 1.7]（辐射区 r^0 标度；<0.6 即感应残留）
"""
import json

import numpy as np

G = 1.0
KS = 1.0
OMEGA0 = 0.3
K_POT = OMEGA0 ** 2 / (4.0 * np.pi ** 2)
AMP = 0.001
N = 96
K0 = np.pi / 4.0
DK = 0.01
N_FRAME = 200
DT_FRAME = 0.25
R_READS = (30.4, 36.4)
N_MODES = 3000
N_READ = 34


def space_axis(n):
    return np.fft.fftfreq(n, d=1.0) * n


def shell_spectrum():
    """谱薄壳初始场：kz>0 锥形权重、随机相位、双向对称由 cos 自带。"""
    rng = np.random.default_rng(42)
    uh0 = np.zeros((N, N, N), dtype=np.complex128)
    ax = space_axis(N)
    kf = np.fft.fftfreq(N, d=1.0) * 2.0 * np.pi
    got = 0
    while got < N_MODES:
        v = rng.normal(size=3)
        nv = np.linalg.norm(v)
        if nv < 1e-9:
            continue
        v = v / nv * (K0 + rng.uniform(-DK / 2.0, DK / 2.0))
        if abs(v[2]) < 0.5 * np.linalg.norm(v):
            continue
        ijk = tuple(int(round(c / s)) % N for c, s in zip(v, (kf[1] - kf[0],) * 3))
        amp = 1.0 / np.linalg.norm(v)
        ph = rng.uniform(0.0, 2.0 * np.pi)
        uh0[ijk] = amp * np.exp(1j * ph) / 2.0
        neg = tuple((-i) % N for i in ijk)
        uh0[neg] = np.conj(uh0[ijk])
        got += 1
    phi0 = np.fft.ifftn(uh0).real
    phi0 *= AMP / np.abs(phi0).max()
    return np.fft.fftn(phi0), phi0


def frames_series(uh0):
    kf = np.fft.fftfreq(N, d=1.0) * 2.0 * np.pi
    kx, ky, kz = (np.meshgrid(kf, kf, kf, indexing="ij"))
    w = np.sqrt(KS * (kx ** 2 + ky ** 2 + kz ** 2) + OMEGA0 ** 2)
    ax = space_axis(N)
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    r2 = x ** 2 + y ** 2 + z ** 2
    quad_w = (3.0 * z ** 2 - r2)
    frames = np.empty((N_FRAME, N, N, N), dtype=np.float32)
    m_seq = np.zeros(N_FRAME)
    q_a = np.zeros(N_FRAME)
    q_b = np.zeros(N_FRAME)
    for f in range(N_FRAME):
        t = f * DT_FRAME
        ph = np.fft.ifftn(uh0 * np.cos(w * t)).real
        pd = np.fft.ifftn(uh0 * (-w) * np.sin(w * t)).real
        grad2 = 0.0
        for axx in range(3):
            du_p = np.roll(ph, -1, axis=axx) - ph
            du_m = ph - np.roll(ph, 1, axis=axx)
            grad2 = grad2 + 0.25 * KS * (du_p ** 2 + du_m ** 2)
        V = K_POT * (1.0 - np.cos(2.0 * np.pi * ph))
        E = (0.5 * pd ** 2 + grad2 + V).astype(np.float32)
        frames[f] = E
        m_seq[f] = float(E.sum(dtype=np.float64))
        q_a[f] = float(np.sum(E.astype(np.float64) * quad_w))
        q_b[f] = float(np.sum(2.0 * grad2 * quad_w))
    return frames, m_seq, (x, y, z, r2)


def moment_tensor(weight, axes):
    x, y, z, r2 = axes
    q = np.zeros((3, 3))
    comps = (x, y, z)
    for i in range(3):
        for j in range(3):
            t = 3.0 * comps[i] * comps[j] - (r2 if i == j else 0.0)
            q[i, j] = np.sum(weight * t)
    return q


def read_points():
    dirs = []
    for th in (np.pi / 3.0, 2.0 * np.pi / 3.0):
        for p in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
            dirs.append((np.sin(th) * np.cos(p), np.sin(th) * np.sin(p), np.cos(th)))
    dirs.append((0.0, 0.0, 1.0))
    dirs.append((0.0, 0.0, -1.0))
    return np.asarray(dirs)


def purity(v, dt):
    """主频±1 bin 幅占比（去 DC、去尾）。"""
    F = np.abs(np.fft.rfft(np.asarray(v) - np.mean(v)))
    i = int(np.argmax(F))
    band = F[max(i - 1, 0):i + 2].sum()
    return float(band / F.sum()), float(np.fft.rfftfreq(len(v), dt)[i])


def main():
    uh0, phi0 = shell_spectrum()
    frames, m_seq, axes = frames_series(uh0)
    x, y, z, r2 = axes
    q_a = np.array([moment_tensor(f.astype(np.float64), axes) for f in frames])
    # 乙候选：grad2 单独分离的矩序列（重算帧的 grad2 部分）
    kf = np.fft.fftfreq(N, d=1.0) * 2.0 * np.pi
    kx, ky, kz = (np.meshgrid(kf, kf, kf, indexing="ij"))
    w = np.sqrt(KS * (kx ** 2 + ky ** 2 + kz ** 2) + OMEGA0 ** 2)
    q_b = np.zeros((N_FRAME, 3, 3))
    for f in range(N_FRAME):
        t = f * DT_FRAME
        ph = np.fft.ifftn(uh0 * np.cos(w * t)).real
        grad2 = 0.0
        for axx in range(3):
            du_p = np.roll(ph, -1, axis=axx) - ph
            du_m = ph - np.roll(ph, 1, axis=axx)
            grad2 = grad2 + 0.25 * KS * (du_p ** 2 + du_m ** 2)
        q_b[f] = moment_tensor(2.0 * grad2, axes)
    dts = DT_FRAME
    q_a_dd = (np.roll(q_a, -1, axis=0) - 2 * q_a + np.roll(q_a, 1, axis=0)) / dts ** 2
    q_b_dd = (np.roll(q_b, -1, axis=0) - 2 * q_b + np.roll(q_b, 1, axis=0)) / dts ** 2
    q_a_dd[0] = q_a_dd[1]
    q_a_dd[-1] = q_a_dd[-2]
    q_b_dd[0] = q_b_dd[1]
    q_b_dd[-1] = q_b_dd[-2]
    m_bar = float(m_seq.mean())
    tr_a = np.trace(q_a_dd, axis1=1, axis2=2) / 3.0
    qn_a = np.linalg.norm(q_a_dd - tr_a[:, None, None], axis=(1, 2))
    tr_b = np.trace(q_b_dd, axis1=1, axis2=2) / 3.0
    qn_b = np.linalg.norm(q_b_dd - tr_b[:, None, None], axis=(1, 2))
    pur_a, f_a = purity(qn_a, dts)
    pur_b, f_b = purity(qn_b, dts)

    dirs = read_points()
    n_read = len(dirs)
    N3 = N * N * N
    frames_flat = frames.reshape(N_FRAME, N3)
    gidx = np.arange(N3)
    ts = np.arange(N_FRAME) * dts
    t_used = ts[ts >= 20.0]

    y_meas = {}
    for r in R_READS:
        ym = np.zeros((len(t_used), n_read))
        for d in range(n_read):
            xd = r * dirs[d]
            R = np.sqrt((x - xd[0]) ** 2 + (y - xd[1]) ** 2 + (z - xd[2]) ** 2).astype(np.float64)
            Rf = R.ravel()
            for it, t_s in enumerate(t_used):
                tau = t_s - Rf
                valid = tau >= 0.0
                fi = np.clip(np.floor(tau / dts).astype(np.int64), 0, N_FRAME - 2)
                fr = (tau / dts - fi).astype(np.float32)
                e_int = frames_flat[fi, gidx] * (1.0 - fr) + frames_flat[fi + 1, gidx] * fr
                e_int[~valid] = 0.0
                ym[it, d] = G * float(np.sum(e_int.astype(np.float64) / Rf))
            ym[:, d] = ym[:, d] / (G * m_bar) - 1.0
        y_meas[r] = ym

    def predict(qdd, r, delay):
        idx = np.clip((t_used - delay) / dts, 1, N_FRAME - 2)
        i0 = idx.astype(int)
        frac = idx - i0
        qd = (1 - frac)[:, None, None] * qdd[i0] + frac[:, None, None] * qdd[i0 + 1]
        ni = dirs / np.linalg.norm(dirs, axis=1)[:, None]
        return np.einsum("tij,di,dj->td", qd, ni, ni) / (2.0 * m_bar)

    crit = {
        "U0_spectrum_purity": {"alpha": pur_a, "beta": pur_b, "freq": f_a,
                               "threshold": 0.9, "pass": bool(min(pur_a, pur_b) > 0.9)},
    }
    resid = {}
    for r in R_READS:
        ym = y_meas[r] - y_meas[r].mean(axis=0)
        pa = predict(q_a_dd, r, r)
        pb = predict(q_b_dd, r, r)
        pan = predict(q_a_dd, r, 0.0)
        ra = float(np.sqrt(np.mean((ym - pa) ** 2)) / np.sqrt(np.mean(ym ** 2)))
        rb = float(np.sqrt(np.mean((ym - pb) ** 2)) / np.sqrt(np.mean(ym ** 2)))
        rn = float(np.sqrt(np.mean((ym - pan) ** 2)) / np.sqrt(np.mean((ym - pa) ** 2)))
        resid[r] = {"alpha": ra, "beta": rb, "no_delay": rn}
    crit["U1_alpha_match"] = {"resid": resid, "threshold": 0.25,
                              "pass": bool(all(v["alpha"] < 0.25 for v in resid.values()))}
    crit["U2_candidate"] = {"ratio": resid[R_READS[0]]["beta"] / max(resid[R_READS[0]]["alpha"], 1e-9),
                            "threshold_ratio": 3.0,
                            "pass": bool(resid[R_READS[0]]["beta"] > 3.0 * resid[R_READS[0]]["alpha"])}
    crit["U3_delay_sensitivity"] = {"ratio": resid[R_READS[0]]["no_delay"],
                                    "threshold": 2.0,
                                    "pass": bool(resid[R_READS[0]]["no_delay"] > 2.0)}
    ratio_rr = resid[R_READS[1]]["alpha"] / max(resid[R_READS[0]]["alpha"], 1e-9)
    crit["U4_radial_scaling"] = {"ratio_36_over_30": ratio_rr, "band": [0.6, 1.7],
                                 "pass": bool(0.6 <= ratio_rr <= 1.7)}
    out = {"criteria": crit, "m_bar": m_bar,
           "m_drift": float(m_seq.std() / m_bar),
           "all_pass": bool(all(v["pass"] for v in crit.values()))}

    with open("验证脚本/p1824_sharp_spectrum_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        r0 = R_READS[0]
        ym = y_meas[r0] - y_meas[r0].mean(axis=0)
        pa = predict(q_a_dd, r0, r0)
        pb = predict(q_b_dd, r0, r0)
        iaxis = int(np.argmax(dirs[:, 2]))
        fig, axp = plt.subplots(figsize=(6.4, 4.2))
        axp.plot(t_used, ym[:, iaxis], lw=1.2, label="kernel (r=%g, z-axis)" % r0)
        axp.plot(t_used, pa[:, iaxis], "--", lw=1.0, label="pred alpha (E)")
        axp.plot(t_used, pb[:, iaxis], ":", lw=1.0, label="pred beta (E+trT)")
        axp.set_xlabel("t")
        axp.set_ylabel("osc part of y")
        axp.set_title("p1824: sharp-spectrum radiation match")
        axp.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig("images/p1824_sharp_spectrum.png", dpi=150)
    except Exception as exc:  # pragma: no cover
        out["plot_error"] = str(exc)

    print(json.dumps({"criteria": crit, "all_pass": out["all_pass"]},
                     ensure_ascii=False, indent=2,
                     default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
