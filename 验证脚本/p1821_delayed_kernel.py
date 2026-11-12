# -*- coding: utf-8 -*-
"""P3-36 动态辐射矩裁决：解析推迟核（第 1821 号）。

1820 号教训：盒内无远场区（读数球不足 1.1λ）。本轮装置换解析推迟核：
线性区 phi 场谱演化精确解（每模式 cos(omega_k t)）生成 E(x,t) 帧序列，
读数球 r=60（r/λ≈4.3，真远场区、读数点可在盒外），完整推迟核逐格点求积：
  theta(x_read, t) = G * sum_grid E(x', t - R) / R，R = |x_read - x'|
远场预测（甲候选，1818 静态裁决的动态延伸）：
  y = theta*r/(G*M) - 1 ≈ M(t-r)/M + Q̈_ij(t-r) n_i n_j / (2 M)
乙候选（Tolman 型）：源矩换 2*grad2。

判据先于实现（远场预算：σ/r=0.04、帧插值 0.4%、Q̈ 差分 0.6%、非线性 0.004%）：
T1 甲候选时空残差比 < 0.15
T2 乙候选残差 > 3×甲 或 > 0.6 绝对（裁决甲）
T3 无推迟残差 / 有推迟 > 2（r=60 推迟 60≈8.5 个振荡周期，无推迟必全错）
"""
import json

import numpy as np

G = 1.0
KS = 1.0
OMEGA0 = 0.3
K_POT = OMEGA0 ** 2 / (4.0 * np.pi ** 2)
AMP = 0.001
N = 96
SIG = (2.5, 2.0, 1.5)
R_READ = 60.0
DT_FRAME = 0.3
N_FRAME = 400
T_START = 70.0
N_READ = 32


def space_axis(n):
    return np.fft.fftfreq(n, d=1.0) * n


def freq_axis(n):
    return np.fft.fftfreq(n, d=1.0) * 2.0 * np.pi


def field_frames():
    """谱演化精确解的 E 帧序列（线性区 sin(2πu)≈2πu，误差 ~0.004%）。"""
    ax = space_axis(N)
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    u0 = AMP * np.exp(-0.5 * ((x / SIG[0]) ** 2 + (y / SIG[1]) ** 2 + (z / SIG[2]) ** 2))
    kx, ky, kz = np.meshgrid(freq_axis(N), freq_axis(N), freq_axis(N), indexing="ij")
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    w = np.sqrt(KS * k2 + OMEGA0 ** 2)
    uh0 = np.fft.fftn(u0)
    frames = np.empty((N_FRAME, N, N, N), dtype=np.float32)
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
        frames[f] = (0.5 * pd ** 2 + grad2 + V).astype(np.float32)
    return frames, (x, y, z, x ** 2 + y ** 2 + z ** 2)


def moment(weight, axes):
    x, y, z, r2 = axes
    q = np.zeros((3, 3))
    comps = (x, y, z)
    for i in range(3):
        for j in range(3):
            t = 3.0 * comps[i] * comps[j] - (r2 if i == j else 0.0)
            q[i, j] = np.sum(weight * t)
    return q


def read_points():
    """两纬环各 16 方向加两极，共 34 个远场读数方向。"""
    dirs = []
    for th in (np.pi / 3.0, 2.0 * np.pi / 3.0):
        for p in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
            dirs.append((np.sin(th) * np.cos(p), np.sin(th) * np.sin(p), np.cos(th)))
    dirs.append((0.0, 0.0, 1.0))
    dirs.append((0.0, 0.0, -1.0))
    return np.asarray(dirs)


def main():
    frames, axes = field_frames()
    x, y, z, r2 = axes
    m_alpha_seq = np.array([float(f.sum(dtype=np.float64)) for f in frames])
    q_alpha_seq = np.array([moment(f.astype(np.float64), axes) for f in frames])
    # 乙候选的矩需要 grad2 单独分离：重算帧的 grad2 部分（线性区 v^2 项不含 grad2）
    ax = space_axis(N)
    kx, ky, kz = np.meshgrid(freq_axis(N), freq_axis(N), freq_axis(N), indexing="ij")
    w = np.sqrt(KS * (kx ** 2 + ky ** 2 + kz ** 2) + OMEGA0 ** 2)
    uh0 = np.fft.fftn(AMP * np.exp(-0.5 * ((x / SIG[0]) ** 2 + (y / SIG[1]) ** 2 + (z / SIG[2]) ** 2)))
    q_beta_seq = []
    m_beta_direct = []
    for f in range(N_FRAME):
        t = f * DT_FRAME
        ph = np.fft.ifftn(uh0 * np.cos(w * t)).real
        grad2 = 0.0
        for axx in range(3):
            du_p = np.roll(ph, -1, axis=axx) - ph
            du_m = ph - np.roll(ph, 1, axis=axx)
            grad2 = grad2 + 0.25 * KS * (du_p ** 2 + du_m ** 2)
        q_beta_seq.append(moment(2.0 * grad2, axes))
        m_beta_direct.append(2.0 * float(grad2.sum()))
    q_beta_seq = np.array(q_beta_seq)
    m_beta_seq = np.array(m_beta_direct)

    dirs = read_points()
    n_read = len(dirs)
    ts = np.arange(N_FRAME) * DT_FRAME
    t_used = ts[ts >= T_START]

    # 推迟核读数：theta(x_read, t) = G * sum E(x', t - R) / R
    N3 = N * N * N
    frames_flat = frames.reshape(N_FRAME, N3)
    gidx = np.arange(N3)
    y_meas = np.zeros((len(t_used), n_read))
    for d in range(n_read):
        xd = R_READ * dirs[d]
        R = np.sqrt((x - xd[0]) ** 2 + (y - xd[1]) ** 2 + (z - xd[2]) ** 2).astype(np.float64)
        R_flat = R.ravel()
        for it, t_s in enumerate(t_used):
            tau = t_s - R_flat
            valid = tau >= 0.0
            fi = np.clip(np.floor(tau / DT_FRAME).astype(np.int64), 0, N_FRAME - 2)
            fr = (tau / DT_FRAME - fi).astype(np.float32)
            e_int = frames_flat[fi, gidx] * (1.0 - fr) + frames_flat[fi + 1, gidx] * fr
            e_int[~valid.ravel()] = 0.0
            y_meas[it, d] = G * float(np.sum(e_int.astype(np.float64) / R_flat))
        y_meas[:, d] = y_meas[:, d] / (G * m_alpha_seq.mean()) - 1.0

    # 矩二阶导（帧间隔中心差分）
    dts = DT_FRAME
    q_a_dd = (np.roll(q_alpha_seq, -1, axis=0) - 2 * q_alpha_seq + np.roll(q_alpha_seq, 1, axis=0)) / dts ** 2
    q_b_dd = (np.roll(q_beta_seq, -1, axis=0) - 2 * q_beta_seq + np.roll(q_beta_seq, 1, axis=0)) / dts ** 2
    q_a_dd[0] = q_a_dd[1]
    q_a_dd[-1] = q_a_dd[-2]
    q_b_dd[0] = q_b_dd[1]
    q_b_dd[-1] = q_b_dd[-2]

    def predict(qdd, m_seq, delay):
        idx = (t_used - delay) / DT_FRAME
        idx = np.clip(idx, 1, N_FRAME - 2)
        i0 = idx.astype(int)
        frac = idx - i0
        qd = (1 - frac)[:, None, None] * qdd[i0] + frac[:, None, None] * qdd[i0 + 1]
        md = (1 - frac) * m_seq[i0] + frac * m_seq[i0 + 1]
        y = (md / m_alpha_seq.mean() - 1.0)[:, None]
        ni = dirs / np.linalg.norm(dirs, axis=1)[:, None]
        y = y + np.einsum("tij,di,dj->td", qd, ni, ni) / (2.0 * m_alpha_seq.mean())
        return y

    y_osc = y_meas - y_meas.mean(axis=0)
    pa = predict(q_a_dd, m_alpha_seq, R_READ)
    pb = predict(q_b_dd, m_beta_seq, R_READ)
    pan = predict(q_a_dd, m_alpha_seq, 0.0)
    ra = float(np.sqrt(np.mean((y_osc - pa) ** 2)) / np.sqrt(np.mean(y_osc ** 2)))
    rb = float(np.sqrt(np.mean((y_osc - pb) ** 2)) / np.sqrt(np.mean(y_osc ** 2)))
    rn = float(np.sqrt(np.mean((y_osc - pan) ** 2)) / np.sqrt(np.mean((y_osc - pa) ** 2)))

    crit = {
        "T1_alpha_match": {"resid": ra, "threshold": 0.15, "pass": bool(ra < 0.15)},
        "T2_candidate": {"resid_alpha": ra, "resid_beta": rb,
                         "ratio": rb / max(ra, 1e-9), "threshold_ratio": 3.0,
                         "threshold_abs": 0.6,
                         "pass": bool(rb > 3.0 * ra or rb > 0.6)},
        "T3_delay_sensitivity": {"no_delay_ratio": rn, "threshold": 2.0,
                                 "pass": bool(rn > 2.0)},
    }
    out = {"criteria": crit, "m_alpha_mean": float(m_alpha_seq.mean()),
           "m_alpha_drift": float(m_alpha_seq.std() / m_alpha_seq.mean()),
           "all_pass": bool(all(v["pass"] for v in crit.values()))}

    with open("验证脚本/p1821_delayed_kernel_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        iaxis = int(np.argmax(dirs[:, 2]))
        fig, axp = plt.subplots(figsize=(6.4, 4.2))
        axp.plot(t_used, y_osc[:, iaxis], lw=1.2, label="kernel (r=60)")
        axp.plot(t_used, pa[:, iaxis], "--", lw=1.0, label="pred alpha (E)")
        axp.plot(t_used, pb[:, iaxis], ":", lw=1.0, label="pred beta (E+trT)")
        axp.set_xlabel("t")
        axp.set_ylabel("osc part of y (z-axis read)")
        axp.set_title("p1821: delayed-kernel radiation match")
        axp.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig("images/p1821_delayed_kernel.png", dpi=150)
    except Exception as exc:  # pragma: no cover
        out["plot_error"] = str(exc)

    print(json.dumps({"criteria": crit, "all_pass": out["all_pass"]},
                     ensure_ascii=False, indent=2,
                     default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
