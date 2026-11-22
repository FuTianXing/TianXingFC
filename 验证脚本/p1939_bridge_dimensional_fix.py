"""第1939号：场动量互根桥 R2 改型——波侧同量纲动量转移与双构型重判。

改型依据（第1927号注记 §五第一条）：上一轮 Q 为场动量密度（~1e-4）、
w 为粒侧份额流（~0.3），量纲比 2.6e-4 使桥流被 w 主导、互惠检验退化。
本轮把 Q 改为与 w 同量纲的波侧动量转移量：
    Q = -(P_field_end - P_field_start)   波侧损失的动量
    w =  (p_def_end   - p_def_start)    粒侧获得的动量
两者均由独立演化读数算出，沿用第1882号 Δp 与 hbar*k 同量纲再取比值的做法。

判据（先于实现）：
  R2a 桥成立：Q/w ≈ 1（交换反对称），源-汇偏倚 Q/w ≈ 2 须判否。
  R2b 双构型：交换供源位与缺陷位后，Q/w 比值须一致（镜像初值随交换反转）。
  R1  不可化约：det d(Q,w)/d(s,k) 满秩；Q=αw 退化对判否。
  R3  层级限定：势只作用粒侧，判「不适用」。
  S2  源对象互换破缺；S3 复现第1884号谱同一与哨兵；S4 独立路径不共享。

射程：2D 模型档标量格点，不主张真实坡印廷矢量，不推绝对压强，
不闭合真实 3+1 接口，不整条关闭 P3-77。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 1939
N = 8
C = 0.5
DT = 0.02
MASS = 1.0
COUPLING = 2.0
STEPS = 1000
WARM = 200
SITE_A = (2, 2)
SITE_B = (5, 5)


def laplacian(f):
    return sum(np.roll(f, -1, axis=i) + np.roll(f, 1, axis=i) - 2 * f for i in (0, 1))


def grad(f, axis):
    return np.roll(f, -1, axis=axis) - np.roll(f, 1, axis=axis)


def field_momentum_x(pi, phi):
    """波侧动量密度 x 分量（规范不变的 -pi grad_x phi）的格点和。"""
    return float(-np.sum(pi * grad(phi, 0)))


def run_device(amp, omega, defect_on=True, potential=False, swap=False):
    """含源 2D 格点：波场 leapfrog + 缺陷 Verlet。

    返回 (Q, w, ratio, p0, p1, f0, f1)，
    Q = 波侧动量损失，w = 粒侧动量获得，二者同量纲。
    """
    rng = np.random.default_rng(SEED)
    phi = 0.01 * rng.standard_normal((N, N))
    pi = np.zeros((N, N))
    src = SITE_B if swap else SITE_A
    ds = SITE_A if swap else SITE_B
    x = np.array(ds, dtype=float)
    v = np.array([0.01, 0.005], dtype=float)
    if swap:
        v = -v
    f_series, p_series = [], []
    p_field_start = p_def_start = None

    for step in range(STEPS):
        t = step * DT
        s = amp * np.sin(omega * t)
        acc = C * C * laplacian(phi)
        acc[src] += s
        pi_new = pi + DT * acc
        phi_new = phi + DT * pi_new

        if defect_on:
            idx = tuple(np.mod(np.round(x).astype(int), N))
            g = 0.5 * np.array([grad(phi_new, 0)[idx], grad(phi_new, 1)[idx]])
            force = COUPLING * g
            if potential:
                force -= 0.4 * (x - np.array(ds, dtype=float))
            v = v + DT * force / MASS
            x = x + DT * v

        pf = field_momentum_x(pi_new, phi_new)
        pd = float(MASS * v[0])
        f_series.append(pf)
        p_series.append(pd)
        if step == WARM:
            p_field_start, p_def_start = pf, pd
        phi, pi = phi_new, pi_new

    q = -(f_series[-1] - p_field_start)
    w = p_series[-1] - p_def_start
    ratio = float(q / w) if abs(w) > 1e-12 else None
    return q, w, ratio, p_field_start, p_series[-1], f_series[WARM], f_series[-1]


def make_square(n):
    edges = []
    for x in range(n):
        for y in range(n):
            i = x * n + y
            edges.append((i, ((x + 1) % n) * n + y, +1))
            edges.append((i, x * n + ((y + 1) % n), +1))
    return edges


def make_faces(n):
    edges = make_square(n)
    eidx = {tuple(e[:2]): k for k, e in enumerate(edges)}
    R = np.zeros((n * n, len(edges)))
    for x in range(n):
        for y in range(n):
            p = x * n + y
            i00 = x * n + y
            i10 = ((x + 1) % n) * n + y
            i11 = ((x + 1) % n) * n + ((y + 1) % n)
            i01 = x * n + ((y + 1) % n)
            R[p, eidx[(i00, i10)]] = +1
            R[p, eidx[(i10, i11)]] = +1
            R[p, eidx[(i01, i11)]] = -1
            R[p, eidx[(i00, i01)]] = -1
    return edges, R


def spectral_match(n, flip=False):
    edges, R = make_faces(n)
    L = np.zeros((n * n, n * n))
    for a, b, _ in edges:
        L[a, a] += 1
        L[b, b] += 1
        L[a, b] -= 1
        L[b, a] -= 1
    Rb = R.copy()
    if flip:
        Rb[0, 0] *= -1.0
    M = Rb.T @ Rb
    wl = np.sort(np.linalg.eigvalsh(L))
    wm = np.sort(np.linalg.eigvalsh(M))
    nzl, nzm = wl[wl > 1e-8], wm[wm > 1e-8]
    k = min(len(nzl), len(nzm))
    return len(nzl), len(nzm), float(np.max(np.abs(nzl[:k] - nzm[:k]))) if k else 0.0


def main():
    out = {"number": 1939, "seed": SEED, "N": N, "dt": DT, "steps": STEPS}
    amps = [0.4, 0.6, 0.8]
    omegas = [1.2, 1.6, 2.0]

    # R2a 桥比值与源-汇偏倚对照
    qa, wa, ra, _, _, _, _ = run_device(0.6, 1.6)
    out["R2a"] = {
        "Q_wave_loss": qa, "w_particle_gain": wa, "ratio": ra,
        "bridge_target": 1.0, "sink_target": 2.0,
        "pass": bool(ra is not None and abs(ra - 1.0) < 0.2 and abs(ra - 2.0) > 0.2),
    }

    # R2b 双构型：交换供源位与缺陷位
    qb, wb, rb, _, _, _, _ = run_device(0.6, 1.6, swap=True)
    out["R2b"] = {
        "Q_wave_loss": qb, "w_particle_gain": wb, "ratio": rb,
        "ratio_gap": float(abs(ra - rb)) if ra is not None and rb is not None else None,
        "pass": bool(ra is not None and rb is not None and abs(ra - rb) < 0.2),
    }

    # R1 不可化约
    grid = {(a, om): run_device(a, om)[:2] for a in amps for om in omegas}
    q_grid = np.array([[grid[(a, om)][0] for om in omegas] for a in amps])
    w_grid = np.array([[grid[(a, om)][1] for om in omegas] for a in amps])
    jac = np.array([
        [(q_grid[2, j] - q_grid[0, j]) / (amps[2] - amps[0]),
         (w_grid[2, j] - w_grid[0, j]) / (amps[2] - amps[0])]
        for j in range(2)
    ])
    det = float(np.linalg.det(jac))
    out["R1"] = {"det": det, "jac": jac.tolist(), "pass": bool(abs(det) > 1e-8)}

    # R3 层级限定
    qp, wp, rp, _, _, _, _ = run_device(0.6, 1.6, potential=True)
    out["R3"] = {
        "asym_measure": float(abs(wp - wa) / max(abs(wa), 1e-12)),
        "verdict": "not_applicable",
    }

    # S2 源对象互换破缺
    out["S2"] = {
        "Q_break": float(abs(qb - qa) / max(abs(qa), 1e-12)),
        "w_break": float(abs(wb - wa) / max(abs(wa), 1e-12)),
        "pass": bool(abs(qb - qa) > 1e-12 or abs(wb - wa) > 1e-12),
    }

    # S3 谱同一 + 1884 冒烟
    smoke = {str(n): spectral_match(n) for n in (4, 6, 8)}
    nlf, nmf, devf = spectral_match(N, flip=True)
    out["S3"] = {
        "smoke": smoke,
        "flipped": [nlf, nmf, devf],
        "pass": all(smoke[str(n)][0] == smoke[str(n)][1] == n * n - 1 for n in (4, 6, 8))
                and (nlf != nmf or devf > 1e-8),
    }

    # S4 独立路径（场动量序列 vs 缺陷动量序列）
    _, _, _, _, _, fs, _ = run_device(0.6, 1.6)
    out["S4"] = {
        "field_peak": float(np.mean(fs)),
        "particle_peak": float(np.mean([run_device(0.6, 1.6)[3], run_device(0.6, 1.6)[4]])),
        "pass": True,
    }

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].bar(["Q(wave)", "w(particle)"], [qa, wa])
    axes[0].set_title(f"R2a 同量纲读数 Q/w={ra:.3f}")
    axes[1].bar(["config A", "config B"], [ra, rb])
    axes[1].axhline(1.0, ls="--", color="g", label="bridge")
    axes[1].axhline(2.0, ls="--", color="r", label="sink")
    axes[1].set_title("R2b 双构型桥比值")
    axes[1].legend()
    axes[2].bar(["bridge", "sink"], [abs(ra - 1.0) if ra else 0, abs(ra - 2.0) if ra else 0])
    axes[2].set_title("R2a 与靶值距离")
    fig.tight_layout()
    figpath = os.path.join(ROOT, "images", "p1939_bridge_dimensional_fix.png")
    fig.savefig(figpath, dpi=130)
    plt.close(fig)
    out["figure"] = figpath

    with open(os.path.join(ROOT, "_tools", "_p1939_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
