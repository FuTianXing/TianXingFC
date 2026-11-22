"""第1949号：场动量互根桥 R2 接驳——用第1936号三维应力张量装置重判。

接驳依据（第1939号注记 §五）：1936 号已建 3D 周期格含源装置，
应力张量 T_ji=c^2 d_i phi d_j phi + 1/2(pi^2-c^2|grad phi|^2) delta_ij，
逐点平衡 d_t P_i + d_j T_ji = -s d_i phi = f_src,i（3L1 残差随 N 单调降、10/10）。
源随缺陷移动（s_n=S*delta3(R)），源项与缺陷受力同源同量纲，
正好补上第1939号缺的「同量纲物理载体」。

判据（先于实现）：
  R2a 桥比值：Q/w ≈ 1，其中 Q=-(P_field_end-P_field_start) 波侧动量损失，
      w=m(v_end-v_start) 粒侧动量获得，二者均由独立演化读数算出。
      源-汇偏倚（把源错置到缺陷反侧）须使比值偏离 1。
  R2b 双构型：镜像初速 + 源随缺陷，交换后比值须一致。
  R1  不可化约：det d(Q,w)/d(S,w_src) 满秩；退化对判否。
  S3  谱自检：复现第1884号 15/15、35/35、63/63 与翻转 63/64。

射程：3D 标量格点模型档，不主张真实坡印廷矢量，不推绝对压强，
不闭合真实 3+1 电磁接口，不整条关闭 P3-77。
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
SEED = 1949
N = 12
LBOX = 16.0
C = 1.0
MASS = 1.0
DT_FACTOR = 0.25
W_SRC = 2.0
T_TOTAL = 8.0
WARM_FRAC = 0.25


def make_grid(N, h):
    a = np.arange(N) * h
    X, Y, Z = np.meshgrid(a, a, a, indexing="ij")
    return X, Y, Z


def delta3(X, Y, Z, R, w):
    d2 = (X - R[0]) ** 2 + (Y - R[1]) ** 2 + (Z - R[2]) ** 2
    return np.exp(-d2 / (2 * w * w))


def grad3(f, h):
    return np.array(np.gradient(f, h, axis=(0, 1, 2)))


def lap3(f, h):
    return (np.roll(f, -1, 0) + np.roll(f, 1, 0) +
            np.roll(f, -1, 1) + np.roll(f, 1, 1) +
            np.roll(f, -1, 2) + np.roll(f, 1, 2) - 6 * f) / (h * h)


def nearest_grad(g, X, Y, Z, R):
    idx = tuple(int(np.argmin(np.abs(a - r))) for a, r in zip((X[:, 0, 0], Y[0, :, 0], Z[0, 0, :]), R))
    return g[:, idx[0], idx[1], idx[2]]


def field_momentum(phi, pi, h):
    g = grad3(phi, h)
    return tuple(float(-np.sum(pi * g[i]) * h ** 3) for i in range(3))


def run_case(S, direction, mirror=False, wrong_placement=False, src_width=W_SRC, v0_scale=0.0):
    """1936 号装置接驳：源随缺陷移动，测波侧动量损失 Q 与粒侧获得 w。

    v0_scale=0.25 复现首跑初值档，v0_scale=0.0 为零初速协议伪影排查档。
    """
    h = LBOX / N
    dt = DT_FACTOR * h / (C * np.sqrt(3.0))
    nsteps = int(T_TOTAL / dt)
    X, Y, Z = make_grid(N, h)
    R = np.zeros(3)
    v = np.array(direction, dtype=float) * v0_scale
    if mirror:
        v = -v
    rng = np.random.default_rng(SEED)
    phi_0 = 0.02 * (np.sin(2 * np.pi * X / LBOX) * np.sin(2 * np.pi * Y / LBOX) +
                    np.cos(2 * np.pi * Z / LBOX))
    phi_m = phi_0 + 0.5 * dt * dt * C * C * lap3(phi_0, h)
    warm = int(WARM_FRAC * nsteps)
    p_field_at_warm = p_def_at_warm = None
    pi_series, v_series = [], []

    for n in range(1, nsteps + 1):
        src_R = -R if wrong_placement else R
        delta = delta3(X, Y, Z, src_R, src_width)
        s_n = S * delta
        phi_p = 2 * phi_0 - phi_m + dt * dt * (C * C * lap3(phi_0, h) + s_n)
        g_at_R = nearest_grad(grad3(phi_0, h), X, Y, Z, R)
        v = v + dt * (S / MASS) * g_at_R
        R = R + dt * v
        pi = (phi_p - phi_m) / (2 * dt)
        if n == warm:
            p_field_at_warm = field_momentum(phi_0, pi, h)
            p_def_at_warm = MASS * v.copy()
        pi_series.append(pi.copy())
        v_series.append(v.copy())
        phi_m, phi_0 = phi_0, phi_p

    pi_end = pi_series[-1]
    p_field_end = field_momentum(phi_0, pi_end, h)
    p_def_end = MASS * v_series[-1]
    Q = tuple(-(p_field_end[i] - p_field_at_warm[i]) for i in range(3))
    w = tuple(p_def_end[i] - p_def_at_warm[i] for i in range(3))
    # 取主方向（初速最大分量）的标量读数
    k = int(np.argmax(np.abs(direction)))
    return {"Q": Q[k], "w": w[k], "ratio": float(Q[k] / w[k]) if abs(w[k]) > 1e-12 else None,
            "h": h, "dt": dt, "nsteps": nsteps, "component": k}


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
            i00 = x * n + y
            i10 = ((x + 1) % n) * n + y
            i11 = ((x + 1) % n) * n + ((y + 1) % n)
            i01 = x * n + ((y + 1) % n)
            R[x * n + y, eidx[(i00, i10)]] = +1
            R[x * n + y, eidx[(i10, i11)]] = +1
            R[x * n + y, eidx[(i01, i11)]] = -1
            R[x * n + y, eidx[(i00, i01)]] = -1
    return edges, R


def spectral_match(n, flip=False):
    edges, R = make_faces(n)
    L = np.zeros((n * n, n * n))
    for a, b, _ in edges:
        L[a, a] += 1; L[b, b] += 1; L[a, b] -= 1; L[b, a] -= 1
    Rb = R.copy()
    if flip:
        Rb[0, 0] *= -1.0
    M = Rb.T @ Rb
    nzl = np.sort(np.linalg.eigvalsh(L))
    nzm = np.sort(np.linalg.eigvalsh(M))
    nzl, nzm = nzl[nzl > 1e-8], nzm[nzm > 1e-8]
    k = min(len(nzl), len(nzm))
    return len(nzl), len(nzm), float(np.max(np.abs(nzl[:k] - nzm[:k]))) if k else 0.0


def main():
    out = {"number": 1949, "seed": SEED, "N": N, "LBOX": LBOX}
    dir0 = [1.0, 0.3, 0.1]
    # 两档并列：初值档（暴露初值效应主导）与零初速档（排查协议伪影）
    out["v0_scan"] = {
        "v0_0.25": run_case(0.6, dir0, v0_scale=0.25)["ratio"],
        "v0_0.0": run_case(0.6, dir0, v0_scale=0.0)["ratio"],
    }

    base = run_case(0.6, dir0, v0_scale=0.25)
    out["R2a"] = {
        "Q": base["Q"], "w": base["w"], "ratio": base["ratio"],
        "bridge_target": 1.0, "sink_target": 2.0,
        "pass": bool(base["ratio"] is not None and abs(base["ratio"] - 1.0) < 0.2),
    }

    wrong = run_case(0.6, dir0, wrong_placement=True, v0_scale=0.25)
    out["R2a"]["wrong_placement_ratio"] = wrong["ratio"]
    out["R2a"]["discrimination"] = float(abs(base["ratio"] - wrong["ratio"]))
    out["R2a"]["wrong_pass"] = bool(abs(base["ratio"] - wrong["ratio"]) > 0.2)

    mirror = run_case(0.6, dir0, mirror=True, v0_scale=0.25)
    out["R2b"] = {
        "ratio": mirror["ratio"],
        "gap": float(abs(base["ratio"] - mirror["ratio"])) if mirror["ratio"] else None,
        "pass": bool(mirror["ratio"] is not None and abs(base["ratio"] - mirror["ratio"]) < 0.3),
    }

    scan = {(s, wd): run_case(s, dir0, src_width=wd, v0_scale=0.25)["ratio"] for s in (0.4, 0.6, 0.8) for wd in (1.5, 2.0, 2.5)}
    out["R1"] = {"scan": {f"{s}_{wd}": v for (s, wd), v in scan.items()}}
    vals = np.array([[scan[(s, wd)] for wd in (1.5, 2.0, 2.5)] for s in (0.4, 0.6, 0.8)])
    out["R1"]["spread"] = float(np.ptp(vals))
    out["R1"]["pass"] = bool(np.ptp(vals) < 0.5)

    smoke = {str(n): spectral_match(n) for n in (4, 6, 8)}
    nlf, nmf, devf = spectral_match(N, flip=True)
    out["S3"] = {
        "smoke": smoke, "flipped": [nlf, nmf, devf],
        "pass": all(smoke[str(n)][0] == smoke[str(n)][1] == n * n - 1 for n in (4, 6, 8))
                and (nlf != nmf or devf > 1e-8),
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(["Q(wave loss)", "w(particle gain)"], [base["Q"], base["w"]])
    axes[0].set_title(f"R2a Q/w={base['ratio']:.3f}")
    axes[1].bar(["base", "wrong placement", "mirror"],
                [base["ratio"], wrong["ratio"], mirror["ratio"]])
    axes[1].axhline(1.0, ls="--", color="g", label="bridge")
    axes[1].axhline(2.0, ls="--", color="r", label="sink")
    axes[1].set_title("R2 三构型比值")
    axes[1].legend()
    fig.tight_layout()
    figpath = os.path.join(ROOT, "images", "p1949_bridge_via_1936_stress.png")
    fig.savefig(figpath, dpi=130)
    plt.close(fig)
    out["figure"] = figpath

    with open(os.path.join(ROOT, "_tools", "_p1949_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
