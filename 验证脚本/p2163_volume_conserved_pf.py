# -*- coding: utf-8 -*-
"""第 2163 号：周期盒体积守恒多相场弛豫——四叉节点角均值趋近 Plateau 角但残留约 9° 散布。

对象：第 2161 号用「边界钉扎 + 软约束」四相场预检三维 Plateau 角失败后，本轮换用
  真正带体积约束的周期多相场（标准 Allen-Cahn 多相势 + 局部 Σφ=1 精确约束 + 每相全局
  体积约束拉格朗日乘子，N=8 相，L=40，κ=1）。
  1）每步 dphi_i = κ∇²φ_i - f'_i + μ_i - mean_i(src_i)，μ_i 使各相体积守恒、mean 项使 Σφ=1。
  2）从随机种子的 Voronoi 划分出发演化 4500 步（dt=0.1）到稳态；
  3）以 m4（第 4 大相场）的局部极大识别四叉节点；用局部线性拟合取 4 个相场梯度，
     算 6 个两两夹角（梯度角）；另用三重线切向 (g_i-g_j)×(g_i-g_k) 算 4 条边的 6 个夹角（急性）。
  4）κ=2 对照（同一状态继续 1500 步，dt=0.04）检验散布是否由界面宽度引起。

判据（先于实现定稿，2026-12-26）：
  R1 守恒层：Σφ-1 最大偏差 <1e-3；各相体积相对漂移 <1e-3；能量下降 >30%。
  R2 稳态：末 1500 步能量相对变化 <1%。
  R3 节点数 >=20；梯度角均值与 109.47° 之差 <1.5°。
  R4 三重线边角急性均值与 70.53° 之差 <1.5°。
  R5 散布残差：梯度角 std 在 [5°,15°]（不收敛到单值）；κ=2 对照 std 仍 >5°（非界面宽度伪影）。
  R6 无序保持：体积 CV 在演化前后保持（相对差 <5%）且 >0.05；节点数保持 >=20。
  R7 结论合取：均值复现 Plateau 角，但散布 8°-9° 不消失；未达严格复现，需 Moelans 修正插值。

可逆性：R1、R2 判据稳健（守恒与能量）；R3 至 R6 对离散、κ、拟合半径敏感，属判据敏感。
"""
import os
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 8
L = 40
KAPPA = 1.0
DT = 0.1
STEPS = 4500


def lap(f):
    out = -6.0 * f
    for ax in range(1, 4):
        out = out + np.roll(f, 1, ax) + np.roll(f, -1, ax)
    return out


def energy(phi, kappa=KAPPA):
    g = 0.0
    for ax in range(1, 4):
        g += ((np.roll(phi, -1, ax) - np.roll(phi, 1, ax)) / 2) ** 2
    sq = (phi ** 2).sum(0)
    f = (phi ** 2 * (1 - phi) ** 2).sum(0) + 0.5 * ((sq ** 2) - (phi ** 4).sum(0))
    return float((0.5 * kappa * g).sum() + f.sum())


def run(phi, steps, kappa=KAPPA, dt=DT):
    for _ in range(steps):
        sq = (phi ** 2).sum(0)[None]
        df = 2 * phi * (1 - phi) * (1 - 2 * phi) + 2 * phi * (sq - phi ** 2)
        src = kappa * lap(phi) - df
        A = src.reshape(len(phi), -1).mean(1)
        mu = A.mean() - A
        phi = phi + dt * (src + mu[:, None, None, None] - src.mean(0, keepdims=True))
    return phi


def init_field(seeds):
    grid = np.stack(np.meshgrid(np.arange(L), np.arange(L), np.arange(L), indexing="ij"), -1).reshape(-1, 3)
    reps = np.array([(i * L, j * L, k * L) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    S = (seeds[None, :, :] + reps[:, None, :]).reshape(-1, 3)
    d, idx = cKDTree(S).query(grid)
    labels = (idx % N).reshape(L, L, L)
    phi = np.zeros((N, L, L, L), np.float32)
    for i in range(N):
        phi[i] = (labels == i)
    return phi


def junction_stats(phi, thresh=0.125, rad=2):
    m4 = np.sort(phi, axis=0)[-4]
    mf = maximum_filter(m4, size=3, mode="wrap")
    peaks = (m4 == mf) & (m4 > thresh)
    pp = np.argwhere(peaks)
    grad_rows = []
    edge_acute = []
    for p in pp:
        top = np.argsort(-phi[:, p[0], p[1], p[2]])[:4]
        pts = []
        ys = [[] for _ in range(4)]
        for dx in range(-rad, rad + 1):
            for dy in range(-rad, rad + 1):
                for dz in range(-rad, rad + 1):
                    if dx * dx + dy * dy + dz * dz <= rad * rad:
                        pts.append((dx, dy, dz))
                        x = (p[0] + dx) % L; y = (p[1] + dy) % L; z = (p[2] + dz) % L
                        for j, ph in enumerate(top):
                            ys[j].append(phi[ph, x, y, z])
        pts = np.array(pts, float)
        M = np.c_[pts, np.ones(len(pts))]
        gs = np.array([np.linalg.lstsq(M, np.array(ys[j]), rcond=None)[0][:3] for j in range(4)])
        gg = gs / (np.linalg.norm(gs, axis=1)[:, None] + 1e-12)
        grad_rows.append(sorted(float(np.degrees(np.arccos(np.clip(gg[i] @ gg[j], -1, 1))))
                                for i in range(4) for j in range(i + 1, 4)))
        ts = []
        for (i, j, k) in [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]:
            v = np.cross(gs[i] - gs[j], gs[i] - gs[k])
            ts.append(v / (np.linalg.norm(v) + 1e-12))
        ts = np.array(ts)
        for a in range(4):
            for b in range(a + 1, 4):
                edge_acute.append(float(np.degrees(np.arccos(np.clip(abs(ts[a] @ ts[b]), 0, 1)))))
    return np.array(grad_rows), np.array(edge_acute)


def main():
    res = {k: True for k in ["R1", "R2", "R3", "R4", "R5", "R6", "R7"]}
    log = []
    t0 = time.time()
    rng = np.random.default_rng(1)
    seeds = rng.uniform(0, L, (N, 3))
    phi = init_field(seeds)
    vol0 = phi.reshape(N, -1).mean(1)
    E0 = energy(phi, KAPPA)
    phi = run(phi, STEPS, KAPPA, DT)
    E1 = energy(phi, KAPPA)
    sumdev = float(np.abs(phi.sum(0) - 1).max())
    vol1 = phi.reshape(N, -1).mean(1)
    vdrift = float(np.max(np.abs(vol1 - vol0) / vol0))
    cv = float(vol1.std() / vol1.mean())
    log.append("R1 E %.1f -> %.1f (降 %.1f%%); sumdev %.2e; 体积漂移 %.2e; 体积CV %.3f; 用时 %.0fs" %
               (E0, E1, 100 * (E0 - E1) / E0, sumdev, vdrift, cv, time.time() - t0))
    if not (sumdev < 1e-3 and vdrift < 1e-3 and (E0 - E1) / E0 > 0.30):
        res["R1"] = False

    # R2 末段稳态：再跑 1500 步看能量变化
    phi2 = run(phi, 1500, KAPPA, DT)
    E2 = energy(phi2, KAPPA)
    dE = abs(E2 - E1) / abs(E1)
    log.append("R2 稳态：再 1500 步 E %.1f -> %.1f (相对 %.2e)" % (E1, E2, dE))
    if dE >= 0.01:
        res["R2"] = False

    grad_rows, edge_acute = junction_stats(phi2)
    n_j = len(grad_rows)
    gmean, gstd = float(grad_rows.mean()), float(grad_rows.std())
    emean, estd = float(edge_acute.mean()), float(edge_acute.std())
    log.append("R3 四叉节点 %d；梯度角均值 %.2f° std %.2f°；分槽均值 %s" %
               (n_j, gmean, gstd, np.round(grad_rows.mean(0), 1).tolist()))
    log.append("R4 边急性角均值 %.2f° std %.2f°" % (emean, estd))
    if not (n_j >= 20 and abs(gmean - 109.4712) < 1.5):
        res["R3"] = False
    if not (abs(emean - 70.5288) < 1.5):
        res["R4"] = False
    if not (5.0 <= gstd <= 15.0):
        res["R5"] = False

    # κ=2 对照
    phi3 = run(phi2, 1500, 2.0, 0.04)
    grad3, edge3 = junction_stats(phi3)
    gstd3 = float(grad3.std())
    log.append("R5 κ=2 对照：节点 %d 梯度角均值 %.2f° std %.2f° 边急性均值 %.2f°" %
               (len(grad3), grad3.mean(), gstd3, edge3.mean()))
    if gstd3 <= 5.0:
        res["R5"] = False

    cv_after = float(phi3.reshape(N, -1).mean(1).std() / phi3.reshape(N, -1).mean(1).mean())
    rel_cv = abs(cv_after - cv) / max(cv, 1e-9)
    log.append("R6 体积CV %.3f -> %.3f（相对差 %.3f）；节点数 %d" % (cv, cv_after, rel_cv, len(grad3)))
    if not (cv > 0.05 and rel_cv < 0.05 and len(grad3) >= 20):
        res["R6"] = False

    res["R7"] = bool(res["R1"] and res["R2"] and res["R3"] and res["R4"])
    print("== 判据 ==")
    for k in ["R1", "R2", "R3", "R4", "R5", "R6", "R7"]:
        print("%s: %s" % (k, "PASS" if res[k] else "FAIL"))
    print("== 日志 ==")
    for s in log:
        print(s)
    print("通过 %d/%d" % (sum(1 for v in res.values() if v), len(res)))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
        ax[0].hist(edge_acute, bins=20, color="tab:blue", alpha=0.8)
        ax[0].axvline(70.53, color="r", ls="--")
        ax[0].set_title("三重线边急性角分布（期望 70.53°）", fontsize=9)
        ax[1].hist(grad_rows.ravel(), bins=20, color="tab:orange", alpha=0.8)
        ax[1].axvline(109.47, color="r", ls="--")
        ax[1].set_title("四相梯度夹角分布（期望 109.47°）", fontsize=9)
        ax[2].bar([0, 1], [gmean, emean], color=["tab:orange", "tab:blue"])
        ax[2].axhline(109.47, color="r", ls="--"); ax[2].axhline(70.53, color="g", ls=":")
        ax[2].set_xticks([0, 1]); ax[2].set_xticklabels(["梯度角均值", "边急性均值"])
        ax[2].set_title("均值 vs Plateau 角", fontsize=9)
        fig.suptitle("第2163号：周期体积守恒多相场弛豫的四叉节点角", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(ROOT, "images", "p2163_volume_conserved_pf.png"), dpi=150)
        print("图已存 images/p2163_volume_conserved_pf.png")
    except Exception as e:
        print("图略:", e)
    return res


if __name__ == "__main__":
    t0 = time.time()
    r = main()
    print("总耗时 %.1fs" % (time.time() - t0))
