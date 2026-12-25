# -*- coding: utf-8 -*-
"""第 2152 号：广义节点配位与凝固波前网络几何——单型周期等价是否自然。

对象：第 2151 号的节点模型只取三叉等边节点（二维截面、三核叠加）。本轮做两件事。
  其一，把节点配位从 3 扩到 4/5/6（Burgers 标量和为零），检验「一般几何噪声远高于
  观测界、仅对称等价零分散」是否只是三叉假设的产物。
  其二，用二维 Voronoi/成核几何模拟凝固波前接缝的三重结网络：周期三角成核给
  120° 规则节点，泊松随机成核给角度散布的节点；用取向平均后的 beta 读位点分散，
  判断「原初网络是否天然单型周期等价」。

模型沿用第 2151 号（与 2026-09-06 位错核心弱化一致）：
  螺型位错位移场 u=sum b_k theta_k/(2*pi)，键耦合 J_eff/J=cos(2*pi*du)；
  节点 beta=1-核心圆盘平均 J_eff/J（R=3，圆盘 52 条键）；质量映射
  m(beta)=sqrt(1-beta)*m，Delta_disp=range(sqrt(1-beta_i))/mean(sqrt(1-beta_i))。
  对 Voronoi 顶点，按三条脊边方向放置三个核心（a=1），并对全局取向 12 档与
  Burgers 标签 3 个排列取平均，以剔除方格点取向假象、只留节点形状效应。

判据（先于实现定稿，2026-12-26）：
  G1 冒烟复现第 2151 号：单核 mean=0.844/RMS=0.906/n=52；三叉 (1,1,-2) beta=0.353083。
  G2 广义配位存在性：n=4/5/6 规则节点（Burgers 和零）beta 落入 0.1 至 0.8 且强于单核。
  G3 广义几何噪声：n=3/4/5/6 各 8 档（角 ±15°、尺度 ±10%）的 Delta_disp 均 >1e-2。
  G4 配位混合：n=3 至 6 规则+扰动合计的 beta 跨度 >0.1、Delta_disp >0.1。
  G5 周期成核（规则波前）：三角成核 Voronoi 内顶点角偏差 <1e-12 rad，
     取向平均 beta 的分散 <1e-10（严格对称等价）。
  G6 随机成核（泊松波前）：内顶点角偏差标准差 >10°，取向平均 beta 的
     Delta_disp >1e-2，且高出观测界 >5 个数量级。
  G7 结论判据：G5 零分散与 G6 大分散同时成立（单型周期等价是特殊条件、非自然）。
判据方向：G3、G4、G6 为反证型（通过表示一般几何给大分散）；G5 为充分条件（周期给零）。
可逆性：G1、G5 判据稳健（冒烟/对称恒真）；G2、G3、G4、G6 依赖二维截面代理、
R=3 与 Voronoi 成核模型，判据敏感。
"""
import os
import numpy as np
from scipy.spatial import Voronoi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 81
C = 40
R_CORE = 3.0
OBS = 1e-8


def node_stats(angles_deg, betas, a=1.0, R=R_CORE, Nn=N, center=(C, C)):
    xs = np.arange(Nn) - center[0]
    ys = np.arange(Nn) - center[1]
    X, Y = np.meshgrid(xs, ys)
    u = np.zeros_like(X, dtype=float)
    for ang, b in zip(angles_deg, betas):
        p = np.deg2rad(ang)
        x0, y0 = a * np.cos(p), a * np.sin(p)
        u += b * np.arctan2(Y - y0, X - x0) / (2.0 * np.pi)
    Jx = np.cos(2.0 * np.pi * np.diff(u, axis=1))
    Jy = np.cos(2.0 * np.pi * np.diff(u, axis=0))
    Xm, Ym = np.meshgrid(xs[:-1] + 0.5, ys)
    Xm2, Ym2 = np.meshgrid(xs, ys[:-1] + 0.5)
    vals = np.concatenate([Jx[(Xm ** 2 + Ym ** 2) <= R ** 2],
                           Jy[(Xm2 ** 2 + Ym2 ** 2) <= R ** 2]])
    return vals.mean(), np.sqrt(np.mean(vals ** 2)), len(vals)


def beta_node(angles_deg, betas, a=1.0, R=R_CORE):
    m, _, _ = node_stats(angles_deg, betas, a=a, R=R)
    return 1.0 - m


def delta_disp(betas):
    s = np.sqrt(1.0 - np.asarray(betas, dtype=float))
    return (s.max() - s.min()) / s.mean()


def voronoi_vertices(seeds, box):
    vor = Voronoi(seeds)
    verts = vor.vertices
    adj = {i: set() for i in range(len(verts))}
    for rv in vor.ridge_vertices:
        if len(rv) == 2 and rv[0] >= 0 and rv[1] >= 0:
            adj[rv[0]].add(rv[1])
            adj[rv[1]].add(rv[0])
    out = []
    for i, v in enumerate(verts):
        if not (box[0] < v[0] < box[1] and box[2] < v[1] < box[3]):
            continue
        nb = list(adj[i])
        if len(nb) != 3:
            continue
        angs = np.sort(np.mod([np.arctan2(vor.vertices[j][1] - v[1],
                                          vor.vertices[j][0] - v[0]) for j in nb],
                              2 * np.pi))
        gaps = np.diff(np.r_[angs, angs[0] + 2 * np.pi])
        out.append((v, gaps))
    return out


def beta_orientation_avg(gaps_rad, a=1.0, R=R_CORE, ntheta=12):
    g = np.rad2deg(gaps_rad)
    phi = np.array([0.0, g[0], g[0] + g[1]])
    vals = []
    for b in [(1, 1, -2), (1, -2, 1), (-2, 1, 1)]:
        for k in range(ntheta):
            th = 360.0 * k / ntheta
            vals.append(beta_node(phi + th, b, a=a, R=R))
    return float(np.mean(vals))


def main():
    res = {k: True for k in ["G1", "G2", "G3", "G4", "G5", "G6", "G7"]}
    log = []

    # ---------- G1 冒烟复现 ----------
    m1, rms1, n1 = node_stats([0.0], [1.0], a=0.0)   # 单核在原点（a=0 不移动核心）
    b3 = beta_node([0.0, 120.0, 240.0], [1, 1, -2])
    log.append("G1 单核 mean=%.5f rms=%.5f n=%d; 三叉 beta=%.6f" % (m1, rms1, n1, b3))
    if abs(m1 - 0.844) > 0.005 or abs(rms1 - 0.906) > 0.005 or n1 != 52 \
            or abs(b3 - 0.353083) > 1e-5:
        res["G1"] = False
    beta_single = 1.0 - m1

    # ---------- G2 广义配位存在性 ----------
    reg = {
        4: ([0, 90, 180, 270], (1, 1, -1, -1)),
        5: ([0, 72, 144, 216, 288], (1, 1, 1, -1, -2)),
        6: ([0, 60, 120, 180, 240, 300], (1, 1, 1, -1, -1, -1)),
    }
    reg_betas = {3: b3}
    for n, (angs, bs) in reg.items():
        if sum(bs) != 0:
            res["G2"] = False
        bb = beta_node(angs, bs)
        reg_betas[n] = bb
        log.append("G2 n=%d b=%s beta=%.6f" % (n, bs, bb))
        if not (0.1 < bb < 0.8 and bb > beta_single):
            res["G2"] = False

    # ---------- G3 广义几何噪声 ----------
    rng = np.random.default_rng(20261226)
    pert_betas = {}
    for n, (angs0, bs) in [(3, ([0, 120, 240], (1, 1, -2)))] + list(reg.items()):
        base = np.arange(n) * 360.0 / n
        vals = []
        for k in range(8):
            ang = base + rng.uniform(-15.0, 15.0, n)
            aa = 1.0 + rng.uniform(-0.10, 0.10)
            vals.append(beta_node(ang, bs, a=aa))
        pert_betas[n] = np.array(vals)
        dd = delta_disp(vals)
        log.append("G3 n=%d 扰动 beta=[%.4f,%.4f] Delta_disp=%.4e"
                   % (n, min(vals), max(vals), dd))
        if dd <= 1e-2:
            res["G3"] = False

    # ---------- G4 配位混合 ----------
    all_b = np.concatenate([np.array([reg_betas[n]] * 8) for n in (3, 4, 5, 6)] +
                           [pert_betas[n] for n in (3, 4, 5, 6)])
    dd4 = delta_disp(all_b)
    log.append("G4 混合 n=3..6 beta=[%.4f,%.4f] std=%.4f Delta_disp=%.4e"
               % (all_b.min(), all_b.max(), all_b.std(), dd4))
    if (all_b.max() - all_b.min()) <= 0.1 or dd4 <= 0.1:
        res["G4"] = False

    # ---------- G5 周期成核（规则波前） ----------
    pts = []
    for j in range(10):
        for i in range(10):
            pts.append((i + 0.5 * j, j * np.sqrt(3) / 2.0))
    vreg = voronoi_vertices(np.array(pts), (2.0, 8.0, 2.0, 7.0))
    gaps_reg = np.array([g for _, g in vreg])
    ang_dev_reg = np.abs(gaps_reg - 2 * np.pi / 3).max()
    beta_reg = [beta_orientation_avg(g) for _, g in vreg[:12]]
    spread5 = delta_disp(beta_reg) if (max(beta_reg) - min(beta_reg)) > 0 else 0.0
    log.append("G5 周期 n=%d 角偏差max=%.2e rad beta=%.5f spread=%.2e"
               % (len(vreg), ang_dev_reg, beta_reg[0], spread5))
    if ang_dev_reg > 1e-12 or (max(beta_reg) - min(beta_reg)) > 1e-10:
        res["G5"] = False

    # ---------- G6 随机成核（泊松波前） ----------
    rng2 = np.random.default_rng(1)
    pts_r = rng2.uniform(0, 100, size=(140, 2))
    vrand = voronoi_vertices(pts_r, (15.0, 85.0, 15.0, 85.0))
    gaps_r = np.array([g for _, g in vrand])
    ang_dev = np.degrees(gaps_r - 2 * np.pi / 3)
    ang_std = ang_dev.std()
    beta_r = np.array([beta_orientation_avg(g) for _, g in vrand[:40]])
    dd6 = delta_disp(beta_r)
    log.append("G6 随机 n=%d 角偏差std=%.2f deg beta=[%.5f,%.5f] std=%.2e Delta_disp=%.4e (高出 %.1f 个数量级)"
               % (len(vrand), ang_std, beta_r.min(), beta_r.max(), beta_r.std(), dd6,
                  np.log10(dd6 / OBS)))
    if ang_std <= 10.0 or dd6 <= 1e-2 or dd6 / OBS <= 1e5:
        res["G6"] = False

    # ---------- G7 结论判据 ----------
    g7 = (res["G5"] and res["G6"] and res["G3"])
    res["G7"] = g7
    log.append("G7 周期零分散且随机大分散：%s" % ("PASS" if g7 else "FAIL"))

    # ---------- 汇总 ----------
    print("== 第 2152 号 广义节点配位与凝固波前网络几何 ==")
    for ln in log:
        print(ln)
    print("== 判据汇总 ==")
    for k in ["G1", "G2", "G3", "G4", "G5", "G6", "G7"]:
        print("%s: %s" % (k, "PASS" if res[k] else "FAIL"))
    print("通过 %d/%d" % (sum(res.values()), len(res)))

    # ---------- 出图 ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    ns = [3, 4, 5, 6]
    ax[0].plot(ns, [reg_betas[n] for n in ns], "ko-", label="规则节点")
    ax[0].axhline(beta_single, color="gray", ls=":", label="单核 %.3f" % beta_single)
    ax[0].set_xlabel("节点配位数 n")
    ax[0].set_ylabel(r"核心削弱 $\beta_{\rm node}$")
    ax[0].set_title("n=3 至 6：规则节点都有核心弱化")
    ax[0].legend(fontsize=7)

    for n in ns:
        x = np.full(len(pert_betas[n]), n) + rng.uniform(-0.12, 0.12, len(pert_betas[n]))
        ax[1].plot(x, pert_betas[n], "o", label="n=%d" % n)
    ax[1].set_xlabel("节点配位数 n")
    ax[1].set_ylabel(r"扰动节点 $\beta_{\rm node}$")
    ax[1].set_title("角 ±15°、尺度 ±10%：散布跨 0.1 至 0.5")
    ax[1].legend(fontsize=7)

    ax[2].plot(np.arange(len(beta_r)), np.sort(beta_r), "o", ms=4, label="泊松成核节点")
    ax[2].axhline(beta_reg[0], color="r", ls="--", lw=1, label="周期成核值")
    ax[2].set_xlabel("节点排序")
    ax[2].set_ylabel(r"取向平均 $\beta_{\rm node}$")
    ax[2].set_title("随机成核：Δdisp=%.3f（周期成核 0）" % dd6)
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "images", "p2152_general_node_front.png"), dpi=150)
    print("图已存 images/p2152_general_node_front.png")
    return res


if __name__ == "__main__":
    main()
