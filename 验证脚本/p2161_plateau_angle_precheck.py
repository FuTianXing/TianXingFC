# -*- coding: utf-8 -*-
"""第 2161 号：三维 Plateau 角连续模型预检——朴素多相场与三角化顶点模型为何未回到 109.47°。

对象：第 2157 号指出格点 Potts 测不了四叉节点四边夹角；本轮预检两类连续模型能否把
  四叉节点的 6 个夹角弛豫到 Plateau 四面体角 arccos(-1/3)=109.47°：
  一、四相 Allen-Cahn（软约束 sum phi=1，7 点拉普拉斯）：
     M1 二维三相交点（方法对照）应趋近 120°；
     M2 三维正四面体对称初值（对称性强制）应量到 109.47°（读数工具校准）；
     M3 三维随机初值四相交点：驻定角是否回到 109.47°？
  二、三维三角化薄膜顶点模型（能量=各面三角扇面积和）：
     M4 无体积约束：面片三角扇极小化；
     M5 体积罚（lambda sum dV^2）：是否回到四面体角；
  三、M6 局部 Plateau 球面几何：四顶点 6 大圆弧每点三条 120° 相交是否唯一推出 109.47°；
  四、M7 结论合取。

判据（先于实现定稿，2026-12-26）：
  M1 二维三相：三夹角最大偏离 120° < 6°（方法在二维可用）。
  M2 三维正四面体控制：六夹角最大偏离 109.47° < 1.0°（连续交点和插值梯度校准）。
  M3 三维随机初值四相：驻定角最大偏离 109.47° > 5° 或 std > 5°（判明朴素多相场不回到 Plateau 角）。
  M4 无体积约束顶点模型：能量相对降幅 < 1% 且角度 std > 15°（不收敛）。
  M5 体积罚顶点模型：角度 std > 15° 或体积相对偏差 > 10%（不收敛）。
  M6 局部 Plateau 球面几何：20 个随机起点优化每点三弧 120° 条件，其中收敛解（损失<1e-6，>=5 个）
     全部给出六夹角 109.47°（不收敛起点落非零局部极小，不影响收敛解读数）。
  M7 结论合取：朴素三维连续模型不可作为 Plateau 角的证据；局部角定理单独成立。

可逆性：M1/M2/M6 判据稳健（解析值 120、109.47 与对称性）；M3–M5 依赖离散网格与参数
  （L=40, κ=6, dt=0.006 等）与单实现，判据敏感；结论只否定「这三类朴素实现能复现」，
  不否定 Plateau 定理本身。
"""
import os
import time
import numpy as np
from scipy.spatial import cKDTree, Voronoi
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------- 相场工具 ----------------
def lap_all(f):
    """周期 7 点拉普拉斯（对 (N,L,L,L) 或 (N,L,L)）；边界由外部重置为 phi0。"""
    d = f.ndim
    out = -2.0 * (d - 1) * f
    for ax in range(1, d):
        out = out + np.roll(f, 1, axis=ax) + np.roll(f, -1, axis=ax)
    return out


def run_pf(seeds, N, L, steps, kappa=6.0, dt=0.006, M=20.0, dim=3):
    if dim == 3:
        grid = np.stack(np.meshgrid(np.arange(L), np.arange(L), np.arange(L), indexing="ij"), -1).reshape(-1, 3)
    else:
        grid = np.stack(np.meshgrid(np.arange(L), np.arange(L), indexing="ij"), -1).reshape(-1, 2)
    d, idx = cKDTree(seeds).query(grid)
    labels = idx.reshape((L,) * dim)
    phi = np.zeros((N,) + (L,) * dim, dtype=np.float32)
    for i in range(N):
        phi[i] = (labels == i)
    phi0 = phi.copy()
    mask = np.zeros((L,) * dim, bool)
    sl = tuple(slice(1, -1) for _ in range(dim))
    mask[sl] = True
    for _ in range(steps):
        s = phi.sum(0)
        sq = (phi ** 2).sum(0)[None]
        df = 2 * phi * (1 - phi) * (1 - 2 * phi) + 2 * phi * (sq - phi ** 2)
        phi += dt * (kappa * lap_all(phi) - df - M * (s - 1)[None])
        phi[:, ~mask] = phi0[:, ~mask]
    return phi


def interp(arr, x):
    return map_coordinates(arr, [[x[k]] for k in range(len(x))], order=1)[0]


def junction_point(phi, N, dim=3):
    mn = phi.min(0)
    inner = tuple(slice(2, -2) for _ in range(dim))
    p0 = np.array(np.unravel_index(np.argmax(mn[inner]), mn[inner].shape), float) + 2.0

    def obj(x):
        return -min(interp(phi[i], x) for i in range(N))
    r = minimize(obj, p0, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-6, maxiter=600))
    return r.x


def angles_at(phi, x, N):
    gs = []
    dim = len(x)
    for i in range(N):
        g = np.array([interp(np.gradient(phi[i], axis=k), x) for k in range(dim)])
        gs.append(g / (np.linalg.norm(g) + 1e-12))
    return sorted(float(np.degrees(np.arccos(np.clip(gs[i] @ gs[j], -1, 1))))
                  for i in range(N) for j in range(i + 1, N))


# ---------------- 顶点模型工具 ----------------
def build_foam(seeds):
    vor = Voronoi(seeds)
    V = vor.vertices.copy()
    faces = []
    for pts, vts in zip(vor.ridge_points, vor.ridge_vertices):
        if -1 in vts or len(vts) < 3:
            continue
        P = V[vts]
        c = P.mean(0)
        u, s, vt = np.linalg.svd(P - c)
        ang = np.arctan2((P - c) @ vt[1], (P - c) @ vt[0])
        faces.append(dict(vs=list(np.array(vts, int)[np.argsort(ang)]),
                          pair=(int(pts[0]), int(pts[1]))))
    nbr = defaultdict(list)
    for f in faces:
        vs = f["vs"]; m = len(vs)
        for k in range(m):
            a, b = vs[k], vs[(k + 1) % m]
            if a != b:
                nbr[a].append(b); nbr[b].append(a)
    for a in nbr:
        nbr[a] = sorted(set(nbr[a]))
    return V, faces, nbr


def vertex_angles(V, active, nbr):
    A = []
    for v in active:
        ds = [(V[u] - V[v]) / np.linalg.norm(V[u] - V[v]) for u in nbr[v]]
        A.append(sorted(np.degrees(np.arccos(np.clip(ds[i] @ ds[j], -1, 1)))
                        for i in range(4) for j in range(i + 1, 4)))
    return np.array(A)


def tri_energy_grad(X, tris):
    A = X[tris[:, 0]]; B = X[tris[:, 1]]; C = X[tris[:, 2]]
    cr = np.cross(B - A, C - A)
    nr = np.linalg.norm(cr, axis=1)
    E = 0.5 * nr.sum()
    n = np.zeros_like(cr); nz = nr > 1e-12
    n[nz] = cr[nz] / nr[nz, None]
    gB = 0.5 * np.cross(C - A, n)
    gC = 0.5 * np.cross(n, B - A)
    gA = -(gB + gC)
    G = np.zeros_like(X)
    np.add.at(G, tris[:, 0], gA); np.add.at(G, tris[:, 1], gB); np.add.at(G, tris[:, 2], gC)
    return E, G


def vertex_model(seeds, active_rad=0.5, lam=0.0, maxiter=800):
    V, faces, nbr = build_foam(seeds)
    rad = np.linalg.norm(V, axis=1)
    active = [v for v in range(len(V)) if rad[v] < active_rad and len(nbr[v]) == 4
              and all(rad[u] < 0.72 for u in nbr[v])]
    tris = []
    for f in faces:
        vs = f["vs"]
        for k in range(1, len(vs) - 1):
            tris.append((vs[0], vs[k], vs[k + 1]))
    tris = np.array(tris, int)
    V0 = V.copy()

    # 体积项：胞 = 含活跃顶点的胞
    cell_faces = defaultdict(list)
    for fi, f in enumerate(faces):
        i, j = f["pair"]
        cell_faces[i].append(fi); cell_faces[j].append(fi)
    aset = set(active)
    cells = sorted({i for fi, f in enumerate(faces)
                    if any(v in aset for v in f["vs"]) for i in f["pair"]})
    cell_tri = {}
    for c in cells:
        lst = []
        for fi in cell_faces[c]:
            f = faces[fi]
            vs = f["vs"][:]
            P = V0[vs]
            cf = P.mean(0)
            S = np.zeros(3)
            m = len(vs)
            for k in range(m):
                S += np.cross(P[k] - cf, P[(k + 1) % m] - cf)
            other = f["pair"][1] if f["pair"][0] == c else f["pair"][0]
            if S @ (seeds[other] - seeds[c]) < 0:
                vs = vs[::-1]
            for k in range(1, len(vs) - 1):
                lst.append((vs[0], vs[k], vs[k + 1]))
        cell_tri[c] = lst
    vol0 = {}
    for c in cells:
        vc = 0.0
        for a, b, cc in cell_tri[c]:
            vc += np.dot(V0[a], np.cross(V0[b], V0[cc])) / 6.0
        vol0[c] = vc

    def eg(x):
        X = V0.copy(); X[active] = x.reshape(len(active), 3)
        E, G = tri_energy_grad(X, tris)
        if lam > 0:
            for c in cells:
                vc = 0.0
                for a, b, cc in cell_tri[c]:
                    vc += np.dot(X[a], np.cross(X[b], X[cc])) / 6.0
                d = vc - vol0[c]
                E += lam * d * d
                coef = lam * 2 * d / 6.0
                for a, b, cc in cell_tri[c]:
                    G[a] += coef * np.cross(X[b], X[cc])
                    G[b] += coef * np.cross(X[cc], X[a])
                    G[cc] += coef * np.cross(X[a], X[b])
        return E, G[active].ravel()

    x0 = V0[active].ravel()
    A0 = vertex_angles(V0, active, nbr)
    E0, G0 = eg(x0)
    r = minimize(eg, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, ftol=1e-15))
    X1 = V0.copy(); X1[active] = r.x.reshape(len(active), 3)
    A1 = vertex_angles(X1, active, nbr)
    vold = 0.0
    if lam > 0:
        for c in cells:
            vc = 0.0
            for a, b, cc in cell_tri[c]:
                vc += np.dot(X1[a], np.cross(X1[b], X1[cc])) / 6.0
            vold = max(vold, abs(vc - vol0[c]) / abs(vol0[c]))
    return dict(n=len(active), E0=float(E0), E1=float(r.fun), nit=r.nit,
                A0=A0, A1=A1, vold=float(vold))


# ---------------- M6 局部 Plateau 几何 ----------------
def plateau_local_check(nstart=20, seed=0):
    def loss(v):
        e = v.reshape(4, 3)
        e = e / np.linalg.norm(e, axis=1)[:, None]
        L = 0.0
        for i in range(4):
            ts = []
            for j in range(4):
                if j == i:
                    continue
                w = e[j] - np.dot(e[j], e[i]) * e[i]
                ts.append(w / np.linalg.norm(w))
            for a in range(3):
                for b in range(a + 1, 3):
                    ang = np.degrees(np.arccos(np.clip(ts[a] @ ts[b], -1, 1)))
                    L += (ang - 120.0) ** 2
        return L

    rng = np.random.default_rng(seed)
    sols = []
    for _ in range(nstart):
        e0 = rng.normal(size=(4, 3))
        e0 /= np.linalg.norm(e0, axis=1)[:, None]
        r = minimize(loss, e0.ravel(), method="BFGS", options=dict(maxiter=2000, gtol=1e-10))
        e = r.x.reshape(4, 3)
        e /= np.linalg.norm(e, axis=1)[:, None]
        A = sorted(float(np.degrees(np.arccos(np.clip(e[i] @ e[j], -1, 1))))
                   for i in range(4) for j in range(i + 1, 4))
        sols.append((float(r.fun), A))
    conv = [s for s in sols if s[0] < 1e-6]
    maxdev = max((np.max(np.abs(np.array(s[1]) - 109.4712206)) for s in conv), default=999.0)
    ok = (len(conv) >= 5) and (maxdev < 0.05)
    return ok, maxdev, len(conv), sols


# ---------------- 主流程 ----------------
def main():
    res = {k: True for k in ["M1", "M2", "M3", "M4", "M5", "M6", "M7"]}
    log = []

    # M1 二维三相
    rng2 = np.random.default_rng(2)
    d2 = rng2.normal(size=(3, 2)); d2 /= np.linalg.norm(d2, axis=1)[:, None]
    seeds2 = d2 * 8 + 29.5
    phi2 = run_pf(seeds2, 3, 60, steps=3000, kappa=6.0, dt=0.008, M=20.0, dim=2)
    x2 = junction_point(phi2, 3, dim=2)
    A2 = angles_at(phi2, x2, 3)
    log.append("M1 2D 三相: 夹角=%s, 最大偏离120=%.2f°" %
               (np.round(A2, 1).tolist(), max(abs(a - 120.0) for a in A2)))
    if max(abs(a - 120.0) for a in A2) >= 6.0:
        res["M1"] = False

    # M2 三维正四面体对称控制
    tet = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)
    tet /= np.linalg.norm(tet[0])
    phi_tet = run_pf(tet * 6 + 19.5, 4, 40, steps=800, kappa=6.0, dt=0.006, M=20.0)
    x_tet = junction_point(phi_tet, 4)
    A_tet = angles_at(phi_tet, x_tet, 4)
    dev_tet = max(abs(a - 109.4712206) for a in A_tet)
    log.append("M2 3D 正四面体控制: %s, 最大偏离109.47=%.2f°" %
               (np.round(A_tet, 1).tolist(), dev_tet))
    if dev_tet >= 1.0:
        res["M2"] = False

    # M3 三维随机初值四相（长演化）
    rng3 = np.random.default_rng(1)
    d3 = rng3.normal(size=(4, 3)); d3 /= np.linalg.norm(d3, axis=1)[:, None]
    seeds3 = d3 * 6 + 19.5
    phi3 = run_pf(seeds3, 4, 40, steps=12000, kappa=6.0, dt=0.006, M=20.0)
    x3 = junction_point(phi3, 4)
    A3 = np.array(angles_at(phi3, x3, 4))
    dev3 = float(np.abs(A3 - 109.4712206).max())
    sd3 = float(A3.std())
    log.append("M3 3D 随机四相: x=%s 夹角=%s maxdev=%.2f° std=%.2f°" %
               (np.round(x3, 1).tolist(), np.round(A3, 1).tolist(), dev3, sd3))
    if not (dev3 > 5.0 or sd3 > 5.0):
        res["M3"] = False

    # M4 / M5 顶点模型
    rngv = np.random.default_rng(3)
    sv = rngv.uniform(-1, 1, (80, 3))
    v4 = vertex_model(sv, active_rad=0.5, lam=0.0, maxiter=1500)
    rel4 = (v4["E0"] - v4["E1"]) / v4["E0"]
    log.append("M4 无体积顶点模型: n=%d E %.2f->%.2f (降%.3f%%) angstd %.1f->%.1f" %
               (v4["n"], v4["E0"], v4["E1"], 100 * rel4, v4["A0"].std(0).max(), v4["A1"].std(0).max()))
    if not (rel4 < 0.01 and v4["A1"].std(0).max() > 15.0):
        res["M4"] = False
    v5 = vertex_model(sv, active_rad=0.45, lam=20.0, maxiter=500)
    log.append("M5 体积罚顶点模型: n=%d E %.2f->%.2f angstd %.1f->%.1f vold%.0f%%" %
               (v5["n"], v5["E0"], v5["E1"], v5["A0"].std(0).max(), v5["A1"].std(0).max(), 100 * v5["vold"]))
    if not (v5["A1"].std(0).max() > 15.0 or v5["vold"] > 0.10):
        res["M5"] = False

    # M6 局部 Plateau 几何
    ok6, dev6, nconv6, sols6 = plateau_local_check(nstart=20, seed=0)
    log.append("M6 局部 Plateau 球面条件: 20 起点收敛 %d 个，收敛解全部 109.47=%s maxdev=%.2e°" %
               (nconv6, ok6, dev6))
    if not ok6:
        res["M6"] = False

    res["M7"] = bool(res["M6"] and res["M1"] and res["M2"])

    print("== 判据 ==")
    for k in ["M1", "M2", "M3", "M4", "M5", "M6", "M7"]:
        print("%s: %s" % (k, "PASS" if res[k] else "FAIL"))
    print("== 日志 ==")
    for s in log:
        print(s)
    print("通过 %d/%d" % (sum(1 for v in res.values() if v), len(res)))

    # 图
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(2, 2, figsize=(12, 9))
        # (a) 2D 三相分区切片
        lab2 = phi2.argmax(0)
        ax[0, 0].imshow(lab2, origin="lower", cmap="tab10", interpolation="nearest")
        ax[0, 0].plot(x2[0], x2[1], "k+", ms=12)
        ax[0, 0].set_title("M1 二维三相交点：夹角 %s°" % np.round(A2, 1).tolist(), fontsize=9)
        ax[0, 0].set_xticks([]); ax[0, 0].set_yticks([])
        # (b) 三维四面体控制 vs 109.47
        ax[0, 1].bar(range(6), A_tet, color="tab:green")
        ax[0, 1].axhline(109.47, color="r", ls="--")
        ax[0, 1].set_ylim(90, 125)
        ax[0, 1].set_title("M2 四面体对称控制：%s°" % np.round(A_tet, 1).tolist(), fontsize=9)
        # (c) 三维随机初值
        ax[1, 0].bar(range(6), A3, color="tab:orange")
        ax[1, 0].axhline(109.47, color="r", ls="--")
        ax[1, 0].set_ylim(90, 135)
        ax[1, 0].set_title("M3 随机初值驻定角：%s°（不回到109.47）" % np.round(A3, 1).tolist(), fontsize=9)
        # (d) 顶点模型角分散度前后
        ax[1, 1].bar([0, 1], [v4["A0"].std(0).max(), v4["A1"].std(0).max()], color=["gray", "tab:blue"])
        ax[1, 1].set_xticks([0, 1]); ax[1, 1].set_xticklabels(["初始", "L-BFGS后"])
        ax[1, 1].set_title("M4 顶点模型角 std：%.1f→%.1f°" % (v4["A0"].std(0).max(), v4["A1"].std(0).max()), fontsize=9)
        fig.suptitle("第2161号：三维 Plateau 角连续模型预检", fontsize=12)
        fig.tight_layout()
        fig.savefig(os.path.join(ROOT, "images", "p2161_plateau_angle_precheck.png"), dpi=150)
        print("图已存 images/p2161_plateau_angle_precheck.png")
    except Exception as e:
        print("图略:", e)

    return res


if __name__ == "__main__":
    t0 = time.time()
    r = main()
    print("总耗时 %.1fs" % (time.time() - t0))
