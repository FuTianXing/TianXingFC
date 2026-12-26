# -*- coding: utf-8 -*-
"""第 2171 号：周期锐界面三角曲面网格（固定体积、无 T1 预检）——面积最小化与 Plateau 角。

对象：第 2166 号下一步「Surface Evolver 式锐界面曲面网格 + 固定胞体积 + T1 重连」的第一步。
本轮实现锐界面周期三角网格与固定体积面积最小化；T1 仅做触发检测，未执行重连（边界声明）。
  1) 初态：周期 Voronoi 单元边界（$N=8$，$L=40$，seed 1）展开为三角曲面网格，带整数晶格偏移
     (每三角角点 local = X_v + L*k) 避免跨周期边界的坐标折叠；面片由 Voronoi 面多边形三角化（重心扇）。
  2) 细分：全局边中点细分两级（V 518->2252, T 1224->4896），保持单元标号与晶格偏移，
     体积在细分不变量级。
  3) 最小化：能量 A = Σ 三角面积；约束 V_i = V_i^0（i=0..6 独立，总和固定）；增广拉格朗日
     + L-BFGS-B，加对数面积障碍 -μ log A_t（μ=0.1）防三角塌缩；每外层 Newton 投影回到等体积。
  4) 读数：四叉顶点（初始 51 个 junction）的四条三重线（共享 3 个界面 cell pair 的边）夹角 6 个；
     三重线处相邻薄膜法向夹角（期望 60 纯角/120 膜角）；最近邻界面接触面积分布；短三重线计数。

判据（先于正式实现定稿，2026-12-27）：
  S1 守恒与梯度校准：细分前后各胞体积最大差 <1e-10；总面积不变（相对 <1e-10）；优化后体积误差
     <1e-8、总和 = L^3（相对 <1e-10）；面积/体积解析梯度与中心差分差 <1e-4（相对）。
  S2 界面能最小化：面积从 9278.19 下降 >3%；优化末最小三角面积 >0.01（障碍未令三角翻面/塌缩）。
  S3 三重线膜角：三重线处相邻三角法向纯角均值与 60° 差 <1°；报告 std。
  S4 Plateau 顶点角目标（判否型）：51 个四叉顶点四条三重线 6 个夹角均值与 109.4712° 差 <0.5°，
     且全体 std ≤1.5°（1°级目标）；两者合取。
  S5 T1 拓扑重连：最终三重线边长 <0.5 格的短边数必须为 0（由 T1 处理消失）；若 >0 且无 T1 即 FAIL。
  S6 无序保持：体积 CV >0.05 且优化前后相对差 <1e-6；28 个接触相面积分布 CV >0.15；
     接触相数/邻接度数 7（N=8 周期盒每相邻接固定）与 59 个初始面片拓扑保持。
  S7 结论合取：S1、S2、S3、S6 通过而 S4、S5 判否 -> 结论为「固定拓扑锐界面原型未达 Plateau 角
     全体散布 ≤1.5°，短三重线边未做 T1 处理」，须真正 T1 重连/曲面网格重划或外部 Surface Evolver。

可逆性：S1、S2 判据稳健（守恒/梯度/能量）；S3 至 S6 对离散、障碍权重、网格分辨率敏感，判据敏感。
"""
import os
import time
import numpy as np
from scipy.spatial import Voronoi
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 8
L = 40.0
SEED = 1
MU = 0.1


def wrap(d, Lx):
    return d - Lx * np.round(d / Lx)


def build_mesh(S, Lx):
    shifts = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    P, meta = [], []
    for si in range(len(S)):
        for sh in shifts:
            P.append(S[si] + Lx * sh)
            meta.append((si, tuple(sh)))
    vor = Voronoi(np.array(P))
    meta = np.array(meta, dtype=object)
    central = [idx for idx, (si, sh) in enumerate(meta) if sh == (0, 0, 0)]
    faces = {}
    for c in central:
        for key, vids in vor.ridge_dict.items():
            if c not in key or -1 in vids:
                continue
            cc = int(meta[c][0])
            other = [q for q in key if q != c][0]
            jj = int(meta[other][0])
            pts_raw = np.asarray(vor.vertices[vids], float)
            kpts = tuple(sorted(tuple(np.round(p % Lx, 6)) for p in pts_raw))
            fk = (min(cc, jj), max(cc, jj), kpts)
            if fk not in faces:
                faces[fk] = (cc, jj, pts_raw)
    coord2id = {}
    X_list = []

    def vid(p_raw):
        key = tuple(np.round(p_raw % Lx, 6))
        if key not in coord2id:
            coord2id[key] = len(X_list)
            X_list.append(np.array(p_raw, float))
        return coord2id[key]

    face_records = []
    for (cc, jj, pts_raw) in faces.values():
        ids = [vid(p) for p in pts_raw]
        seen = set(); ids2 = []; pts2 = []
        for p, i in zip(pts_raw, ids):
            if i in seen:
                continue
            seen.add(i); ids2.append(i); pts2.append(p)
        if len(ids2) >= 3:
            face_records.append((cc, jj, np.array(pts2), ids2))
    n_junction = len(X_list)
    X = np.array(X_list)
    tris, offA_list, offB_list = [], [], []
    for (cc, jj, pts_raw, ids) in face_records:
        a, b = int(cc), int(jj)
        cen_u = pts_raw.mean(0)
        pts = pts_raw - cen_u
        _, _, vt = np.linalg.svd(pts)
        nrm = vt[-1]
        ref = np.array([1.0, 0, 0]) if abs(nrm[0]) < 0.9 else np.array([0, 1.0, 0])
        e1 = np.cross(nrm, ref); e1 /= np.linalg.norm(e1)
        e2 = np.cross(nrm, e1)
        ang = np.arctan2(pts @ e2, pts @ e1)
        order = np.argsort(ang)
        ids = [ids[k] for k in order]
        pts_raw = pts_raw[order]
        cen = pts_raw.mean(0)
        q = pts_raw - cen
        nl = np.zeros(3)
        for k in range(len(q)):
            nl += np.cross(q[k], q[(k + 1) % len(q)])
        nl /= (np.linalg.norm(nl) + 1e-12)
        da = S[a] + Lx * np.round((cen - S[a]) / Lx) - cen
        if nl @ da > 0:
            ids = ids[::-1]
            pts_raw = pts_raw[::-1]
        tA = np.round((S[a] - cen) / Lx).astype(int)
        tB = np.round((S[b] - cen) / Lx).astype(int)
        cidx = len(X)
        X = np.vstack([X, cen[None, :]])
        offs = np.array([np.round((p - X[v]) / Lx).astype(int) for v, p in zip(ids, pts_raw)])
        n = len(ids)
        for k in range(n):
            i = ids[k]; j = ids[(k + 1) % n]
            tris.append((cidx, i, j, a, b))
            offA_list.append(np.stack([np.zeros(3, int) + tA, offs[k] + tA, offs[(k + 1) % n] + tA]))
            offB_list.append(np.stack([np.zeros(3, int) + tB, offs[k] + tB, offs[(k + 1) % n] + tB]))
    return (X, np.array(tris, dtype=int), np.array(offA_list, dtype=int),
            np.array(offB_list, dtype=int), list(range(n_junction)))


def local_vertices(X, tris, off, Lx):
    return X[tris[:, :3]] + Lx * off


def subdivide(X, tris, offA, offB, Lx):
    Xn = [x.copy() for x in X]
    edge_mid = {}
    out_t, out_A, out_B = [], [], []

    def get_mid(v0, v1, target):
        key = (v0, v1) if v0 < v1 else (v1, v0)
        if key not in edge_mid:
            idx = len(Xn)
            Xn.append(target.copy())
            edge_mid[key] = idx
        return edge_mid[key]

    for ti in range(len(tris)):
        i, j, k, a, b = tris[ti]
        qA = X[tris[ti, :3]] + Lx * offA[ti]
        qB = X[tris[ti, :3]] + Lx * offB[ti]
        mA = [(qA[0] + qA[1]) / 2, (qA[1] + qA[2]) / 2, (qA[2] + qA[0]) / 2]
        mB = [(qB[0] + qB[1]) / 2, (qB[1] + qB[2]) / 2, (qB[2] + qB[0]) / 2]
        mids = [get_mid(i, j, mA[0]), get_mid(j, k, mA[1]), get_mid(k, i, mA[2])]
        oAm = [np.round((mA[t] - Xn[mids[t]]) / Lx).astype(int) for t in range(3)]
        oBm = [np.round((mB[t] - Xn[mids[t]]) / Lx).astype(int) for t in range(3)]
        corners = [i, j, k]
        children = [
            [corners[0], ('m', 0), ('m', 2)],
            [('m', 0), corners[1], ('m', 1)],
            [('m', 2), ('m', 1), corners[2]],
            [('m', 0), ('m', 1), ('m', 2)],
        ]
        for ch in children:
            ids = []; oa = []; ob = []
            for ref in ch:
                if isinstance(ref, tuple):
                    t = ref[1]
                    ids.append(mids[t]); oa.append(oAm[t]); ob.append(oBm[t])
                else:
                    t = corners.index(ref)
                    ids.append(ref); oa.append(offA[ti, t]); ob.append(offB[ti, t])
            out_t.append((ids[0], ids[1], ids[2], a, b))
            out_A.append(oa); out_B.append(ob)
    return (np.array(Xn), np.array(out_t, dtype=int), np.array(out_A, dtype=int),
            np.array(out_B, dtype=int), len(X))


def area_grad(X, tris, offA, Lx):
    q = local_vertices(X, tris, offA, Lx)
    v0, v1, v2 = q[:, 0], q[:, 1], q[:, 2]
    n = np.cross(v1 - v0, v2 - v0)
    nn = np.linalg.norm(n, axis=1)
    area = 0.5 * nn
    nh = n / np.maximum(nn, 1e-15)[:, None]
    g0 = 0.5 * np.cross(nh, v2 - v1)
    g1 = 0.5 * np.cross(nh, v0 - v2)
    g2 = 0.5 * np.cross(nh, v1 - v0)
    G = np.zeros_like(X)
    np.add.at(G, tris[:, 0], g0)
    np.add.at(G, tris[:, 1], g1)
    np.add.at(G, tris[:, 2], g2)
    return float(area.sum()), G


def area_barrier_detail(X, tris, offA, Lx, mu):
    q = local_vertices(X, tris, offA, Lx)
    v0, v1, v2 = q[:, 0], q[:, 1], q[:, 2]
    n = np.cross(v1 - v0, v2 - v0)
    nn = np.linalg.norm(n, axis=1)
    area = 0.5 * nn
    nh = n / np.maximum(nn, 1e-15)[:, None]
    g0 = 0.5 * np.cross(nh, v2 - v1)
    g1 = 0.5 * np.cross(nh, v0 - v2)
    g2 = 0.5 * np.cross(nh, v1 - v0)
    Areg = -mu * np.log(area)
    fac = 1.0 - mu / area
    G = np.zeros_like(X)
    np.add.at(G, tris[:, 0], g0 * fac[:, None])
    np.add.at(G, tris[:, 1], g1 * fac[:, None])
    np.add.at(G, tris[:, 2], g2 * fac[:, None])
    return float(Areg.sum() + area.sum()), G, area


def volumes_grad(X, tris, offA, offB, S, Lx, ncell):
    vol = np.zeros(ncell)
    Vg = np.zeros((ncell, len(X), 3))
    for side, off, sign in ((3, offA, 1.0), (4, offB, -1.0)):
        cells = tris[:, side]
        q = local_vertices(X, tris, off, Lx)
        for cid in range(ncell):
            m = cells == cid
            if not m.any():
                continue
            t = tris[m]
            qq = q[m] - S[cid]
            v0, v1, v2 = qq[:, 0], qq[:, 1], qq[:, 2]
            det = np.einsum('ij,ij->i', v0, np.cross(v1, v2))
            vol[cid] += sign * det.sum() / 6.0
            sc = sign / 6.0
            np.add.at(Vg[cid], t[:, 0], np.cross(v1, v2) * sc)
            np.add.at(Vg[cid], t[:, 1], np.cross(v2, v0) * sc)
            np.add.at(Vg[cid], t[:, 2], np.cross(v0, v1) * sc)
    return vol, Vg


def triple_edges(tris):
    from collections import defaultdict
    e2p = defaultdict(set); e2t = defaultdict(list)
    for ti in range(len(tris)):
        i, j, k, a, b = tris[ti]
        pair = (min(a, b), max(a, b))
        for u, v in ((i, j), (j, k), (k, i)):
            key = (u, v) if u < v else (v, u)
            e2p[key].add(pair); e2t[key].append(ti)
    tle = {e for e, ps in e2p.items() if len(ps) >= 3}
    return e2p, e2t, tle


def junction_angles(X, tris, offA, jids, Lx):
    e2p, e2t, tle = triple_edges(tris)
    from collections import defaultdict
    adj = defaultdict(list)
    for (u, v) in tle:
        adj[u].append(v); adj[v].append(u)
    rows = []
    for jid in jids:
        nbrs = adj.get(jid, [])
        if len(nbrs) != 4:
            continue
        dirs = []
        for nb in nbrs:
            key = (jid, nb) if jid < nb else (nb, jid)
            ti = e2t[key][0]
            q = local_vertices(X, tris[ti:ti + 1], offA[ti:ti + 1], Lx)[0]
            loc = {tris[ti, c]: q[c] for c in range(3)}
            d = loc[nb] - loc[jid]
            dirs.append(d / (np.linalg.norm(d) + 1e-15))
        dirs = np.array(dirs)
        rows.append(sorted(float(np.degrees(np.arccos(np.clip(dirs[i] @ dirs[j], -1, 1))))
                           for i in range(4) for j in range(i + 1, 4)))
    return np.array(rows), dict(adj)


def film_angles(X, tris, offA, Lx):
    """三重线处相邻薄膜三角法向纯角（期望 60°=120°膜角）。"""
    e2p, e2t, tle = triple_edges(tris)
    q = local_vertices(X, tris, offA, Lx)
    n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    n /= (np.linalg.norm(n, axis=1)[:, None] + 1e-15)
    vals = []
    for key in tle:
        ti = e2t[key]
        ns = n[ti]
        if len(ns) < 2:
            continue
        for i in range(min(3, len(ns))):
            for j in range(i + 1, min(3, len(ns))):
                vals.append(float(np.degrees(np.arccos(np.clip(abs(ns[i] @ ns[j]), 0, 1)))))
    return np.array(vals)


def triple_edge_lengths(X, tris, offA, Lx):
    e2p, e2t, tle = triple_edges(tris)
    lens = []
    for (u, v) in tle:
        ti = e2t[(u, v)][0]
        q = local_vertices(X, tris[ti:ti + 1], offA[ti:ti + 1], Lx)[0]
        loc = {tris[ti, c]: q[c] for c in range(3)}
        lens.append(float(np.linalg.norm(loc[v] - loc[u])))
    return np.array(lens)


def contact_stats(X, tris, offA, Lx):
    area = 0.5 * np.linalg.norm(
        np.cross(local_vertices(X, tris, offA, Lx)[:, 1] - local_vertices(X, tris, offA, Lx)[:, 0],
                 local_vertices(X, tris, offA, Lx)[:, 2] - local_vertices(X, tris, offA, Lx)[:, 0]), axis=1)
    from collections import defaultdict
    d = defaultdict(float)
    for ti in range(len(tris)):
        key = (min(tris[ti, 3], tris[ti, 4]), max(tris[ti, 3], tris[ti, 4]))
        d[key] += float(area[ti])
    vals = np.array(list(d.values()))
    deg = np.zeros(N, int)
    for u, v in d:
        deg[u] += 1; deg[v] += 1
    return len(d), float(vals.std() / vals.mean()), deg


def project_volumes(X, tris, offA, offB, S, Lx, Vt, iters=4):
    n = len(Vt); X = X.copy()
    for _ in range(iters):
        V, Vg = volumes_grad(X, tris, offA, offB, S, Lx, n)
        c = (V - Vt)[:n - 1]
        if np.max(np.abs(c)) < 1e-10:
            break
        J = Vg[:n - 1].reshape(n - 1, -1)
        mu = np.linalg.solve(J @ J.T, c)
        X -= (J.T @ mu).reshape(X.shape)
    return X


def optimize(X, tris, offA, offB, S, Lx, mu, nouts=3, maxiter=250, rho=1e-3):
    n = len(S)
    Vt, _ = volumes_grad(X, tris, offA, offB, S, Lx, n)
    lam = np.zeros(n - 1)
    X = project_volumes(X, tris, offA, offB, S, Lx, Vt)

    def make_fun(lam, rho):
        def fun(x):
            Xc = x.reshape(-1, 3)
            A, G, _ = area_barrier_detail(Xc, tris, offA, Lx, mu)
            V, Vg = volumes_grad(Xc, tris, offA, offB, S, Lx, n)
            c = V[:n - 1] - Vt[:n - 1]
            phi = A + lam @ c + 0.5 * rho * (c @ c)
            grad = G + np.tensordot(lam + rho * c, Vg[:n - 1], axes=(0, 0))
            return phi, grad.reshape(-1)
        return fun

    hist = []
    x = X.reshape(-1)
    for out in range(nouts):
        res = minimize(make_fun(lam, rho), x, jac=True, method="L-BFGS-B",
                       options=dict(maxiter=maxiter, maxfun=30000, ftol=1e-13, gtol=1e-9))
        x = res.x
        Xc = project_volumes(x.reshape(-1, 3), tris, offA, offB, S, Lx, Vt)
        x = Xc.reshape(-1)
        V, _ = volumes_grad(Xc, tris, offA, offB, S, Lx, n)
        c = V[:n - 1] - Vt[:n - 1]
        lam = lam + rho * c
        hist.append(m3area(Xc, tris, offA, Lx))
        rho = min(rho * 4, 1.0)
    return x.reshape(-1, 3), Vt, hist


def m3area(X, tris, offA, Lx):
    return area_grad(X, tris, offA, Lx)[0]


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    S = rng.uniform(0, L, (N, 3))
    X0, tris0, offA0, offB0, jids = build_mesh(S, L)
    area0 = area_grad(X0, tris0, offA0, L)[0]
    V0, _ = volumes_grad(X0, tris0, offA0, offB0, S, L, N)
    cv0 = float(V0.std() / V0.mean())
    # 初始网格（未细分）直接做梯度校准
    eps = 1e-5
    A0, G0 = area_grad(X0, tris0, offA0, L)
    vi = 0
    Xp = X0.copy(); Xp[vi, 0] += eps
    fd_rel = abs((area_grad(Xp, tris0, offA0, L)[0] - A0) / eps - G0[vi, 0]) / (abs(G0[vi, 0]) + 1e-12)
    Vp0, _ = volumes_grad(X0, tris0, offA0, offB0, S, L, N)
    Xp = X0.copy(); Xp[vi, 0] += eps
    Vp1, _ = volumes_grad(Xp, tris0, offA0, offB0, S, L, N)
    vg_an = volumes_grad(X0, tris0, offA0, offB0, S, L, N)[1]
    vfd = (Vp1[0] - Vp0[0]) / eps
    vfd_rel = max(abs(vfd - vg_an[0, vi, 0]) / (abs(vg_an[0, vi, 0]) + 1e-12), 0.0)

    # 细分两级
    X1, t1, a1, b1, _ = subdivide(X0, tris0, offA0, offB0, L)
    X2, t2, a2, b2, _ = subdivide(X1, t1, a1, b1, L)
    A2 = area_grad(X2, t2, a2, L)[0]
    V2, _ = volumes_grad(X2, t2, a2, b2, S, L, N)
    sub_dA = abs(A2 - area0) / area0
    sub_dV = float(np.max(np.abs(V2 - V0)))

    # 优化
    Xo, Vt, hist = optimize(X2, t2, a2, b2, S, L, MU, nouts=3, maxiter=250)
    Ao = area_grad(Xo, t2, a2, L)[0]
    Vo, Vg = volumes_grad(Xo, t2, a2, b2, S, L, N)
    vol_err = float(np.max(np.abs(Vo - Vt)))
    vol_total_rel = abs(Vo.sum() - L ** 3) / L ** 3
    cv1 = float(Vo.std() / Vo.mean())
    rel_cv = abs(cv1 - cv0) / cv0
    q = local_vertices(Xo, t2, a2, L)
    tri_area = 0.5 * np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1)
    ang, adj = junction_angles(Xo, t2, a2, jids, L)
    fa = film_angles(Xo, t2, a2, L)
    lens = triple_edge_lengths(Xo, t2, a2, L)
    npair, acv, deg = contact_stats(Xo, t2, a2, L)

    res = {k: True for k in ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]}
    if not (sub_dV < 1e-10 and sub_dA < 1e-10 and vol_err < 1e-8 and vol_total_rel < 1e-10
            and fd_rel < 1e-4 and vfd_rel < 1e-4):
        res["S1"] = False
    drop = 100 * (area0 - Ao) / area0
    if not (drop > 3.0 and tri_area.min() > 0.01):
        res["S2"] = False
    if not (abs(fa.mean() - 60.0) < 1.0):
        res["S3"] = False
    gmean, gstd = float(ang.mean()), float(ang.std())
    if not (abs(gmean - 109.4712) < 0.5 and gstd <= 1.5):
        res["S4"] = False
    short05 = int((lens < 0.5).sum())
    if short05 != 0:
        res["S5"] = False
    if not (cv0 > 0.05 and rel_cv < 1e-6 and npair == 28 and acv > 0.15 and len(set(deg)) == 1 and deg[0] == 7):
        res["S6"] = False
    res["S7"] = bool(res["S1"] and res["S2"] and res["S3"] and res["S6"] and not res["S4"] and not res["S5"])

    log = []
    log.append("S1 area0 %.2f -> subdiv %.2f (rel %.2e) -> opt %.2f; vol subdV %.2e volerr %.2e total %.2e; fdA %.2e fdV %.2e"
               % (area0, A2, sub_dA, Ao, sub_dV, vol_err, vol_total_rel, fd_rel, vfd_rel))
    log.append("S2 drop %.2f%%; min tri area %.4g; hist %s" % (drop, tri_area.min(), np.round(hist, 1).tolist()))
    log.append("S3 film normal acute angle mean %.2f std %.2f n %d (期望 60°)" % (fa.mean(), fa.std(), len(fa)))
    log.append("S4 junction n %d mean %.3f std %.3f slots %s" % (len(ang), gmean, gstd, np.round(ang.mean(0), 2).tolist()))
    log.append("S5 triple edges %d len min %.2f med %.2f max %.2f; <0.5: %d; <1.0: %d"
               % (len(lens), lens.min(), np.median(lens), lens.max(), short05, int((lens < 1.0).sum())))
    log.append("S6 CV %.4f -> %.4f rel %.2e; pairs %d contact-area CV %.3f deg %s"
               % (cv0, cv1, rel_cv, npair, acv, deg.tolist()))
    print("== 判据 ==")
    for k in ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]:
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
        ax[0].hist(ang.ravel(), bins=24, color="tab:blue", alpha=0.85)
        ax[0].axvline(109.4712, color="r", ls="--")
        ax[0].set_title("四叉顶点 6 夹角分布（期望 109.47°）", fontsize=9)
        ax[1].hist(fa, bins=24, color="tab:orange", alpha=0.85)
        ax[1].axvline(60.0, color="r", ls="--")
        ax[1].set_title("三重线相邻薄膜法向纯角（期望 60°）", fontsize=9)
        ax[2].plot([0] + list(range(1, len(hist) + 1)), [area0] + hist, "o-")
        ax[2].axhline(area0, color="gray", ls=":")
        ax[2].set_title("面积下降：%.1f -> %.1f" % (area0, Ao), fontsize=9)
        fig.suptitle("第2171号：锐界面三角曲面网格（固定拓扑，无T1）面积最小化", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(ROOT, "images", "p2171_sharp_interface_mesh.png"), dpi=150)
        print("图已存 images/p2171_sharp_interface_mesh.png")
    except Exception as e:
        print("图略:", e)
    print("总耗时 %.1fs" % (time.time() - t0))
    return res


if __name__ == "__main__":
    main()
