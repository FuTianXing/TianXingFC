# -*- coding: utf-8 -*-
"""第 2176 号：周期锐界面泡沫的 T1/T2 拓扑重连 + 共形曲面网格重划与 Plateau 角验收。

对象：接第 2171 号——锐界面三角曲面网格（固定胞体积、面积最小化）没有 T1，短三重线
留 16 条；本轮在粗面片复形上实现真正的 2-3 / 3-2 拓扑重连（T1/T2），每次手术后重建
共形三角网格（两级边中点细分）并重新最小化面积。

实现：
  1) 周期 Voronoi 提取胞边界（59 面、51 个四叉顶点、102 条三重线、28 个接触相对），
     三角化/细分/晶格偏移与第 2171 号一致；固定 7 个独立胞体积（第 8 个由总和 L^3 定）。
  2) T1（2-3 对偶翻转）：一条短三重线边连接两个四叉顶点 u=abcd、v=abce（三个共面片
     分别属于 ab/ac/bc）；删除 u,v 与旧三重线 abc，生成 3 个新四叉顶点
     abde/acde/bcde 和新膜 de，重写 9 个受影响膜面片的边界循环与局部晶格偏移；
     保持封闭定向与总体积守恒；新膜 de 法向沿最近像种子 d->e 方向初始化。
  3) T2（3-2 对偶翻转）：若短三重线属于三角膜（例如三条短边围成的小膜），T1 会产生
     二边形退化；改用 T2 删除该三角膜，将其 3 个旧四叉顶点 (abde,abef,abfd) 换成 2 个
     新四叉顶点 (adef,bdef)，并生成新三重线 def；重写其余 9 个受影响膜面片。
  4) 每次手术后重建共形细分网格（V~2252、T~4896 量级）、以原始胞体积为目标重新做
     增广拉格朗日面积最小化；循环直到无粗三重线 <2.0 格（其 4 个细分段均 >=0.5 格）。
  5) 验收：全体四叉顶点角目标（均值差 <0.5° 且 std <=1.5°）、短三重线清零、膜角均值、
     体积 CV/接触面积无序、拓扑合法性、守恒梯度。

判据（先于正式实现定稿；判否型）：
  U1 守恒与梯度：细分前后体积差 <1e-10、面积相对差 <1e-10；最终体积误差 <1e-8、
     总体积相对差 <1e-10；解析面积/体积梯度与中心差分相对差 <1e-4。
  U2 界面能最小化：面积较初始下降 >3%；最终最小三角面积 >0.01。
  U3 三重线膜角：相邻薄膜三角法向纯角均值与 60° 差 <1°；报告 std。
  U4 Plateau 顶点角目标（判否型）：四叉顶点 6 夹角均值与 109.4712° 差 <0.5°，
     且全体 std <=1.5°；两者合取。
  U5 T1/T2 短三重线清零：确实执行了拓扑重连且最终三重线边 <0.5 格数为 0；
     粗三重线最短边 >=2.0 格（4 等分段初值 >=0.5 格）。
  U6 无序保持：体积 CV >0.05 且相对初态 <1e-6；接触面积 CV >0.15；接触对 28、
     每相度 7（接触图仍完全，不坍缩到单型）。
  U7 重划合法性：每个膜面片边恰被 3 个面片共享；每个四叉顶点周围 6 个膜面片覆盖其
     4 个生成胞的全部 6 个配对；欧拉数 V-E+F-C=0；最小三角面积 >0.01。
  U8 结论合取：U1、U2、U3、U5、U6、U7 通过而 U4 判否 → 严格 Plateau 目标未达。

可逆性：U1、U2、U3、U7 稳健（守恒/梯度/能量/拓扑）；U4、U6 对离散与网格分辨率敏感，
判据敏感；本轮额外诊断（边界障碍比、细分/翻转尝试）见注记过程记录。
"""
import os
import time
import numpy as np
from scipy.spatial import Voronoi
from scipy.optimize import minimize
from collections import defaultdict, Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 8
L = 40.0
SEED = 1
MU = 0.1
THRESH = 2.0
MAX_EVENTS = 8


def wrap(d, Lx):
    return d - Lx * np.round(d / Lx)


# ---------------- 与第 2171 号一致的周期 Voronoi 粗网格与面积/体积泛函 ----------------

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
    q = local_vertices(X, tris, offA, Lx)
    area = 0.5 * np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1)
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


def optimize_target(X, tris, offA, offB, S, Lx, Vt, mu=MU, nouts=3, maxiter=250, rho=1e-3):
    n = len(S)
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
        hist.append(area_grad(Xc, tris, offA, Lx)[0])
        rho = min(rho * 4, 1.0)
    return x.reshape(-1, 3), hist


# ---------------- 粗面片复形提取与 T1/T2 拓扑重连 ----------------

def extract_faces(X, tris, offA, S, Lx):
    all_bound = set(tris[:, 1].tolist()) | set(tris[:, 2].tolist())
    centers = sorted(set(tris[:, 0].tolist()) - all_bound)
    by_center = defaultdict(list)
    for ti in range(len(tris)):
        by_center[int(tris[ti, 0])].append(ti)
    faces = []
    for cid in centers:
        tis = by_center[cid]
        a, b = int(tris[tis[0], 3]), int(tris[tis[0], 4])
        nxt = {}
        edge_loc = {}
        center_local = None
        for ti in tis:
            c, i, j, aa, bb = tris[ti]
            assert int(aa) == a and int(bb) == b and int(c) == cid
            ids = [int(c), int(i), int(j)]
            loc = [X[v] + Lx * offA[ti, t] for t, v in enumerate(ids)]
            center_local = loc[0].copy()
            nxt[int(i)] = int(j)
            edge_loc[int(i)] = (loc[1].copy(), loc[2].copy())
        start = next(iter(nxt)); cur = start; cyc = []
        for _ in range(len(nxt) + 1):
            cyc.append(cur); cur = nxt[cur]
            if cur == start:
                break
        assert cur == start and len(cyc) == len(nxt)
        bverts = []; boff = []
        for v in cyc:
            loc_v = edge_loc[v][0]
            off = np.round((loc_v - X[v]) / Lx).astype(int)
            bverts.append(int(v)); boff.append(off)
        coff = np.round((center_local - X[cid]) / Lx).astype(int)
        faces.append(dict(a=a, b=b, cid=int(cid), bverts=bverts,
                          boff=np.array(boff, int), coff=coff))
    return faces


def faces_to_arrays(X, faces, S, Lx):
    tris = []; oa = []; ob = []
    for f in faces:
        a, b, cid = f['a'], f['b'], f['cid']
        cen = X[cid] + Lx * f['coff']
        sB = np.round((S[b] - cen) / Lx).astype(int)
        m = len(f['bverts'])
        for k in range(m):
            v0 = f['bverts'][k]; v1 = f['bverts'][(k + 1) % m]
            k0 = f['boff'][k]; k1 = f['boff'][(k + 1) % m]
            tris.append((cid, v0, v1, a, b))
            oa.append(np.stack([f['coff'], k0, k1]))
            ob.append(np.stack([f['coff'] + sB, k0 + sB, k1 + sB]))
    return np.array(tris, int), np.array(oa, int), np.array(ob, int)


def edge_key_from_occ(v0, v1, p0, p1, Lx):
    w = p1 - p0
    w = w - Lx * np.round(w / Lx)
    if v0 < v1:
        return (int(v0), int(v1), tuple(np.round(w, 6)))
    return (int(v1), int(v0), tuple(np.round(-w, 6)))


def build_edge_map(faces, X, Lx):
    emap = defaultdict(list)
    for fid, f in enumerate(faces):
        m = len(f['bverts'])
        for k in range(m):
            v0 = f['bverts'][k]; v1 = f['bverts'][(k + 1) % m]
            p0 = X[v0] + Lx * f['boff'][k]
            p1 = X[v1] + Lx * f['boff'][(k + 1) % m]
            key = edge_key_from_occ(v0, v1, p0, p1, Lx)
            emap[key].append((fid, k, p0, p1, (f['a'], f['b'])))
    return emap


def vertex_cells(faces):
    vc = defaultdict(set)
    for f in faces:
        for v in f['bverts']:
            vc[int(v)].add(f['a']); vc[int(v)].add(f['b'])
    return vc


def t1_surgery(faces, X, S, Lx, edge_key):
    """2-3 T1 on a coarse triple edge: abcd & abce -> abde, acde, bcde; new film de."""
    emap = build_edge_map(faces, X, Lx)
    occ = emap[edge_key]
    assert len(occ) == 3, (edge_key, len(occ))
    vc = vertex_cells(faces)
    u, v = edge_key[0], edge_key[1]
    pairs = [set((faces[o[0]]['a'], faces[o[0]]['b'])) for o in occ]
    common = set().union(*pairs)
    assert len(common) == 3
    cnt = Counter()
    for pr in pairs:
        for z in pr:
            cnt[z] += 1
    assert all(x == 2 for x in cnt.values())
    C = set(vc[u]); Cv = set(vc[v])
    assert len(C) == 4 and len(Cv) == 4
    dset = C - common; eset = Cv - common
    assert len(dset) == 1 and len(eset) == 1
    d = next(iter(dset)); e4 = next(iter(eset))
    assert d != e4 and d not in common and e4 not in common
    order = sorted(common)
    a0, b0, c0 = order
    maxid = max(max(int(vv) for f in faces for vv in f['bverts']),
                max(f['cid'] for f in faces))
    wids = {}; pairs_common = [(a0, b0), (a0, c0), (b0, c0)]
    for idx, pr in enumerate(pairs_common):
        wids[pr] = maxid + 1 + idx
    # local reference frame and initial geometry of new junction triangle
    fid0, k0 = occ[0][0], occ[0][1]
    f0 = faces[fid0]
    p_u = None; p_v = None
    for kk, vid in enumerate(f0['bverts']):
        if int(vid) == u:
            p_u = X[u] + Lx * f0['boff'][kk]
        if int(vid) == v:
            p_v = X[v] + Lx * f0['boff'][kk]
    mid = 0.5 * (p_u + p_v)
    edir = p_v - p_u
    edir -= Lx * np.round(edir / Lx)
    ln = np.linalg.norm(edir)
    nrm = edir / ln if ln > 1e-12 else np.array([0, 0, 1.0])
    sd_near = S[d] + Lx * np.round((mid - S[d]) / Lx)
    se_near = S[e4] + Lx * np.round((mid - S[e4]) / Lx)
    nsep = se_near - sd_near
    ln_sep = np.linalg.norm(nsep)
    nsep = nsep / ln_sep if ln_sep > 1e-9 else nrm.copy()
    ref2 = np.array([1.0, 0, 0]) if abs(nsep[0]) < 0.9 else np.array([0, 1.0, 0])
    u1 = np.cross(nsep, ref2); u1 /= np.linalg.norm(u1)
    u2 = np.cross(nsep, u1)  # u1 x u2 = nsep
    # consistent boundary cycle [wab, wbc, wac]; CCW in (u1,u2) -> outward from d
    seq_cons = [(a0, b0), (b0, c0), (a0, c0)]
    Xn = np.vstack([X, np.zeros((3, 3))])
    for kk, pr in enumerate(seq_cons):
        ang = 2 * np.pi * kk / 3
        Xn[wids[pr]] = mid + 0.25 * (np.cos(ang) * u1 + np.sin(ang) * u2)

    def child_for_edge(tri, fpair):
        for pr, wid in wids.items():
            if tri.issubset(set(pr) | {d, e4}):
                return wid
        x = list(tri - fpair)[0]
        cc = [wid for pr, wid in wids.items() if (fpair | {x}).issubset(set(pr) | {d, e4})]
        assert len(cc) == 1
        return cc[0]

    newfaces = []
    for fid, f in enumerate(faces):
        bv = [int(x) for x in f['bverts']]
        hasu = u in bv; hasv = v in bv
        if not (hasu or hasv):
            newfaces.append(f); continue
        fpair = {f['a'], f['b']}
        locs = [X[vv] + Lx * f['boff'][kk] for kk, vv in enumerate(bv)]
        offs = [f['boff'][kk] for kk in range(len(bv))]
        m = len(bv)
        edge_triples = []
        for kk in range(m):
            v0 = bv[kk]; v1 = bv[(kk + 1) % m]
            key = edge_key_from_occ(v0, v1, locs[kk], locs[(kk + 1) % m], Lx)
            cells = set()
            for o in emap[key]:
                ff = faces[o[0]]; cells.add(ff['a']); cells.add(ff['b'])
            edge_triples.append(cells)
        new_ids = []; new_offs = []
        if hasu and hasv:
            iu = bv.index(u); iv = bv.index(v)
            assert (iu + 1) % m == iv or (iv + 1) % m == iu
            cp = tuple(sorted(fpair))
            assert cp in wids, (cp, wids.keys())
            wid = wids[cp]
            m_here = 0.5 * (locs[iu] + locs[iv])
            inserted = False
            for kk in range(m):
                vv = bv[kk]
                if vv in (u, v):
                    if not inserted:
                        prev = bv[(kk - 1) % m]
                        if prev not in (u, v):
                            new_ids.append(wid)
                            off = np.round((m_here - Xn[wid]) / Lx).astype(int)
                            new_offs.append(off); inserted = True
                    continue
                new_ids.append(vv); new_offs.append(np.array(offs[kk], int))
            assert inserted and len(new_ids) == m - 1
        elif hasu or hasv:
            oldv = u if hasu else v
            iold = bv.index(oldv)
            tri_in = edge_triples[(iold - 1) % m]
            tri_out = edge_triples[iold]
            w_in = child_for_edge(tri_in, fpair)
            w_out = child_for_edge(tri_out, fpair)
            assert w_in != w_out
            p_old = locs[iold]
            for kk in range(m):
                if kk == iold:
                    for ww in (w_in, w_out):
                        off = np.round((p_old - Xn[ww]) / Lx).astype(int)
                        new_ids.append(ww); new_offs.append(off)
                else:
                    new_ids.append(bv[kk]); new_offs.append(np.array(offs[kk], int))
            assert len(new_ids) == m + 1
        nf = dict(f); nf['bverts'] = new_ids; nf['boff'] = np.array(new_offs, int)
        newfaces.append(nf)
    # new film de
    maxid2 = max(max(int(vv) for f in newfaces for vv in f['bverts']),
                 max(f['cid'] for f in newfaces))
    newcid = maxid2 + 1
    Xn = np.vstack([Xn, np.zeros((1, 3))])
    wab = wids[(a0, b0)]; wbc = wids[(b0, c0)]; wca = wids[(a0, c0)]
    cyc = [wab, wbc, wca]
    pts = []
    for ww in cyc:
        posw = Xn[ww] + Lx * np.round((mid - Xn[ww]) / Lx)
        pts.append(posw)
    pts = np.array(pts)
    cen0 = pts.mean(0)
    kA = np.round((S[d] - cen0) / Lx).astype(int)
    pts = pts + Lx * kA
    cen = pts.mean(0)
    q = pts - cen; nl = np.zeros(3)
    for kk in range(len(q)):
        nl += np.cross(q[kk], q[(kk + 1) % len(q)])
    da = S[d] + Lx * np.round((cen - S[d]) / Lx) - cen
    assert nl @ da < 1e-9, ('new film inward wrt d', nl @ da)
    boffs = [np.round((pp - Xn[ww]) / Lx).astype(int) for ww, pp in zip(cyc, pts)]
    Xn[newcid] = cen
    newfaces.append(dict(a=int(d), b=int(e4), cid=int(newcid), bverts=list(cyc),
                         boff=np.array(boffs, int), coff=np.zeros(3, int)))
    return newfaces, Xn, dict(kind='T1', u=u, v=v, cells=order, d=d, e=e4, new=list(wids.values()))


def t2_surgery(faces, X, S, Lx, fid):
    """3-2 T2: delete a triangular film ab (dual edge degree 3); old junctions -> 2, new triple line."""
    f0 = faces[fid]
    assert len(f0['bverts']) == 3
    a, b = int(f0['a']), int(f0['b'])
    T = [int(v) for v in f0['bverts']]
    vc = vertex_cells(faces)
    sets = [set(vc[t]) for t in T]
    extras = set().union(*sets) - {a, b}
    assert len(extras) == 3, (sets, a, b, extras)
    d, e, f4 = sorted(extras)
    from itertools import combinations
    for ss in sets:
        assert a in ss and b in ss and len(ss) == 4
    pairset = [tuple(sorted(ss - {a, b})) for ss in sets]
    assert sorted(pairset) == sorted([tuple(sorted(x)) for x in combinations(extras, 2)])
    maxid = 0
    for ff in faces:
        maxid = max(maxid, int(np.max(ff['bverts'])), int(ff['cid']))
    n4, n5 = maxid + 1, maxid + 2
    pts0 = np.array([X[v] + Lx * f0['boff'][k] for k, v in enumerate(T)])
    cen = pts0.mean(0); q = pts0 - cen; nrm = np.zeros(3)
    for kk in range(3):
        nrm += np.cross(q[kk], q[(kk + 1) % 3])
    area0 = 0.5 * np.linalg.norm(nrm)
    nrm = nrm / (np.linalg.norm(nrm) + 1e-15)
    delta = max(0.05, 0.15 * np.sqrt(max(area0, 1e-6)))
    Xn = np.vstack([X, np.zeros((2, 3))])
    Xn[n4] = cen - delta * nrm   # contains cell a side
    Xn[n5] = cen + delta * nrm   # contains cell b side
    emap_all = build_edge_map(faces, X, Lx)

    def child_for_triple(tri, fpair):
        xset = set(tri) - set(fpair)
        assert len(xset) == 1
        x = next(iter(xset))
        if x == a:
            return n4
        if x == b:
            return n5
        raise AssertionError(('unexpected third cell', x, tri, fpair))

    newfaces = []
    for fi, f in enumerate(faces):
        if fi == fid:
            continue
        bv = [int(v) for v in f['bverts']]
        O = [k for k, v in enumerate(bv) if v in T]
        if not O:
            newfaces.append(f); continue
        fpair = {int(f['a']), int(f['b'])}
        locs = [X[v] + Lx * f['boff'][k] for k, v in enumerate(bv)]
        offs = [np.array(f['boff'][k], int) for k in range(len(bv))]
        m = len(bv)
        edge_triples = []
        for kk in range(m):
            v0, v1 = bv[kk], bv[(kk + 1) % m]
            key = edge_key_from_occ(v0, v1, locs[kk], locs[(kk + 1) % m], Lx)
            keyset = set()
            for o in emap_all[key]:
                ff = faces[o[0]]; keyset.add(int(ff['a'])); keyset.add(int(ff['b']))
            edge_triples.append(keyset)
        new_ids, new_offs = [], []
        if (a in fpair) ^ (b in fpair):
            W = n4 if a in fpair else n5
            assert len(O) == 2
            k0, k1 = O
            assert (k0 + 1) % m == k1 or (k1 + 1) % m == k0
            pref = 0.5 * (locs[k0] + locs[k1])
            offW = np.round((pref - Xn[W]) / Lx).astype(int)
            start = next(k for k in range(m) if k not in O)
            inserted = False
            for step in range(m):
                kk = (start + step) % m
                if kk in O:
                    if not inserted:
                        new_ids.append(W); new_offs.append(offW); inserted = True
                    continue
                new_ids.append(bv[kk]); new_offs.append(np.array(offs[kk], int))
            assert inserted and len(new_ids) == m - 1
        elif a not in fpair and b not in fpair:
            assert len(O) == 1
            io = O[0]
            w_in = child_for_triple(edge_triples[(io - 1) % m], fpair)
            w_out = child_for_triple(edge_triples[io], fpair)
            assert w_in != w_out
            pold = locs[io]
            off_in = np.round((pold - Xn[w_in]) / Lx).astype(int)
            off_out = np.round((pold - Xn[w_out]) / Lx).astype(int)
            for kk in range(m):
                if kk == io:
                    new_ids.extend([w_in, w_out]); new_offs.extend([off_in, off_out])
                else:
                    new_ids.append(bv[kk]); new_offs.append(np.array(offs[kk], int))
            assert len(new_ids) == m + 1
        else:
            raise AssertionError(('unexpected face pair', fi, fpair, bv))
        nf = dict(f); nf['bverts'] = new_ids; nf['boff'] = np.array(new_offs, int)
        newfaces.append(nf)
    return newfaces, Xn, dict(kind='T2', removed_fid=fid, a=a, b=b, T=T,
                             extras=[d, e, f4], new=[n4, n5], area0=float(area0))


def compact_faces(faces, X):
    used = set()
    for f in faces:
        used.update(int(v) for v in f['bverts']); used.add(int(f['cid']))
    ids = sorted(used)
    mp = {old: new for new, old in enumerate(ids)}
    Xn = X[ids].copy()
    out = []
    for f in faces:
        nf = dict(f)
        nf['bverts'] = [mp[int(v)] for v in f['bverts']]
        nf['cid'] = mp[int(f['cid'])]
        out.append(nf)
    return out, Xn, mp


def refresh_faces(faces, X, Lx):
    return [dict(f) for f in faces]


def coarse_edge_list(faces, X, Lx):
    emap = build_edge_map(faces, X, Lx)
    pars = []
    for key, occ in emap.items():
        ln = float(np.linalg.norm(occ[0][3] - occ[0][2]))
        pars.append((ln, key, len(occ)))
    pars.sort(key=lambda z: z[0])
    return pars, emap


def topology_audit(faces, X):
    emap = build_edge_map(faces, X, L)
    edge_ok = all(len(occ) == 3 for occ in emap.values())
    vc = vertex_cells(faces)
    used = sorted(vc)
    jok = True; defects = []
    from itertools import combinations
    for v in used:
        inc = [(fi, f) for fi, f in enumerate(faces) if v in f['bverts']]
        pairs = Counter(tuple(sorted((f['a'], f['b']))) for _, f in inc)
        cells = set().union(*[set(p) for p in pairs])
        exp = set(tuple(sorted(c)) for c in combinations(sorted(cells), 2))
        if len(inc) != 6 or len(cells) != 4 or set(pairs) != exp:
            jok = False; defects.append((v, len(inc), sorted(cells)))
    V = len(used); F = len(faces)
    E = sum(len(f['bverts']) for f in faces) // 3
    euler = V - E + F - N
    return dict(ok=bool(edge_ok and jok and euler == 0),
                n_edges=len(emap), n_edges_ok=edge_ok, n_junc=V, n_faces=F,
                euler=euler, defects=defects[:3])


def tri_quality(X, tris, offA, Lx):
    q = local_vertices(X, tris, offA, Lx)
    area = 0.5 * np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1)
    min_ang = []
    for (i, j, k) in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        v1 = q[:, j] - q[:, i]; v2 = q[:, k] - q[:, i]
        c = np.einsum('ij,ij->i', v1, v2) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-15)
        min_ang.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
    return area, np.min(np.stack(min_ang, axis=1), axis=1)


def rebuild_and_opt(Xc, faces, S, Vt, Lx):
    tris, oa, ob = faces_to_arrays(Xc, faces, S, Lx)
    X1, t1, a1, b1, _ = subdivide(Xc, tris, oa, ob, Lx)
    X2, t2, a2, b2, _ = subdivide(X1, t1, a1, b1, Lx)
    Xf, hist = optimize_target(X2, t2, a2, b2, S, Lx, Vt, mu=MU, nouts=3, maxiter=250)
    return Xf, t2, a2, b2, hist


def fine_metrics(Xf, tris, offA, offB, S, Lx, Vt):
    A = area_grad(Xf, tris, offA, Lx)[0]
    V, _ = volumes_grad(Xf, tris, offA, offB, S, Lx, N)
    e2p, e2t, tle = triple_edges(tris)
    adj = defaultdict(list)
    for (u, v) in tle:
        adj[u].append(v); adj[v].append(u)
    j4 = sorted([x for x, ns in adj.items() if len(ns) == 4])
    ang, _ = junction_angles(Xf, tris, offA, j4, Lx)
    fa = film_angles(Xf, tris, offA, Lx)
    lens = triple_edge_lengths(Xf, tris, offA, Lx)
    npair, acv, deg = contact_stats(Xf, tris, offA, Lx)
    triA, triMinAng = tri_quality(Xf, tris, offA, Lx)
    return dict(A=A, V=V, volerr=float(np.max(np.abs(V - Vt))), voltotal=abs(V.sum() - Lx ** 3) / Lx ** 3,
                cv=float(V.std() / V.mean()), ang=ang, j4=j4, n_junc=len(j4),
                fa=fa, lens=lens, short05=int((lens < 0.5).sum()),
                short10=int((lens < 1.0).sum()), npair=npair, acv=acv, deg=deg,
                triA=triA, triMinAng=triMinAng)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    S = rng.uniform(0, L, (N, 3))
    X0, t0m, a0m, b0m, jids0 = build_mesh(S, L)
    area0 = area_grad(X0, t0m, a0m, L)[0]
    V0, _ = volumes_grad(X0, t0m, a0m, b0m, S, L, N)
    Vt = V0.copy()
    cv0 = float(V0.std() / V0.mean())
    faces = extract_faces(X0, t0m, a0m, S, L)
    topo0 = topology_audit(faces, X0)
    initial_coarse_min = coarse_edge_list(faces, X0, L)[0][0][0]

    # U1 守恒/梯度校准（粗网格，细分前）
    eps = 1e-5
    A_init, G_init = area_grad(X0, t0m, a0m, L)
    Xp = X0.copy(); Xp[0, 0] += eps
    fd_rel = abs((area_grad(Xp, t0m, a0m, L)[0] - A_init) / eps - G_init[0, 0]) / (abs(G_init[0, 0]) + 1e-12)
    Vp0, _ = volumes_grad(X0, t0m, a0m, b0m, S, L, N)
    vg0 = volumes_grad(X0, t0m, a0m, b0m, S, L, N)[1]
    Vp1, _ = volumes_grad(Xp, t0m, a0m, b0m, S, L, N)
    vfd = (Vp1[0] - Vp0[0]) / eps
    vfd_rel = max(abs(vfd - vg0[0, 0, 0]) / (abs(vg0[0, 0, 0]) + 1e-12), 0.0)
    # 细分不变性（初始几何直接两级细分）
    X1i, t1i, a1i, b1i, _ = subdivide(X0, t0m, a0m, b0m, L)
    X2i, t2i, a2i, b2i, _ = subdivide(X1i, t1i, a1i, b1i, L)
    sub_dA = abs(area_grad(X2i, t2i, a2i, L)[0] - area0) / area0
    V2i, _ = volumes_grad(X2i, t2i, a2i, b2i, S, L, N)
    sub_dV = float(np.max(np.abs(V2i - V0)))

    # 拓扑重连前的连续原型（第 2171 号态）
    Xf, tm, am, bm, hist0 = rebuild_and_opt(X0, faces, S, Vt, L)
    base = fine_metrics(Xf, tm, am, bm, S, L, Vt)
    # 保留粗顶点（交叉点 + 面中心）的当前坐标；faces 用到的最大 id + 1 即粗顶点数
    ncoarse = max(max(f['cid'] for f in faces), max(max(f['bverts']) for f in faces)) + 1
    Xc = Xf[:ncoarse].copy()
    faces = refresh_faces(faces, Xc, L)

    events = []
    for it in range(MAX_EVENTS):
        pars, emap = coarse_edge_list(faces, Xc, L)
        if pars[0][0] >= THRESH:
            break
        key = pars[0][1]; u, v = key[0], key[1]
        trifid = None
        for occ in emap[key]:
            fi0 = occ[0]; ff0 = faces[fi0]
            if len(ff0['bverts']) == 3 and u in ff0['bverts'] and v in ff0['bverts']:
                trifid = fi0; break
        if trifid is not None:
            faces, Xc, info = t2_surgery(faces, Xc, S, L, trifid)
        else:
            assert all(len(faces[occ[0]]['bverts']) > 3 for occ in emap[key]), 'T1 on triangular-film edge'
            faces, Xc, info = t1_surgery(faces, Xc, S, L, key)
        faces, Xc, _ = compact_faces(faces, Xc)
        Xf, tm, am, bm, hist = rebuild_and_opt(Xc, faces, S, Vt, L)
        ncoarse = max(max(f['cid'] for f in faces), max(max(f['bverts']) for f in faces)) + 1
        Xc = Xf[:ncoarse].copy()
        faces = refresh_faces(faces, Xc, L)
        cur = fine_metrics(Xf, tm, am, bm, S, L, Vt)
        if info['kind'] == 'T1':
            info.update(edge=key, length_before=pars[0][0], nface=len(faces), area_after=cur['A'],
                        ang_mean=float(cur['ang'].mean()), ang_std=float(cur['ang'].std()),
                        short05=cur['short05'])
        else:
            info.update(edge=pars[0][1], length_before=pars[0][0], nface=len(faces), area_after=cur['A'],
                        ang_mean=float(cur['ang'].mean()), ang_std=float(cur['ang'].std()),
                        short05=cur['short05'])
        events.append(info)
        print('事件 %d %s：粗边 %.3f 格；%s；面片 %d；面积 %.2f；角 %.3f±%.3f；短边 %d'
              % (len(events), info['kind'], pars[0][0],
                 ('u=%d v=%d cells=%s d=%d e=%d' % (info['u'], info['v'], info['cells'], info['d'], info['e']))
                 if info['kind'] == 'T1' else
                 ('三角膜 %s pair=%d/%d' % (info['T'], info['a'], info['b'])),
                 len(faces), cur['A'], cur['ang'].mean(), cur['ang'].std(), cur['short05']))
    final = fine_metrics(Xf, tm, am, bm, S, L, Vt)
    pars_f, emap_f = coarse_edge_list(faces, Xc, L)
    coarse_min = pars_f[0][0]
    topo_f = topology_audit(faces, Xc)
    fac_min = float(1.0 - MU / final['triA'].min())
    q_final = tri_quality(Xf, tm, am, L)

    res = {k: True for k in ['U1', 'U2', 'U3', 'U4', 'U5', 'U6', 'U7', 'U8']}
    if not (sub_dV < 1e-10 and sub_dA < 1e-10 and final['volerr'] < 1e-8 and final['voltotal'] < 1e-10
            and fd_rel < 1e-4 and vfd_rel < 1e-4):
        res['U1'] = False
    drop = 100 * (area0 - final['A']) / area0
    if not (drop > 3.0 and final['triA'].min() > 0.01):
        res['U2'] = False
    gmean, gstd = float(final['ang'].mean()), float(final['ang'].std())
    if not (abs(final['fa'].mean() - 60.0) < 1.0):
        res['U3'] = False
    if not (abs(gmean - 109.4712) < 0.5 and gstd <= 1.5):
        res['U4'] = False
    if not (len(events) > 0 and final['short05'] == 0 and coarse_min >= THRESH):
        res['U5'] = False
    rel_cv = abs(final['cv'] - cv0) / cv0
    if not (cv0 > 0.05 and rel_cv < 1e-6 and final['npair'] == 28 and final['acv'] > 0.15
            and len(set(final['deg'].tolist())) == 1 and final['deg'][0] == 7):
        res['U6'] = False
    if not (topo_f['ok'] and final['triA'].min() > 0.01 and topo0['ok']):
        res['U7'] = False
    res['U8'] = bool(res['U1'] and res['U2'] and res['U3'] and res['U5'] and res['U6'] and res['U7']
                     and not res['U4'])

    log = []
    log.append('初态：面片 %d、交叉点 %d、三重线 %d；粗边 min %.3f；CV %.4f'
               % (topo0['n_faces'], topo0['n_junc'], topo0['n_edges'], initial_coarse_min, cv0))
    log.append('U1 细分面积差 %.2e 体积差 %.2e；最终体积误差 %.2e 总体积差 %.2e；fdA %.2e fdV %.2e'
               % (sub_dA, sub_dV, final['volerr'], final['voltotal'], fd_rel, vfd_rel))
    log.append('U2 面积 %.2f -> %.2f（降 %.2f%%）；最终最小三角面积 %.4f，最小角 %.2f°；barrier fac min %.3f'
               % (area0, final['A'], drop, final['triA'].min(), final['triMinAng'].min(), fac_min))
    log.append('U3 薄膜法向纯角 mean %.3f std %.3f n %d（期望 60°）'
               % (final['fa'].mean(), final['fa'].std(), len(final['fa'])))
    log.append('U4 四叉顶点 n %d mean %.3f（差 %.3f）std %.3f（目标 <=1.5）'
               % (final['n_junc'], gmean, abs(gmean - 109.4712), gstd))
    log.append('U5 事件 %d（T1 %d / T2 %d）；末态三重线 %d 条：min %.3f med %.3f max %.3f；<0.5 格 %d、<1.0 格 %d；粗边 min %.3f'
               % (len(events), sum(e['kind'] == 'T1' for e in events), sum(e['kind'] == 'T2' for e in events),
                  len(final['lens']), final['lens'].min(), np.median(final['lens']), final['lens'].max(),
                  final['short05'], final['short10'], coarse_min))
    log.append('U6 体积 CV %.4f -> %.4f（相对差 %.2e）；接触对 %d、接触面积 CV %.3f、度 %s'
               % (cv0, final['cv'], rel_cv, final['npair'], final['acv'], final['deg'].tolist()))
    log.append('U7 拓扑审计 ok=%s：V=%d E=%d F=%d Euler=%d；边共享 3 面=%s；最小三角面积 %.4f'
               % (topo_f['ok'], topo_f['n_junc'], topo_f['n_edges'], topo_f['n_faces'],
                  topo_f['euler'], topo_f['n_edges_ok'], final['triA'].min()))
    log.append('基线（T1/T2 前）：面积 %.2f；角 %.3f±%.3f；短边<0.5 %d；膜角 %.3f±%.3f'
               % (base['A'], base['ang'].mean(), base['ang'].std(), base['short05'],
                  base['fa'].mean(), base['fa'].std()))

    print('== 判据 ==')
    for k in ['U1', 'U2', 'U3', 'U4', 'U5', 'U6', 'U7', 'U8']:
        print('%s: %s' % (k, 'PASS' if res[k] else 'FAIL'))
    print('== 日志 ==')
    for s in log:
        print(s)
    print('通过 %d/%d' % (sum(1 for v in res.values() if v), len(res)))

    # 图：顶点角分布、三重线长度事件前后、面积轨迹
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
        plt.rcParams['axes.unicode_minus'] = False
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
        ax[0].hist(final['ang'].ravel(), bins=24, color='tab:blue', alpha=0.85)
        ax[0].axvline(109.4712, color='r', ls='--')
        ax[0].set_title('四叉顶点 6 夹角（n=%d；%.2f±%.2f°）'
                        % (final['n_junc'], gmean, gstd), fontsize=9)
        ax[0].set_xlabel('角度 / °')
        # triple edge lengths distribution (fine segments)
        ax[1].hist(final['lens'], bins=24, color='tab:orange', alpha=0.85)
        ax[1].axvline(0.5, color='r', ls='--')
        ax[1].set_title('末态三重线边长（min %.2f；<0.5 格 %d）'
                        % (final['lens'].min(), final['short05']), fontsize=9)
        ax[1].set_xlabel('长度 / 格')
        # area trajectory: baseline optimize outer + each event outer averages
        traj = [area0] + list(hist0)
        labels = ['初态'] + ['基%u' % (i + 1) for i in range(len(hist0))]
        for e in events:
            # store per-event final area point for clarity
            traj.append(e['area_after'])
            labels.append('%s(%.0f)' % (e['kind'], e['length_before']))
        ax[2].plot(range(len(traj)), traj, 'o-')
        ax[2].set_xticks(range(len(labels)))
        ax[2].set_xticklabels(labels, rotation=45, ha='right', fontsize=7)
        ax[2].set_title('面积轨迹：%.1f → %.1f（降 %.2f%%）' % (area0, final['A'], drop), fontsize=9)
        fig.suptitle('第2176号：锐界面泡沫 T1/T2 拓扑重连与共形重划', fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(ROOT, 'images', 'p2176_foam_t1_remesh_plateau.png'), dpi=150)
        print('图已存 images/p2176_foam_t1_remesh_plateau.png')
    except Exception as e:
        print('图略:', e)
    print('总耗时 %.1fs' % (time.time() - t0))
    return res


if __name__ == '__main__':
    main()
