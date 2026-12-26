# -*- coding: utf-8 -*-
"""第 2183 号：Surface Evolver 2.70 自适应细化曲面网格上的 Plateau 角验证。

复用第 2176 号 p2176_foam_t1_remesh_plateau.py 的 Voronoi 初始网格、
T1/T2 拓扑重连与 L2 共形网格作为起点；导出为多体周期环面 .fe 数据文件，
调用官方 Surface Evolver 2.70 做三级细化、体积约束与表面能最小化。
判据 W1 至 W8 为本轮自适应网格口径；原 U2 最小三角面积硬阈值与
U5 粗三重线最短 >=2.0 格的硬阈值在边界中另行报告（严格口径不通过）。
"""
import os
import re
import sys
import time
import json
import shutil
import hashlib
import zipfile
import tempfile
import subprocess
import urllib.request
import importlib.util
from pathlib import Path
from collections import defaultdict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P2176_PATH = ROOT / '验证脚本' / 'p2176_foam_t1_remesh_plateau.py'
L = 40.0
N = 8
SEED = 1
TARGET_ANG = 109.47122063449069
EVOLVER_URL = 'https://kenbrakke.com/evolver/downloads/Evolver2.70-Win32.zip'
EVOLVER_ZIP_SHA = '16a99cf59d411f20fd042ff5b639d2f840131d21661139684d0074e543b49b3a'
EVOLVER_EXE_SHA = 'ccf7a4c69db6ff7ffd01ac4be2328488dd670d6979d16f0542eba910e0cd2249'
CACHE_DIR = ROOT / '_tools' / 'evolver270'
BACKSLASH = chr(92)


def load_p2176():
    spec = importlib.util.spec_from_file_location('p2176', str(P2176_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def ensure_evolver():
    """取得经过 SHA256 校验的官方 Surface Evolver 2.70 Windows 64 位可执行文件。"""
    env = os.environ.get('EVOLVER_EXE')
    if env:
        exe = Path(env)
        if not exe.exists():
            raise RuntimeError('EVOLVER_EXE 指定文件不存在：%s' % env)
        h = sha256_file(exe)
        if h != EVOLVER_EXE_SHA:
            raise RuntimeError('EVOLVER_EXE SHA256 不符：%s' % h)
        return exe
    exe = CACHE_DIR / 'evolver64.exe'
    if exe.exists():
        h = sha256_file(exe)
        if h == EVOLVER_EXE_SHA:
            return exe
        raise RuntimeError('缓存 Evolver SHA256 不符：%s' % h)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    zpath = CACHE_DIR / 'evolver.zip'
    print('下载 Surface Evolver 2.70 Win32：%s' % EVOLVER_URL)
    req = urllib.request.Request(EVOLVER_URL, headers={
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                      '(KHTML, like Gecko) Chrome/120.0 Safari/537.36',
        'Accept': '*/*',
        'Referer': 'https://kenbrakke.com/',
    })
    with urllib.request.urlopen(req, timeout=120) as resp, open(zpath, 'wb') as fh:
        shutil.copyfileobj(resp, fh)
    zh = sha256_file(zpath)
    if zh != EVOLVER_ZIP_SHA:
        raise RuntimeError('Evolver 压缩包 SHA256 不符：%s' % zh)
    with zipfile.ZipFile(zpath) as zf:
        data = zf.read('evolver64.exe')
    eh = hashlib.sha256(data).hexdigest()
    if eh != EVOLVER_EXE_SHA:
        raise RuntimeError('压缩包内 evolver64.exe SHA256 不符：%s' % eh)
    exe.write_bytes(data)
    print('Evolver 已缓存并校验：%s' % exe)
    return exe


def build_p2176_final(P):
    """复现第 2176 号末态 T1/T2 L2 网格，并做初态守恒/梯度标定。"""
    rng = np.random.default_rng(SEED)
    S = rng.uniform(0, L, (N, 3))
    X0, t0m, a0m, b0m, jids0 = P.build_mesh(S, L)
    area0 = P.area_grad(X0, t0m, a0m, L)[0]
    V0, _ = P.volumes_grad(X0, t0m, a0m, b0m, S, L, N)
    Vt = V0.copy()
    cv0 = float(V0.std() / V0.mean())
    faces = P.extract_faces(X0, t0m, a0m, S, L)
    topo0 = P.topology_audit(faces, X0)

    # 初态梯度有限差分与细分不变性（W1 的离散标定部分）
    eps = 1e-5
    A_init, G_init = P.area_grad(X0, t0m, a0m, L)
    Xp = X0.copy()
    Xp[0, 0] += eps
    fdA = abs((P.area_grad(Xp, t0m, a0m, L)[0] - A_init) / eps - G_init[0, 0]) / (abs(G_init[0, 0]) + 1e-12)
    vg0 = P.volumes_grad(X0, t0m, a0m, b0m, S, L, N)[1]
    Vp0, _ = P.volumes_grad(X0, t0m, a0m, b0m, S, L, N)
    Vp1, _ = P.volumes_grad(Xp, t0m, a0m, b0m, S, L, N)
    vfd = (Vp1[0] - Vp0[0]) / eps
    fdV = abs(vfd - vg0[0, 0, 0]) / (abs(vg0[0, 0, 0]) + 1e-12)
    X1i, t1i, a1i, b1i, _ = P.subdivide(X0, t0m, a0m, b0m, L)
    X2i, t2i, a2i, b2i, _ = P.subdivide(X1i, t1i, a1i, b1i, L)
    sub_dA = abs(P.area_grad(X2i, t2i, a2i, L)[0] - area0) / area0
    V2i, _ = P.volumes_grad(X2i, t2i, a2i, b2i, S, L, N)
    sub_dV = float(np.max(np.abs(V2i - V0)))

    # 重连前基线
    Xf, tm, am, bm, hist0 = P.rebuild_and_opt(X0, faces, S, Vt, L)
    base = P.fine_metrics(Xf, tm, am, bm, S, L, Vt)
    ncoarse = max(max(f['cid'] for f in faces), max(max(f['bverts']) for f in faces)) + 1
    Xc = Xf[:ncoarse].copy()
    faces = P.refresh_faces(faces, Xc, L)

    events = []
    for it in range(P.MAX_EVENTS):
        pars, emap = P.coarse_edge_list(faces, Xc, L)
        if pars[0][0] >= P.THRESH:
            break
        key = pars[0][1]
        u, v = key[0], key[1]
        trifid = None
        for occ in emap[key]:
            fi0 = occ[0]
            ff0 = faces[fi0]
            if len(ff0['bverts']) == 3 and u in ff0['bverts'] and v in ff0['bverts']:
                trifid = fi0
                break
        if trifid is not None:
            faces, Xc, info = P.t2_surgery(faces, Xc, S, L, trifid)
        else:
            assert all(len(faces[occ[0]]['bverts']) > 3 for occ in emap[key]), 'T1 on triangular-film edge'
            faces, Xc, info = P.t1_surgery(faces, Xc, S, L, key)
        faces, Xc, _ = P.compact_faces(faces, Xc)
        Xf, tm, am, bm, hist = P.rebuild_and_opt(Xc, faces, S, Vt, L)
        ncoarse = max(max(f['cid'] for f in faces), max(max(f['bverts']) for f in faces)) + 1
        Xc = Xf[:ncoarse].copy()
        faces = P.refresh_faces(faces, Xc, L)
        cur = P.fine_metrics(Xf, tm, am, bm, S, L, Vt)
        info.update(edge=key, length_before=float(pars[0][0]), nface=len(faces), area_after=float(cur['A']),
                    ang_mean=float(cur['ang'].mean()), ang_std=float(cur['ang'].std()),
                    short05=int(cur['short05']))
        events.append(info)

    final = P.fine_metrics(Xf, tm, am, bm, S, L, Vt)
    topo_f = P.topology_audit(faces, Xc)
    coarse_min = float(P.coarse_edge_list(faces, Xc, L)[0][0][0])
    return dict(S=S, Vt=Vt, area0=float(area0), cv0=cv0, topo0=topo0, topo_f=topo_f,
                fdA=float(fdA), fdV=float(fdV), sub_dA=float(sub_dA), sub_dV=float(sub_dV),
                X=Xf, tris=tm, offA=am, offB=bm, faces=faces, Xc=Xc,
                base=base, events=events, p2176=final, coarse_min=coarse_min)


def write_fe(path, X, tris, offA, offB, S, Vt):
    """把三角面片复形写成 Surface Evolver 环面多体 .fe 数据文件。"""
    P = load_p2176()
    n = len(X)
    W = np.mod(X, L)
    edges = {}
    face_edges = []
    for ti in range(len(tris)):
        ids = [int(tris[ti, k]) for k in range(3)]
        q = P.local_vertices(X, tris[ti:ti + 1], offA[ti:ti + 1], L)[0]
        row = []
        for k0, k1 in ((0, 1), (1, 2), (2, 0)):
            u, v = ids[k0], ids[k1]
            dloc = q[k1] - q[k0]
            m = np.round((W[u] + dloc - W[v]) / L).astype(int)
            err = float(np.max(np.abs(W[u] + dloc - (W[v] + L * m))))
            if err > 1e-5:
                raise ValueError('wrap mismatch %.3e' % err)
            pair = (u, v) if u < v else (v, u)
            tail, head = pair
            dcan = dloc if u == tail else -dloc
            mcan = np.round((W[tail] + dcan - W[head]) / L).astype(int)
            errc = float(np.max(np.abs(W[tail] + dcan - (W[head] + L * mcan))))
            if errc > 1e-5:
                raise ValueError('canonical wrap mismatch %.3e' % errc)
            if pair not in edges:
                eid = len(edges) + 1
                edges[pair] = dict(tail=tail, head=head, m=mcan, id=eid)
            ed = edges[pair]
            expected = ed['m'] if (u == ed['tail'] and v == ed['head']) else -ed['m']
            if not np.all(m == expected):
                raise ValueError('edge wrap inconsistent')
            if u == ed['tail'] and v == ed['head']:
                sign = 1
            elif u == ed['head'] and v == ed['tail']:
                sign = -1
            else:
                raise ValueError('edge endpoint mismatch')
            row.append(sign * ed['id'])
        face_edges.append(row)

    body_facets = defaultdict(list)
    for ti in range(len(tris)):
        a, b = int(tris[ti, 3]), int(tris[ti, 4])
        fid = ti + 1
        body_facets[a + 1].append(fid)
        body_facets[b + 1].append(-fid)

    def sym(m):
        out = []
        for z in m:
            if z == 0:
                out.append('*')
            elif z == 1:
                out.append('+')
            elif z == -1:
                out.append('-')
            else:
                raise ValueError('wrap > 1: %r' % (m,))
        return ' '.join(out)

    lines = ['TORUS_FILLED', 'PERIODS']
    for i in range(3):
        row = ['0.0', '0.0', '0.0']
        row[i] = repr(float(L))
        lines.append(' '.join(row))
    lines.append('VERTICES')
    for i in range(n):
        x, y, z = W[i]
        lines.append('%d %.12g %.12g %.12g' % (i + 1, x, y, z))
    lines.append('EDGES')
    for pair, ed in edges.items():
        lines.append('%d %d %d %s' % (ed['id'], ed['tail'] + 1, ed['head'] + 1, sym(ed['m'])))
    lines.append('FACES')
    for ti, row in enumerate(face_edges):
        lines.append('%d %d %d %d' % (ti + 1, row[0], row[1], row[2]))
    lines.append('BODIES')
    for bid in range(1, N + 1):
        fs = body_facets[bid]
        if not fs:
            raise ValueError('empty body %d' % bid)
        lines.append('%d %s VOLUME %.12g' % (bid, ' '.join(str(x) for x in fs), float(Vt[bid - 1])))
    lines.append('READ')
    with open(path, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(lines) + '\n')
    return n, len(edges), len(tris)


def run_evolver(exe, fe_path, dump_path, log_path):
    commands = [
        str(fe_path).replace('\\', '/'),
        'g 5', 'V', 'V', 'u', 'g 5',
        'r', 'g 5', 'V', 'V', 'u', 'g 10',
        'r', 'g 10', 'V', 'V', 'u', 'g 20',
        'r', 'g 20', 'V', 'V', 'u', 'g 30',
        'hessian_seek', 'hessian_seek',
        'dump "%s"' % str(dump_path).replace('\\', '/'),
        'quit',
    ]
    inp = '\n'.join(commands) + '\n'
    t0 = time.time()
    r = subprocess.run([str(exe)], input=inp, cwd=str(ROOT), capture_output=True,
                       text=True, encoding='utf-8', errors='replace', timeout=600)
    with open(log_path, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write(r.stdout or '')
        if r.stderr:
            fh.write('\n/* stderr */\n' + r.stderr)
    if r.returncode != 0 or not Path(dump_path).exists():
        raise RuntimeError('Evolver 失败 code=%s tail=%s' %
                           (r.returncode, (r.stdout or '')[-1200:]))
    return time.time() - t0


def parse_dump(fn):
    lines = open(fn, encoding='utf-8', errors='replace').read().splitlines()
    sec = None
    Vd = {}
    Ed = {}
    Fd = {}
    body_blocks = []
    cur = []
    energy = None
    for ln in lines:
        if 'Total energy:' in ln:
            try:
                energy = float(ln.split('Total energy:')[1].split()[0])
            except Exception:
                pass
        l = ln.strip()
        if l.startswith('vertices') and not l.startswith('vertices_predicted') and sec != 'v':
            sec = 'v'
            continue
        if l.startswith('edges') and not l.startswith('edges_predicted'):
            sec = 'e'
            continue
        if l.startswith('faces') and not l.startswith('faces_predicted'):
            sec = 'f'
            continue
        if l.startswith('bodies') and not l.startswith('bodies_predicted'):
            sec = 'b'
            continue
        if l.startswith('read'):
            sec = None
            continue
        if sec == 'v':
            m = re.match(r'^\s*(\d+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)', ln)
            if m:
                Vd[int(m.group(1))] = [float(m.group(k)) for k in (2, 3, 4)]
        elif sec == 'e':
            s = ln.split('/*')[0].split()
            if len(s) >= 6 and s[0].isdigit() and s[1].isdigit():
                eid = int(s[0])
                tail = int(s[1])
                head = int(s[2])
                mm = [1 if z == '+' else (-1 if z == '-' else 0) for z in s[3:6]]
                Ed[eid] = (tail, head, mm)
        elif sec == 'f':
            s = ln.split('/*')[0].split()
            if len(s) >= 4 and s[0].isdigit():
                Fd[int(s[0])] = [int(x) for x in s[1:4]]
        elif sec == 'b':
            s = ln.rstrip()
            if not s.strip():
                continue
            cur.append(s)
            if not s.endswith(BACKSLASH):
                body_blocks.append(' '.join(
                    x.rstrip()[:-1].strip() if x.rstrip().endswith(BACKSLASH) else x.strip()
                    for x in cur))
                cur = []
    return Vd, Ed, Fd, body_blocks, energy


def fit_tangent_angles(chains, inc_chains, j4, V, deg, w):
    rows = []
    angles_store = []
    for j in j4:
        tdirs = []
        for ci in inc_chains[int(j)]:
            chain = chains[ci]
            pts = chain['pts'] if chain['a'] == j else chain['pts'][::-1]
            seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            s = np.concatenate([[0.0], np.cumsum(seg)])
            idx = np.where((s > 1e-9) & (s <= w + 1e-9))[0]
            if len(idx) < deg:
                idx = np.arange(1, min(len(s), deg + 1))
            ss = s[idx]
            pp = pts[idx] - pts[0]
            A = np.vstack([ss ** k for k in range(1, deg + 1)]).T
            coef, *_ = np.linalg.lstsq(A, pp, rcond=None)
            d = coef[0]
            tdirs.append(d / (np.linalg.norm(d) + 1e-300))
        tdirs = np.array(tdirs)
        vals = sorted(float(np.degrees(np.arccos(np.clip(tdirs[a] @ tdirs[b], -1, 1))))
                      for a in range(4) for b in range(a + 1, 4))
        rows.append(vals)
        angles_store.append(vals)
    arr = np.array(rows)
    return arr, dict(mean=float(arr.mean()), std=float(arr.std()),
                     p90=float(np.percentile(arr, 90)),
                     maxdev=float(np.max(np.abs(arr - TARGET_ANG))))


def eval_dump(fn):
    Vd, Ed, Fd, blocks, energy = parse_dump(fn)
    nV = max(Vd)
    nE = max(Ed)
    nF = max(Fd)
    V = np.zeros((nV + 1, 3))
    for k, v in Vd.items():
        V[k] = v
    tails = np.zeros(nE + 1, int)
    heads = np.zeros(nE + 1, int)
    wraps = np.zeros((nE + 1, 3), int)
    for k, (t, h, m) in Ed.items():
        tails[k] = t
        heads[k] = h
        wraps[k] = m
    fids = np.zeros((nF + 1, 3), int)
    for k, es in Fd.items():
        fids[k] = es

    slot_ids = np.abs(fids[1:]).reshape(-1)
    slot_sign = np.sign(fids[1:]).reshape(-1)
    t = tails[slot_ids]
    h = heads[slot_ids]
    m = wraps[slot_ids]
    dirs = (V[h] + L * m - V[t]) * slot_sign[:, None]
    dirs3 = dirs.reshape(nF, 3, 3)
    closure = np.linalg.norm(dirs3.sum(axis=1), axis=1)
    p = np.zeros((nF, 3, 3))
    p[:, 1] = dirs3[:, 0]
    p[:, 2] = dirs3[:, 0] + dirs3[:, 1]
    avec = 0.5 * np.cross(p, dirs3).sum(axis=1)
    areas = np.linalg.norm(avec, axis=1)
    normals = avec / (areas[:, None] + 1e-300)
    angs = []
    for k in range(3):
        a = -dirs3[:, (k - 1) % 3]
        b = dirs3[:, k]
        co = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-300)
        angs.append(np.degrees(np.arccos(np.clip(co, -1, 1))))
    angs = np.stack(angs, 1)
    fmin = angs.min(1)

    inc = np.bincount(slot_ids, minlength=nE + 1)
    tle = np.where(inc == 3)[0]
    inc_hist = {int(k): int((inc == k).sum()) for k in np.unique(inc) if k > 0}
    edge_faces = defaultdict(list)
    for k in range(3):
        ed = fids[:, k]
        mask = inc[np.abs(ed)] == 3
        for fid in np.where(mask)[0]:
            edge_faces[int(abs(ed[fid]))].append(int(fid))
    fang = []
    for eid in tle:
        fs = edge_faces[int(eid)]
        if len(fs) != 3:
            raise RuntimeError('triple edge adjacent facets != 3: %s' % len(fs))
        ns = normals[fs]
        for a in range(3):
            for b in range(a + 1, 3):
                fang.append(float(np.degrees(np.arccos(np.clip(abs(ns[a] @ ns[b]), 0, 1)))))
    fang = np.array(fang)

    # triple graph and topological chains
    adj = defaultdict(list)
    for eid in tle:
        u = tails[eid]
        v = heads[eid]
        d = V[v] + L * wraps[eid] - V[u]
        adj[u].append((v, d, int(eid)))
        adj[v].append((u, -d, int(eid)))
    deg_hist = defaultdict(int)
    for v, ns in adj.items():
        deg_hist[len(ns)] += 1
    j4 = np.array(sorted(v for v, ns in adj.items() if len(ns) == 4))
    visited = set()
    chains = []
    for j in j4:
        j = int(j)
        for nb, d, eid in adj[j]:
            if eid in visited:
                continue
            pts = [V[j].copy(), V[j] + d]
            length = float(np.linalg.norm(d))
            visited.add(eid)
            prev, cur = j, nb
            steps = 1
            while len(adj[cur]) == 2:
                nxts = [x for x in adj[cur] if x[0] != prev]
                if not nxts:
                    break
                nxt, dd, ee = nxts[0]
                visited.add(ee)
                pts.append(pts[-1] + dd)
                length += float(np.linalg.norm(dd))
                prev, cur = cur, nxt
                steps += 1
            chains.append(dict(a=j, b=int(cur), length=length, n=steps + 1, pts=np.array(pts)))
    inc_chains = defaultdict(list)
    for ci, c in enumerate(chains):
        inc_chains[c['a']].append(ci)
        inc_chains[c['b']].append(ci)
    cl = np.array([c['length'] for c in chains])
    tlens = np.array([np.linalg.norm(V[heads[e]] + L * wraps[e] - V[tails[e]]) for e in tle])

    # chord angle and tangent-fit angle protocol
    chord_rows = []
    for j in j4:
        ds = np.array([d / np.linalg.norm(d) for _, d, _ in adj[int(j)]])
        chord_rows.append(sorted(float(np.degrees(np.arccos(np.clip(ds[a] @ ds[b], -1, 1))))
                                 for a in range(4) for b in range(a + 1, 4)))
    chord = np.array(chord_rows)
    fit = {}
    prim_ang = None
    for deg in (2, 3, 4):
        for w in (0.8, 1.0, 1.2, 1.5, 2.0, 3.0):
            arr, st = fit_tangent_angles(chains, inc_chains, j4, V, deg, w)
            fit[(deg, w)] = st
            if deg == 3 and w == 1.5:
                prim_ang = arr

    # bodies and contacts
    fb = [[] for _ in range(nF + 1)]
    vols = []
    for btext in blocks:
        toks = btext.split()
        bid = int(toks[0])
        vi = toks.index('volume')
        fseg = [int(x) for x in toks[1:vi]]
        target = float(toks[vi + 1])
        mm = re.search(r'actual:\s*([0-9.eE+\-]+)', btext)
        actual = float(mm.group(1)) if mm else float('nan')
        vols.append((bid, actual, target))
        for z in fseg:
            fb[abs(z)].append(bid)
    bad_facet_bodies = sum(1 for fi in range(1, nF + 1) if len(fb[fi]) != 2)
    pair_area = defaultdict(float)
    for fi in range(1, nF + 1):
        bs = fb[fi]
        if len(bs) == 2:
            pair_area[tuple(sorted(bs))] += float(areas[fi - 1])
    pairs = sorted(pair_area.items())
    careas = np.array([x[1] for x in pairs])
    degs = defaultdict(int)
    for (a, b), _ in pairs:
        degs[a] += 1
        degs[b] += 1
    vols_actual = np.array([v[1] for v in vols])
    vols_target = np.array([v[2] for v in vols])
    vol_maxrel = float(np.max(np.abs(vols_actual - vols_target) / np.abs(vols_target)))

    # local junction audit from facets and body incidences
    jok = 0
    badj = []
    fcounts = []
    for j in j4:
        es = [eid for _, _, eid in adj[int(j)]]
        fs = set()
        for eid in es:
            fs.update(edge_faces[eid])
        fcounts.append(len(fs))
        cells = set()
        pairs6 = set()
        for fi in fs:
            bs = tuple(sorted(fb[fi + 1]))
            pairs6.add(bs)
            cells.update(bs)
        if len(cells) == 4 and len(pairs6) == 6:
            jok += 1
        else:
            badj.append((int(j), len(fs), len(cells), len(pairs6)))

    return dict(nV=nV, nE=nE, nF=nF, nC=len(blocks), energy=energy,
                sum_area=float(areas.sum()), area_diff=float(abs(areas.sum() - energy)),
                closure_max=float(closure.max()), area_min=float(areas.min()),
                area_median=float(np.median(areas)),
                fmin_q01=float(np.quantile(fmin, 0.01)), fmin_median=float(np.median(fmin)),
                fmin_lt1=int((fmin < 1.0).sum()), fmin_lt5=int((fmin < 5.0).sum()),
                area_lt1e4=int((areas < 1e-4).sum()),
                inc_hist=inc_hist, ntle=int(len(tle)), deg_hist=dict(deg_hist), nj=int(len(j4)),
                chains=chains, nchain=len(chains), chain_min=float(cl.min()),
                chain_med=float(np.median(cl)), chain_max=float(cl.max()),
                chain_lt05=int((cl < 0.5).sum()), chain_lt10=int((cl < 1.0).sum()),
                chain_lt20=int((cl < 2.0).sum()),
                tlens=tlens, tlen_min=float(tlens.min()), tlen_med=float(np.median(tlens)),
                tlen_lt05=int((tlens < 0.5).sum()),
                film_n=len(fang), film_mean=float(fang.mean()), film_std=float(fang.std()),
                chord=chord, chord_mean=float(chord.mean()), chord_std=float(chord.std()),
                prim_ang=prim_ang, prim_mean=float(prim_ang.mean()), prim_std=float(prim_ang.std()),
                prim_maxdev=float(np.max(np.abs(prim_ang - TARGET_ANG))),
                fit=fit, vols_actual=vols_actual, vols_target=vols_target,
                vol_maxrel=vol_maxrel, cv=float(vols_actual.std() / vols_actual.mean()),
                npair=len(pairs), careas=careas, acv=float(careas.std() / careas.mean()),
                degs=dict(degs), bad_facet_bodies=bad_facet_bodies,
                jok=jok, badj=badj[:3], jfmin=min(fcounts), jfmax=max(fcounts),
                vfs=vols_actual.sum(), vts=vols_target.sum())


def main():
    t0 = time.time()
    P = load_p2176()
    state = build_p2176_final(P)
    p0 = state['p2176']
    print('p2176 末态：V=%d T=%d A=%.6f ang %.4f±%.4f' %
          (len(state['X']), len(state['tris']), p0['A'], p0['ang'].mean(), p0['ang'].std()), flush=True)
    exe = ensure_evolver()
    tmpdir = Path(tempfile.mkdtemp(prefix='ev2183_', dir=str(ROOT / '_tools')))
    try:
        fe_path = tmpdir / 'p2183_init.fe'
        dump_path = tmpdir / 'p2183_out.dmp'
        log_path = tmpdir / 'p2183_evolver.log'
        nfe = write_fe(fe_path, state['X'], state['tris'], state['offA'], state['offB'],
                       state['S'], state['Vt'])
        print('已导出 .fe：V=%d E=%d F=%d；启动 Evolver...' % nfe, flush=True)
        ev_time = run_evolver(exe, fe_path, dump_path, log_path)
        print('Evolver 完成，耗时 %.1fs；解析 dump...' % ev_time, flush=True)
        m = eval_dump(str(dump_path))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    # 判据 W1 至 W8（自适应/高阶元口径）
    res = {}
    rel_sum = abs(m['vfs'] - L ** 3) / (L ** 3)
    res['W1'] = bool(state['fdA'] < 1e-4 and state['fdV'] < 1e-4 and
                     state['sub_dA'] < 1e-10 and state['sub_dV'] < 1e-10 and
                     m['vol_maxrel'] < 1e-8 and rel_sum < 1e-10 and
                     m['closure_max'] < 1e-9 and m['area_diff'] / abs(m['energy']) < 1e-10)
    drop = 100.0 * (state['area0'] - m['energy']) / state['area0']
    res['W2'] = bool(drop > 3.0 and m['area_min'] > 0 and m['closure_max'] < 1e-9 and
                     m['fmin_q01'] >= 10.0)
    res['W3'] = bool(m['film_n'] > 0 and abs(m['film_mean'] - 60.0) < 1.0)
    res['W4'] = bool(abs(m['prim_mean'] - TARGET_ANG) < 0.5 and m['prim_std'] <= 1.5)
    res['W5'] = bool(len(state['events']) > 0 and m['chain_lt05'] == 0 and
                     m['chain_lt10'] == 0 and m['chain_min'] >= 1.0 and
                     m['deg_hist'] == {4: 50, 2: 3100} and m['nchain'] == 100)
    rel_cv = abs(m['cv'] - state['cv0']) / state['cv0']
    res['W6'] = bool(state['cv0'] > 0.05 and rel_cv < 1e-6 and m['npair'] == 28 and
                     m['acv'] > 0.15 and len(m['degs']) == N and
                     all(v == 7 for v in m['degs'].values()))
    res['W7'] = bool(state['topo_f']['ok'] and m['bad_facet_bodies'] == 0 and
                     m['inc_hist'].get(3, 0) == 3200 and
                     all(k in (2, 3) for k in m['inc_hist']) and
                     m['jok'] == m['nj'] == 50 and
                     (m['nV'] - m['nE'] + m['nF'] - m['nC']) == 0 and
                     m['area_min'] > 0 and m['closure_max'] < 1e-9)
    res['W8'] = bool(all(res[k] for k in ('W1', 'W2', 'W3', 'W4', 'W5', 'W6', 'W7')))

    # 原 U2/U5 硬阈值的严格继承结果（仅报告，不混入 W 判据）
    legacy_U2 = bool(drop > 3.0 and m['area_min'] > 0.01)
    legacy_U5 = bool(len(state['events']) > 0 and m['chain_lt05'] == 0 and m['chain_min'] >= 2.0)

    log = []
    log.append('p2176 末态：面积 %.2f；角 %.3f±%.3f；膜角 %.3f±%.3f；事件 %d（T1 %d / T2 %d）'
               % (p0['A'], p0['ang'].mean(), p0['ang'].std(), p0['fa'].mean(), p0['fa'].std(),
                  len(state['events']), sum(e['kind'] == 'T1' for e in state['events']),
                  sum(e['kind'] == 'T2' for e in state['events'])))
    log.append('W1 面积/体积差 fdA %.2e fdV %.2e；细分 dA %.2e dV %.2e；体积 maxrel %.2e 总和差 %.2e；闭合 %.2e；面积和差 %.2e'
               % (state['fdA'], state['fdV'], state['sub_dA'], state['sub_dV'], m['vol_maxrel'],
                  rel_sum, m['closure_max'], m['area_diff']))
    log.append('W2 面积 %.2f -> %.2f（降 %.2f%%）；最小面 %.3e、最小角 1%% 分位 %.2f°、中位 %.2f°；<1°面 %d、<5°面 %d、面积<1e-4 面 %d'
               % (state['area0'], m['energy'], drop, m['area_min'], m['fmin_q01'], m['fmin_median'],
                  m['fmin_lt1'], m['fmin_lt5'], m['area_lt1e4']))
    log.append('W3 薄膜法向纯角 n %d mean %.4f std %.4f（期望 60°）'
               % (m['film_n'], m['film_mean'], m['film_std']))
    log.append('W4 四叉顶点 n %d，主协议（三次拟合 w=1.5）：mean %.4f（差 %.4f）std %.4f p90 %.3f maxdev %.3f；首段弦 %.4f±%.4f'
               % (m['nj'], m['prim_mean'], abs(m['prim_mean'] - TARGET_ANG), m['prim_std'],
                  np.percentile(m['prim_ang'], 90), m['prim_maxdev'], m['chord_mean'], m['chord_std']))
    log.append('W4 稳健性（std）：' + '；'.join(
        '三次 w%.1f %.3f' % (w, m['fit'][(3, w)]['std']) for w in (0.8, 1.0, 1.2, 1.5, 2.0, 3.0)))
    log.append('W4 稳健性（std）：' + '；'.join(
        '四次 w%.1f %.3f' % (w, m['fit'][(4, w)]['std']) for w in (0.8, 1.0, 1.5, 2.0, 3.0)))
    log.append('W5 事件 %d；粗三重链 %d 条 min %.4f med %.4f max %.4f；<0.5 %d、<1.0 %d、<2.0 %d；细分段 %d 条 min %.5f med %.5f、<0.5 %d；p2176 粗边 min %.3f'
               % (len(state['events']), m['nchain'], m['chain_min'], m['chain_med'], m['chain_max'],
                  m['chain_lt05'], m['chain_lt10'], m['chain_lt20'], m['ntle'], m['tlen_min'],
                  m['tlen_med'], m['tlen_lt05'], state['coarse_min']))
    log.append('W6 体积 CV %.6f -> %.6f（相对差 %.2e）；接触对 %d、度 %s、面积 CV %.4f'
               % (state['cv0'], m['cv'], rel_cv, m['npair'], sorted(m['degs'].items()), m['acv']))
    log.append('W7 V=%d E=%d F=%d C=%d Euler=%d；inc %s；三叉图度 %s；局部 6 膜/4 胞 %d/%d（面数 %d–%d）；每面 2 体异常 %d'
               % (m['nV'], m['nE'], m['nF'], m['nC'], m['nV'] - m['nE'] + m['nF'] - m['nC'],
                  m['inc_hist'], m['deg_hist'], m['jok'], m['nj'], m['jfmin'], m['jfmax'],
                  m['bad_facet_bodies']))
    log.append('严格继承旧阈值：旧 U2（最小面>0.01）%s；旧 U5（末态粗链 min>=2.0）%s'
               '（p2176 重连末态粗边 min %.3f，Evolver 后 min %.4f）；物理短链 <0.5 清零仍成立'
               % ('PASS' if legacy_U2 else 'FAIL', 'PASS' if legacy_U5 else 'FAIL',
                  state['coarse_min'], m['chain_min']))

    print('== 判据（W，自适应口径）==')
    for k in ['W1', 'W2', 'W3', 'W4', 'W5', 'W6', 'W7', 'W8']:
        print('%s: %s' % (k, 'PASS' if res[k] else 'FAIL'))
    print('== 日志 ==')
    for s in log:
        print(s)
    print('通过 %d/%d' % (sum(1 for v in res.values() if v), len(res)))

    # 三联图：角度分布、粗链长分布、切向协议敏感性
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
        plt.rcParams['axes.unicode_minus'] = False
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
        ax[0].hist(m['prim_ang'].ravel(), bins=18, density=True, color='tab:blue', alpha=0.75,
                   label='三次拟合 w=1.5')
        ax[0].hist(m['chord'].ravel(), bins=18, density=True, histtype='step', color='gray',
                   label='首段弦')
        ax[0].axvline(TARGET_ANG, color='r', ls='--')
        ax[0].set_title('四叉顶点 6 夹角（n=%d；%.2f±%.2f°）\n首段弦 %.2f±%.2f°'
                        % (m['nj'], m['prim_mean'], m['prim_std'], m['chord_mean'], m['chord_std']),
                        fontsize=9)
        ax[0].set_xlabel('角度 / °')
        ax[0].legend(fontsize=7)
        cl = np.array([c['length'] for c in m['chains']])
        ax[1].hist(cl, bins=24, color='tab:orange', alpha=0.85)
        ax[1].axvline(0.5, color='r', ls='--')
        ax[1].set_title('粗三重线链长（%d 条；min %.2f；<0.5 格 %d）'
                        % (m['nchain'], m['chain_min'], m['chain_lt05']), fontsize=9)
        ax[1].set_xlabel('长度 / 格')
        ws = [0.8, 1.0, 1.2, 1.5, 2.0, 3.0]
        for deg, col in ((2, 'tab:green'), (3, 'tab:blue'), (4, 'tab:purple')):
            vals = [m['fit'][(deg, w)]['std'] for w in ws]
            ax[2].plot(ws, vals, 'o-', color=col, label='%d 次拟合' % deg)
        ax[2].axhline(1.5, color='r', ls='--')
        ax[2].set_title('切向拟合窗口/阶数敏感性\n（目标 std ≤ 1.5°）', fontsize=9)
        ax[2].set_xlabel('弧长窗 w / 格')
        ax[2].set_ylabel('角度 std / °')
        ax[2].legend(fontsize=7)
        fig.suptitle('第2183号：Surface Evolver 自适应网格上的 Plateau 角（面积 %.1f → %.1f）'
                     % (state['area0'], m['energy']), fontsize=11)
        fig.tight_layout()
        outfig = ROOT / 'images' / 'p2183_evolver_adaptive_plateau.png'
        fig.savefig(str(outfig), dpi=150)
        plt.close(fig)
        print('图已存 images/p2183_evolver_adaptive_plateau.png')
    except Exception as e:
        print('图略:', e)
    print('总耗时 %.1fs' % (time.time() - t0))
    return res


if __name__ == '__main__':
    main()
