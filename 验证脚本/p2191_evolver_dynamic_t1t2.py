# -*- coding: utf-8 -*-
"""第 2191 号：Evolver 自适应网格接口上的动态 T1/T2 拓扑演化与 Plateau 角复核。

循环耦合：第 2176 号粗面片复形（初始由随机 Voronoi 经 3 次 T1/T2 得到）
-> 两级线性细分导出 .fe -> Surface Evolver 2.70 面积/体积弛豫 -> 从末态提取
粗顶点位置 -> 检测粗三重线最短边 <2.0 格触发第 2176 号 T1/T2 手术 ->
重建共形 L2 网格再弛豫。结束后对固定末态做三级细化与局部切向 Plateau 角复核。

判据 V1 至 V10（8/10：V4 严格局部角判否、V8 BCC 单型判否）。
"""
import importlib.util
import subprocess
import tempfile
import shutil
import time
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
L = 40.0
TARGET_ANG = 109.47122063449069
THRESH = 2.0
MAX_EVENTS = 80
MAX_ITERS = 200


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P2183 = load_mod('p2183', ROOT / '验证脚本' / 'p2183_evolver_adaptive_plateau.py')
P2176 = P2183.load_p2176()
EXE = P2183.ensure_evolver()


def run_evolver(cmds, log_path):
    inp = '\n'.join(cmds) + '\n'
    r = subprocess.run([str(EXE)], input=inp, cwd=str(ROOT), capture_output=True,
                       text=True, encoding='utf-8', errors='replace', timeout=600)
    Path(log_path).write_text(r.stdout or '', encoding='utf-8')
    if r.returncode != 0:
        raise RuntimeError('Evolver failed: ' + (r.stdout or '')[-800:])
    return r.stdout or ''


def build_l2(Xc, faces, S):
    tris0, oa0, ob0 = P2176.faces_to_arrays(Xc, faces, S, L)
    X1, t1, a1, b1, _ = P2176.subdivide(Xc, tris0, oa0, ob0, L)
    X2, t2, a2, b2, _ = P2176.subdivide(X1, t1, a1, b1, L)
    return X2, t2, a2, b2


def relax_l2(fe, dmp, log):
    cmds = [str(fe).replace('\\', '/'), 'g 20', 'V', 'u', 'g 20',
            'hessian_seek', 'hessian_seek', 'hessian_seek',
            'dump "%s"' % str(dmp).replace('\\', '/'), 'quit']
    run_evolver(cmds, log)
    Vd, Ed, Fd, blocks, energy = P2183.parse_dump(str(dmp))
    return Vd, Ed, Fd, blocks, energy


def refine_three(fe, dmp, log):
    cmds = [str(fe).replace('\\', '/'), 'g 5', 'V', 'V', 'u', 'g 5',
            'r', 'g 5', 'V', 'V', 'u', 'g 10',
            'r', 'g 10', 'V', 'V', 'u', 'g 20',
            'r', 'g 20', 'V', 'V', 'u', 'g 30',
            'hessian_seek', 'hessian_seek',
            'dump "%s"' % str(dmp).replace('\\', '/'), 'quit']
    run_evolver(cmds, log)


def local_angle_protocols(fn):
    """首段弦与局部膜片法向 SVD（R=0.2）两个独立局部口径，外加无截距线性窗。"""
    Vd, Ed, Fd, blocks, energy = P2183.parse_dump(fn)
    nV = max(Vd); nE = max(Ed); nF = max(Fd)
    V = np.zeros((nV + 1, 3))
    for k, v in Vd.items():
        V[k] = v
    tails = np.zeros(nE + 1, int); heads = np.zeros(nE + 1, int); wraps = np.zeros((nE + 1, 3), int)
    for k, (t, h, wm) in Ed.items():
        tails[k] = t; heads[k] = h; wraps[k] = wm
    fids = np.zeros((nF + 1, 3), int)
    for k, es in Fd.items():
        fids[k] = es
    slot_ids = np.abs(fids[1:]).reshape(-1)
    slot_sign = np.sign(fids[1:]).reshape(-1)
    tt = tails[slot_ids]; hh = heads[slot_ids]; ww = wraps[slot_ids]
    dirs = (V[hh] + L * ww - V[tt]) * slot_sign[:, None]
    dirs3 = dirs.reshape(nF, 3, 3)
    inter = np.zeros((nF, 3, 3))
    inter[:, 1] = dirs3[:, 0]
    inter[:, 2] = dirs3[:, 0] + dirs3[:, 1]
    avec = 0.5 * np.cross(inter, dirs3).sum(axis=1)
    areas = np.linalg.norm(avec, axis=1)
    nh = avec / (areas[:, None] + 1e-300)
    face_cen = np.zeros((nF, 3))
    for fi in range(nF):
        e0 = fids[fi + 1]
        vs = []
        for e in e0:
            eid = abs(int(e))
            if e > 0:
                vs.append(V[tails[eid]])
            else:
                vs.append(V[heads[eid]] + L * wraps[eid])
        cen0 = np.mean(vs, axis=0)
        face_cen[fi] = (np.array(vs) + L * np.round((cen0 - np.array(vs)) / L)).mean(axis=0)
    fb = [[] for _ in range(nF + 1)]
    for btext in blocks:
        toks = btext.split()
        bid = int(toks[0]); vi = toks.index('volume')
        for x in toks[1:vi]:
            fb[abs(int(x))].append(bid)
    fpair = [tuple(sorted(fb[i])) for i in range(1, nF + 1)]
    pair_faces = defaultdict(list)
    for fi, pr in enumerate(fpair):
        pair_faces[pr].append(fi)
    pair_faces = {k: np.array(v, int) for k, v in pair_faces.items()}
    inc = np.bincount(slot_ids, minlength=nE + 1)
    tle = np.where(inc == 3)[0]
    edge_faces = defaultdict(list)
    for k in range(3):
        ed = fids[:, k]
        mask = inc[np.abs(ed)] == 3
        for fid0 in np.where(mask)[0]:
            edge_faces[int(abs(ed[fid0]))].append(int(fid0))
    adj = defaultdict(list)
    for eid in tle:
        u = tails[eid]; v = heads[eid]
        d = V[v] + L * wraps[eid] - V[u]
        adj[u].append((v, d, int(eid)))
        adj[v].append((u, -d, int(eid)))
    j4 = sorted([v for v, ns in adj.items() if len(ns) == 4])
    visited = set()
    chains = []
    for j in j4:
        for nb, d, eid in adj[j]:
            if eid in visited:
                continue
            pts = [V[j].copy(), V[j] + d]
            eids = [eid]
            visited.add(eid)
            prev, cur = j, nb
            while len(adj[cur]) == 2:
                nxts = [x for x in adj[cur] if x[0] != prev]
                if not nxts:
                    break
                nxt, dd, ee = nxts[0]
                visited.add(ee)
                pts.append(pts[-1] + dd)
                eids.append(ee)
                prev, cur = cur, nxt
            chains.append(dict(a=j, b=int(cur), pts=np.array(pts), eids=eids))
    inc_chains = defaultdict(list)
    for ci, c in enumerate(chains):
        inc_chains[c['a']].append(ci); inc_chains[c['b']].append(ci)

    def six(dirs4):
        ds = [d / (np.linalg.norm(d) + 1e-15) for d in dirs4]
        return sorted(float(np.degrees(np.arccos(np.clip(ds[i] @ ds[k], -1, 1))))
                      for i in range(4) for k in range(i + 1, 4))

    rows_short, rows_svd, rows_lin = [], [], []
    Rloc = 0.2
    for j in j4:
        sh, svs, lis = [], [], []
        for ci in inc_chains[j]:
            c = chains[ci]
            pts = c['pts'] if c['a'] == j else c['pts'][::-1]
            eids = c['eids'] if c['a'] == j else c['eids'][::-1]
            steps = np.diff(pts, axis=0)
            seg = np.linalg.norm(steps, axis=1)
            cum = np.concatenate([[0.0], np.cumsum(seg)])
            sh.append(steps[0])
            sel = cum[1:] <= 0.5
            if sel.sum() < 1:
                sel = np.zeros(len(cum) - 1, bool); sel[0] = True
            s5 = cum[1:][sel]; y5 = np.cumsum(steps, axis=0)[sel]
            lis.append((s5[:, None] * y5).sum(0) / (s5 ** 2).sum())
            f0 = edge_faces[eids[0]]
            pairs = sorted(set(fpair[fi] for fi in f0))[:3]
            jp = V[j]
            nfilms = []
            for pr in pairs:
                idxs = pair_faces[pr]
                dc = face_cen[idxs] - jp
                dc -= L * np.round(dc / L)
                near = np.linalg.norm(dc, axis=1) <= Rloc
                sub = idxs[near] if near.sum() >= 1 else np.array([fi for fi in f0 if fpair[fi] == pr], int)
                nv = (nh[sub] * areas[sub, None]).sum(0)
                nfilms.append(nv / (np.linalg.norm(nv) + 1e-15))
            _, _, vt = np.linalg.svd(np.array(nfilms))
            tv = vt[-1]
            if tv @ steps[0] < 0:
                tv = -tv
            svs.append(tv)
        rows_short.append(six(sh))
        rows_svd.append(six(svs))
        rows_lin.append(six(lis))
    A = np.array(rows_short); B = np.array(rows_svd); C = np.array(rows_lin)
    return dict(short=A, svd=B, lin=C,
                short_mean=float(A.mean()), short_std=float(A.std()),
                svd_mean=float(B.mean()), svd_std=float(B.std()),
                lin_mean=float(C.mean()), lin_std=float(C.std()))


def kelvin_cubic_control():
    """在非 Plateau 的 Kelvin 对照上检查带锚三次拟合是否给出伪低散布。"""
    q = load_mod('p2181', ROOT / '验证脚本' / 'p2181_plateau_angle_protocol_origin.py')
    Sk = q.kelvin_S()
    Xk, tk, ak, bk, jk = q.p.build_mesh(Sk, L)
    Vk = q.p.volumes_grad(Xk, tk, ak, bk, Sk, L, len(Sk))[0].copy()
    Xk2, tk2, ak2, bk2 = q.subdiv_levels(Xk, tk, ak, bk, 2)
    Xko = q.p.optimize_target(Xk2, tk2, ak2, bk2, Sk, L, Vk, mu=0.1, nouts=3, maxiter=300)[0]
    mp = q.multi_protocol_angles(Xko, tk2, ak2, jk)
    e2p, e2t, tle = q.p.triple_edges(tk2)
    adj = defaultdict(list)
    for u, v in tle:
        adj[u].append(v); adj[v].append(u)
    rows = []
    for jid in jk:
        nbs = sorted(set(adj.get(jid, [])))
        if len(nbs) != 4:
            continue
        dc = []
        for nb in nbs:
            steps, endj = q.branch_info(Xko, tk2, ak2, adj, e2t, jid, nb, jset=set(jk))
            seg = np.linalg.norm(steps, axis=1)
            cum = np.concatenate([[0.0], np.cumsum(seg)])
            pts = np.vstack([np.zeros(3), np.cumsum(steps, axis=0)])
            sel = cum <= 1.5 + 1e-9
            if sel.sum() < 4:
                sel = np.zeros(len(cum), bool); sel[:min(4, len(cum))] = True
            ss = cum[sel]; pp = pts[sel]
            A = np.vstack([ss, ss ** 2, ss ** 3]).T
            coef, *_ = np.linalg.lstsq(A, pp, rcond=None)
            dc.append(coef[0])
        rows.append(q.six_angles(dc))
    arr = np.array(rows)
    return dict(cubic_std=float(arr.std()), cubic_mean=float(arr.mean()),
                short_std=float(mp['short'].std()), svd_std=float(mp['film_svd'].std()),
                jj_std=float(mp['jj_chord'].std()), free_quad_std=float(mp['free_quad'].std()))


def main():
    t0 = time.time()
    state = P2183.build_p2176_final(P2176)
    faces = state['faces']
    Xc = state['Xc'].copy()
    S = state['S']
    Vt = state['Vt']
    p2176 = state['p2176']
    print('起点 p2176 末态：V=%d T=%d A=%.4f ang %.4f±%.4f coarse min %.4f' %
          (len(state['X']), len(state['tris']), p2176['A'], p2176['ang'].mean(),
           p2176['ang'].std(), state['coarse_min']), flush=True)

    tmpdir = Path(tempfile.mkdtemp(prefix='p2191_', dir=str(ROOT / '_tools')))
    try:
        fe = tmpdir / 'cur.fe'
        dmp = tmpdir / 'cur.dmp'
        log = tmpdir / 'cur.log'
        events = []
        traj = []
        converged = False
        for it in range(MAX_ITERS):
            X2, t2, a2, b2 = build_l2(Xc, faces, S)
            P2183.write_fe(fe, X2, t2, a2, b2, S, Vt)
            Vd, Ed, Fd, blocks, energy = relax_l2(fe, dmp, log)
            ncoarse = len(Xc)
            raw = np.array([Vd[k + 1] for k in range(ncoarse)])
            Xc = raw + L * np.round((Xc - raw) / L)
            pars, emap = P2176.coarse_edge_list(faces, Xc, L)
            emin = float(pars[0][0])
            key = pars[0][1]
            traj.append(dict(it=it, energy=float(energy), emin=emin,
                             nXc=len(Xc), nfaces=len(faces), events=len(events)))
            if it % 5 == 0 or emin >= THRESH:
                print('cyc %02d E %.4f emin %.4f coarseV %d F %d events %d'
                      % (it, energy, emin, len(Xc), len(faces), len(events)), flush=True)
            if emin >= THRESH:
                converged = True
                break
            if len(events) >= MAX_EVENTS:
                break
            u, v = key[0], key[1]
            trifid = None
            for occ in emap[key]:
                fi0 = occ[0]
                ff0 = faces[fi0]
                if len(ff0['bverts']) == 3 and u in ff0['bverts'] and v in ff0['bverts']:
                    trifid = fi0
                    break
            if trifid is not None:
                faces, Xc, info = P2176.t2_surgery(faces, Xc, S, L, trifid)
                kind = 'T2'
            else:
                faces, Xc, info = P2176.t1_surgery(faces, Xc, S, L, key)
                kind = 'T1'
            faces, Xc, _ = P2176.compact_faces(faces, Xc)
            events.append(dict(kind=kind, length=emin, key=[int(key[0]), int(key[1])],
                               nfaces=len(faces), nXc=len(Xc)))
            if len(events) % 10 == 0:
                print('  events %d last %s len %.4f faces %d'
                      % (len(events), kind, emin, len(faces)), flush=True)

        print('动态完成：事件 %d，收敛 %s，末态 coarse V %d F %d'
              % (len(events), converged, len(Xc), len(faces)), flush=True)

        # 固定末态三级细化与 Plateau 角复核
        X2, t2, a2, b2 = build_l2(Xc, faces, S)
        fe2 = tmpdir / 'final.fe'
        dmp2 = tmpdir / 'final.dmp'
        log2 = tmpdir / 'final.log'
        P2183.write_fe(fe2, X2, t2, a2, b2, S, Vt)
        print('末态三级细化：T=%d...' % len(t2), flush=True)
        refine_three(fe2, dmp2, log2)
        m = P2183.eval_dump(str(dmp2))
        localp = local_angle_protocols(str(dmp2))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    topo_final = P2176.topology_audit(faces, Xc)
    n_edges = len(P2176.build_edge_map(faces, Xc, L))
    cell_sides = defaultdict(list)
    for f in faces:
        k = len(f['bverts'])
        cell_sides[int(f['a'])].append(k)
        cell_sides[int(f['b'])].append(k)
    face_side_ct = Counter(len(f['bverts']) for f in faces)
    cell_counts = [len(cell_sides[i]) for i in range(8)]
    cell_sigs = [tuple(sorted(Counter(cell_sides[i]).items())) for i in range(8)]
    n_cell_types = len(set(cell_sigs))
    bcc_sig = ((4, 6), (6, 8))
    bcc_ok = bool(all(c == 14 for c in cell_counts) and all(s == bcc_sig for s in cell_sigs))
    print('末态粗拓扑：junc %d edges %d faces %d Euler %d ok %s；胞面数 %s；面型 %s；胞类型数 %d'
          % (topo_final['n_junc'], n_edges, len(faces), topo_final['euler'], topo_final['ok'],
             cell_counts, dict(face_side_ct), n_cell_types), flush=True)

    localp = localp
    kel = kelvin_cubic_control()
    drop_start = 100.0 * (p2176['A'] - m['energy']) / p2176['A']
    drop_init = 100.0 * (state['area0'] - m['energy']) / state['area0']
    rel_cv = abs(m['cv'] - state['cv0']) / state['cv0']
    nT1 = sum(e['kind'] == 'T1' for e in events)
    nT2 = sum(e['kind'] == 'T2' for e in events)

    res = {}
    res['V1'] = bool(state['fdA'] < 1e-4 and state['fdV'] < 1e-4 and
                     m['vol_maxrel'] < 1e-8 and
                     abs(m['vfs'] - L ** 3) / (L ** 3) < 1e-10 and
                     m['closure_max'] < 1e-9 and
                     m['area_diff'] / abs(m['energy']) < 1e-10)
    res['V2'] = bool(converged and len(events) > 0 and nT1 > 0 and nT2 > 0 and
                     topo_final['ok'] and len(Xc) == topo_final['n_junc'] + len(faces) and
                     m['chain_min'] >= THRESH and m['chain_lt05'] == 0)
    res['V3'] = bool(drop_start > 1.0 and drop_init > 5.0)
    res['V4'] = bool(abs(localp['short_mean'] - TARGET_ANG) < 0.5 and
                     localp['short_std'] <= 1.5 and localp['svd_std'] <= 1.5)
    res['V5'] = bool(m['film_n'] > 0 and abs(m['film_mean'] - 60.0) < 1.0)
    res['V6'] = bool(state['cv0'] > 0.05 and rel_cv < 1e-6 and m['npair'] == 28 and
                     len(m['degs']) == 8 and all(v == 7 for v in m['degs'].values()) and
                     m['acv'] > 0.15)
    res['V7'] = bool(topo_final['ok'] and m['bad_facet_bodies'] == 0 and
                     m['inc_hist'].get(3, 0) == 3072 and
                     all(k in (2, 3) for k in m['inc_hist']) and
                     m['deg_hist'] == {4: 48, 2: 2976} and
                     m['jok'] == m['nj'] == 48 and
                     (m['nV'] - m['nE'] + m['nF'] - m['nC']) == 0 and
                     m['area_min'] > 0 and m['fmin_q01'] >= 10.0 and m['fmin_lt1'] == 0)
    res['V8'] = bool(bcc_ok)
    res['V9'] = bool(kel['cubic_std'] < 1.0 and kel['short_std'] > 3.0 and
                     kel['jj_std'] > 10.0 and m['prim_std'] < 1.5 and
                     localp['short_std'] > 1.5 and localp['svd_std'] > 1.5)
    res['V10'] = bool(all(res[k] for k in ('V1', 'V2', 'V3', 'V5', 'V6', 'V7', 'V9'))
                      and not res['V4'] and not res['V8'])

    log_lines = [
        'V1 守恒：fdA %.2e fdV %.2e；末态 volmax %.2e 总和差 %.2e；闭合 %.2e；面积和差 %.2e'
        % (state['fdA'], state['fdV'], m['vol_maxrel'],
           abs(m['vfs'] - L ** 3) / (L ** 3), m['closure_max'],
           m['area_diff'] / abs(m['energy'])),
        'V2 动态事件：总计 %d（T1 %d、T2 %d）；收敛 %s；末态粗 junc %d edges %d faces %d Euler %d；emin %.4f；短链<0.5 %d'
        % (len(events), nT1, nT2, converged, topo_final['n_junc'], n_edges, len(faces),
           topo_final['euler'], traj[-1]['emin'], m['chain_lt05']),
        'V3 面积：初态 %.2f -> p2176 %.2f -> 固定末态 r3 %.2f（较 p2176 降 %.2f%%，较初态降 %.2f%%）'
        % (state['area0'], p2176['A'], m['energy'], drop_start, drop_init),
        'V4 有效局部口径：首段弦 %.4f±%.4f；局部膜片 SVD R=0.2 %.4f±%.4f；无截距线性 w=0.5 %.4f±%.4f（均要求 std≤1.5）'
        % (localp['short_mean'], localp['short_std'], localp['svd_mean'],
           localp['svd_std'], localp['lin_mean'], localp['lin_std']),
        'V4 参考（伪低协议）：带锚三次 w=1.5 %.4f±%.4f；三次 w0.8 至 3.0 std %s；四次 w0.8 至 3.0 std %s'
        % (m['prim_mean'], m['prim_std'],
           '/'.join('%.3f' % m['fit'][(3, w)]['std'] for w in (0.8, 1.0, 1.2, 1.5, 2.0, 3.0)),
           '/'.join('%.3f' % m['fit'][(4, w)]['std'] for w in (0.8, 1.0, 1.5, 2.0, 3.0))),
        'V5 膜角：n %d mean %.4f std %.4f' % (m['film_n'], m['film_mean'], m['film_std']),
        'V6 无序：体积 CV %.6f -> %.6f（差 %.2e）；接触对 %d 度 %s 面积 CV %.4f'
        % (state['cv0'], m['cv'], rel_cv, m['npair'], sorted(m['degs'].items()), m['acv']),
        'V7 网格/拓扑：V %d E %d F %d C %d Euler %d；inc %s；deg %s；局部 6 膜/4 胞 %d/%d；链 n %d min %.4f med %.4f max %.4f；最小面 %.3e；最小角1%% %.2f°；<1°面 %d'
        % (m['nV'], m['nE'], m['nF'], m['nC'], m['nV'] - m['nE'] + m['nF'] - m['nC'],
           m['inc_hist'], m['deg_hist'], m['jok'], m['nj'], m['nchain'], m['chain_min'],
           m['chain_med'], m['chain_max'], m['area_min'], m['fmin_q01'], m['fmin_lt1']),
        'V8 BCC 单型：总面数 %d；面型 %s；胞面数 %s；胞类型签名数 %d；bcc_ok %s（判否）'
        % (len(faces), dict(face_side_ct), cell_counts, n_cell_types, bcc_ok),
        'V9 协议负对照：Kelvin 非 Plateau 构型 粗弦 std %.3f、首段弦 %.3f、膜片SVD %.3f、自由截距二次 %.3f，带锚三次 %.3f（伪低）'
        % (kel['jj_std'], kel['short_std'], kel['svd_std'], kel['free_quad_std'], kel['cubic_std']),
        'V10 结论合取：V1至V3、V5至V7、V9 通过且 V4、V8 判否 -> %s' % res['V10'],
    ]

    print('== 判据 ==')
    for k in ['V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10']:
        tag = 'PASS' if res[k] else 'FAIL'
        if k in ('V4', 'V8') and not res[k]:
            tag = 'FAIL（判否）'
        print('%s: %s' % (k, tag))
    print('== 日志 ==')
    for line in log_lines:
        print(line)
    print('通过 %d/%d' % (sum(1 for v in res.values() if v), len(res)))

    # 四联图
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
        plt.rcParams['axes.unicode_minus'] = False
        fig, ax = plt.subplots(2, 2, figsize=(12, 9))
        ee = [x['energy'] for x in traj]
        ax[0, 0].plot(range(len(ee)), ee, '-o', ms=2, color='tab:blue')
        ax[0, 0].axhline(m['energy'], color='r', ls='--', label='末态 r3 %.2f' % m['energy'])
        ax[0, 0].set_title('面积轨迹：%d 次事件，%.2f → %.2f' %
                         (len(events), p2176['A'], m['energy']), fontsize=10)
        ax[0, 0].set_xlabel('迭代（弛豫步）')
        ax[0, 0].set_ylabel('面积')
        ax[0, 0].legend(fontsize=8)
        ax[0, 1].hist(localp['short'].ravel(), bins=18, density=True, color='tab:blue',
                      alpha=0.75, label='首段弦 %.2f°' % localp['short_std'])
        ax[0, 1].hist(localp['svd'].ravel(), bins=18, density=True, histtype='step',
                      color='tab:orange', label='膜片SVD %.2f°' % localp['svd_std'])
        ax[0, 1].hist(m['prim_ang'].ravel(), bins=18, density=True, histtype='step',
                      color='gray', ls='--', label='带锚三次 %.2f°(伪低)' % m['prim_std'])
        ax[0, 1].axvline(TARGET_ANG, color='r', ls='--')
        ax[0, 1].set_title('四叉顶点角 n=%d；首段弦 %.2f±%.2f°，膜片SVD %.2f±%.2f°\n带锚三次 %.2f±%.2f°（伪低）'
                          % (m['nj'], localp['short_mean'], localp['short_std'],
                             localp['svd_mean'], localp['svd_std'],
                             m['prim_mean'], m['prim_std']), fontsize=9)
        ax[0, 1].set_xlabel('角度 / °')
        ax[0, 1].legend(fontsize=7)
        xs = list(range(8))
        ax[1, 0].bar(xs, cell_counts, color='tab:green', alpha=0.8)
        ax[1, 0].axhline(14, color='r', ls='--', label='BCC 单型应为 14 面')
        ax[1, 0].set_xticks(xs)
        ax[1, 0].set_title('各胞面数（胞类型签名 %d 种）' % n_cell_types, fontsize=10)
        ax[1, 0].set_xlabel('胞编号')
        ax[1, 0].set_ylabel('面数')
        ax[1, 0].legend(fontsize=8)
        sides = sorted(set(face_side_ct.keys()) | {4, 6})
        act = [face_side_ct.get(s, 0) for s in sides]
        exp = [24 if s == 4 else (32 if s == 6 else 0) for s in sides]
        w = 0.35
        ax[1, 1].bar([x - w / 2 for x in range(len(sides))], act, width=w,
                     color='tab:orange', label='实际')
        ax[1, 1].bar([x + w / 2 for x in range(len(sides))], exp, width=w,
                     color='tab:red', alpha=0.55, label='BCC 期望')
        ax[1, 1].set_xticks(range(len(sides)))
        ax[1, 1].set_xticklabels([str(s) + ' 边形' for s in sides])
        ax[1, 1].set_title('薄膜边数分布：实际 %s' % dict(face_side_ct), fontsize=10)
        ax[1, 1].legend(fontsize=8)
        fig.suptitle('第2191号：动态 T1/T2（%d 次）后局部角 %.2f±%.2f° 未达 1.5°、非 BCC 单型'
                     % (len(events), localp['short_mean'], localp['short_std']), fontsize=12)
        fig.tight_layout()
        outfig = ROOT / 'images' / 'p2191_evolver_dynamic_t1t2.png'
        fig.savefig(str(outfig), dpi=150)
        plt.close(fig)
        print('图已存 images/p2191_evolver_dynamic_t1t2.png')
    except Exception as exc:
        print('图略:', exc)
    print('总耗时 %.1fs' % (time.time() - t0))
    return res


if __name__ == '__main__':
    main()
