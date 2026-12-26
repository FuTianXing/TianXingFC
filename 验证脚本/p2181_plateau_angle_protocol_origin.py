# -*- coding: utf-8 -*-
"""第 2181 号：Plateau 角残余的离散对称零点与测量口径归因。

判据 P1 至 P9 已先于正式实现落盘（判据设计与修订记录见
内部草稿/判据设计-Plateau角残余的离散对称零点与测量口径归因（判据P1至P9，第2181号）.md）。
复用第 2176 号 p2176_foam_t1_remesh_plateau.py 的网格、优化与 T1/T2 重连函数。
"""
import os
import time
import json
import importlib.util
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    'p2176', os.path.join(ROOT, '验证脚本', 'p2176_foam_t1_remesh_plateau.py'))
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)

L = 40.0
PLATEAU = 109.47122063449069


def kelvin_S():
    a = 20.0
    S = []
    for ix in range(2):
        for iy in range(2):
            for iz in range(2):
                S.append([ix * a, iy * a, iz * a])
                S.append([ix * a + a / 2, iy * a + a / 2, iz * a + a / 2])
    return np.array(S, float)


def subdiv_levels(X0, t0, a0, b0, levels):
    X, t, a, b = X0.copy(), t0, a0, b0
    for _ in range(levels):
        X, t, a, b, _ = p.subdivide(X, t, a, b, L)
    return X, t, a, b


def seg_step(X, tris, oa, e2t, u, v):
    key = (u, v) if u < v else (v, u)
    ti = e2t[key][0]
    q = X[tris[ti, :3]] + L * oa[ti]
    loc = {int(tris[ti, c]): q[c] for c in range(3)}
    return loc[v] - loc[u]


def branch_info(X, tris, oa, adj, e2t, jid, nb, jset=None, max_len=30.0):
    steps = [seg_step(X, tris, oa, e2t, jid, nb)]
    prev, cur = jid, nb
    for _ in range(60):
        if sum(np.linalg.norm(s) for s in steps) > max_len:
            break
        nxts = [x for x in adj[cur] if x != prev]
        if not nxts:
            break
        nxt = nxts[0]
        steps.append(seg_step(X, tris, oa, e2t, cur, nxt))
        prev, cur = cur, nxt
        if jset is not None and cur in jset:
            break
    return np.array(steps), cur


def six_angles(dirs):
    us = [d / (np.linalg.norm(d) + 1e-15) for d in dirs]
    return sorted(float(np.degrees(np.arccos(np.clip(us[i] @ us[k], -1, 1))))
                  for i in range(4) for k in range(i + 1, 4))


def multi_protocol_angles(X, tris, oa, jids):
    """Return dict of angle arrays (n_junc x 6) under several explicit protocols."""
    e2p, e2t, tle = p.triple_edges(tris)
    adj = defaultdict(list)
    for (u, v) in tle:
        adj[u].append(v)
        adj[v].append(u)
    jset = set(jids)
    out = {k: [] for k in ('short', 'jj_chord', 'free_quad', 'no_intercept', 'film_svd')}
    q = X[tris[:, :3]] + L * oa
    cr = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    ar = 0.5 * np.linalg.norm(cr, axis=1)
    nh = cr / (np.linalg.norm(cr, axis=1)[:, None] + 1e-15)
    cen = q.mean(axis=1)
    tpair = [(int(min(t[3], t[4])), int(max(t[3], t[4]))) for t in tris]

    for jid in jids:
        nbs = sorted(set(adj.get(jid, [])))
        if len(nbs) != 4:
            continue
        sh_dirs, ch_dirs, fq_dirs, ni_dirs, sv_dirs = [], [], [], [], []
        for nb in nbs:
            steps, end_j = branch_info(X, tris, oa, adj, e2t, jid, nb, jset=jset)
            seg_l = np.linalg.norm(steps, axis=1)
            cum = np.concatenate([[0.0], np.cumsum(seg_l)])
            pl = np.vstack([np.zeros(3), np.cumsum(steps, axis=0)])
            # 1. short chord
            sh_dirs.append(steps[0])
            # 2. junction-to-junction chord (minimum image on endpoint positions)
            dch = X[end_j] - X[jid]
            dch = dch - L * np.round(dch / L)
            ch_dirs.append(dch)
            # 3. free-intercept quadratic fit window 3.5
            sel = cum <= 3.5
            if sel.sum() < 4:
                sel = np.zeros(len(cum), dtype=bool)
                sel[:min(4, len(cum))] = True
            cf = np.polyfit(cum[sel], pl[sel], deg=2)
            fq_dirs.append(cf[-2])
            # 4. no-intercept local linear fit window 2.5
            sel2 = cum[1:] <= 2.5
            if sel2.sum() < 2:
                sel2 = np.zeros(len(cum) - 1, dtype=bool)
                sel2[0] = True
            sv = cum[1:][sel2]
            Y = np.cumsum(steps, axis=0)[sel2]
            t_ni = (sv[:, None] * Y).sum(0) / (sv ** 2).sum()
            ni_dirs.append(t_ni)
            # 5. local film normal SVD with R=1.8
            key = (jid, nb) if jid < nb else (nb, jid)
            tis0 = e2t[key]
            pairs = sorted(set(tpair[ti] for ti in tis0))
            jp = X[jid]
            nfilms = []
            for pr in pairs[:3]:
                idx = [i for i, tp in enumerate(tpair) if tp == pr]
                dc = cen[idx] - jp
                dc = dc - L * np.round(dc / L)
                near = np.linalg.norm(dc, axis=1) <= 1.8
                sub = [idx[k] for k in np.where(near)[0]] if near.sum() >= 1 else tis0
                nv = (nh[sub] * ar[sub, None]).sum(0)
                nv /= (np.linalg.norm(nv) + 1e-15)
                nfilms.append(nv)
            _, _, vt = np.linalg.svd(np.array(nfilms))
            tv = vt[-1]
            if np.dot(tv, steps[0]) < 0:
                tv = -tv
            sv_dirs.append(tv)
        out['short'].append(six_angles(sh_dirs))
        out['jj_chord'].append(six_angles(ch_dirs))
        out['free_quad'].append(six_angles(fq_dirs))
        out['no_intercept'].append(six_angles(ni_dirs))
        out['film_svd'].append(six_angles(sv_dirs))
        # negative control on free_quad: replace branch 0 with branch 1
        if len(fq_dirs) == 4:
            bad = [fq_dirs[1], fq_dirs[1], fq_dirs[2], fq_dirs[3]]
            out.setdefault('neg_ctrl_free_quad', []).append(six_angles(bad))
    return {k: np.array(v) for k, v in out.items()}


def local_film_svd_std(X, tris, oa, jids):
    res = multi_protocol_angles(X, tris, oa, jids)
    return float(res['film_svd'].std())


def relax_surgery(faces, Xc_pos, S, Vt, nouts=2, maxiter=180):
    tris, oa, ob = p.faces_to_arrays(Xc_pos, faces, S, L)
    X1, t1, a1, b1, _ = p.subdivide(Xc_pos, tris, oa, ob, L)
    X2, t2, a2, b2, _ = p.subdivide(X1, t1, a1, b1, L)
    Xf, _ = p.optimize_target(X2, t2, a2, b2, S, L, Vt, mu=0.1, nouts=nouts, maxiter=maxiter)
    nco = max(max(f['cid'] for f in faces), max(max(f['bverts']) for f in faces)) + 1
    m = p.fine_metrics(Xf, t2, a2, b2, S, L, Vt)
    return Xf[:nco].copy(), m


def p2176_standard(S, Vt):
    """Exact p2176 standard pipeline for given S and target volumes Vt; returns final coarse faces/Xc and fine metrics."""
    X0, t0m, a0m, b0m, _ = p.build_mesh(S, L)
    faces = p.extract_faces(X0, t0m, a0m, S, L)
    Xf, tm, am, bm, _ = p.rebuild_and_opt(X0, faces, S, Vt, L)
    nco = max(max(f['cid'] for f in faces), max(max(f['bverts']) for f in faces)) + 1
    Xc = Xf[:nco].copy()
    faces = p.refresh_faces(faces, Xc, L)
    n_ev = 0
    events_kind = []
    for _ in range(p.MAX_EVENTS):
        pars, emap = p.coarse_edge_list(faces, Xc, L)
        if pars[0][0] >= p.THRESH:
            break
        key = pars[0][1]
        u, v = key[0], key[1]
        trifid = next((occ[0] for occ in emap[key]
                       if len(faces[occ[0]]['bverts']) == 3
                       and u in faces[occ[0]]['bverts'] and v in faces[occ[0]]['bverts']), None)
        if trifid is not None:
            faces, Xc, info = p.t2_surgery(faces, Xc, S, L, trifid)
        else:
            if not all(len(faces[occ[0]]['bverts']) > 3 for occ in emap[key]):
                break
            faces, Xc, info = p.t1_surgery(faces, Xc, S, L, key)
        events_kind.append(info['kind'])
        faces, Xc, _ = p.compact_faces(faces, Xc)
        Xf, tm, am, bm, _ = p.rebuild_and_opt(Xc, faces, S, Vt, L)
        nco = max(max(f['cid'] for f in faces), max(max(f['bverts']) for f in faces)) + 1
        Xc = Xf[:nco].copy()
        faces = p.refresh_faces(faces, Xc, L)
        n_ev += 1
    m = p.fine_metrics(Xf, tm, am, bm, S, L, Vt)
    return faces, Xc, m, n_ev, events_kind


def topology_anneal(seed, Vt, max_proposals=12):
    """Fixed-proposal-budget T1/T2 annealing; records all clean-zero candidate states and polishes the lowest-area one."""
    t0 = time.time()
    rng = np.random.default_rng(1000 + seed)
    S = np.random.default_rng(seed).uniform(0, L, (p.N, 3))
    X0, t0m, a0m, b0m, _ = p.build_mesh(S, L)
    faces = p.extract_faces(X0, t0m, a0m, S, L)
    Xc, m = relax_surgery(faces, X0[:len(X0)], S, Vt, nouts=3, maxiter=250)
    faces = p.refresh_faces(faces, Xc, L)
    best_zero = None
    zero_pool = []

    def record_zero(fcs, xc_pos):
        nonlocal best_zero
        Xpz, tpz, apz, bpz, _ = p.rebuild_and_opt(xc_pos, fcs, S, Vt, L)
        mpz = p.fine_metrics(Xpz, tpz, apz, bpz, S, L, Vt)
        cmin = p.coarse_edge_list(fcs, xc_pos, L)[0][0][0]
        if mpz['short05'] == 0 and mpz['volerr'] < 1e-6 and cmin >= 2.0:
            rec = dict(A=float(mpz['A']), mean=float(mpz['ang'].mean()), std=float(mpz['ang'].std()),
                       short05=int(mpz['short05']), cv=float(mpz['cv']), fa_mean=float(mpz['fa'].mean()),
                       verr=float(mpz['volerr']), npair=int(mpz['npair']), acv=float(mpz['acv']),
                       coarse_min=float(cmin), Xc=xc_pos.copy(), faces=[dict(f) for f in fcs])
            zero_pool.append({k: v for k, v in rec.items() if k not in ('Xc', 'faces')})
            if best_zero is None or rec['A'] < best_zero['A']:
                best_zero = rec

    cmin0 = p.coarse_edge_list(faces, Xc, L)[0][0][0]
    if m['short05'] == 0 and cmin0 >= 2.0:
        record_zero(faces, Xc)

    n_acc = 0
    n_t1 = n_t2 = 0
    for ev in range(max_proposals):
        pars, emap = p.coarse_edge_list(faces, Xc, L)
        if pars[0][0] >= 4.5:
            break
        T_a = max(4.0 * (0.82 ** ev), 0.4)
        moved = False
        for _, key, _ in pars[:6]:
            u, v = key[0], key[1]
            trifid = next((occ[0] for occ in emap[key]
                           if len(faces[occ[0]]['bverts']) == 3
                           and u in faces[occ[0]]['bverts'] and v in faces[occ[0]]['bverts']), None)
            try:
                if trifid is not None:
                    nf, nXc, info = p.t2_surgery(faces, Xc, S, L, trifid)
                else:
                    if not all(len(faces[occ[0]]['bverts']) > 3 for occ in emap[key]):
                        continue
                    nf, nXc, info = p.t1_surgery(faces, Xc, S, L, key)
                nf, nXc, _ = p.compact_faces(nf, nXc)
                if not p.topology_audit(nf, nXc)['ok']:
                    continue
                cXc, cm = relax_surgery(nf, nXc, S, Vt, nouts=2, maxiter=180)
            except Exception:
                continue
            if cm['volerr'] > 1e-6 or not np.isfinite(cm['A']) or cm['A'] > 1.2 * 9000:
                continue
            dA = cm['A'] - m['A']
            pen_cur = 15.0 * int(m['short05'] > 0)
            pen_cand = 15.0 * int(cm['short05'] > 0)
            dScore = dA + (pen_cand - pen_cur)
            if dScore < 0 or rng.random() < np.exp(-max(0.0, dScore) / T_a):
                faces = p.refresh_faces(nf, cXc, L)
                Xc, m = cXc, cm
                n_acc += 1
                if info['kind'] == 'T1':
                    n_t1 += 1
                else:
                    n_t2 += 1
                if cm['short05'] == 0 and p.coarse_edge_list(faces, Xc, L)[0][0][0] >= 2.0:
                    record_zero(faces, Xc)
                moved = True
                break
        print('  [退火 seed %d] 提议 %d: 当前 A=%.1f 短边=%d 接受=%d 累计清零态=%d (%.0fs)' % (
            seed, ev + 1, m['A'], m['short05'], n_acc, len(zero_pool), time.time() - t0), flush=True)
    return dict(n_t1=n_t1, n_t2=n_t2, n_acc=n_acc, zero_pool=zero_pool, best_zero=best_zero)


def main():
    t_all = time.time()
    res_json = {}

    # ---------- Seed 1 initial ----------
    S1 = np.random.default_rng(1).uniform(0, L, (8, 3))
    X0, t0m, a0m, b0m, jids1 = p.build_mesh(S1, L)
    Vt1 = p.volumes_grad(X0, t0m, a0m, b0m, S1, L, 8)[0].copy()
    cv01 = float(Vt1.std() / Vt1.mean())

    # ---------- P1: standard p2176 reproduction (smoke + historical) ----------
    faces_std, Xc_std, m_std, n_ev_std, ev_kind_std = p2176_standard(S1, Vt1)
    j4_std = m_std['j4']
    # need Xf for final state angle protocols; p2176_standard gives m_std['ang'] (short) and faces/Xc for rebuilding fine X:
    # modify: recompute fine mesh once from final coarse state to also run multi-protocol angles on Xf:
    Xf_std, tf_std, af_std, bf_std, _ = p.rebuild_and_opt(Xc_std, faces_std, S1, Vt1, L)
    m_std = p.fine_metrics(Xf_std, tf_std, af_std, bf_std, S1, L, Vt1)
    mp_std = multi_protocol_angles(Xf_std, tf_std, af_std, m_std['j4'])
    p1_ok = (abs(m_std['A'] - 8703.93) < 0.5
             and abs(m_std['ang'].mean() - 109.496) < 0.01
             and abs(m_std['ang'].std() - 5.105) < 0.02
             and m_std['short05'] == 0 and m_std['volerr'] < 1e-9)
    print('P1: A=%.2f short mean=%.4f std=%.4f short05=%d volerr=%.2e events=%s -> %s' % (
        m_std['A'], m_std['ang'].mean(), m_std['ang'].std(), m_std['short05'], m_std['volerr'], ev_kind_std, p1_ok), flush=True)
    res_json['P1'] = dict(A=float(m_std['A']), mean=float(m_std['ang'].mean()), std=float(m_std['ang'].std()),
                          short05=int(m_std['short05']), volerr=float(m_std['volerr']), events=ev_kind_std, PASS=bool(p1_ok))

    # ---------- P2: symmetric junction gradient zero vs disordered nonzero ----------
    Sk = kelvin_S()
    Xk, tk, ak, bk, jk = p.build_mesh(Sk, L)
    Vk = p.volumes_grad(Xk, tk, ak, bk, Sk, L, len(Sk))[0].copy()
    Xk2, tk2, ak2, bk2 = subdiv_levels(Xk, tk, ak, bk, 2)
    _, Gk2 = p.area_grad(Xk2, tk2, ak2, L)
    gk_max = float(np.max(np.linalg.norm(Gk2[jk], axis=1)))
    Xd2, td2, ad2, bd2 = subdiv_levels(X0, t0m, a0m, b0m, 2)
    _, Gd2 = p.area_grad(Xd2, td2, ad2, L)
    gd_max = float(np.max(np.linalg.norm(Gd2[jids1], axis=1)))
    # perturb Kelvin coarse junctions with sigma=0.15, and zero-perturb control:
    rng_p = np.random.default_rng(42)
    Xkp = Xk.copy()
    Xkp[jk] += rng_p.normal(0, 0.15, (len(jk), 3))
    Xkp = p.project_volumes(Xkp, tk, ak, bk, Sk, L, Vk, iters=4)
    Xkp2, tkp2, akp2, _ = subdiv_levels(Xkp, tk, ak, bk, 2)
    _, Gkp2 = p.area_grad(Xkp2, tkp2, akp2, L)
    gkp_max = float(np.max(np.linalg.norm(Gkp2[jk], axis=1)))
    Xk0p2, tk0p2, ak0p2, _ = subdiv_levels(Xk.copy(), tk, ak, bk, 2)
    _, Gk0p2 = p.area_grad(Xk0p2, tk0p2, ak0p2, L)
    gk0p_max = float(np.max(np.linalg.norm(Gk0p2[jk], axis=1)))
    p2_ok = (gk_max < 1e-12 and gd_max > 1.0 and gkp_max > 0.1 and gk0p_max < 1e-12)
    print('P2: gk_max=%.2e gd_max=%.3f gkp_max=%.4f (zero-kick ctrl %.2e) -> %s' % (gk_max, gd_max, gkp_max, gk0p_max, p2_ok), flush=True)
    res_json['P2'] = dict(gk_max=gk_max, gd_max=gd_max, gkp_max=gkp_max, gk0p_max=gk0p_max, PASS=bool(p2_ok))

    # ---------- P3 & P4: Kelvin pinning and multi-protocol audit ----------
    Xko = p.optimize_target(Xk2, tk2, ak2, bk2, Sk, L, Vk, mu=0.1, nouts=3, maxiter=300)[0]
    disp_k = np.linalg.norm(Xko[jk] - Xk[jk], axis=1)
    mp_k = multi_protocol_angles(Xko, tk2, ak2, jk)
    stds_k = {k: float(v.std()) for k, v in mp_k.items()}
    means_k = {k: float(v.mean()) for k, v in mp_k.items()}
    print('P3: Kelvin coarse junction disp max=%.2e short mean=%.4f std=%.4f' % (disp_k.max(), means_k['short'], stds_k['short']), flush=True)
    # Explicitly compute full junction-to-junction chord angles via minimum image of Xko on jids0 connected in initial Voronoi:
    e2p_k0, e2t_k0, tle_k0 = p.triple_edges(tk)
    adj_k0 = defaultdict(set)
    for u, v in tle_k0:
        adj_k0[u].add(v); adj_k0[v].add(u)
    rows_jj0 = []
    for j in jk:
        ds = []
        for nb in sorted(adj_k0[j]):
            dv = Xko[nb] - Xko[j]
            dv = dv - L * np.round(dv / L)
            ds.append(dv / np.linalg.norm(dv))
        rows_jj0.append(six_angles(ds))
    rows_jj0 = np.array(rows_jj0)
    p3_ok = (float(disp_k.max()) < 1e-5 and abs(rows_jj0.mean() - 110.0) < 0.01
             and abs(rows_jj0.std() - 14.1421356) < 0.01)
    res_json['P3'] = dict(disp_max=float(disp_k.max()), chord_unsubdiv_mean=float(rows_jj0.mean()),
                          chord_unsubdiv_std=float(rows_jj0.std()), short_subdiv_mean=means_k['short'],
                          short_subdiv_std=stds_k['short'], PASS=bool(p3_ok))

    key_stds = [stds_k['short'], stds_k['jj_chord'], stds_k['free_quad'], stds_k['no_intercept']]
    spread_k = max(key_stds) - min(key_stds)
    neg_std = float(mp_k['neg_ctrl_free_quad'].std())
    # P4 criterion: spread across reading protocols > 5 deg, and negative control destroys apparent plateau-like low value:
    # also audit no_intercept and film_svd on same Kelvin state to prove true local tangent does not give 109.47 equilibrium:
    p4_ok = (spread_k > 5.0 and neg_std > 5.0 and stds_k['no_intercept'] > 2.0 and stds_k['film_svd'] > 2.0)
    print('P4: Kelvin stds=%s spread=%.3f neg_ctrl_std=%.3f -> %s' % ({k: round(v, 3) for k, v in stds_k.items()}, spread_k, neg_std, p4_ok), flush=True)
    res_json['P4'] = dict(stds=stds_k, means=means_k, spread=float(spread_k), neg_std=neg_std, PASS=bool(p4_ok))

    # ---------- P5: disordered residual is intra-vertex non-symmetry, confirmed by film SVD ----------
    ang_d = m_std['ang']
    tot_mse = float(np.mean((ang_d - PLATEAU) ** 2))
    vmeans = ang_d.mean(axis=1)
    vstds = ang_d.std(axis=1)
    within_var = float(np.mean(vstds ** 2))
    within_frac = float(np.mean((ang_d - vmeans[:, None]) ** 2) / tot_mse)
    vmean_std = float(vmeans.std())
    fa_mean = float(m_std['fa'].mean())
    sv_std_d = float(mp_std['film_svd'].std())
    ni_std_d = float(mp_std['no_intercept'].std())
    p5_ok = (within_frac > 0.99 and vmean_std < 0.3 and abs(fa_mean - 60.0) < 0.1 and abs(sv_std_d - float(ang_d.std())) < 0.5)
    print('P5: within_frac=%.4f vmean_std=%.3f fa_mean=%.4f short_std=%.3f film_svd_std=%.3f no_intercept_std=%.3f -> %s' % (
        within_frac, vmean_std, fa_mean, float(ang_d.std()), sv_std_d, ni_std_d, p5_ok), flush=True)
    res_json['P5'] = dict(within_frac=within_frac, tot_mse=tot_mse, within_var=within_var,
                          vmean_std=vmean_std, fa_mean=fa_mean, short_std=float(ang_d.std()),
                          film_svd_std=sv_std_d, no_intercept_std=ni_std_d, PASS=bool(p5_ok))

    # ---------- P6: barrier mu vs subdivision level on fixed topology of p2176 final ----------
    Xc_c, fc_c = Xc_std, faces_std
    tr0, oa0, ob0 = p.faces_to_arrays(Xc_c, fc_c, S1, L)
    p6_reads = {}
    for lv in (2, 3):
        Xsub, tsub, asub, bsub = subdiv_levels(Xc_c, tr0, oa0, ob0, lv)
        Xsub = p.project_volumes(Xsub, tsub, asub, bsub, S1, L, Vt1, iters=4)
        for mu in (0.1, 0.03):
            Xo = p.optimize_target(Xsub, tsub, asub, bsub, S1, L, Vt1, mu=mu, nouts=3, maxiter=400)[0]
            # coarse boundary junction nodes (vertex ids appearing in face bverts)
            bverts = sorted(set(int(v) for f in fc_c for v in f['bverts']))
            ang_o, _ = p.junction_angles(Xo, tsub, asub, bverts, L)
            p6_reads['L%d_mu%.2f' % (lv, mu)] = dict(std=float(ang_o.std()), mean=float(ang_o.mean()), n=len(ang_o))
    p6_diff1 = p6_reads['L3_mu0.10']['std'] - p6_reads['L2_mu0.10']['std']
    p6_diff2 = p6_reads['L3_mu0.10']['std'] - p6_reads['L3_mu0.03']['std']
    p6_ok = (p6_diff1 > 3.0 and p6_diff2 > 3.0)
    print('P6: %s diff(L3-L2 at mu0.1)=%.3f diff(L3 mu0.1-mu0.03)=%.3f -> %s' % (
        {k: round(v['std'], 3) for k, v in p6_reads.items()}, p6_diff1, p6_diff2, p6_ok), flush=True)
    res_json['P6'] = dict(reads=p6_reads, diff_L3_minus_L2=p6_diff1, diff_mu01_minus_mu003=p6_diff2, PASS=bool(p6_ok))

    # ---------- P7: free-volume coarsening control ----------
    Xfree = Xf_std.copy()
    Abar0 = m_std['A'] / len(tf_std)
    mu_f = 0.05 * Abar0
    from scipy.optimize import minimize
    x = Xfree.reshape(-1)
    for _ in range(5):
        def fun(xf):
            Xl = xf.reshape(-1, 3)
            A, G, _ = p.area_barrier_detail(Xl, tf_std, af_std, L, mu_f)
            return A, G.reshape(-1)
        r = minimize(fun, x, jac=True, method='L-BFGS-B', options=dict(maxiter=800, maxfun=100000, ftol=1e-14, gtol=1e-10))
        x = r.x
    Xfree = x.reshape(-1, 3)
    Vfree, _ = p.volumes_grad(Xfree, tf_std, af_std, bf_std, S1, L, 8)
    cv_free = float(Vfree.std() / Vfree.mean())
    vmin_ratio = float(Vfree.min() / Vfree.max())
    m_free = p.fine_metrics(Xfree, tf_std, af_std, bf_std, S1, L, Vt1)
    p7_ok = (cv_free > 0.5 and vmin_ratio < 0.1 and m_free['ang'].std() > 15.0
             and abs(m_free['V'].sum() - L ** 3) / L ** 3 < 1e-10)
    print('P7: free-volume CV=%.4f (fixed 0.1400) min/max V=%.4f short std=%.3f A=%.1f Vsum rel err=%.1e -> %s' % (
        cv_free, vmin_ratio, m_free['ang'].std(), m_free['A'], abs(m_free['V'].sum() - L ** 3) / L ** 3, p7_ok), flush=True)
    res_json['P7'] = dict(cv_free=cv_free, cv_fixed=float(Vt1.std() / Vt1.mean()), vmin_ratio=vmin_ratio,
                          short_std=float(m_free['ang'].std()), A=float(m_free['A']), PASS=bool(p7_ok))

    # ---------- P8: strict Plateau target on best zero-short-line topology after budgeted annealing ----------
    anneal_out = []
    best_cand = dict(A=float(m_std['A']), mean=float(m_std['ang'].mean()), std=float(m_std['ang'].std()), src='standard')
    for sd in (1, 2):
        # above lambda uses positional order matching volumes_grad(X, tris, offA, offB, S, L, ncell) - verify cleanly below
        S_s = np.random.default_rng(sd).uniform(0, L, (8, 3))
        X0s, t0s, a0s, b0s, _ = p.build_mesh(S_s, L)
        Vt_s = p.volumes_grad(X0s, t0s, a0s, b0s, S_s, L, 8)[0].copy()
        ao = topology_anneal(sd, Vt_s, max_proposals=10)
        # freeze topology control on standard baseline for seed: continuous-only same-order L-BFGS budget comparison already P6/control; report pool stats
        pool = ao['zero_pool']
        std_best = min([r['std'] for r in pool], default=None)
        rec = dict(seed=sd, n_t1=ao['n_t1'], n_t2=ao['n_t2'], n_acc=ao['n_acc'], n_zero=len(pool),
                   min_std_among_zero=float(std_best) if std_best is not None else None, best_zero=ao['best_zero'])
        if ao['best_zero'] and ao['best_zero']['A'] < best_cand['A']:
            bz = ao['best_zero']
            best_cand = dict(A=float(bz['A']), mean=float(bz['mean']), std=float(bz['std']), src='anneal_seed%d' % sd)
        # drop non-JSON heavy objects before storing summary (keep all for trace? store summary pool only):
        rec.pop('best_zero')
        rec['best_zero_summary'] = ({k: v for k, v in ao['best_zero'].items() if k not in ('Xc', 'faces')}
                                    if ao['best_zero'] else None)
        anneal_out.append(rec)
        print('P8 seed %d anneal: n_t1=%d n_t2=%d n_acc=%d zero_pool=%d min_std=%s best_zero=%s' % (
            sd, ao['n_t1'], ao['n_t2'], ao['n_acc'], len(pool), std_best, rec['best_zero_summary']), flush=True)
    p8_std_ok = (abs(best_cand['mean'] - PLATEAU) < 0.5 and best_cand['std'] <= 1.5)
    p8_ok = bool(p8_std_ok)  # pass only if strict target achieved
    print('P8: best candidate %s strict PASS? %s' % (best_cand, p8_ok), flush=True)
    res_json['P8'] = dict(best_candidate=best_cand, anneal=anneal_out, strict_target_met=p8_ok, PASS=bool(p8_ok))

    # ---------- P9: conjunction ----------
    core_ok = all(res_json['P%d' % i]['PASS'] for i in range(1, 8))
    p9_ok = bool(core_ok and not p8_ok)
    res_json['P9'] = dict(core_P1_to_P7=all(bool(res_json['P%d' % i]['PASS']) for i in range(1, 8)), PASS=p9_ok)
    n_pass = sum(1 for i in range(1, 10) if res_json['P%d' % i]['PASS'])
    res_json['summary'] = dict(n_pass=n_pass, n_total=9, pass_codes=[i for i in range(1, 10) if res_json['P%d' % i]['PASS']],
                               fail_codes=[i for i in range(1, 10) if not res_json['P%d' % i]['PASS']],
                               elapsed=time.time() - t_all)
    print('SUMMARY: %d/9 PASS; FAIL codes: %s' % (n_pass, res_json['summary']['fail_codes']), flush=True)

    with open(os.path.join(ROOT, '_p2181_results.json'), 'w', encoding='utf-8') as f:
        json.dump(res_json, f, ensure_ascii=False, indent=1)

    # ---------- Figure ----------
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ax = axes[0]
    vals_k = [stds_k['short'], stds_k['jj_chord'], stds_k['no_intercept'], stds_k['film_svd'], stds_k['free_quad']]
    labels_k = ['首段短弦', '路口-路口弦', '无截距切向', '局部膜片SVD', '自由截距二次拟合']
    cols = ['#4472C4', '#4472C4', '#4472C4', '#4472C4', '#C00000']
    ax.bar(range(len(vals_k)), vals_k, color=cols)
    ax.set_xticks(range(len(vals_k)))
    ax.set_xticklabels(labels_k, rotation=30, ha='right', fontsize=9)
    ax.axhline(1.5, color='red', ls='--', lw=1.2, label='Plateau 目标 1.5°')
    for i, v in enumerate(vals_k):
        ax.text(i, v + 0.25, '%.2f' % v, ha='center', fontsize=9)
    ax.set_ylabel('六夹角 std（度）')
    ax.set_title('左：同一 Kelvin 构型换口径读数差异巨大\n红线伪影与对称钉死并存')
    ax.legend(fontsize=8)

    ax = axes[1]
    lv_labels = ['L2, μ=0.10', 'L2, μ=0.03', 'L3, μ=0.10', 'L3, μ=0.03']
    keys_p6 = ['L2_mu0.10', 'L2_mu0.03', 'L3_mu0.10', 'L3_mu0.03']
    vals_p6 = [p6_reads[k]['std'] for k in keys_p6]
    ax.bar(range(4), vals_p6, color=['#70AD47', '#A9D18E', '#ED7D31', '#F4B183'])
    ax.axhline(1.5, color='red', ls='--', lw=1.2)
    for i, v in enumerate(vals_p6):
        ax.text(i, v + 0.15, '%.2f' % v, ha='center', fontsize=10)
    ax.set_xticks(range(4))
    ax.set_xticklabels(lv_labels)
    ax.set_ylabel('粗路口短弦角 std（度）')
    ax.set_title('中：固定拓扑细分级数与障碍 μ 耦合\nμ 不随面积缩放会放大路口偏置')

    ax = axes[2]
    ax.scatter(ang_d.ravel(), np.zeros_like(ang_d.ravel()) + np.random.default_rng(0).normal(0, 0.05, ang_d.size),
               s=8, alpha=0.4, label='无序末态全部六夹角')
    ax.hist(ang_d.ravel(), bins=20, density=True, alpha=0.0)
    # plot histogram cleanly on twin axis instead of strip overlap:
    ax.clear()
    ax.hist(ang_d.ravel(), bins=22, color='#5B9BD5', alpha=0.85, label='无序短弦角分布')
    ax.axvline(PLATEAU, color='red', ls='--', lw=1.5, label='Plateau 109.471°')
    ax.axvline(float(ang_d.mean()), color='black', lw=1.2, label='均值 %.3f°' % float(ang_d.mean()))
    ax.set_xlabel('角度（度）')
    ax.set_ylabel('频数')
    ax.set_title('右：无序固定体积态短弦角分布\n均值准而顶点内散布约 %.2f°' % float(ang_d.std()))
    ax.legend(fontsize=8)

    fig.tight_layout()
    out_png = os.path.join(ROOT, 'images', 'p2181_plateau_angle_protocol_origin.png')
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print('saved figure:', out_png, 'total elapsed %.1fs' % (time.time() - t_all), flush=True)


if __name__ == '__main__':
    main()
