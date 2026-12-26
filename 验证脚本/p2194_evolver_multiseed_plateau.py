# -*- coding: utf-8 -*-
"""第 2194 号：Surface Evolver 多随机初值 Plateau 角稳健性验证。

判据 R1 至 R7（含随第 2191 号协议更正收紧后的修订）先落盘于
内部草稿/判据设计-Surface Evolver多随机初值Plateau角稳健性验证（判据R1至R7，第2194号）.md。
有效局部角度口径直接调用第 2191 号 p2191_evolver_dynamic_t1t2.py 的 local_angle_protocols。
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import time
import json
import shutil
import tempfile
import importlib.util
import subprocess
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_mod(name, pth):
    sp = importlib.util.spec_from_file_location(name, str(pth))
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


P2183 = load_mod('p2183', ROOT / '验证脚本' / 'p2183_evolver_adaptive_plateau.py')
P2191 = load_mod('p2191', ROOT / '验证脚本' / 'p2191_evolver_dynamic_t1t2.py')
P = P2183.load_p2176()
L = P2183.L
TARGET_ANG = P2183.TARGET_ANG
EXE = P2183.ensure_evolver()

STD_CMDS = [
    'g 5', 'V', 'V', 'u', 'g 5',
    'r', 'g 5', 'V', 'V', 'u', 'g 10',
    'r', 'g 10', 'V', 'V', 'u', 'g 20',
    'r', 'g 20', 'V', 'V', 'u', 'g 30',
    'hessian_seek', 'hessian_seek',
]

MORE_G_CMDS = [
    'g 10', 'V', 'V', 'u', 'g 10',
    'r', 'g 20', 'V', 'V', 'u', 'g 30', 'u',
    'r', 'g 30', 'V', 'V', 'u', 'g 50', 'u',
    'r', 'g 50', 'V', 'V', 'u', 'g 80', 'u',
]


def run_evolver_cmds(X, tris, am, bm, S, Vt, commands, tag):
    tmpdir = Path(tempfile.mkdtemp(prefix='ev2194_%s_' % tag, dir=str(ROOT / '_tools')))
    try:
        fe_path = tmpdir / 'in.fe'
        dmp_path = tmpdir / 'out.dmp'
        log_path = tmpdir / 'ev.log'
        P2183.write_fe(fe_path, X, tris, am, bm, S, Vt)
        fe_s = str(fe_path).replace('\\', '/')
        dp_s = str(dmp_path).replace('\\', '/')
        inp = '\n'.join([fe_s] + commands + ['dump "%s"' % dp_s, 'quit']) + '\n'
        t0 = time.time()
        r = subprocess.run([str(EXE)], input=inp, cwd=str(ROOT), capture_output=True,
                           text=True, encoding='utf-8', errors='replace', timeout=900)
        with open(log_path, 'w', encoding='utf-8', newline='\n') as fh:
            fh.write(r.stdout or '')
            if r.stderr:
                fh.write('\n/* stderr */\n' + r.stderr)
        if r.returncode != 0 or not dmp_path.exists():
            raise RuntimeError('Evolver failed code=%s tail=%s' % (r.returncode, (r.stdout or '')[-500:]))
        m = P2183.eval_dump(str(dmp_path))
        lp = P2191.local_angle_protocols(str(dmp_path))
        t_el = time.time() - t0
        # cubic anchored primary from p2183 kept only as reference (known false-low):
        return dict(m=m, lp=lp, ev_time=t_el)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def summarize(st, run):
    m = run['m']
    lp = run['lp']
    vol_tot_rel = abs(m['vfs'] - L ** 3) / L ** 3
    return dict(
        A0=float(st['area0']), E=float(m['energy']),
        drop_pct=float(100.0 * (st['area0'] - m['energy']) / st['area0']),
        chord_mean=lp['short_mean'], chord_std=lp['short_std'],
        svd_mean=lp['svd_mean'], svd_std=lp['svd_std'],
        lin_mean=lp['lin_mean'], lin_std=lp['lin_std'],
        cubic_mean_ref=float(m['prim_mean']), cubic_std_ref=float(m['prim_std']),
        ev_nj=int(m['nj']), nj_audit=int(m['jok']),
        nchain=int(m['nchain']), chain_min=float(m['chain_min']),
        chain_lt05=int(m['chain_lt05']), chain_lt10=int(m['chain_lt10']),
        vol_maxrel=float(m['vol_maxrel']), vol_tot_rel=float(vol_tot_rel),
        film_mean=float(m['film_mean']), film_std=float(m['film_std']),
        cv=float(m['cv']), cv0=float(st['cv0']), acv=float(m['acv']),
        fmin_q01=float(m['fmin_q01']), bad_facet_bodies=int(m['bad_facet_bodies']),
        ev_time=float(run['ev_time']),
    )


def build_baseline_no_t1(sd):
    S = np.random.default_rng(sd).uniform(0, L, (8, 3))
    X0, t0m, a0m, b0m, _ = P.build_mesh(S, L)
    area0 = float(P.area_grad(X0, t0m, a0m, L)[0])
    Vt = P.volumes_grad(X0, t0m, a0m, b0m, S, L, 8)[0].copy()
    faces = P.extract_faces(X0, t0m, a0m, S, L)
    Xf, tm, am, bm, _ = P.rebuild_and_opt(X0, faces, S, Vt, L)
    return dict(S=S, X=Xf, tris=tm, offA=am, offB=bm, Vt=Vt, area0=area0,
                cv0=float(Vt.std() / Vt.mean()))


def save_partial(out):
    with open(ROOT / '_p2194_partial.json', 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)




def scan_one_seed(sd):
    try:
        st = e_build(sd)
        p0 = st['p2176']
        clean = bool(st['topo_f']['ok'] and p0['short05'] == 0 and st['coarse_min'] >= 2.0)
        rec = dict(seed=sd, clean=clean, n_ev=len(st['events']),
                   A=float(p0['A']), chord_std=float(p0['ang'].std()),
                   short05=int(p0['short05']), coarse_min=float(st['coarse_min']), err=None)
        return rec, st
    except Exception as ex:
        rec = dict(seed=sd, clean=False, err=('%s: %s' % (type(ex).__name__, str(ex)))[:80])
        return rec, None


def run_seed_pipeline(sd):
    st = e_build(sd)
    run = run_evolver_cmds(st['X'], st['tris'], st['offA'], st['offB'], st['S'], st['Vt'], STD_CMDS, 'std_%d' % sd)
    sm = summarize(st, run)
    sm['n_events_p2176'] = len(st['events'])
    return sd, sm, st


def run_more_g_for_seed(args):
    sd, st = args
    run = run_evolver_cmds(st['X'], st['tris'], st['offA'], st['offB'], st['S'], st['Vt'], MORE_G_CMDS, 'more_%d' % sd)
    return sd, summarize(st, run)


def main():
    t_all = time.time()
    out = {}

    # ---- R1: sample selection scan over seed=1..19 ----
    print('=== R1 扫描 seed=1..19 标准预处理 ===', flush=True)
    scan = []
    clean_list = []
    scan_map = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(scan_one_seed, sd): sd for sd in range(1, 20)}
        for fut in as_completed(futs):
            rec, _ = fut.result()
            scan_map[rec['seed']] = rec
            print('  seed %2d clean=%s %s' % (rec['seed'], rec['clean'], '' if rec['clean'] else str(rec.get('err', ''))[:50]), flush=True)
            save_partial({'R1_scan_progress': [scan_map[k] for k in sorted(scan_map)]})
    scan = [scan_map[k] for k in sorted(scan_map)]
    clean_list = [r['seed'] for r in scan if r['clean']]
    first6 = clean_list[:6]
    n_clean19 = sum(1 for r in scan if r['clean'])
    n_assert_fail = sum(1 for r in scan if r['err'] is not None)
    n_dirty = 19 - n_clean19 - n_assert_fail
    r1_ok = (first6 == [1, 2, 11, 12, 15, 17] and (n_clean19 / 19.0) < 0.40)
    out['R1'] = dict(first6=first6, clean_all=clean_list, n_clean19=n_clean19,
                     pass_rate=n_clean19 / 19.0, n_assert_fail=n_assert_fail, n_dirty=n_dirty,
                     scan=scan, PASS=bool(r1_ok))
    print('R1: first6=%s clean=%d/19 assert_fail=%d dirty=%d PASS=%s' % (first6, n_clean19, n_assert_fail, n_dirty, r1_ok), flush=True)
    save_partial(out)

    # ---- Run 6 clean seeds through Evolver ----
    seeds_run = [1, 2, 11, 12, 15, 17]
    states = {}
    std_reads = {}
    print('=== 并行 3 workers 运行 6 个干净 seed Evolver 主流程 ===', flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        futs = {pool.submit(run_seed_pipeline, sd): sd for sd in seeds_run}
        for fut in as_completed(futs):
            sd, sm, st = fut.result()
            states[sd] = st
            std_reads[sd] = sm
            print('  seed %2d: E=%.2f drop=%.2f%% chord=%.3f+-%.3f svd=%.3f+-%.3f lin_std=%.3f cubic_ref_std=%.3f nj=%d lt05=%d volrel=%.1e (%.0fs)' % (
                sd, sm['E'], sm['drop_pct'], sm['chord_mean'], sm['chord_std'], sm['svd_mean'], sm['svd_std'],
                sm['lin_std'], sm['cubic_std_ref'], sm['ev_nj'], sm['chain_lt05'], sm['vol_maxrel'], sm['ev_time']), flush=True)
            out['std_seeds'] = {str(k): v for k, v in std_reads.items()}
            save_partial(out)

    # ---- R2: seed 1 reproduction of p2183 reference (chord std 2.441 and cubic ref 1.155) ----
    s1 = std_reads[1]
    r2_ok = (2.0 <= s1['chord_std'] <= 2.8 and abs(s1['chord_mean'] - TARGET_ANG) < 0.5
             and abs(s1['cubic_std_ref'] - 1.155) < 0.05 and s1['ev_nj'] == 50)
    out['R2'] = dict(chord_std=s1['chord_std'], chord_mean=s1['chord_mean'],
                     cubic_ref_std=s1['cubic_std_ref'], nj=s1['ev_nj'], PASS=bool(r2_ok))
    print('R2: %s PASS=%s' % (out['R2'], r2_ok), flush=True)

    # ---- R3: conservation, area drop, film angle, body membership ----
    r3_detail = []
    for sd in seeds_run:
        r = std_reads[sd]
        ok_i = (r['drop_pct'] > 3.0 and r['vol_maxrel'] < 1e-8 and r['vol_tot_rel'] < 1e-10
                and abs(r['film_mean'] - 60.0) < 1.0 and r['bad_facet_bodies'] == 0)
        r3_detail.append(dict(seed=sd, ok=bool(ok_i), drop=r['drop_pct'], film_mean=r['film_mean'], vol_maxrel=r['vol_maxrel']))
    r3_ok = all(d['ok'] for d in r3_detail)
    out['R3'] = dict(detail=r3_detail, PASS=bool(r3_ok))
    print('R3: PASS=%s' % r3_ok, flush=True)

    # ---- R4: mean convergence across 6 seeds under svd and chord ----
    dev_svd = [abs(std_reads[sd]['svd_mean'] - TARGET_ANG) for sd in seeds_run]
    dev_ch = [abs(std_reads[sd]['chord_mean'] - TARGET_ANG) for sd in seeds_run]
    r4_ok = (max(dev_svd) < 0.5 and max(dev_ch) < 0.5)
    out['R4'] = dict(max_svd_mean_dev=float(max(dev_svd)), max_chord_mean_dev=float(max(dev_ch)), PASS=bool(r4_ok))
    print('R4: max_svd_dev=%.4f max_chord_dev=%.4f PASS=%s' % (max(dev_svd), max(dev_ch), r4_ok), flush=True)

    # ---- R5: universal valid local Plateau target (judgment expected false) ----
    per_seed_ok = {sd: (abs(std_reads[sd]['svd_mean'] - TARGET_ANG) < 0.5
                        and abs(std_reads[sd]['chord_mean'] - TARGET_ANG) < 0.5
                        and std_reads[sd]['chord_std'] <= 1.5 and std_reads[sd]['svd_std'] <= 1.5)
                   for sd in seeds_run}
    pass_seeds = [sd for sd in seeds_run if per_seed_ok[sd]]
    r5_ok = (len(pass_seeds) == 6)
    out['R5'] = dict(pass_seeds=pass_seeds, pass_count=len(pass_seeds),
                     per_seed_ok={str(k): bool(v) for k, v in per_seed_ok.items()}, PASS=bool(r5_ok))
    print('R5: pass_seeds=%s strict PASS=%s' % (pass_seeds, r5_ok), flush=True)

    # ---- R6: exhaustive gradient control on up to first 4 failed seeds ----
    failed_seeds = [sd for sd in seeds_run if not per_seed_ok[sd]][:4]
    more_reads = {}
    r6_detail = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        futs = {pool.submit(run_more_g_for_seed, (sd, states[sd])): sd for sd in failed_seeds}
        for fut in as_completed(futs):
            sd, sm = fut.result()
            more_reads[sd] = sm
            std_ok_m = (sm['chord_std'] <= 1.5 and sm['svd_std'] <= 1.5)
            r6_detail.append(dict(seed=sd, chord_std_std=std_reads[sd]['chord_std'], svd_std_std=std_reads[sd]['svd_std'],
                                  chord_std_more=sm['chord_std'], svd_std_more=sm['svd_std'], still_fail=bool(not std_ok_m)))
            print('  seed %d more_g: chord_std %.3f->%.3f svd_std %.3f->%.3f still_fail=%s' % (
                sd, std_reads[sd]['chord_std'], sm['chord_std'], std_reads[sd]['svd_std'], sm['svd_std'], not std_ok_m), flush=True)
            out['more_g'] = {str(k): v for k, v in more_reads.items()}
            save_partial(out)
    more_reads = {k: more_reads[k] for k in failed_seeds if k in more_reads}
    r6_detail.sort(key=lambda d: d['seed'])
    r6_ok = len(r6_detail) > 0 and all(d['still_fail'] for d in r6_detail)
    out['R6'] = dict(detail=r6_detail, PASS=bool(r6_ok))

    # ---- R7: no-T1 ablation on seed 1 + conjunction ----
    print('=== 运行 R7 无 T1/T2 预处理消融对照（seed 1） ===', flush=True)
    b_st = build_baseline_no_t1(1)
    run_b = run_evolver_cmds(b_st['X'], b_st['tris'], b_st['offA'], b_st['offB'], b_st['S'], b_st['Vt'], STD_CMDS, 'noT1_1')
    b_sum = summarize(b_st, run_b)
    ab_ok = (b_sum['chain_lt05'] > 0 and b_sum['chord_std'] > 5.0)
    core_ok = all(out[k]['PASS'] for k in ('R1', 'R2', 'R3', 'R4', 'R6'))
    r7_ok = bool(core_ok and ab_ok and not r5_ok)
    out['R7_ablation'] = dict(no_T1_summary=b_sum, ablation_condition_ok=bool(ab_ok))
    out['R7'] = dict(core=bool(core_ok), ablation_ok=bool(ab_ok), R5_judged_false=bool(not r5_ok), PASS=r7_ok)
    n_pass = sum(1 for i in range(1, 8) if out['R%d' % i]['PASS'])
    out['summary'] = dict(n_pass=n_pass, n_total=7,
                          pass_codes=[i for i in range(1, 8) if out['R%d' % i]['PASS']],
                          fail_codes=[i for i in range(1, 8) if not out['R%d' % i]['PASS']],
                          elapsed=time.time() - t_all)
    print('SUMMARY: %d/7 PASS; FAIL: %s; elapsed %.0fs' % (
        n_pass, out['summary']['fail_codes'], time.time() - t_all), flush=True)

    with open(ROOT / '_p2194_results.json', 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)

    # ---- Figure ----
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    ax = axes[0]
    xs = np.arange(len(seeds_run))
    wb = 0.26
    ax.bar(xs - wb, [std_reads[sd]['chord_std'] for sd in seeds_run], width=wb, color='#4472C4', label='首段弦')
    ax.bar(xs, [std_reads[sd]['svd_std'] for sd in seeds_run], width=wb, color='#ED7D31', label='膜片 SVD')
    ax.bar(xs + wb, [std_reads[sd]['lin_std'] for sd in seeds_run], width=wb, color='#70AD47', label='无截距线性')
    ax.axhline(1.5, color='red', ls='--', lw=1.4, label='目标 1.5°')
    ax.set_xticks(xs)
    ax.set_xticklabels(['seed %d' % sd for sd in seeds_run], fontsize=9)
    ax.set_ylabel('六夹角 std（度）')
    ax.set_title('左：6 个干净初值的有效局部口径散布\n首段弦与膜片 SVD 同时达标样本为 %d/6' % len(pass_seeds))
    ax.legend(fontsize=8)

    ax = axes[1]
    wb2 = 0.35
    ax.bar(xs - wb2 / 2, [std_reads[sd]['cubic_std_ref'] for sd in seeds_run], width=wb2, color='#A6A6A6', label='带锚三次（已判伪低）')
    ax.bar(xs + wb2 / 2, [std_reads[sd]['svd_std'] for sd in seeds_run], width=wb2, color='#ED7D31', label='局部膜片 SVD')
    ax.axhline(1.5, color='red', ls='--', lw=1.4)
    ax.set_xticks(xs)
    ax.set_xticklabels(['seed %d' % sd for sd in seeds_run], fontsize=9)
    ax.set_ylabel('六夹角 std（度）')
    ax.set_title('中：伪低协议与有效局部口径对照\n三次拟合在部分样本上也未必给出 1.5° 以下')
    ax.legend(fontsize=8)

    ax = axes[2]
    y0 = np.arange(len(failed_seeds))
    ax.barh(y0 - 0.2, [std_reads[sd]['svd_std'] for sd in failed_seeds], height=0.26, color='#ED7D31', label='标准 SVD std')
    ax.barh(y0 + 0.0, [more_reads[sd]['svd_std'] for sd in failed_seeds], height=0.26, color='#C55A11', label='加量梯度 SVD std')
    ax.barh(y0 + 0.2, [more_reads[sd]['chord_std'] for sd in failed_seeds], height=0.26, color='#4472C4', label='加量梯度首段弦 std')
    ax.axvline(1.5, color='red', ls='--', lw=1.4)
    ax.set_yticks(y0)
    ax.set_yticklabels(['seed %d' % sd for sd in failed_seeds])
    ax.set_xlabel('六夹角 std（度）')
    ax.set_title('右：加量梯度对照\n排除「只是 Evolver 没跑够步数」')
    ax.legend(fontsize=7.5)

    fig.tight_layout()
    png = str(ROOT / 'images' / 'p2194_evolver_multiseed_plateau.png')
    fig.savefig(png, dpi=150)
    plt.close(fig)
    print('saved figure:', png, flush=True)


def e_build(sd):
    P2183.SEED = sd
    return P2183.build_p2176_final(P)


if __name__ == '__main__':
    main()
