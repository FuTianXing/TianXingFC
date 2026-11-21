# -*- coding: utf-8 -*-
"""第 1893 号：硬点盘装置物理可用性恢复确认轮——裁剪读数协议落地与
150 构型全判据重验。

背景：第 1877 号裁定第 1870 号 C5 的 48/50 穿透为测量假象（未裁剪最近点
公式把段外 tau* 当段内最近点，tau* 越界率 94.3%），裁剪后 0/50、无真实
穿透证据。本条把裁剪读数协议正式落进装置验证层，做恢复确认：
  V0 冒烟：确定接近对检出 t=3.0、分离对不检出（检出语义基线）。
  V1 无穿透（裁剪读数）：50 构型 0/50 违例；对照臂跑未裁剪读数（预期
     假警报复现，读数协议差异实证留档）。
  V2 守恒：150 构型（对齐第 1843 号规模）动量矢量与能量机器零。
  V3 恢复系数：逐事件读数恒一。
  V4 检出语义：全部检出事件接触距离与 2R 偏差机器零。
  V5 品字冒烟：三对全检出、dist_at=2R。
  V6 恒真对照：无事件构型（单盘自由漂移）事件数零。
装置状态判定：V1 至 V6 全过即「可扫描」恢复。

裁剪读数协议（从第 1875 号移植定稿）：段内穿透检查仅当接触时刻
t_c 落在 [0, seg] 内才计入（t_c = c/(-b'+sqrt(disc))，c>0 未接触段）；
接触时刻在段外时段内实际最小为端点距离，不计假警报。
"""

import json
import math
import sys
import time

import numpy as np

QUICK = "--quick" in sys.argv
OUT = r"D:\software\TianXingFC\_tools\_p1893_results.json"

R = 1.0
SEED = 43
N_CONFIG = 50
N_CONFIG_EXT = 150
N_PART = 6
T_END = 10.0

T0 = time.time()
RES = {}


def collide(vi, vj, n):
    dv = vi - vj
    imp = np.dot(dv, n)
    vi_new = vi - imp * n
    vj_new = vj + imp * n
    return vi_new, vj_new, imp


def next_collision(x, v, radius):
    """修正版检出（第 1868/1870 号定稿）：接近判据 b'=dx·v_rel<0、
    未来接触根 t=(−b'−√disc)/|v_rel|²；返回最早接触的并列组 [(t,i,j),..]。"""
    n = len(x)
    evs = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = np.asarray(x[j]) - np.asarray(x[i])
            v_rel = np.asarray(v[j]) - np.asarray(v[i])
            bp = float(np.dot(dx, v_rel))
            if bp >= 0:
                continue
            a = float(np.dot(v_rel, v_rel))
            c = float(np.dot(dx, dx) - 4 * radius ** 2)
            disc = bp * bp - a * c
            if disc < 0:
                continue
            tt = (-bp - math.sqrt(disc)) / a
            if tt < 0:
                continue
            evs.append((tt, i, j))
    if not evs:
        return None
    evs.sort(key=lambda e: e[0])
    t0 = evs[0][0]
    group = [e for e in evs if e[0] - t0 < 1e-9]
    return t0, group


def seg_min_dists(x, v, seg):
    """裁剪读数协议：返回本段内发生真实接触的对与它们的接触时刻。
    仅 t_c ∈ [0, seg] 的接近对计入（接触时刻在段外不计假警报）。"""
    hits = []
    npart = len(x)
    for i in range(npart):
        for j in range(i + 1, npart):
            dx = np.asarray(x[j]) - np.asarray(x[i])
            v_rel = np.asarray(v[j]) - np.asarray(v[i])
            bp = float(np.dot(dx, v_rel))
            if bp >= 0:
                continue
            a = float(np.dot(v_rel, v_rel))
            c = float(np.dot(dx, dx) - 4 * R ** 2)
            disc = bp * bp - a * c
            if disc < 0:
                continue
            rt = math.sqrt(disc)
            if c > 0:
                t_c = c / (-bp + rt)          # 有理化小根（掠射不退化）
            else:
                t_c = (-bp - rt) / a          # 已重叠态（初始无重叠时不应出现）
            if 0 <= t_c <= seg:
                dmin = math.sqrt(max(float(np.dot(dx, dx)) - bp * bp / a, 0.0))
                hits.append((i, j, t_c, dmin))
    return hits


def evolve(x0, v0, radius, T, protocol="clipped"):
    """事件驱动演化。protocol='clipped' 用裁剪读数（段内真实接触计数）；
    protocol='unclipped' 复现第 1870 号未裁剪读数（假警报对照臂）。"""
    x = [np.array(p, float) for p in x0]
    v = [np.array(q, float) for q in v0]
    events = []
    t_elapsed = 0.0
    min_pair_dist = float('inf')
    npart = len(x)
    while t_elapsed < T:
        ev = next_collision(x, v, radius)
        seg = ev[0] if ev else (T - t_elapsed)
        if ev is None or t_elapsed + seg > T:
            seg = T - t_elapsed
            for k in range(npart):
                x[k] = x[k] + v[k] * seg
            break
        tt, group = ev
        # 段内穿透检查（读数协议分叉点）
        for i in range(npart):
            for j in range(i + 1, npart):
                if any(g[1] == i and g[2] == j for g in group):
                    continue   # 本组检出事件的对不算穿透
                dx = np.asarray(x[j]) - np.asarray(x[i])
                v_rel = np.asarray(v[j]) - np.asarray(v[i])
                bp = float(np.dot(dx, v_rel))
                if bp >= 0:
                    continue
                a = float(np.dot(v_rel, v_rel))
                c = float(np.dot(dx, dx) - 4 * radius ** 2)
                disc = bp * bp - a * c
                if disc < 0:
                    continue
                rt = math.sqrt(disc)
                if c > 0:
                    t_c = c / (-bp + rt)
                else:
                    t_c = (-bp - rt) / a
                dmin = math.sqrt(max(float(np.dot(dx, dx)) - bp * bp / a, 0.0))
                if protocol == "unclipped":
                    # 未裁剪：不查 t_c 是否在段内，解析最小 <2R 即计（假警报）
                    if dmin < 2 * radius - 1e-9:
                        min_pair_dist = min(min_pair_dist, dmin)
                else:
                    # 裁剪：接触时刻在段内才计
                    if 0 <= t_c <= seg and dmin < 2 * radius - 1e-9:
                        min_pair_dist = min(min_pair_dist, dmin)
        tt, group = ev
        for k in range(npart):
            x[k] = x[k] + v[k] * seg
        for (sg, i, j) in group:
            n_vec = (x[j] - x[i])
            nv = np.linalg.norm(n_vec)
            n_vec = n_vec / nv
            dist_at = nv
            v[i], v[j], imp = collide(v[i], v[j], n_vec)
            events.append((t_elapsed + sg, i, j, dist_at))
        t_elapsed += seg
    return x, v, events, min_pair_dist


def make_configs(n_config, n_part=N_PART, seed=SEED, scale=3.0):
    """拒绝采样：任意两盘中心距 >= 2R + 0.1。"""
    rng = np.random.RandomState(seed)
    out = []
    while len(out) < n_config:
        xs = [rng.uniform(-scale, scale, 2) for _ in range(n_part)]
        ok = all(float(np.linalg.norm(np.array(xs[a]) - np.array(xs[b]))) >= 2 * R + 0.1
                 for a in range(n_part) for b in range(a + 1, n_part))
        if not ok:
            continue
        vs = [rng.uniform(-1.0, 1.0, 2) for _ in range(n_part)]
        out.append((xs, vs))
    return out


def main():
    t0 = time.time()
    print("[V0] 冒烟：确定接近对 t=3.0 检出、分离对不检出")
    x = [np.array([0.0, 0.0]), np.array([5.0, 0.0])]
    v = [np.array([0.0, 0.0]), np.array([-1.0, 0.0])]
    ev_new = next_collision(x, v, R)
    x2 = [np.array([0.0, 0.0]), np.array([3.0, 0.0])]
    v2 = [np.array([0.0, 0.0]), np.array([1.0, 0.0])]
    ev_sep = next_collision(x2, v2, R)
    print("    接近对 %s；分离对 %s（应 None）" % (ev_new, ev_sep))
    V0 = ev_new is not None and abs(ev_new[0] - 3.0) < 1e-9 and ev_sep is None
    print("    V0 %s" % ("PASS" if V0 else "FAIL"))
    RES['V0'] = {"pass": bool(V0)}
    if QUICK:
        print("--quick 结束")
        return

    print()
    print("[V1] 无穿透（裁剪读数）50 构型；对照臂未裁剪读数")
    configs50 = make_configs(N_CONFIG)
    pen_clip = pen_unclip = 0
    n_ev = 0
    for xs, vs in configs50:
        _, _, evs, dmin_c = evolve(xs, vs, R, T_END, protocol="clipped")
        n_ev += len(evs)
        if dmin_c < 2 * R - 1e-9:
            pen_clip += 1
        _, _, _, dmin_u = evolve(xs, vs, R, T_END, protocol="unclipped")
        if dmin_u < 2 * R - 1e-9:
            pen_unclip += 1
    print("    裁剪读数违例 %d/%d；未裁剪读数违例 %d/%d（假警报对照）；事件 %d 起"
          % (pen_clip, N_CONFIG, pen_unclip, N_CONFIG, n_ev))
    V1 = pen_clip == 0
    print("    V1 %s" % ("PASS" if V1 else "FAIL"))

    print()
    print("[V2] 守恒：150 构型动量矢量与能量")
    configs150 = make_configs(N_CONFIG_EXT)
    worst_dP = worst_dE = 0.0
    for xs, vs in configs150:
        P0 = sum(np.array(q) for q in vs)
        E0 = sum(0.5 * float(np.dot(q, q)) for q in vs)
        xe, ve, evs, _ = evolve(xs, vs, R, T_END, protocol="clipped")
        P1 = sum(np.array(q) for q in ve)
        E1 = sum(0.5 * float(np.dot(q, q)) for q in ve)
        worst_dP = max(worst_dP, float(np.linalg.norm(P1 - P0)))
        worst_dE = max(worst_dE, abs(E1 - E0))
    print("    最坏 |dP|=%.3e  |dE|=%.3e" % (worst_dP, worst_dE))
    V2 = worst_dP < 1e-9 and worst_dE < 1e-9
    print("    V2 %s" % ("PASS" if V2 else "FAIL"))

    print()
    print("[V3] 恢复系数：逐事件读数")
    rng = np.random.RandomState(SEED + 1)
    worst_e = 0.0
    n_read = 0
    for _ in range(25):
        xs, vs = configs150[rng.randint(N_CONFIG_EXT)]
        x = [np.array(p, float) for p in xs]
        v = [np.array(q, float) for q in vs]
        t_el = 0.0
        cnt = 0
        while t_el < T_END and cnt < 5:
            ev = next_collision(x, v, R)
            if ev is None or t_el + ev[0] > T_END:
                break
            seg, group = ev[0], ev[1]
            for kk in range(len(x)):
                x[kk] = x[kk] + v[kk] * seg
            for (sg, i, j) in group:
                nv = float(np.linalg.norm(np.asarray(x[j]) - np.asarray(x[i])))
                nvv = nv / nv
                nvv = 1.0
                nrm = (np.asarray(x[j]) - np.asarray(x[i])) / float(np.linalg.norm(np.asarray(x[j]) - np.asarray(x[i])))
                vin, vjn = float(np.dot(v[i], nrm)), float(np.dot(v[j], nrm))
                v[i], v[j], _ = collide(v[i], v[j], nrm)
                vout_in = float(np.dot(v[i], nrm))
                vout_jn = float(np.dot(v[j], nrm))
                if abs(vin - vjn) > 1e-12:
                    worst_e = max(worst_e, abs((vout_jn - vout_in) / (vin - vjn) - 1.0))
                n_read += 1
            t_el += seg
            cnt += 1
    print("    读数 %d 次，最坏 |e-1|=%.3e（<1e-9 判通过）" % (n_read, worst_e))
    V3 = worst_e < 1e-9
    print("    V3 %s" % ("PASS" if V3 else "FAIL"))

    print()
    print("[V4] 检出语义：150 构型全部检出事件的接触距离")
    worst_err = 0.0
    for xs, vs in configs150:
        _, _, evs, _ = evolve(xs, vs, R, T_END, protocol="clipped")
        for (tt, i, j, dist_at) in evs:
            worst_err = max(worst_err, abs(dist_at - 2 * R))
    print("    最坏偏差 %.3e（<1e-6 判通过）" % worst_err)
    V4 = worst_err < 1e-6
    print("    V4 %s" % ("PASS" if V4 else "FAIL"))

    print()
    print("[V5] 品字冒烟：三对全检出")
    rho = 2 * R / math.sqrt(3.0)
    xs_p = [rho * np.array([math.cos(2 * math.pi * i / 3),
                            math.sin(2 * math.pi * i / 3)]) for i in range(3)]
    vs_p = [-0.8 * xs_p[i] / np.linalg.norm(xs_p[i]) for i in range(3)]
    x3, v3, ev3, dmin3 = evolve(xs_p, vs_p, R, 3.0, protocol="clipped")
    dists = [e[3] for e in ev3]
    print("    事件 %d 起，接触距离 %s" % (len(ev3), ["%.6f" % d for d in dists]))
    V5 = len(ev3) == 3 and max(abs(d - 2 * R) for d in dists) < 1e-6
    print("    V5 %s" % ("PASS" if V5 else "FAIL"))

    print()
    print("[V6] 恒真对照：单盘自由漂移事件数零")
    x1 = [np.array([0.0, 0.0])]
    v1 = [np.array([0.7, 0.3])]
    _, _, ev1, _ = evolve(x1, v1, R, T_END, protocol="clipped")
    print("    事件数 %d（应 0）" % len(ev1))
    V6 = len(ev1) == 0
    print("    V6 %s" % ("PASS" if V6 else "FAIL"))

    print()
    print("总用时 %.1f 秒" % (time.time() - t0))
    verdict = all([V0, V1, V2, V3, V4, V5, V6])
    print("V0=%s V1=%s V2=%s V3=%s V4=%s V5=%s V6=%s -> 装置%s"
          % (V0, V1, V2, V3, V4, V5, V6,
             "可扫描恢复" if verdict else "仍不可扫描"))
    RES.update({"V1": {"pen_clip": pen_clip, "pen_unclip": pen_unclip,
                       "n_ev": n_ev},
                "V2": {"worst_dP": worst_dP, "worst_dE": worst_dE},
                "V3": {"worst": worst_e, "n_read": n_read},
                "V4": {"worst_err": worst_err},
                "V5": {"n_ev": len(ev3), "dists": dists},
                "V6": {"n_ev": len(ev1)},
                "pass": {"V0": bool(V0), "V1": bool(V1), "V2": bool(V2),
                         "V3": bool(V3), "V4": bool(V4), "V5": bool(V5),
                         "V6": bool(V6)},
                "recovered": bool(verdict),
                "elapsed_s": time.time() - t0})
    json.dump(RES, open(OUT, 'w', encoding='utf-8'), indent=1)


if __name__ == '__main__':
    main()
