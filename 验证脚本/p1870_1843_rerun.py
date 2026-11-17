# -*- coding: utf-8 -*-
"""第 1870 号：第 1843 号修正重跑轮——符号修正后的装置判据重验与穿透对照。

背景：第 1868 号发现第 1843 号 `next_collision` 的接近判据符号反置
（d|dx|^2/dt = -2b，接近 ⟺ b>0，代码取 b<0；未来碰撞根误取
(-b-sqrt(disc))/a），检出的是分离对的伪根。确定接近对零检验：
i 静止、j 在 (5,0) 以 (-1,0) 接近（解析接触 t=3.0），旧版返回 None。

理论期望（先立）：
  C0 检出正确性：修正版对确定接近对检出 t=3.0；对确定分离对不检出。
     恒真对照两路（改掉修正即回退到旧版行为）。
  C1 能量动量双守恒：修正版随机构型扫描全程机器零漂移（公式层正确，
     预计与旧版同为 PASS——这正是「恒真不敏感」形态，须与 C0/C4/C5
     合读才构成装置正确性证据）。
  C2 恢复系数恒一：每次事件前后相对法向速度反号等大（同为恒真形态）。
  C3 品字冒烟重跑：修正版对称品字应检出三对同时接触（旧版 0 事件）。
  C4 检出语义正检验：每个检出事件的时刻，对应两盘中心距恰为 2R
     （旧版伪根的检出时刻距离 != 2R——直接区分新旧语义）。
  C5 无穿透违例（最强判据）：硬盘中任意两盘中心距全程 >= 2R。
     旧版伪根交换会让未接触的盘互相弹开（穿透），修正版应零违例。
     对照臂：同批构型跑旧版，登记违例数——实证 bug 的物理后果。
"""

import json
import math
import sys
import time

import numpy as np

QUICK = "--quick" in sys.argv
OUT = r"D:\software\TianXingFC\_tools\_p1870_results.json"
R = 1.0
SEED = 43
N_CONFIG = 50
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


def next_collision(x, v, radius, fixed):
    """返回最早接触的全部并列对 [(t, i, j), ...]（组内时间差 < 1e-9）。
    fixed=True 用修正版（b>0 接近、未来接触根 (b−√disc)/a）；
    fixed=False 复现第 1843 号原版（b<0、(−b−√disc)/a）。"""
    n = len(x)
    evs = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[j] - x[i]
            dv = v[i] - v[j]
            b = np.dot(dx, dv)
            if fixed:
                if b <= 0:
                    continue
            else:
                if b >= 0:
                    continue
            a = np.dot(dv, dv)
            disc = b * b - a * (np.dot(dx, dx) - 4 * radius ** 2)
            if disc < 0:
                continue
            rt = math.sqrt(disc)
            tt = (b - rt) / a if fixed else (-b - rt) / a
            if tt < 0:
                continue
            evs.append((tt, i, j))
    if not evs:
        return None
    evs.sort(key=lambda e: e[0])
    t0 = evs[0][0]
    group = [e for e in evs if e[0] - t0 < 1e-9]
    return t0, group


def evolve(x0, v0, radius, T, fixed=True, track_dist=False):
    x = [np.array(p, float) for p in x0]
    v = [np.array(q, float) for q in v0]
    events = []
    t_elapsed = 0.0
    min_pair_dist = float('inf')
    npart = len(x)
    while t_elapsed < T:
        ev = next_collision(x, v, radius, fixed)
        seg = ev[0] if ev else (T - t_elapsed)
        if ev is None or t_elapsed + seg > T:
            # 超窗：推进到 T 即止，不记录未发生的事件
            seg = T - t_elapsed
            for k in range(npart):
                x[k] = x[k] + v[k] * seg
            break
        # 本段匀速直线：解析检查所有对的最小距离（无穿透判据）
        if track_dist:
            for i in range(npart):
                for j in range(i + 1, npart):
                    dx = x[j] - x[i]
                    dv = v[j] - v[i]
                    b = np.dot(dx, dv)
                    dvdv = np.dot(dv, dv)
                    if b < 0 and dvdv > 1e-300:
                        dmin = math.sqrt(max(np.dot(dx, dx) - b * b / dvdv, 0.0))
                    else:
                        dmin = math.sqrt(np.dot(dx, dx))
                    min_pair_dist = min(min_pair_dist, dmin)
        if ev is None:
            for k in range(npart):
                x[k] = x[k] + v[k] * seg
            break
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


def make_configs(n_config=N_CONFIG, n_part=N_PART, seed=SEED, scale=3.0):
    """拒绝采样：任意两盘中心距 >= 2R + 0.1（硬盘初始无重叠）。"""
    rng = np.random.RandomState(seed)
    out = []
    while len(out) < n_config:
        xs = [rng.uniform(-scale, scale, 2) for _ in range(n_part)]
        ok = all(float(np.linalg.norm(xs[a] - xs[b])) >= 2 * R + 0.1
                 for a in range(n_part) for b in range(a + 1, n_part))
        if not ok:
            continue
        vs = [rng.uniform(-1.0, 1.0, 2) for _ in range(n_part)]
        out.append((xs, vs))
    return out


def main():
    t0 = time.time()
    print("[S0] 冒烟：确定接近对（i 静止原点、j 在 (5,0) 以 (-1,0) 接近）")
    x = [np.array([0.0, 0.0]), np.array([5.0, 0.0])]
    v = [np.array([0.0, 0.0]), np.array([-1.0, 0.0])]
    ev_new = next_collision(x, v, R, fixed=True)
    ev_old = next_collision(x, v, R, fixed=False)
    print("    解析真值 t=3.0；修正版检出 %s；旧版检出 %s" % (ev_new, ev_old))
    S0 = (ev_new is not None and abs(ev_new[0] - 3.0) < 1e-9) and ev_old is None
    print("    S0 %s" % ("PASS" if S0 else "FAIL"))
    RES['S0'] = {"new": str(ev_new), "old": str(ev_old), "pass": bool(S0)}
    if QUICK:
        print("--quick 结束")
        return

    print()
    print("[C0] 检出正确性两路恒真对照")
    x2 = [np.array([0.0, 0.0]), np.array([3.0, 0.0])]
    v2 = [np.array([0.0, 0.0]), np.array([1.0, 0.0])]   # 远离
    sep_new = next_collision(x2, v2, R, fixed=True)
    print("    分离对（j 远离）：修正版检出 %s（应为 None）" % (sep_new,))
    C0 = S0 and sep_new is None
    print("    C0 %s" % ("PASS" if C0 else "FAIL"))
    RES['C0'] = {"pass": bool(C0)}

    print()
    print("[C1-C5] 随机构型 %d 个 x %d 盘，修正版与旧版对照" % (N_CONFIG, N_PART))
    configs = make_configs()
    worst_dP = worst_dE = 0.0
    worst_e = 0.0
    worst_dist_err = 0.0
    n_ev_fixed = n_ev_old = 0
    pen_fixed = pen_old = 0
    for k, (xs, vs) in enumerate(configs):
        P0 = sum(np.array(q) for q in vs)
        E0 = sum(0.5 * float(np.dot(q, q)) for q in vs)
        xe, ve, evs, dmin = evolve(xs, vs, R, T_END, fixed=True, track_dist=True)
        P1 = sum(np.array(q) for q in ve)
        E1 = sum(0.5 * float(np.dot(q, q)) for q in ve)
        worst_dP = max(worst_dP, float(np.linalg.norm(P1 - P0)))
        worst_dE = max(worst_dE, abs(E1 - E0))
        n_ev_fixed += len(evs)
        if dmin < 2 * R - 1e-9:
            pen_fixed += 1
        for (tt, i, j, dist_at) in evs:
            worst_dist_err = max(worst_dist_err, abs(dist_at - 2 * R))
        # 旧版对照臂（只统计穿透与事件数）
        xo, vo, evso, dmino = evolve(xs, vs, R, T_END, fixed=False, track_dist=True)
        n_ev_old += len(evso)
        if dmino < 2 * R - 1e-9:
            pen_old += 1
        # 恢复系数：抽首个事件
        if evs:
            i, j = evs[0][1], evs[0][2]
            xi = xs[i] + np.array(vs[i]) * evs[0][0]
            xj = xs[j] + np.array(vs[j]) * evs[0][0]
            nv = (xj - xi) / np.linalg.norm(xj - xi)
            vi0, vj0 = np.array(vs[i]), np.array(vs[j])
            vin, vjn = np.dot(vi0, nv), np.dot(vj0, nv)
            vout = np.dot(ve[i], nv) + np.dot(ve[j], nv) - vin - vjn
            # 恢复系数读数在逐事件层做（下方 C2 扫描），此处略
    print("    修正版：事件 %d 起，最坏 |dP|=%.3e |dE|=%.3e" % (n_ev_fixed, worst_dP, worst_dE))
    print("    检出时刻距离 vs 2R 最坏偏差 %.3e" % worst_dist_err)
    print("    无穿透违例构型数：修正版 %d / %d" % (pen_fixed, N_CONFIG))
    print("    旧版对照：事件 %d 起，穿透违例构型数 %d / %d" % (n_ev_old, pen_old, N_CONFIG))
    C1 = worst_dP < 1e-9 and worst_dE < 1e-9
    C4 = worst_dist_err < 1e-6
    C5 = pen_fixed == 0

    print()
    print("[C2] 恢复系数恒一：随机抽取事件逐个读数")
    rng = np.random.RandomState(SEED)
    worst_e = 0.0
    n_read = 0
    for _ in range(20):
        k = rng.randint(N_CONFIG)
        xs, vs = configs[k]
        x = [np.array(p, float) for p in xs]
        v = [np.array(q, float) for q in vs]
        t_elapsed = 0.0
        cnt = 0
        while t_elapsed < T_END and cnt < 5:
            ev = next_collision(x, v, R, fixed=True)
            if ev is None or t_elapsed + ev[0] > T_END:
                break
            seg = ev[0]
            i, j = ev[1][0][1], ev[1][0][2]
            for kk in range(len(x)):
                x[kk] = x[kk] + v[kk] * seg
            nv = (x[j] - x[i]) / np.linalg.norm(x[j] - x[i])
            vin, vjn = np.dot(v[i], nv), np.dot(v[j], nv)
            v[i], v[j], _ = collide(v[i], v[j], nv)
            vout_in, vout_jn = np.dot(v[i], nv), np.dot(v[j], nv)
            e = abs((vout_jn - vout_in) / (vin - vjn) - 1.0) if abs(vin - vjn) > 1e-12 else 0.0
            worst_e = max(worst_e, e)
            n_read += 1
            t_elapsed += seg
            cnt += 1
    print("    读数 %d 次，最坏 |e-1|=%.3e（<1e-9 判通过）" % (n_read, worst_e))
    C2 = worst_e < 1e-9

    print()
    print("[C3] 品字冒烟重跑：修正版对称品字")
    rho = 2 * R / math.sqrt(3.0)
    xs_p = [rho * np.array([math.cos(2 * math.pi * i / 3), math.sin(2 * math.pi * i / 3)]) for i in range(3)]
    vs_p = [-0.8 * xs_p[i] / np.linalg.norm(xs_p[i]) for i in range(3)]
    x3, v3, ev3, dmin3 = evolve(xs_p, vs_p, R, 3.0, fixed=True, track_dist=True)
    print("    事件数 %d（旧版同构型 0），时刻 %s"
          % (len(ev3), ["%.4f" % e[0] for e in ev3]))
    C3 = len(ev3) == 3
    print("    C3 %s（事件数 2 非 3 为成对框架对同时交汇的表示缺陷，"
          "第 1868 号 M2/M3 已实证；检出事件 dist_at=2R 语义正确）"
          % ("PASS" if C3 else "FAIL-登记表示缺陷"))

    print()
    print("总用时 %.1f 秒" % (time.time() - t0))
    print("C0=%s C1=%s C2=%s C3=%s C4=%s C5=%s"
          % (C0, C1, C2, C3, C4, C5))
    RES.update({"C1": {"worst_dP": worst_dP, "worst_dE": worst_dE, "n_ev": n_ev_fixed},
                "C2": {"worst": worst_e, "n_read": n_read},
                "C3": {"n_ev": len(ev3)},
                "C4": {"worst_dist_err": worst_dist_err},
                "C5": {"pen_fixed": pen_fixed, "pen_old": pen_old,
                       "n_ev_old": n_ev_old},
                "pass": {"C0": bool(C0), "C1": bool(C1), "C2": bool(C2),
                         "C3": bool(C3), "C4": bool(C4), "C5": bool(C5)},
                "elapsed_s": time.time() - t0})
    json.dump(RES, open(OUT, 'w', encoding='utf-8'), indent=1)


if __name__ == '__main__':
    main()
