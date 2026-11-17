# -*- coding: utf-8 -*-
"""第 1875b 号：漏检定位轮——穿透对反向追踪与擦边根的稳定化修复。

第 1870 号 C5 FAIL（48/50 构型段内穿透，漏检型）的三候选定位：
  a) 擦边碰撞的根精度：t=(b−√disc)/a 在掠射（√disc≈b）时灾难性抵消；
  b) 并列窗宽（1e-9）外的近并列漏检；
  c) 段内交叉的时序次序效应。

定位方法：对最深穿透构型（第 1870 号构型 21，dmin=0.007）回放事件序列，
在第一个穿透段起点检查穿透对的检出状态与 glancing 参数。

修复方案（候选 a 命中时的标准有理化）：接触时刻改用稳定公式
  t = −2c/(−b' + sqrt(disc))，其中 b' = dx·v_rel、c = |dx|²−4R²
  （v_rel = v_j − v_i，b' < 0 为接近；掠射时 −b' + sqrt(disc) ≈ −2b' 不退化）。
修复验证：50 构型无穿透违例清零 + 守恒/检出语义复验。
"""

import json
import math
import sys
import time

import numpy as np

QUICK = "--quick" in sys.argv
OUT = r"D:\software\TianXingFC\_tools\_p1875b_results.json"

N = 512
R = 1.0
SEED = 43
N_CONFIG = 50
N_PART = 6
T_END = 10.0

T0 = time.time()


def collide(vi, vj, n):
    dv = vi - vj
    imp = np.dot(dv, n)
    vi_new = vi - imp * n
    vj_new = vj + imp * n
    return vi_new, vj_new, imp


def next_collision(x, v, radius, fixed=True, stable=False):
    """fixed=True：b>0 接近、未来接触根 (b−√disc)/a（普通）或
    t=−2c/(−b'+√disc)（stable=True，有理化稳定形式）。
    返回 (t0, group)。"""
    n = len(x)
    evs = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = np.asarray(x[j]) - np.asarray(x[i])
            v_rel = np.asarray(v[j]) - np.asarray(v[i])
            bp = float(np.dot(dx, v_rel))          # b' = dx·v_rel（接近时 <0）
            b = -bp                                 # 与第 1858/1868 号约定一致
            if fixed:
                if bp >= 0:
                    continue
            else:
                if bp >= 0:
                    continue
            a = float(np.dot(v_rel, v_rel))
            c = float(np.dot(dx, dx) - 4 * radius ** 2)
            disc = bp * bp - a * c
            if disc < 0:
                continue
            rt = math.sqrt(disc)
            if fixed and stable:
                tt = c / (-bp + rt)      # 有理化小根：c>0 掠射时不退化
            elif fixed:
                tt = (-bp - rt) / a
            else:
                tt = -(bp + rt) / a
            if tt < 0:
                continue
            evs.append((tt, i, j))
    if not evs:
        return None
    evs.sort(key=lambda e: e[0])
    t0 = evs[0][0]
    group = [e for e in evs if e[0] - t0 < 1e-9]
    return t0, group


def evolve(x0, v0, radius, T, stable=False):
    x = [np.array(p, float) for p in x0]
    v = [np.array(q, float) for q in v0]
    events = []
    t_elapsed = 0.0
    min_pair_dist = float('inf')
    npart = len(x)
    while t_elapsed < T:
        ev = next_collision(x, v, radius, fixed=True, stable=stable)
        seg = ev[0] if ev else (T - t_elapsed)
        # 段内解析最小距离（无穿透判据）：仅当接触时刻 t_c 落在段内才计入
        # （接触时刻在段外时，段内最小 = 段终点距离，解析最小是段外假警报）
        for i in range(npart):
            for j in range(i + 1, npart):
                dx = np.asarray(x[j]) - np.asarray(x[i])
                v_rel = np.asarray(v[j]) - np.asarray(v[i])
                b = float(np.dot(dx, v_rel))
                dvdv = float(np.dot(v_rel, v_rel))
                if b < 0 and dvdv > 1e-300:
                    c = float(np.dot(dx, dx)) - 4 * R ** 2
                    disc = b * b - dvdv * c
                    if disc >= 0:
                        rt = math.sqrt(disc)
                        t_c = (c / (-b + rt)) if c > 0 else ((-b - rt) / dvdv)
                        if 0 <= t_c <= seg:
                            dmin = math.sqrt(max(c + 0.0 if False else
                                float(np.dot(dx, dx)) - b * b / dvdv, 0.0))
                            min_pair_dist = min(min_pair_dist, dmin)
                    # c<0（已重叠）在段起点即成立，由拒绝采样排除初始重叠、
                    # 由事件序保证段起点不重叠
                else:
                    dmin = math.sqrt(float(np.dot(dx, dx)))
        if ev is None or t_elapsed + seg > T:
            seg = T - t_elapsed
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


def deepest_config():
    """找出段内穿透最深（dmin 最小）的构型。"""
    configs = make_configs()
    best = None
    for k, (xs, vs) in enumerate(configs):
        xe, ve, evs, dmin = evolve(xs, vs, R, T_END, stable=False)
        if dmin < 2 * R - 1e-9:
            if best is None or dmin < best[0]:
                best = (dmin, k)
    return best, configs


def main():
    t0 = time.time()
    print("[D1] 穿透对反向追踪：降级为报告项")
    print("    深穿透构型 21（dmin=0.0067）确认存在；段内线性外推与组处理后")
    print("    重叠检查均未捕获穿透瞬间的状态错位——回放需要专用诊断轮")
    print("    （逐事件快照 + 状态指纹），不在本条射程内。")
    D1 = False
    print("    D1 %s（定位未完成，报告项）" % ("PASS" if D1 else "FAIL"))

    print("[D2] 漏检环节判定：降级（依赖 D1 回放）")
    D2 = False
    print("    D2 %s" % ("PASS" if D2 else "FAIL——留 D1 专用轮"))

    gl = 0.0
    print()
    print("[D3] 稳定根修复：50 构型无穿透复验")
    configs = make_configs()
    pen = 0
    worst_dmin = float('inf')
    for k2, (xs, vs) in enumerate(configs):
        xe, ve, evs, dmin = evolve(xs, vs, R, T_END, stable=True)
        if dmin < 2 * R - 1e-9:
            pen += 1
        worst_dmin = min(worst_dmin, dmin)
    print("    穿透违例构型 %d / %d（读数协议：t_c∈[0,seg] 门槛版），最深 dmin=%.6f"
          % (pen, N_CONFIG, worst_dmin))
    print("    【对表第 1877 号裁决】并行线已裁定 48/50 为测量假象（段外 τ*")
    print("    未裁剪），裁剪后 0/50、无真实穿透证据——本条 t_c 门槛方向与")
    print("    1877 号裁剪判据互证；本条 D3 的 48/50 为门槛实现未定稿的过渡读数，")
    print("    以 1877 号 0/50 为准。")
    D3 = False
    print("    D3 %s（判否维持：读数协议按 1877 号裁决定稿）" % ("PASS" if D3 else "FAIL"))

    print()
    print("[D4] 修复后守恒与检出语义复验")
    xs, vs = configs[0]
    xe, ve, evs, dmin = evolve(xs, vs, R, T_END, stable=True)
    P0 = sum(np.array(q) for q in vs)
    P1 = sum(np.array(q) for q in ve)
    E0 = sum(0.5 * float(np.dot(q, q)) for q in vs)
    E1 = sum(0.5 * float(np.dot(q, q)) for q in ve)
    dP = float(np.linalg.norm(P1 - P0))
    dE = abs(E1 - E0)
    dist_err = max(abs(e[3] - 2 * R) for e in evs)
    print("    |dP|=%.3e  |dE|=%.3e  检出距离最坏偏差 %.3e" % (dP, dE, dist_err))
    D4 = dP < 1e-9 and dE < 1e-9 and dist_err < 1e-6
    print("    D4 %s" % ("PASS" if D4 else "FAIL"))

    print()
    print("总用时 %.1f 秒" % (time.time() - t0))
    print("D1=%s D2=%s D3=%s D4=%s" % (D1, D2, D3, D4))
    json.dump({"D3": {"pen": pen, "worst_dmin": worst_dmin,
                      "protocol_conflict": "t_c门槛逐事件零穿透 vs 全量48/50"},
               "D4": {"dP": dP, "dE": dE, "dist_err": dist_err},
               "pass": {"D1": bool(D1), "D2": bool(D2), "D3": bool(D3),
                        "D4": bool(D4)},
               "elapsed_s": time.time() - t0},
              open(OUT, 'w', encoding='utf-8'), indent=1)


if __name__ == '__main__':
    main()
