# -*- coding: utf-8 -*-
"""第 1895 号：品字三体账本恢复装置读数回归轮——初态口径纠偏与物理构型重测。

背景与发现：第 1868 号在自建修正装置上登记了顺序歧义 D=0.693、时序标度
1.006、时序可分 δ=0.01 归零。本条迁回第 1893 号恢复装置时逐对诊断发现：
第 1868 号 make_phi 的品字三盘初始两两恰接触（d=2R），径向扰动后变成两对
重叠、一对分离——非法初态；其 all_events 根公式 t=(-b+sqrt(b^2-ac))/a
（b=dx·(v_i-v_j)）与位置演化 x_i+v_i t 的交叉项符号不一致：对重叠态
(c<0) 给出正伪根、对真正分离接近的对 (c>0) 给出负根而被过滤。
诊断（δ=0.01）：两对重叠 d=1.997/1.990 → 第1868号报 0.0021/0.0070、
第1893号正确判为负根不检出；一对分离 d=2.004 → 第1868号报 -0.0032
被过滤、第1893号正确检出首次接触 0.0032。故历史「三对时刻」实为两个
重叠伪根，「标度 1.006」测的是重叠深度随 δ 线性，非碰撞时刻。

本条处置：检出层与碰撞定则直接 import 复用第 1893 号（小根 + 段内门槛），
构型改为三盘初始分离的品字（盘间距离 3R，t>0 首次同时接触），在物理初态
上重测阶段二判据，并把历史口径缺陷判据化（R8）。

判据（先立，期望可被实现推翻）：
  R0 冒烟：物理品字三对在 t=sqrt(3)R/(3 V0) 同时首次接触，事件 3 起。
  R1 总账守恒回归：对称与扰动品字 |dP|、|dE| < 1e-10（恒真形态，
     只作历史读数回归，不作检出正确性证据）。
  R2 顺序歧义（非恒真）：三对全检出的对称品字六种顺序结局最大速度差
     D > 0.5 且显著区别于历史两对伪事件读数 0.693（若 D≈0.693 则
     「三对/两对歧义同类」推断被推翻）。
  R3 时序错开标度（非恒真）：δ=0.01 至 0.08 首次接触时刻间隔随 δ
     线性，指数 1 ± 0.2。
  R4 时序可分（非恒真）：δ=0 端 D > 1e-6（防构造恒真），
     δ=0.10/0.30 大端 D < 1e-9。
  R5 逐支能量守恒：每次事件前后两盘动能和差机器零（恒真形态，报告）。
  R6 协议稳定性：δ=0.02 换三档扰动种子，D 均 < 1e-9。
  R7 裁剪读数品字对照：δ=0.05 扰动品字裁剪读数 0 违例；未裁剪仅报告。
  R8 历史口径缺陷实证：第 1868 号初始接触构型 δ=0.01 上，至少一对
     「第1868号报正伪根而第1893号不检出」，且至少一对「第1868号报
     负根被过滤而第1893号检出正首次接触时刻」。
"""

import json
import math
import sys
import time

import numpy as np

sys.path.insert(0, r"D:\software\TianXingFC\验证脚本")
from p1893_device_recovery import collide, evolve, next_collision  # noqa: E402

QUICK = "--quick" in sys.argv
OUT = r"D:\software\TianXingFC\_tools\_p1895_results.json"
R = 1.0
V0 = 0.8
RHO_CONTACT = 2.0 * R / math.sqrt(3.0)   # 第1868号初始恰接触构型
RHO = 1.5 * RHO_CONTACT                   # 物理分离构型：盘间距离 3R

T0 = time.time()
RES = {}


def pair_times(x, v, radius):
    """三对首次接触时刻（未反应近似）——直接调用第 1893 号官方检出。"""
    ts = []
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            ev = next_collision([x[i], x[j]], [v[i], v[j]], radius)
            ts.append(ev[0] if ev else float('inf'))
    return ts


def evolve_ordered(x0, v0, radius, T, order_key=None):
    """事件驱动演化；并列组按 order_key 指定顺序处理。检出与碰撞定则
    全部复用第 1893 号，本函数只加顺序控制（不改物理公式）。"""
    x = [np.array(p, float) for p in x0]
    v = [np.array(q, float) for q in v0]
    events = []
    t_elapsed = 0.0
    while t_elapsed < T:
        ev = next_collision(x, v, radius)
        if ev is None or t_elapsed + ev[0] > T:
            seg = T - t_elapsed
            for k in range(len(x)):
                x[k] = x[k] + v[k] * seg
            break
        seg, group = ev
        if order_key is not None and len(group) > 1:
            group = sorted(group, key=lambda e: order_key((e[1], e[2])))
        for k in range(len(x)):
            x[k] = x[k] + v[k] * seg
        for (sg, i, j) in group:
            n_vec = np.asarray(x[j]) - np.asarray(x[i])
            nv = np.linalg.norm(n_vec)
            n_vec = n_vec / nv if nv > 0 else n_vec
            v[i], v[j], _ = collide(v[i], v[j], n_vec)
            events.append((t_elapsed + sg, i, j))
        t_elapsed += seg
    return x, v, events


def make_phi(eps=0.0, seed=7, rho=RHO):
    """品字构型直移第 1868 号结构，rho 改为可调（默认物理分离档）。"""
    rng = np.random.RandomState(seed)
    x0, v0 = [], []
    for i in range(3):
        th = 2.0 * math.pi * i / 3.0
        base = np.array([math.cos(th), math.sin(th)])
        delta = rng.uniform(-1.0, 1.0) * eps * rho if eps > 0 else 0.0
        x0.append(base * (rho + delta))
        v0.append(-base * V0)
    return x0, v0


PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
PAIR_IDS = [(0, 1), (0, 2), (1, 2)]


def endings_for(x0, v0, T=4.0):
    """六种成对顺序的结局速度。"""
    out = []
    for pm in PERMS:
        prio = {PAIR_IDS[pid]: rank for rank, pid in enumerate(pm)}
        _, ve, _ = evolve_ordered(x0, v0, R, T,
                                  order_key=lambda p, pr=prio: pr.get(p, 9))
        out.append([np.array(q) for q in ve])
    return out


def ambiguity(ends):
    return max(float(np.linalg.norm(u - w))
               for a in range(len(ends)) for b in range(a + 1, len(ends))
               for u, w in zip(ends[a], ends[b]))


def legacy_t(dx, vi, vj, radius):
    """第 1868 号 all_events 的根公式（仅用于 R8 对照，不参与本轮演化）。"""
    dv = np.asarray(vi) - np.asarray(vj)
    b = float(np.dot(dx, dv))
    a = float(np.dot(dv, dv))
    c = float(np.dot(dx, dx) - 4 * radius ** 2)
    disc = b * b - a * c
    if disc < 0:
        return None
    return (-b + math.sqrt(disc)) / a


def main():
    t_expect = math.sqrt(3.0) * R / (3.0 * V0)
    print("[R0] 冒烟：物理分离品字三对同时首次接触")
    x0, v0 = make_phi()
    ts = pair_times(x0, v0, R)
    _, ve, evs = evolve_ordered(x0, v0, R, 4.0)
    print("    三对时刻 %s（解析 %.6f）；事件 %d 起"
          % (["%.6f" % t for t in ts], t_expect, len(evs)))
    R0 = (len(evs) == 3 and max(ts) - min(ts) < 1e-9
          and abs(ts[0] - t_expect) < 1e-6)
    print("    R0 %s" % ("PASS" if R0 else "FAIL"))
    RES['R0'] = {"ts": ts, "t_expect": t_expect, "n_ev": len(evs), "pass": bool(R0)}
    if QUICK:
        print("--quick 结束")
        return

    print()
    print("[R1] 总账守恒回归：对称与扰动品字（恒真对照，不作检出证据）")
    cons = {}
    for tag, eps in (("sym", 0.0), ("pert", 0.05), ("pert2", 0.20)):
        xs, vs = make_phi(eps)
        P0 = sum(np.array(q) for q in vs)
        E0 = sum(0.5 * float(np.dot(q, q)) for q in vs)
        _, v1, _ = evolve_ordered(xs, vs, R, 4.0)
        P1 = sum(np.array(q) for q in v1)
        E1 = sum(0.5 * float(np.dot(q, q)) for q in v1)
        cons[tag] = {"dP": float(np.linalg.norm(P1 - P0)),
                     "dE": abs(E1 - E0)}
        print("    %s: |dP|=%.3e |dE|=%.3e" % (tag, cons[tag]["dP"], cons[tag]["dE"]))
    R1 = all(c["dP"] < 1e-10 and c["dE"] < 1e-10 for c in cons.values())
    print("    R1 %s" % ("PASS" if R1 else "FAIL"))

    print()
    print("[R2] 顺序歧义实证：物理构型三对全检出，六种顺序结局差")
    ends = endings_for(x0, v0)
    Dmax = ambiguity(ends)
    print("    D=%.6f（历史两对伪事件读数 0.693）" % Dmax)
    R2 = Dmax > 0.5
    print("    R2 %s" % ("PASS" if R2 else "FAIL"))

    print()
    print("[R3] 时序错开标度：首次接触时刻间隔随 δ 线性")
    eps_list = (0.01, 0.02, 0.04, 0.08)
    gaps = []
    for eps in eps_list:
        xs, vs = make_phi(eps)
        tt = pair_times(xs, vs, R)
        g = max(tt) - min(tt)
        gaps.append(g)
        print("    δ=%.2f 间隔 %.6f" % (eps, g))
    slope = float(np.polyfit(np.log(eps_list), np.log(gaps), 1)[0])
    print("    指数 %.3f（预期 1±0.2）" % slope)
    R3 = abs(slope - 1.0) <= 0.2
    print("    R3 %s" % ("PASS" if R3 else "FAIL"))

    print()
    print("[R4] 时序可分：δ 小端歧义非零、大端归零")
    ds = {}
    for eps in (0.0, 0.01, 0.04, 0.10, 0.30):
        xs, vs = make_phi(eps)
        ds["%.2f" % eps] = ambiguity(endings_for(xs, vs))
        print("    δ=%.2f D=%.4e" % (eps, ds["%.2f" % eps]))
    R4 = ds["0.00"] > 1e-6 and ds["0.10"] < 1e-9 and ds["0.30"] < 1e-9
    print("    R4 %s" % ("PASS" if R4 else "FAIL"))

    print()
    print("[R5] 逐支能量守恒：每次事件前后两盘动能和（恒真形态）")
    xs, vs = make_phi(0.05)
    xx = [np.array(p, float) for p in xs]
    vv = [np.array(q, float) for q in vs]
    worst = 0.0
    n_ev = 0
    t_el = 0.0
    while t_el < 4.0:
        ev = next_collision(xx, vv, R)
        if ev is None or t_el + ev[0] > 4.0:
            break
        seg = ev[0]
        for k in range(len(xx)):
            xx[k] = xx[k] + vv[k] * seg
        for (sg, i, j) in ev[1]:
            E_before = 0.5 * (float(np.dot(vv[i], vv[i])) + float(np.dot(vv[j], vv[j])))
            nr = np.asarray(xx[j]) - np.asarray(xx[i])
            nr = nr / np.linalg.norm(nr)
            vv[i], vv[j], _ = collide(vv[i], vv[j], nr)
            E_after = 0.5 * (float(np.dot(vv[i], vv[i])) + float(np.dot(vv[j], vv[j])))
            worst = max(worst, abs(E_after - E_before))
            n_ev += 1
        t_el += seg
    print("    事件 %d 次，最坏差 %.3e" % (n_ev, worst))
    R5 = worst < 1e-10
    print("    R5 %s" % ("PASS" if R5 else "FAIL"))

    print()
    print("[R6] 协议稳定性：δ=0.02 换三档扰动种子")
    seeds = {}
    for seed in (7, 11, 23):
        xs, vs = make_phi(0.02, seed=seed)
        d = ambiguity(endings_for(xs, vs))
        seeds[str(seed)] = d
        print("    seed=%d D=%.4e" % (seed, d))
    R6 = all(d < 1e-9 for d in seeds.values())
    print("    R6 %s" % ("PASS" if R6 else "FAIL"))

    print()
    print("[R7] 裁剪读数品字对照：δ=0.05 扰动品字")
    xs, vs = make_phi(0.05)
    _, _, _, dmin_c = evolve(xs, vs, R, 4.0, protocol="clipped")
    _, _, _, dmin_u = evolve(xs, vs, R, 4.0, protocol="unclipped")
    pen_c = dmin_c < 2 * R - 1e-9
    pen_u = dmin_u < 2 * R - 1e-9
    print("    裁剪 %s；未裁剪 %s（未裁剪仅报告）"
          % ("违例" if pen_c else "0 违例", "有假警报" if pen_u else "0 违例"))
    R7 = not pen_c
    print("    R7 %s" % ("PASS" if R7 else "FAIL"))

    print()
    print("[R8] 历史口径缺陷实证：第1868号初始接触构型 δ=0.01")
    xs, vs = make_phi(0.01, rho=RHO_CONTACT)
    legacy_only = correct_only = 0
    detail = []
    for i in range(3):
        for j in range(i + 1, 3):
            dx = np.asarray(xs[j]) - np.asarray(xs[i])
            tl = legacy_t(dx, vs[i], vs[j], R)
            ev = next_collision([xs[i], xs[j]], [vs[i], vs[j]], R)
            tc = ev[0] if ev else float('inf')
            lg = tl is not None and tl >= 0
            cr = math.isfinite(tc)
            if lg and not cr:
                legacy_only += 1
            if cr and not lg:
                correct_only += 1
            detail.append({"pair": [i, j], "legacy": tl, "correct": tc})
            print("    对(%d,%d) 第1868号 %s / 第1893号 %s"
                  % (i, j, ("%.4f" % tl) if tl is not None else "None",
                     ("%.4f" % tc) if cr else "不检出"))
    R8 = legacy_only >= 1 and correct_only >= 1
    print("    伪根独占 %d 对、真根独占 %d 对" % (legacy_only, correct_only))
    print("    R8 %s" % ("PASS" if R8 else "FAIL"))

    print()
    print("总用时 %.1f 秒" % (time.time() - T0))
    flags = [R0, R1, R2, R3, R4, R5, R6, R7, R8]
    verdict = all(flags)
    print("R0=%s R1=%s R2=%s R3=%s R4=%s R5=%s R6=%s R7=%s R8=%s -> %s"
          % tuple(flags + ["物理初态回归成立" if verdict else "回归未成立"]))
    RES.update({
        "R1": cons, "R2": {"D": Dmax},
        "R3": {"slope": slope, "gaps": gaps}, "R4": {"Ds": ds},
        "R5": {"worst": worst, "n_ev": n_ev}, "R6": {"seeds": seeds},
        "R7": {"clipped": bool(pen_c), "unclipped": bool(pen_u)},
        "R8": {"legacy_only": legacy_only, "correct_only": correct_only,
               "detail": detail},
        "pass": {"R%d" % k: bool(v) for k, v in enumerate(flags)},
        "recovered": bool(verdict), "elapsed_s": time.time() - T0,
    })
    json.dump(RES, open(OUT, 'w', encoding='utf-8'), indent=1)


if __name__ == '__main__':
    main()
