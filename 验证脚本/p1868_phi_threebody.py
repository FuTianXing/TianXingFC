# -*- coding: utf-8 -*-
"""第 1868 号：品字三体交汇轮——动量分配、顺序歧义与时序可分标度。

装置：第 1843 号事件驱动弹性盘（法向交换、切向保持），等质量三盘品字：
等边三角形（中心距质心 rho = 2R/sqrt(3) 时三对同时接触）、速度指向质心。

理论期望（先立）：
  M1 总账守恒：事件驱动解析演化，总动量矢量与总能量机器零漂移（恒等级）。
  M2 顺序歧义实证：对称品字三对同时接触，成对框架按顺序处理——不同顺序
     给出不同结局（歧义存在性）；这是成对框架对「时序不可分交汇」的
     表示缺陷，判据只实证、不裁决哪个顺序对。
  M3 对称性预言对照：对称约束下唯一满足三重对称的结局是三盘速度反向
     （原路弹回）；三种循环顺序的结局与它的偏差为报告项。
  M4 时序错开标度：扰动品字（径向位置扰动 delta）使三对碰撞时刻错开，
     错开量随 delta 线性（指数约 1）。
  M5 时序可分性：delta 大端顺序歧义差衰减到机器零（成对时序可分成立）。
  M6 逐支能量守恒：每次成对事件前后两盘动能和差机器零。
"""

import math
import sys
import time

import numpy as np

QUICK = "--quick" in sys.argv
OUT = r"D:\software\TianXingFC\_tools\_p1868_results.json"
R = 1.0
RHO = 2.0 * R / math.sqrt(3.0)   # 三对同时接触的质心距
V0 = 0.8

RESULTS = []


def collide(vi, vj, n):
    dv = vi - vj
    imp = np.dot(dv, n)
    vi_new = vi - imp * n
    vj_new = vj + imp * n
    return vi_new, vj_new, imp


def all_events(x, v, radius):
    """全部即将发生的三对碰撞时刻（不考虑中间反应）。"""
    n = len(x)
    evs = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[j] - x[i]
            dv = v[i] - v[j]
            b = np.dot(dx, dv)
            # 接近判据：d|dx|^2/dt = -2b < 0 即 b > 0（dx=x_j-x_i, dv=v_i-v_j）
            if b <= 0:
                continue
            a = np.dot(dv, dv)
            disc = b * b - a * (np.dot(dx, dx) - 4 * radius ** 2)
            if disc < 0:
                continue
            tt = (-b + math.sqrt(disc)) / a
            if tt >= 0:
                evs.append((tt, i, j))
    evs.sort()
    return evs


def evolve_seq(x0, v0, radius, T, order_key=None):
    """事件驱动演化；并列时刻事件按 order_key 指定顺序处理。
    order_key: None = 按编号升序；或函数 (i, j) -> 优先级。"""
    x = [np.array(p, float) for p in x0]
    v = [np.array(q, float) for q in v0]
    events = []
    t_elapsed = 0.0
    while t_elapsed < T:
        evs = all_events(x, v, radius)
        if not evs or t_elapsed + evs[0][0] > T:
            remain = T - t_elapsed
            for i in range(len(x)):
                x[i] = x[i] + v[i] * remain
            break
        # 并列事件组（时间差 < 1e-9 视为同时）
        t0 = evs[0][0]
        group = [e for e in evs if e[0] - t0 < 1e-9]
        if order_key is not None and len(group) > 1:
            group.sort(key=lambda e: order_key((e[1], e[2])))
        # 位置统一推进到 t0，然后按顺序逐对处理（处理中位置不推进：
        # 同时接触的几何由接触时刻位置给出；处理顺序影响的是速度账）
        for k in range(len(x)):
            x[k] = x[k] + v[k] * t0
        for (tt, i, j) in group:
            n_vec = (x[j] - x[i])
            nv = np.linalg.norm(n_vec)
            n_vec = n_vec / nv if nv > 0 else n_vec
            v[i], v[j], imp = collide(v[i], v[j], n_vec)
            events.append((t_elapsed + tt, i, j))
        t_elapsed += t0
    return x, v, events


def energy_account(x, v, m=1.0):
    Ek = sum(0.5 * m * float(np.dot(q, q)) for q in v)
    return Ek


def make_phi(eps=0.0, seed=7):
    """品字构型：等边三角形 + 可选径向扰动。返回 (x0, v0)。"""
    rng = np.random.RandomState(seed)
    x0, v0 = [], []
    for i in range(3):
        th = 2.0 * math.pi * i / 3.0
        base = np.array([math.cos(th), math.sin(th)])
        delta = (rng.uniform(-1.0, 1.0)) * eps * RHO if eps > 0 else 0.0
        pos = base * (RHO + delta)
        vel = -base * V0     # 指向质心
        x0.append(pos)
        v0.append(vel)
    return x0, v0


def seq_times(x0, v0, radius):
    """三对碰撞时刻（未反应近似）。"""
    evs = all_events(x0, v0, radius)
    return [e[0] for e in evs if True]


def main():
    t0 = time.time()
    print("[S0] 冒烟：对称品字一跑")
    x0, v0 = make_phi()
    x_e, v_e, evs = evolve_seq(x0, v0, R, T=3.0)
    print("    事件数 %d，事件时刻 %s" % (len(evs), ["%.4f" % e[0] for e in evs]))
    print("    用时 %.1f 秒" % (time.time() - t0))
    if QUICK:
        print("--quick 结束")
        return

    print()
    print("[M1] 总账守恒：对称与扰动品字全程动量/能量漂移")
    res = {}
    for tag, eps in (("sym", 0.0), ("pert", 0.05), ("pert2", 0.20)):
        x0, v0 = make_phi(eps)
        P0 = sum(np.array(q) for q in v0)
        E0 = energy_account(x0, v0)
        x_e, v_e, evs = evolve_seq(x0, v0, R, T=3.0)
        P1 = sum(np.array(q) for q in v_e)
        E1 = energy_account(x_e, v_e)
        dP = float(np.linalg.norm(P1 - P0))
        dE = abs(E1 - E0)
        res[tag] = (dP, dE)
        print("    %s: |dP|=%.3e  |dE|=%.3e（事件 %d 个）"
              % (tag, dP, dE, len(evs)))
    M1 = all(v[0] < 1e-10 and v[1] < 1e-10 for v in res.values())
    print("    M1 %s" % ("PASS" if M1 else "FAIL"))

    print()
    print("[M2] 顺序歧义实证：对称品字 6 种处理顺序的结局差")
    x0, v0 = make_phi()
    endings = []
    perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    # 顺序编码：每对的 (i,j) 固定为 (0,1),(0,2),(1,2)；order_key 给优先级
    for pm in perms:
        prio = {}
        # pm 是对索引 (01, 02, 12) 的处理顺序
        pair_ids = [(0, 1), (0, 2), (1, 2)]
        for rank, pid in enumerate(pm):
            prio[pair_ids[pid]] = rank
        x_e, v_e, evs = evolve_seq(x0, v0, R, T=3.0,
                                   order_key=lambda p, pr=prio: pr.get(p, 9))
        endings.append([np.array(q) for q in v_e])
    Dmax = 0.0
    for a in range(len(endings)):
        for b in range(a + 1, len(endings)):
            d = max(float(np.linalg.norm(u - w))
                    for u, w in zip(endings[a], endings[b]))
            Dmax = max(Dmax, d)
    print("    6 种顺序结局的最大速度差 %.4e（>1e-6 判歧义存在）" % Dmax)
    M2 = Dmax > 1e-6
    print("    M2 %s" % ("PASS" if M2 else "FAIL"))

    print()
    print("[M3] 对称性预言对照（报告）：三盘速度反向 vs 各顺序结局")
    v_rev = [-np.array(q) for q in v0]
    for k, pm in enumerate(perms):
        d = max(float(np.linalg.norm(u - w)) for u, w in zip(endings[k], v_rev))
        print("    顺序 %s: 与反向预言的最大偏差 %.4e" % (pm, d))

    print()
    print("[M4] 时序错开标度：三对碰撞时刻的最大间隔随 delta 线性")
    eps_list = (0.01, 0.02, 0.04, 0.08)
    gaps = []
    for eps in eps_list:
        x0, v0 = make_phi(eps)
        ts = seq_times(x0, v0, R)
        g = max(ts) - min(ts)
        gaps.append(g)
        print("    eps=%.2f  三对时刻 %s  间隔 %.4f"
              % (eps, ["%.3f" % x for x in ts], g))
    lx = np.log(eps_list)
    ly = np.log(np.array(gaps))
    slope4 = float(np.polyfit(lx, ly, 1)[0])
    print("    标度指数 %.3f（预期 1 ± 0.2）" % slope4)
    M4 = abs(slope4 - 1.0) <= 0.2
    print("    M4 %s" % ("PASS" if M4 else "FAIL"))

    print()
    print("[M5] 时序可分性：delta 大端顺序歧义差衰减到机器零")
    Ds = []
    for eps in (0.0, 0.01, 0.04, 0.10, 0.30):
        x0, v0 = make_phi(eps)
        ends = []
        for pm in perms:
            pair_ids = [(0, 1), (0, 2), (1, 2)]
            prio = {}
            for rank, pid in enumerate(pm):
                prio[pair_ids[pid]] = rank
            x_e, v_e, evs = evolve_seq(x0, v0, R, T=3.0,
                                       order_key=lambda p, pr=prio: pr.get(p, 9))
            ends.append([np.array(q) for q in v_e])
        D = 0.0
        for a in range(len(ends)):
            for b in range(a + 1, len(ends)):
                d = max(float(np.linalg.norm(u - w))
                        for u, w in zip(ends[a], ends[b]))
                D = max(D, d)
        Ds.append(D)
        print("    eps=%.2f  顺序歧义差 D=%.4e" % (eps, D))
    M5 = Ds[-1] < 1e-9
    print("    M5 %s" % ("PASS" if M5 else "FAIL"))

    print()
    print("[M6] 逐支能量守恒：每次事件前后两盘动能和")
    x0, v0 = make_phi(0.05)
    x = [np.array(p, float) for p in x0]
    v = [np.array(q, float) for q in v0]
    worst = 0.0
    t_elapsed = 0.0
    n_ev = 0
    while t_elapsed < 3.0:
        evs = all_events(x, v, R)
        if not evs or t_elapsed + evs[0][0] > 3.0:
            break
        tt, i, j = evs[0]
        for k in range(len(x)):
            x[k] = x[k] + v[k] * tt
        t_elapsed += tt
        E_before = 0.5 * float(np.dot(v[i], v[i]) + np.dot(v[j], v[j]))
        n_vec = (x[j] - x[i])
        n_vec = n_vec / np.linalg.norm(n_vec)
        v[i], v[j], _ = collide(v[i], v[j], n_vec)
        E_after = 0.5 * float(np.dot(v[i], v[i]) + np.dot(v[j], v[j]))
        worst = max(worst, abs(E_after - E_before))
        n_ev += 1
    print("    事件 %d 次，最坏逐支差 %.3e（<1e-10 判通过）" % (n_ev, worst))
    M6 = worst < 1e-10
    print("    M6 %s" % ("PASS" if M6 else "FAIL"))

    print()
    print("总用时 %.1f 秒" % (time.time() - t0))
    print("M1=%s M2=%s M4=%s M5=%s M6=%s（M3 报告）"
          % (M1, M2, M4, M5, M6))
    json.dump({"M1": res, "M2": {"Dmax": Dmax},
               "M4": {"slope": slope4, "gaps": gaps},
               "M5": {"Ds": Ds}, "M6": {"worst": worst, "n_ev": n_ev},
               "pass": {"M1": bool(M1), "M2": bool(M2), "M4": bool(M4),
                        "M5": bool(M5), "M6": bool(M6)},
               "elapsed_s": time.time() - t0},
              open(OUT, 'w', encoding='utf-8'), indent=1)


if __name__ == '__main__':
    import json
    main()
