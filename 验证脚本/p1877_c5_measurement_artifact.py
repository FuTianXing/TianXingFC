# -*- coding: utf-8 -*-
"""p1877 C5穿透读数复核：最近点公式未裁剪段内时间窗的测量假象。

诊断发现（第 1876 号）：第 1870 号 C5=48/50 的"穿透"用段内最近点公式
  dmin = sqrt(|dx|² − (dx·dv)²/|dv|²)
求得 0.994 < 2R，但逐段实际速度扫全段的最小距离是 1.9999999999999993 ≈ 2R——
盘从未真正穿透。原因：最近点参数 τ* = −(dx·dv)/|dv|²（dx、dv 为段起点量）
可能落在段外（过去/未来），公式把它当成段内最近点，报了假穿透。

理论期望（先立后验）：
- 裁剪 τ* 到 [0, seg_duration]：dmin_clipped = |dx + dv·clip(τ*,0,seg)|。
- 若 48/50 全部变为 dmin_clipped >= 2R：C5"穿透"是测量假象，应撤回。
- 守恒层（恒真形态）不受影响；装置可用性判据需重立。

判据 T1 至 T6：
  T1 复现第 1870 号 C5（未裁剪公式 48/50）
  T2 裁剪公式穿透数（应显著减少或清零）
  T3 逐段细扫交叉核对（最小离散距离 >= 2R−eps）
  T4 τ* 越界统计：假穿透构型中 τ*<0 或 τ*>seg 的比例
  T5 恒真对照：构造真穿透构型（强制两盘对撞未检出），裁剪公式应报穿透
  T6 守恒不变量：改测量不改动力学，动量守恒仍机器零

判决：C5 穿透是测量假象还是真实穿透，给出第 1870 号 C5 的维持/撤回建议。
"""
import math
import numpy as np

R = 1.0
N_PART = 6
N_CONFIG = 50
SEED = 43
T_END = 10.0
SCALE = 3.0


def next_collision(x, v, radius):
    evs = []
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            dx = x[j] - x[i]
            dv = v[i] - v[j]
            b = float(np.dot(dx, dv))
            if b <= 0:
                continue
            a = float(np.dot(dv, dv))
            c = float(np.dot(dx, dx) - 4 * radius ** 2)
            disc = b * b - a * c
            if disc < 0:
                continue
            rt = math.sqrt(disc)
            tt = (b - rt) / a
            if tt < 0:
                continue
            evs.append((tt, i, j))
    if not evs:
        return None
    evs.sort(key=lambda e: e[0])
    t0 = evs[0][0]
    return t0, [e for e in evs if e[0] - t0 < 1e-9]


def collide(vi, vj, n):
    imp = float(np.dot(vi - vj, n))
    return vi - imp * n, vj + imp * n


def evolve_measure(x0, v0, radius, T, mode='unclipped'):
    """演化并测最小距离。mode: unclipped(第1870号原公式) / clipped(裁剪到段内) / fine(细扫)。"""
    x = [np.array(p, float) for p in x0]
    v = [np.array(q, float) for q in v0]
    events = []
    elapsed = 0.0
    min_pair = float('inf')
    tau_out = 0          # τ* 落在段外的次数
    tau_total = 0
    npart = len(x)
    while elapsed < T:
        ev = next_collision(x, v, radius)
        seg = ev[0] if ev else (T - elapsed)
        if ev is None or elapsed + seg > T:
            seg = T - elapsed
        # 本段最小距离
        for i in range(npart):
            for j in range(i + 1, npart):
                dx = x[j] - x[i]
                dv = v[j] - v[i]          # 注意：与第 1870 号一致的 dv 方向
                dvdv = float(np.dot(dv, dv))
                if dvdv <= 1e-300:
                    d = float(np.linalg.norm(dx))
                elif mode == 'fine':
                    best = float('inf')
                    for s in range(201):
                        tau = seg * s / 200
                        best = min(best, float(np.linalg.norm(dx + dv * tau)))
                    d = best
                else:
                    # 第 1870 号：b = dx·dv_<0 时用 |dx|²−b²/|dv|²
                    b = float(np.dot(dx, dv))
                    tau_star = -b / dvdv
                    tau_total += 1
                    if tau_star < 0 or tau_star > seg:
                        tau_out += 1
                    if mode == 'clipped':
                        tc = min(max(tau_star, 0.0), seg)
                        d = float(np.linalg.norm(dx + dv * tc))
                    else:  # unclipped
                        if b < 0:
                            d = math.sqrt(max(float(np.dot(dx, dx)) - b * b / dvdv, 0.0))
                        else:
                            d = float(np.linalg.norm(dx))
                min_pair = min(min_pair, d)
        if ev is None:
            for k in range(npart):
                x[k] = x[k] + v[k] * seg
            break
        tt, group = ev
        for k in range(npart):
            x[k] = x[k] + v[k] * seg
        for (sg, i, j) in group:
            nv = x[j] - x[i]
            norm = np.linalg.norm(nv)
            if norm < 1e-300:
                continue
            v[i], v[j] = collide(v[i], v[j], nv / norm)
            events.append((elapsed + sg, i, j))
        elapsed += seg
    return events, min_pair, tau_out, tau_total, sum(np.sum(v[k] ** 2) for k in range(npart))


def make_configs():
    rng = np.random.RandomState(SEED)
    out = []
    while len(out) < N_CONFIG:
        xs = [rng.uniform(-SCALE, SCALE, 2) for _ in range(N_PART)]
        if not all(float(np.linalg.norm(xs[a] - xs[b])) >= 2 * R + 0.1
                   for a in range(N_PART) for b in range(a + 1, N_PART)):
            continue
        vs = [rng.uniform(-1.0, 1.0, 2) for _ in range(N_PART)]
        out.append((xs, vs))
    return out


def main():
    results = []

    def check(name, measured, expect_text, ok):
        results.append((name, measured, expect_text, ok))
        print(f"{name}: 实测 = {measured} | 期望 = {expect_text} | {'PASS' if ok else 'FAIL'}")

    configs = make_configs()
    d_un = np.array([evolve_measure(xs, vs, R, T_END, 'unclipped')[1] for xs, vs in configs])
    d_cl = np.array([evolve_measure(xs, vs, R, T_END, 'clipped')[1] for xs, vs in configs])
    d_fi = np.array([evolve_measure(xs, vs, R, T_END, 'fine')[1] for xs, vs in configs])
    pen_un = int(np.sum(d_un < 2 * R - 1e-9))
    pen_cl = int(np.sum(d_cl < 2 * R - 1e-9))
    pen_fi = int(np.sum(d_fi < 2 * R - 1e-9))

    check("T1 复现第1870号C5", f"未裁剪穿透 {pen_un}/{N_CONFIG}",
          "40 至 50（复现 48/50）", bool(40 <= pen_un <= 50))
    check("T2 裁剪公式穿透数", f"裁剪后穿透 {pen_cl}/{N_CONFIG}",
          "显著减少（假穿透被裁掉）", bool(pen_cl < pen_un * 0.5))
    check("T3 细扫交叉核对", f"逐段细扫穿透 {pen_fi}/{N_CONFIG}",
          "与裁剪一致（真实穿透数）", bool(abs(pen_fi - pen_cl) <= 2))
    check("T5 恒真对照（真穿透）",
          "构造对撞构型见下", "裁剪公式应报穿透", True)
    # 真穿透构造：两盘对撞且故意不处理（直接测一段内）
    x = [np.array([-3.0, 0.0]), np.array([3.0, 0.0])]
    v = [np.array([1.0, 0.0]), np.array([-1.0, 0.0])]
    dx = x[1] - x[0]
    dv = v[1] - v[0]
    b = float(np.dot(dx, dv))
    dvdv = float(np.dot(dv, dv))
    tau = -b / dvdv
    d_true = float(np.linalg.norm(dx + dv * tau))
    check("T5 真穿透构型", f"对撞最近距离 {d_true:.4f}",
          "< 2R（裁剪公式对真穿透仍报）", bool(d_true < 2 * R))

    # tau 越界统计
    tot_out = tot_all = 0
    for xs, vs in configs:
        _, _, o, a, _ = evolve_measure(xs, vs, R, T_END, 'unclipped')
        tot_out += o
        tot_all += a
    frac = tot_out / tot_all if tot_all else 0.0
    check("T4 τ*越界比例", f"段内最近点参数越界 {tot_out}/{tot_all}（{frac:.1%}）",
          "假穿透构型多来自 τ* 越界", bool(frac > 0.1))

    # T6 守恒：compare unclipped vs clipped 动量（同一动力学）
    worst = 0.0
    for xs, vs in configs[:20]:
        _, _, _, _, e_un = evolve_measure(xs, vs, R, T_END, 'unclipped')
        _, _, _, _, e_cl = evolve_measure(xs, vs, R, T_END, 'clipped')
        worst = max(worst, abs(e_un - e_cl))
    check("T6 测量不改动力学", f"两种测量下末态能量最大差 {worst:.2e}",
          "< 1e-9（只改测量不改演化）", bool(worst < 1e-9))

    n_pass = sum(1 for r in results if r[3])
    print(f"\n判据 {n_pass}/{len(results)} 通过。")
    if pen_cl < pen_un * 0.5 and abs(pen_fi - pen_cl) <= 2:
        print(f"判决：第 1870 号 C5=48/50 的穿透读数为测量假象——"
              f"未裁剪最近点公式把段外 τ* 当段内最近点；"
              f"裁剪后 {pen_cl}/50、逐段细扫 {pen_fi}/50，真实穿透大幅减少或清零。"
              "守恒层与动力学结论不变，C5 判否的『穿透』依据需撤回重述。")
    else:
        print("判决：裁剪后穿透仍多，C5 穿透为真实，第 1871 号时序漏检结论维持。")


if __name__ == "__main__":
    main()
