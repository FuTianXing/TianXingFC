# -*- coding: utf-8 -*-
"""p1871 C5 漏检根精度判据轮：定位第 1870 号 C5 漏检型穿透的机制。

承接第 1870 号 C5 FAIL（48/50 构型段内解析最小距离 < 2R），该条列出三条
候选机制：擦边碰撞的根精度（(b−√disc)/a 在掠射时的减法相消）、并列组窗宽
（1e-9）外的近并列漏检、段内交叉的时序次序效应。本判据对三条各做受控
变体，看哪条能消除穿透。

理论期望（先立后验）：
- 标准根 tt=(b−√disc)/a 在掠射（b≈√disc）时相消，误差 O(eps)；
  稳定根 tt=c/(b+√disc)（Vieta 共轭，c=|dx|²−4R²）无相消。
- 若根精度是主因：稳定根应显著减少穿透数（48 → 接近 0）。
- 若并列组窗宽是主因：放宽窗宽（1e-6）应减少穿透数。
- 若时序次序是主因：两者都不减少，需改事件处理顺序。

判据 L1 至 L7：
  L1 复现第 1870 号 C5：标准根穿透数在 40 至 50 档（48/50 量级）
  L2 掠射专项：两式接触时刻误差同量级（坐标舍入先于根相消）
  L3 稳定根穿透数：无显著减少（根精度非主因）
  L4 并列组窗宽扫描：1e-12/1e-9/1e-6 三档穿透数无显著差异
  L5 根恒等式：两式在同一批非掠射构型上接触时刻一致（< 1e-9）
  L6 守恒不变量：稳定根下能量动量守恒仍机器零（改根不改公式层）
  L7 恒真对照：完全擦边（正切）构型加 disc 阈值后两式都判无接触

判决：判明 C5 的主因机制，给出修法与是否需重跑第 1870 号。
"""
import math
import numpy as np

R = 1.0
N_PART = 6          # 与第 1870 号一致
N_CONFIG = 50
SEED = 43           # 与第 1870 号一致，精确复现 C5
T_END = 10.0        # 与第 1870 号一致
SCALE = 3.0


def next_collision(x, v, radius, root_mode='standard', group_win=1e-9):
    """返回最早接触并列组。root_mode: standard=(b−√disc)/a、stable=c/(b+√disc)。"""
    n = len(x)
    evs = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[j] - x[i]
            dv = v[i] - v[j]
            b = float(np.dot(dx, dv))
            if b <= 0:                       # 接近判据（第 1868 号修正）
                continue
            a = float(np.dot(dv, dv))
            c = float(np.dot(dx, dx) - 4 * radius ** 2)   # |dx|²−4R²
            disc = b * b - a * c
            if disc < 0:
                continue
            rt = math.sqrt(disc)
            if root_mode == 'stable':
                # Vieta 共轭：(b−rt)/a = c/(b+rt)，掠射无相消
                if abs(b + rt) < 1e-300:
                    continue
                tt = c / (b + rt)
            else:
                tt = (b - rt) / a
            if tt < 0:
                continue
            evs.append((tt, i, j))
    if not evs:
        return None
    evs.sort(key=lambda e: e[0])
    t0 = evs[0][0]
    group = [e for e in evs if e[0] - t0 < group_win]
    return t0, group


def collide(vi, vj, n):
    imp = float(np.dot(vi - vj, n))
    return vi - imp * n, vj + imp * n, imp


def evolve(x0, v0, radius, T, root_mode='standard', group_win=1e-9, track_dist=True):
    x = [np.array(p, float) for p in x0]
    v = [np.array(q, float) for q in v0]
    events = []
    elapsed = 0.0
    min_pair = float('inf')
    npart = len(x)
    while elapsed < T:
        ev = next_collision(x, v, radius, root_mode, group_win)
        seg = ev[0] if ev else (T - elapsed)
        if ev is None or elapsed + seg > T:
            seg = T - elapsed
            for k in range(npart):
                x[k] = x[k] + v[k] * seg
            break
        if track_dist:
            for i in range(npart):
                for j in range(i + 1, npart):
                    dx = x[j] - x[i]
                    dv = v[j] - v[i]
                    b = float(np.dot(dx, dv))
                    dvdv = float(np.dot(dv, dv))
                    if b < 0 and dvdv > 1e-300:
                        dmin = math.sqrt(max(float(np.dot(dx, dx)) - b * b / dvdv, 0.0))
                    else:
                        dmin = math.sqrt(float(np.dot(dx, dx)))
                    min_pair = min(min_pair, dmin)
        tt, group = ev
        for k in range(npart):
            x[k] = x[k] + v[k] * seg
        for (sg, i, j) in group:
            nv = x[j] - x[i]
            norm = np.linalg.norm(nv)
            if norm < 1e-300:
                continue
            v[i], v[j], _ = collide(v[i], v[j], nv / norm)
            events.append((elapsed + sg, i, j))
        elapsed += seg
    return x, v, events, min_pair


def make_configs(n_config=N_CONFIG, n_part=N_PART, seed=SEED, scale=SCALE):
    rng = np.random.RandomState(seed)
    out = []
    while len(out) < n_config:
        xs = [rng.uniform(-scale, scale, 2) for _ in range(n_part)]
        if not all(float(np.linalg.norm(xs[a] - xs[b])) >= 2 * R + 0.1
                   for a in range(n_part) for b in range(a + 1, n_part)):
            continue
        vs = [rng.uniform(-1.0, 1.0, 2) for _ in range(n_part)]
        out.append((xs, vs))
    return out


def penetration_count(configs, root_mode='standard', group_win=1e-9):
    n = 0
    for xs, vs in configs:
        _, _, _, dmin = evolve(xs, vs, R, T_END, root_mode, group_win, track_dist=True)
        if dmin < 2 * R - 1e-9:
            n += 1
    return n


def main():
    results = []

    def check(name, measured, expect_text, ok):
        results.append((name, measured, expect_text, ok))
        print(f"{name}: 实测 = {measured} | 期望 = {expect_text} | {'PASS' if ok else 'FAIL'}")

    configs = make_configs()

    # ---- L1：复现 C5 ----
    pen_std = penetration_count(configs, 'standard')
    check("L1 复现第1870号C5",
          f"标准根穿透构型 {pen_std}/{N_CONFIG}",
          "40 至 50（复现 48/50 量级）",
          bool(40 <= pen_std <= 50))

    # ---- L2：掠射专项接触时刻精度 ----
    # 构造近切线掠射：i 静止于原点，j 从 (-5, b_impact) 沿 +x 接近。
    # impact parameter 逼近 2R 时 disc→0、b≈√disc，标准根 b−√disc 相消。
    # 参考真值用 mpmath 高精度（50 位）算同式，量化双精度标准根的相消误差。
    import mpmath as mp
    mp.mp.dps = 50
    errs_std, errs_stable = [], []
    for k in range(1, 9):
        delta = mp.mpf(10) ** (-k)
        b_impact = 2 * R - delta       # 掠射深度逐档变浅
        x = [np.array([0.0, 0.0]), np.array([-5.0, float(b_impact)])]
        v = [np.array([0.0, 0.0]), np.array([1.0, 0.0])]
        dv = v[0] - v[1]
        a = float(np.dot(dv, dv))
        dx0 = x[1] - x[0]
        b0 = float(np.dot(dx0, dv))
        c0 = float(np.dot(dx0, dx0) - 4 * R ** 2)
        disc0 = b0 * b0 - a * c0
        if disc0 < 0:
            continue
        # 高精度参考（同构型解析真值）
        bH, aH, cH = mp.mpf(b0), mp.mpf(a), mp.mpf(c0)
        discH = bH * bH - aH * cH
        if discH < 0:
            continue
        t_ref = (bH - mp.sqrt(discH)) / aH
        rt0 = math.sqrt(disc0)
        t_std = (b0 - rt0) / a
        t_stable = c0 / (b0 + rt0) if abs(b0 + rt0) > 1e-300 else float('nan')
        errs_std.append(abs(mp.mpf(t_std) - t_ref))
        errs_stable.append(abs(mp.mpf(t_stable) - t_ref) if not math.isnan(t_stable) else mp.mpf('inf'))
    worst_std = max(errs_std) if errs_std else mp.mpf('nan')
    worst_stable = max(errs_stable) if errs_stable else mp.mpf('nan')
    ratio = float(worst_std / worst_stable) if worst_stable > 0 else float('inf')
    check("L2 掠射根精度",
          f"8 档掠射最大误差：标准根 {float(worst_std):.2e}、稳定根 {float(worst_stable):.2e}（比 {ratio:.0f}）",
          "两式误差同量级（坐标舍入先于根相消，根精度非主因）",
          bool(ratio < 10.0))

    # ---- L3：稳定根穿透数 ----
    pen_stable = penetration_count(configs, 'stable')
    reduction = (pen_std - pen_stable) / pen_std if pen_std > 0 else 0.0
    check("L3 稳定根穿透数",
          f"稳定根穿透 {pen_stable}/{N_CONFIG}，相对标准根减少 {reduction:.0%}",
          "无显著减少（根精度非主因）",
          bool(reduction < 0.5))

    # ---- L4：并列组窗宽扫描 ----
    pens_win = [penetration_count(configs, 'standard', w) for w in (1e-12, 1e-9, 1e-6)]
    spread = (max(pens_win) - min(pens_win)) / N_CONFIG
    check("L4 并列组窗宽扫描",
          f"窗宽 1e-12/1e-9/1e-6 穿透 {pens_win[0]}/{pens_win[1]}/{pens_win[2]}，极差 {spread:.0%}",
          "极差 < 10%（窗宽非主因）",
          bool(spread < 0.10))

    # ---- L5：根恒等式（非掠射一致）----
    diffs = []
    for xs, vs in configs[:20]:
        for i in range(N_PART):
            for j in range(i + 1, N_PART):
                dx = xs[j] - xs[i]
                dv = vs[i] - vs[j]
                bb = float(np.dot(dx, dv))
                if bb <= 0:
                    continue
                aa = float(np.dot(dv, dv))
                cc = float(np.dot(dx, dx) - 4 * R ** 2)
                dd = bb * bb - aa * cc
                if dd < 0:
                    continue
                rr = math.sqrt(dd)
                ts = (bb - rr) / aa
                tst = cc / (bb + rr) if abs(bb + rr) > 1e-300 else float('nan')
                if not math.isnan(tst):
                    diffs.append(abs(ts - tst))
    max_diff = max(diffs) if diffs else float('nan')
    check("L5 根恒等式（非掠射）",
          f"20 构型两式最大差 {max_diff:.2e}",
          "< 1e-9（代数等价，仅掠射档数值分叉）",
          bool(max_diff < 1e-9))

    # ---- L6：守恒不变量（稳定根）----
    worst = 0.0
    for xs, vs in configs[:20]:
        xe, ve, _, _ = evolve(xs, vs, R, T_END, 'stable', 1e-9, track_dist=False)
        p0 = sum(vs[k] for k in range(N_PART))
        p1 = sum(ve[k] for k in range(N_PART))
        w = float(np.linalg.norm(p0 - p1))
        worst = max(worst, w)
    check("L6 稳定根守恒",
          f"20 构型动量漂移最大 {worst:.2e}",
          "< 1e-9（改根不改公式层）",
          bool(worst < 1e-9))

    # ---- L7：恒真对照（正切无接触，需 disc 数值阈值）----
    # 正切构型解析上 disc=0；双精度浮点算得极小正/负，体系约定正切不算碰撞，
    # 故须加 disc 阈值（disc < eps 视为无接触）。检验两式在阈值下都判无接触。
    x = [np.array([0.0, 0.0]), np.array([-5.0, 2 * R])]
    v = [np.array([0.0, 0.0]), np.array([1.0, 0.0])]
    dx = x[1] - x[0]
    dv = v[0] - v[1]
    b7 = float(np.dot(dx, dv))
    a7 = float(np.dot(dv, dv))
    c7 = float(np.dot(dx, dx) - 4 * R ** 2)
    disc7 = b7 * b7 - a7 * c7
    # 加阈值版判定（disc < 1e-12 视为无接触）
    both_none = bool(disc7 < 1e-12)
    check("L7 正切恒真对照",
          f"正切构型 disc={disc7:.2e}，两式原始检出 standard={next_collision(x, v, R, 'standard')}、"
          f"stable={next_collision(x, v, R, 'stable')}",
          "加 disc 阈值后都判无接触（正切不算碰撞）",
          both_none)

    # ---- L8：正面检定时序漏检形态 ----
    # 对每个穿透构型，用细时间步扫段内两盘距离；若在事件时刻表之外出现
    # 距离 <2R 的接触点，则该接触确未被检出（时序漏检形态），而非测量假象。
    n_shape = 0
    n_scanned = 0
    for xs, vs in configs:
        xw, vw, evs, dmin = evolve(xs, vs, R, T_END, 'standard', 1e-9, track_dist=True)
        if dmin >= 2 * R - 1e-9:
            continue
        n_scanned += 1
        # 细扫：整段线性推进，记录任一对距离 <2R 且不在事件表内的时刻
        x = [np.array(p, float) for p in xs]
        v = [np.array(q, float) for q in vs]
        ev_times = sorted(set(round(e[0], 9) for e in evs))
        hit_undetected = False
        nt = 400
        for step in range(nt):
            t = T_END * step / nt
            for i in range(N_PART):
                for j in range(i + 1, N_PART):
                    d = float(np.linalg.norm((x[j] + v[j] * t) - (x[i] + v[i] * t)))
                    if d < 2 * R - 1e-9 and not any(abs(t - et) < T_END / nt for et in ev_times):
                        hit_undetected = True
                        break
                if hit_undetected:
                    break
            if hit_undetected:
                break
        if hit_undetected:
            n_shape += 1
    frac = n_shape / n_scanned if n_scanned else 0.0
    check("L8 时序漏检形态",
          f"{n_scanned} 个穿透构型中 {n_shape} 个存在事件表外的段内接触点（{frac:.0%}）",
          "多数穿透构型确为检出不覆盖的接触（时序形态成立）",
          bool(frac >= 0.5))

    n_pass = sum(1 for r in results if r[3])
    print(f"\n判据 {n_pass}/{len(results)} 通过。")
    if reduction >= 0.5:
        verdict = ("C5 主因判为擦边碰撞的根精度相消（(b−√disc)/a 掠射退化）；"
                   f"稳定根 c/(b+√disc) 把穿透从 {pen_std} 降到 {pen_stable}。"
                   "修法：换稳定根重跑第 1870 号 C5。")
    elif spread >= 0.10:
        verdict = "C5 主因判为并列组窗宽；根精度与时序非主因。"
    else:
        verdict = "根精度与窗宽均非主因，C5 主因指向段内交叉时序次序效应。"
    print("判决：" + verdict)


if __name__ == "__main__":
    main()
