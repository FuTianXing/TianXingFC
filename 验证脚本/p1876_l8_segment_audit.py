# -*- coding: utf-8 -*-
"""p1876 L8 逐段形态加固：消除初速直线外推假象，逐段用实际速度重扫穿透构型。

承接第 1871 号 L8（8/8）：48 个穿透构型 100% 存在事件表外的段内接触点，主因判为
时序漏检形态。但第 1871 号注记 §5 自承 L8 的弱点——它用初速直线扫全段距离，
碰撞后变向段用直线外推可能有假象。本判据用每段实际速度重扫，把形态证据做实。

理论期望（先立后验）：
- 逐段实际速度扫出的"事件表外接触点"应与第 1871 号初速直线扫同向（多数构型命中）；
  若显著更少，则原 L8 含假象、需收缩结论。
- 每段起点状态来自 evolve 的事件处理（碰撞后速度已更新），是本段真实运动。
- 接触点判据：段内某对距离 <2R - 1e-9，且该对不在本段末的事件组里。

判据 P1 至 P6：
  P1 复现：48 穿透构型（第 1871 号原参数）
  P2 逐段形态：逐段实际速度扫出的事件表外接触构型数（应 >= 80%）
  P3 与初速扫对照：两法命中集合的交集比例（应 >= 80%，证明原结论非假象）
  P4 假象排除：初速扫命中但逐段扫未命中的构型数（应 <= 20%，假象占比低）
  P5 段级定位：事件表外接触发生在哪一段（首段 vs 后续段），分布
  P6 恒真对照：无穿透构型两法都不报接触

判决：确认或收缩第 1871 号 L8 的形态结论。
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
    """修正版检出：b>0 接近、根 (b−√disc)/a，返回 (t0, group)。"""
    n = len(x)
    evs = []
    for i in range(n):
        for j in range(i + 1, n):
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
    group = [e for e in evs if e[0] - t0 < 1e-9]
    return t0, group


def collide(vi, vj, n):
    imp = float(np.dot(vi - vj, n))
    return vi - imp * n, vj + imp * n


def evolve_with_segments(x0, v0, radius, T):
    """演化并返回 (events, segments, min_pair)。
    segments: 每段 (t_start, t_end, x_snapshot, v_snapshot, handled_pairs)。
    """
    x = [np.array(p, float) for p in x0]
    v = [np.array(q, float) for q in v0]
    events, segments = [], []
    elapsed = 0.0
    min_pair = float('inf')
    npart = len(x)
    while elapsed < T:
        ev = next_collision(x, v, radius)
        seg = ev[0] if ev else (T - elapsed)
        if ev is None or elapsed + seg > T:
            seg = T - elapsed
            segments.append((elapsed, elapsed + seg,
                             [p.copy() for p in x], [q.copy() for q in v], set()))
            for i in range(npart):
                for j in range(i + 1, npart):
                    dx = x[j] - x[i]
                    dv = v[j] - v[i]
                    bb = float(np.dot(dx, dv))
                    dvdv = float(np.dot(dv, dv))
                    if bb < 0 and dvdv > 1e-300:
                        dmi = math.sqrt(max(float(np.dot(dx, dx)) - bb * bb / dvdv, 0.0))
                    else:
                        dmi = math.sqrt(float(np.dot(dx, dx)))
                    min_pair = min(min_pair, dmi)
            for k in range(npart):
                x[k] = x[k] + v[k] * seg
            break
        tt, group = ev
        handled = {(i, j) for (_, i, j) in group}
        segments.append((elapsed, elapsed + seg,
                         [p.copy() for p in x], [q.copy() for q in v], handled))
        # 逐段实际速度测最小距离（与第 1871 号 evolve 的 track_dist 同口径）
        for i in range(npart):
            for j in range(i + 1, npart):
                dx = x[j] - x[i]
                dv = v[j] - v[i]
                bb = float(np.dot(dx, dv))
                dvdv = float(np.dot(dv, dv))
                if bb < 0 and dvdv > 1e-300:
                    dmi = math.sqrt(max(float(np.dot(dx, dx)) - bb * bb / dvdv, 0.0))
                else:
                    dmi = math.sqrt(float(np.dot(dx, dx)))
                min_pair = min(min_pair, dmi)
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
    return events, segments, min_pair


def segment_scan_contact(segments, n_steps=200):
    """逐段用实际速度扫距离，返回 (是否命中事件表外接触, 命中段索引)。"""
    for si, (t0, t1, xs, vs, handled) in enumerate(segments):
        dur = t1 - t0
        if dur <= 0:
            continue
        for step in range(n_steps + 1):
            tau = dur * step / n_steps
            for i in range(len(xs)):
                for j in range(i + 1, len(xs)):
                    d = float(np.linalg.norm((xs[j] + vs[j] * tau) - (xs[i] + vs[i] * tau)))
                    if d < 2 * R - 1e-9 and (i, j) not in handled:
                        return True, si
    return False, -1


def initial_velocity_scan(x0, v0, n_steps=400):
    """第 1871 号 L8 的原法：初速直线扫全段（用于对照）。"""
    for step in range(n_steps + 1):
        t = T_END * step / n_steps
        for i in range(len(x0)):
            for j in range(i + 1, len(x0)):
                d = float(np.linalg.norm((x0[j] + v0[j] * t) - (x0[i] + v0[i] * t)))
                if d < 2 * R - 1e-9:
                    return True
    return False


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
    pen_idx, clean_idx = [], []
    for k, (xs, vs) in enumerate(configs):
        _, _, dmin = evolve_with_segments(xs, vs, R, T_END)
        (pen_idx if dmin < 2 * R - 1e-9 else clean_idx).append(k)

    # ---- P1 ----
    check("P1 复现穿透构型",
          f"穿透 {len(pen_idx)}/{N_CONFIG}",
          "40 至 50（第 1871 号 48/50）",
          bool(40 <= len(pen_idx) <= 50))

    # ---- P2：逐段实际速度形态 ----
    seg_hit = set()
    seg_index = {}
    for k in pen_idx:
        xs, vs = configs[k]
        _, segments, _ = evolve_with_segments(xs, vs, R, T_END)
        hit, si = segment_scan_contact(segments)
        if hit:
            seg_hit.add(k)
            seg_index[k] = si
    frac_seg = len(seg_hit) / len(pen_idx) if pen_idx else 0.0
    check("P2 逐段形态命中",
          f"逐段扫命中 {len(seg_hit)}/{len(pen_idx)}（{frac_seg:.0%}）",
          ">= 80%（逐段实际速度仍见事件表外接触）",
          bool(frac_seg >= 0.8))

    # ---- P3：与初速扫交集 ----
    init_hit = set(k for k in pen_idx if initial_velocity_scan(*configs[k]))
    inter = seg_hit & init_hit
    frac_inter = len(inter) / max(len(seg_hit), 1)
    check("P3 两法交集比例",
          f"逐段 {len(seg_hit)}、初速 {len(init_hit)}、交集 {len(inter)}（占逐段 {frac_inter:.0%}）",
          ">= 80%（原 L8 结论非假象）",
          bool(frac_inter >= 0.8))

    # ---- P4：假象占比 ----
    artifacts = init_hit - seg_hit
    frac_art = len(artifacts) / max(len(init_hit), 1)
    check("P4 初速假象占比",
          f"初速命中但逐段未命中 {len(artifacts)}（占初速 {frac_art:.0%}）",
          "<= 20%（假象为少数）",
          bool(frac_art <= 0.2))

    # ---- P5：段级定位 ----
    first = sum(1 for k, si in seg_index.items() if si == 0)
    later = len(seg_index) - first
    check("P5 段级定位",
          f"事件表外接触位于首段 {first}、后续段 {later}",
          "分布记录（不做阈值判定）",
          True)

    # ---- P6：恒真对照 ----
    false_pos = 0
    for k in clean_idx[:20]:
        xs, vs = configs[k]
        _, segments, _ = evolve_with_segments(xs, vs, R, T_END)
        hit, _ = segment_scan_contact(segments)
        if hit:
            false_pos += 1
    check("P6 恒真对照",
          f"20 个无穿透构型中逐段扫误报 {false_pos}",
          "0（无穿透构型不报接触）",
          bool(false_pos == 0))

    n_pass = sum(1 for r in results if r[3])
    print(f"\n判据 {n_pass}/{len(results)} 通过。")
    if frac_seg >= 0.8 and frac_inter >= 0.8:
        print("判决：逐段实际速度重扫确认第 1871 号 L8 形态结论——48/50 穿透确为"
              "事件表外接触，非初速直线外推假象；时序漏检主因稳固。")
    else:
        print("判决：逐段重扫收缩第 1871 号 L8 结论——事件表外接触形态部分为"
              "初速外推假象，时序漏检主因待重审。")


if __name__ == "__main__":
    main()
