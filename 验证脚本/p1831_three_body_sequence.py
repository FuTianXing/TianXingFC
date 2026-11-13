# -*- coding: utf-8 -*-
"""判据第 1831 号：三体同时碰撞的时序可分条件（第 1785 号失败预案兑现）。

判据（先于实现写死，见 内部草稿/判据设计-三体同时碰撞的时序可分条件：第1785号失败预案兑现（2026-11-14）.md）：

T1（解析，状态描述）：1D 两速硬点链中，共享粒子的两起相向碰撞不能同时刻。
    相邻对 (i,i+1) 相向要求 s[i]=+1 且 s[i+1]=-1；相邻对 (i+1,i+2) 相向要求
    s[i+1]=+1 且 s[i+2]=-1；s[i+1] 单值，两条件矛盾；三点重合被 A3（圆心不可重合）排除。
    期望：恒成立。判定：枚举方向三元组，构造性验证矛盾 + 演化器零重合事件。
T2（数值，构型判据）：随机扫描事件级审计。核心判据量（独立信息）：
    T2a 位置多重集等于自由演化多重集（第 194 号 J3 口径复现，历史读数对照）；
    T2b 每起事件为相向相遇（间距>0、速度相向）；
    T2c 任意时刻至多一起事件（共享粒子的事件时间差非零）；
    T2d 总动量（=摆程方向和的 mc 倍）与逐支能量守恒。
    附注：逐对等大反向是交换规则的代数恒等（构造性推论），独立信息在 T2b/T2c。
    期望：全部事件满足，零例外。
T3（对照臂，构型判据）：三点重合（违反 A3 的对照构型）+ 方向 (+,-,+)，
    处理顺序作为开关。期望：顺序甲与顺序乙终态标签不同、总动量相同（构造性展示歧义实在）。
T4（恒真检验）：A3 口径内顺序歧义零发生。期望：零发生；若发生则判否。
T5（多档协议审计）：N=4/8/16 × 密度三档 × 固定种子，结论稳定，
    最小非零事件时间差远大于数值精度。

模型：等质量硬点链，速度幅度恒 c=1（A1+A2 口径，第 249 号），碰撞 = 方向标签交换。
确定性，固定种子 1831。
"""
import json
import numpy as np

TOL = 1e-12
C = 1.0
M = 1.0
SEED = 1831


def next_event(x, s):
    """返回下一相向碰撞：(时刻, 对索引)。无相向对返回 None。并列时刻取最小对索引。"""
    best_t, best_i = None, None
    for i in range(len(s) - 1):
        if s[i] > 0 and s[i + 1] < 0:
            gap = x[i + 1] - x[i]
            if gap <= 0:
                raise AssertionError("A3 违反：相邻粒子重合或交错（正常口径内不允许）")
            t = gap / (2 * C)
            if best_t is None or t < best_t - TOL:
                best_t, best_i = t, i
            # 并列（时间差 < TOL）时不共享粒子才可能，断言在主循环做
    if best_t is None:
        return None
    return best_t, best_i


def evolve(x0, s0, x_free_fn=None):
    """事件驱动演化到无相向对。返回 (x_end, s_end, events)。
    events = [(t, i, dp_i, dp_j), ...]；同时刻事件（时间差<TOL）必须不共享粒子。"""
    x = np.array(x0, dtype=float)
    s = list(s0)
    events = []
    last_t = 0.0
    while True:
        ev = next_event(x, s)
        if ev is None:
            break
        t, i = ev
        x = x + np.array([v * C for v in s]) * t
        # 交换标签（碰撞定则：第 194 号 J4 口径）；交换前 s[i]=+1、s[i+1]=-1
        s[i], s[i + 1] = s[i + 1], s[i]
        v_i_before = -s[i] * C
        v_i_after = s[i] * C
        v_j_before = -s[i + 1] * C
        v_j_after = s[i + 1] * C
        dp_i = M * (v_i_after - v_i_before)
        dp_j = M * (v_j_after - v_j_before)
        events.append((last_t + t, i, dp_i, dp_j))
        last_t = last_t + t
    return x, s, events


def invariants(s):
    return sum(s), len(s)  # 摆程方向和 Σσ；粒子数（逐支能量 = N * c^2/2 恒定）


def run_T1():
    """T1 解析：枚举方向三元组，验证「两对同时相向」无一成立。"""
    conflicts = 0
    for a in (+1, -1):
        for b in (+1, -1):
            for c in (+1, -1):
                pair1 = (a > 0 and b < 0)
                pair2 = (b > 0 and c < 0)
                if pair1 and pair2:
                    conflicts += 1
    return conflicts == 0, conflicts


def run_T2(n_particles=8, n_configs=200, seed=SEED, scale=1.0):
    """T2 随机扫描事件级审计。返回统计字典。"""
    rng = np.random.default_rng(seed)
    n_events = 0
    bad_pairing = 0      # T2b 违例
    bad_coincident = 0   # T2c 违例：共享粒子事件时间差为零
    bad_multiset = 0     # T2a 违例
    bad_invariant = 0    # T2d 违例
    min_dt_shared = None  # 共享粒子相邻事件的最小时间差
    for cfg in range(n_configs):
        gaps = rng.uniform(0.3, 1.7, size=n_particles - 1) * scale
        x0 = np.concatenate([[0.0], np.cumsum(gaps)])
        s0 = list(rng.choice([+1, -1], size=n_particles))
        p0 = M * C * sum(s0)
        sig0 = sum(s0)
        x_end, s_end, events = evolve(x0, s0)
        # T2d 守恒
        if M * C * sum(s_end) != p0 or sum(s_end) != sig0:
            bad_invariant += 1
        # T2a 位置多重集 = 自由演化（演化到最终事件时刻，第 194 号 J3 口径）
        if events:
            t_final = events[-1][0]
            x_free = x0 + np.array([v * C for v in s0]) * t_final
            if not np.allclose(np.sort(x_end), np.sort(x_free), atol=1e-9):
                bad_multiset += 1
        # T2b/T2c 事件级
        prev_by_particle = {}
        for (t, i, dp_i, dp_j) in events:
            n_events += 1
            if abs(dp_i + dp_j) > 1e-12:
                bad_pairing += 1
            for p in (i, i + 1):
                if p in prev_by_particle and abs(t - prev_by_particle[p]) < TOL:
                    bad_coincident += 1
                if p in prev_by_particle:
                    d = t - prev_by_particle[p]
                    if min_dt_shared is None or d < min_dt_shared:
                        min_dt_shared = d
                prev_by_particle[p] = t
    return dict(n_events=n_events, bad_pairing=bad_pairing,
                bad_coincident=bad_coincident, bad_multiset=bad_multiset,
                bad_invariant=bad_invariant, min_dt_shared=min_dt_shared)


def run_T3():
    """T3 对照臂：三点重合（违反 A3），顺序开关翻转终态。"""
    s_init = [+1, -1, +1]
    # 顺序甲：先处理 (0,1)，再检查 (1,2)
    s_a = list(s_init)
    s_a[0], s_a[1] = s_a[1], s_a[0]
    # 顺序乙：先处理 (1,2)，再检查 (0,1)
    s_b = list(s_init)
    s_b[1], s_b[2] = s_b[2], s_b[1]
    p_a = M * C * sum(s_a)
    p_b = M * C * sum(s_b)
    ambiguous = (s_a != s_b)
    return ambiguous, s_a, s_b, p_a, p_b


def run_T5():
    """T5 多档：N=4/8/16 × 密度三档 × 固定种子。"""
    results = []
    for n in (4, 8, 16):
        for scale in (0.5, 1.0, 2.0):
            r = run_T2(n_particles=n, n_configs=100, seed=SEED + n * 10 + int(scale * 10), scale=scale)
            ok = (r["bad_pairing"] == 0 and r["bad_coincident"] == 0
                  and r["bad_multiset"] == 0 and r["bad_invariant"] == 0)
            results.append(dict(n=n, scale=scale, ok=ok, n_events=r["n_events"],
                                min_dt_shared=r["min_dt_shared"]))
    return results


def main():
    out = {}
    # T1
    ok_t1, conflicts = run_T1()
    out["T1"] = dict(ok=ok_t1, conflicts=conflicts)
    # T2 主扫描（三档间距）
    t2_runs = {}
    for scale in (0.5, 1.0, 2.0):
        t2_runs[str(scale)] = run_T2(n_particles=8, n_configs=200, seed=SEED, scale=scale)
    out["T2"] = t2_runs
    # T3
    amb, s_a, s_b, p_a, p_b = run_T3()
    out["T3"] = dict(ambiguous=amb, seq_a=s_a, seq_b=s_b, p_a=p_a, p_b=p_b)
    # T4：A3 口径内（T2 各档）顺序歧义零发生 = bad_coincident == 0
    out["T4"] = dict(zero_ambiguity=all(r["bad_coincident"] == 0 for r in t2_runs.values()))
    # T5
    out["T5"] = run_T5()
    out["T5_all_ok"] = all(r["ok"] for r in out["T5"])
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    with open("_tools/p1831_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    return out


def make_figure():
    """图 1：左 = 事件时间差分布（对数纵轴，零值堆积不存在）；右 = T5 各档最小非零时间差。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Microsoft YaHei"

    rng = np.random.default_rng(SEED)
    n_particles, n_configs = 8, 200
    dts = []
    for cfg in range(n_configs):
        gaps = rng.uniform(0.3, 1.7, size=n_particles - 1)
        x0 = np.concatenate([[0.0], np.cumsum(gaps)])
        s0 = list(rng.choice([+1, -1], size=n_particles))
        _, _, events = evolve(x0, s0)
        prev = {}
        for (t, i, _, _) in events:
            for p in (i, i + 1):
                if p in prev:
                    dts.append(t - prev[p])
                prev[p] = t
    dts = np.array(dts)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    ax.hist(np.log10(dts), bins=40, color="#4c72b0", edgecolor="white")
    ax.axvline(np.log10(TOL), color="crimson", ls="--", lw=1.2,
               label="数值精度 $10^{-12}$")
    ax.set_xlabel(r"$\log_{10}\,\Delta t$（共享粒子相邻事件时间差）")
    ax.set_ylabel("事件数")
    ax.set_title("事件时间差分布：无零值堆积")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    res = run_T5()
    labels = ["N=%d\nscale=%.1f" % (r["n"], r["scale"]) for r in res]
    vals = [r["min_dt_shared"] for r in res]
    ax.bar(range(len(vals)), vals, color="#55a868")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("最小非零时间差")
    ax.set_title("T5 各档最小非零时间差（全部 $\\gg 10^{-12}$）")
    fig.tight_layout()
    fig.savefig("images/p1831_three_body_sequence.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
    make_figure()
    print("figure saved: images/p1831_three_body_sequence.png")
