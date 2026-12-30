"""第 2030 号：丙路唯一性——立方格最近邻算子的对称性唯一化与 D 锚独立性。

判据设计见 验证脚本/判据设计/判据设计-丙路唯一性...（第2030号）.md。
判据先于实现写下：U1 等价类维数=1；U2/U3/U4 去约束后维数变大；
U5 两参数化 N_c 一致；U5' 错误归一化替身必须 FAIL。

约定：格点维度 d=3，八面体群 O_h 取 48 个带符号置换矩阵；
位移模板按整数三元组，零行和守恒指 sum c_delta=0（算子消灭常数场）。
"""
import os
import itertools
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def oh_group():
    """带符号置换群 B3，阶 48（三维立方对称群 O_h）。"""
    mats = []
    seen = set()
    for perm in itertools.permutations(range(3)):
        P = np.zeros((3, 3), dtype=int)
        for i, j in enumerate(perm):
            P[i, j] = 1
        for signs in itertools.product([1, -1], repeat=3):
            M = P @ np.diag(signs)
            key = M.tobytes()
            if key not in seen:
                seen.add(key)
                mats.append(M)
    return mats


def shell(norm_sq_max):
    rng = range(-2, 3)
    return tuple(
        (a, b, c)
        for a in rng
        for b in rng
        for c in rng
        if 0 <= a * a + b * b + c * c <= norm_sq_max
    )


def constraint_matrix(S, G, symmetry=True, zero_sum=True):
    """对称性约束 c_delta=c_{g delta} 与零行和约束 sum c_delta=0。"""
    idx = {d: i for i, d in enumerate(S)}
    rows = []
    if symmetry:
        # 用并查集先求 O_h 轨道，每条轨道只取一条等价约束，
        # 避免全群逐行把同一轨道重复写满导致数值秩虚高。
        parent = list(range(len(S)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for g in G:
            pm = g.reshape(3, 3)
            for d in S:
                gd = tuple((pm @ np.array(d)).tolist())
                assert gd in idx, ("模板不封闭", d, gd)
                union(idx[d], idx[gd])
        for i in range(len(S)):
            r = find(i)
            if r != i:
                row = np.zeros(len(S))
                row[i] = 1.0
                row[r] = -1.0
                rows.append(row)
    if zero_sum:
        rows.append(np.ones(len(S)))
    return np.array(rows, dtype=float) if rows else np.zeros((0, len(S)))


def nullity(M):
    """约束矩阵零空间维数。"""
    n = M.shape[1]
    return int(n - np.linalg.matrix_rank(M))


def main():
    G = oh_group()
    S1 = shell(1)          # {0} + 六个最近邻，共 7 点
    S2 = shell(2)          # 再加十二个面面对角，共 19 点

    # 冒烟：群阶、模板尺寸、群作用封闭性
    smoke = {
        "群阶 O_h": len(G),
        "最近邻模板点数": len(S1),
        "含二阶壳模板点数": len(S2),
    }
    assert len(G) == 48, smoke
    assert len(S1) == 7 and len(S2) == 19, smoke
    for g in G:
        pm = g.reshape(3, 3)
        for d in S2:
            assert tuple((pm @ np.array(d)).tolist()) in S2

    # U1 至 U4：约束空间维数
    dims = {
        "U1": nullity(constraint_matrix(S1, G, True, True)),
        "U2": nullity(constraint_matrix(S1, G, False, True)),
        "U3": nullity(constraint_matrix(S2, G, True, True)),
        "U4": nullity(constraint_matrix(S1, G, True, False)),
    }
    expect = {"U1": 1, "U2": 6, "U3": 2, "U4": 2}
    passed = {k: (dims[k] == expect[k]) for k in dims}

    # U5 与 U5'：N_c 在等价类内的不变性
    d = 3
    alpha = 1.0
    w = 1.0
    s_avg = 2 * d * w / alpha
    Nc_avg = 4 * np.pi * w / s_avg
    alpha_prime = alpha / (2 * d)
    Nc_sum = 4 * np.pi * alpha_prime
    rel_ok = abs(Nc_sum - Nc_avg) / Nc_avg

    alpha_prime_bad = alpha
    Nc_bad = 4 * np.pi * alpha_prime_bad
    rel_bad = abs(Nc_bad - Nc_avg) / Nc_avg

    passed["U5"] = bool(rel_ok < 1e-12)
    passed["U5'"] = bool(rel_bad > 1e-3)  # 替身必须 FAIL

    # 复现第 733 号登记读数（技能§二：新主题须复现同主题既有读数）
    Nc_733 = 2.094395102
    repro = abs(Nc_avg - Nc_733) / Nc_733
    passed["复现733"] = bool(repro < 1e-8)

    out = {
        "smoke": smoke,
        "dims": dims,
        "expect_dims": expect,
        "Nc_avg": Nc_avg,
        "Nc_sum": Nc_sum,
        "rel_ok": rel_ok,
        "Nc_bad": Nc_bad,
        "rel_bad": rel_bad,
        "Nc_733": Nc_733,
        "repro733_rel": repro,
        "passed": passed,
        "all_pass": all(passed.values()),
    }
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2030_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # 出图
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    keys = ["U1", "U2", "U3", "U4"]
    x = np.arange(4)
    ax[0].bar(x - 0.18, [dims[k] for k in keys], 0.36, label="实测维数")
    ax[0].bar(x + 0.18, [expect[k] for k in keys], 0.36, label="理论期望")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(keys)
    ax[0].set_ylabel("零空间维数")
    ax[0].set_title("约束空间维数与判别力")
    ax[0].legend()

    bars = ["平均写法", "求和写法", "错误替身", "第733号"]
    vals = [Nc_avg, Nc_sum, Nc_bad, Nc_733]
    ax[1].bar(range(4), vals, color=["steelblue", "steelblue", "indianred", "gray"])
    ax[1].set_xticks(range(4))
    ax[1].set_xticklabels(bars, rotation=15)
    ax[1].set_ylabel("N_c")
    ax[1].set_title("$N_c$ 等价类不变性与替身判别")
    ax[1].axhline(Nc_733, color="k", ls="--", lw=0.8)
    fig.tight_layout()
    fig.savefig("images/p2030_cubic_uniqueness.png", dpi=140)

    print(json.dumps(out, ensure_ascii=False, indent=2))
    assert out["all_pass"], "判据未全过"


if __name__ == "__main__":
    main()
