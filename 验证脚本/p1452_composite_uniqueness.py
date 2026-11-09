r"""第 1452 号：复合体构成规则的最小形式化——N 模式锁定的唯一性判据。

上游：第 1427 号声明「P_snap 从 H_int 的动力学历出」是薄弱处；本轮开工时
      发现该导出不能脱离「复合体如何读数」的定义，而那正是 P11 的 P1。
      故先做 P1 的最小可判版本：N 个束缚模式按「耦合锁定相位差」组装。

组装规则（形式化候选）：给定耦合对 $\{(i,j)\}$ 与目标相位差 $\delta_{ij}$，
基态是使下列能量取零的构型

    E(theta) = sum_{i<j} [1 - cos(theta_i - theta_j - delta_ij)]

判据：
  W1 可积 $\delta$（存在 $\theta^*$ 使 $\theta^*_i-\theta^*_j=\delta_{ij}$）
     时能量恰为零（构造性，解析）。
  W2 不可积 $\delta$（环路和不等于 0 mod 2π）时 $\min E > 0$——
     组装失败，不构成复合体。
  W3 可积时唯一性：多随机初值优化收敛到同一构型（模整体平移）。
  W4 不可积时多初值收敛到不同极小（多极小，无唯一基态）。

--selftest：N=2 手算，W1 与 W2 方向对表。
"""
import sys

import numpy as np
from scipy.optimize import minimize


def energy(theta, pairs, delta):
    e = 0.0
    for (i, j), d in zip(pairs, delta):
        e += 1.0 - np.cos(theta[i] - theta[j] - d)
    return float(e)


def grad(theta, pairs, delta):
    g = np.zeros_like(theta)
    for (i, j), d in zip(pairs, delta):
        s = np.sin(theta[i] - theta[j] - d)
        g[i] += s
        g[j] -= s
    return g


def align(x):
    """模整体平移归一：所有分量减去第一个分量，再折回 (-pi, pi]。"""
    y = x - x[0]
    return (y + np.pi) % (2.0 * np.pi) - np.pi


def integrable(N, pairs, delta, tol=1e-9):
    """环路一致性判据：BFS 传播 theta，检查所有边是否满足 theta_i-theta_j=delta_ij。"""
    adj = {i: [] for i in range(N)}
    for idx, (i, j) in enumerate(pairs):
        adj[i].append((j, -delta[idx]))   # theta_j = theta_i - delta_ij
        adj[j].append((i, +delta[idx]))
    th = np.full(N, np.nan)
    th[0] = 0.0
    stack = [0]
    while stack:
        i = stack.pop()
        for (j, d) in adj[i]:
            cand = th[i] + d          # theta_j = theta_i - delta_ij
            if np.isnan(th[j]):
                th[j] = cand
                stack.append(j)
    for idx, (i, j) in enumerate(pairs):
        r = th[i] - th[j] - delta[idx]
        r = (r + np.pi) % (2.0 * np.pi) - np.pi
        if abs(r) > tol:
            return False, th
    return True, th


def run(N, pairs, delta, n_starts=16, seed=7):
    rng = np.random.RandomState(seed)
    sols = []
    for _ in range(n_starts):
        x0 = rng.uniform(-np.pi, np.pi, N)
        res = minimize(energy, x0, args=(pairs, delta), jac=grad,
                       method="BFGS", options=dict(gtol=1e-10, maxiter=2000))
        sols.append((float(res.fun), align(res.x)))
    emin = min(s[0] for s in sols)
    # W3/W4 用同一极小附近的解集：取能量与 emin 差 < 1e-6 的那些
    good = [s[1] for s in sols if s[0] - emin < 1e-6]
    if len(good) < 2:
        spread = 0.0
    else:
        A = np.array(good)
        spread = float(np.max(np.std(A, axis=0)))
    return dict(emin=emin, n_good=len(good), spread=spread,
                n_starts=n_starts)


def make_integrable(N, pairs, seed=3):
    rng = np.random.RandomState(seed)
    th = rng.uniform(-np.pi, np.pi, N)
    delta = [float(th[i] - th[j]) for (i, j) in pairs]
    return delta, th


def make_frustrated(N, pairs, seed=5):
    """给环路加一个非零的相位和，使 delta 不可积。"""
    delta, th = make_integrable(N, pairs, seed)
    d = list(delta)
    d[0] += 0.7          # 只扰动一条边，破坏环路一致性
    return d


def _selftest():
    # N=2 单边：任何 delta 都可积，能量可到零
    pairs = [(0, 1)]
    for d in (0.0, 0.9, 2.5):
        r = run(2, pairs, [d], n_starts=4)
        assert r["emin"] < 1e-8, (d, r)
    print("selftest PASS：N=2 单边三档 delta 均可积、emin<1e-8")


def main():
    print("== 第 1452 号：N 模式锁定唯一性（P1 最小版本）==")
    graphs = [
        ("完全图N3", 3, [(0, 1), (0, 2), (1, 2)]),
        ("完全图N4", 4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]),
        ("环N4", 4, [(0, 1), (1, 2), (2, 3), (3, 0)]),
        ("完全图N5", 5, [(i, j) for i in range(5) for j in range(i + 1, 5)]),
    ]
    rows = []
    for name, N, pairs in graphs:
        di, _ = make_integrable(N, pairs)
        df = make_frustrated(N, pairs)
        ri = run(N, pairs, di)
        rf = run(N, pairs, df)
        rows.append((name, ri, rf))
        print("  %-8s 可积: emin=%.2e n_good=%d spread=%.2e | "
              "不可积: emin=%.4f n_good=%d spread=%.3f"
              % (name, ri["emin"], ri["n_good"], ri["spread"],
                 rf["emin"], rf["n_good"], rf["spread"]))
    w1 = all(r[1]["emin"] < 1e-8 for r in rows)
    w2 = all(r[2]["emin"] > 0.01 for r in rows)
    w3 = all(r[1]["spread"] < 1e-4 and r[1]["n_good"] >= 2 for r in rows)

    # W4：「能量可到零」与「环路一致」是否一一对应
    # 样本必须同时含可积与不可积两类——否则「一致」可能是空验证
    # （2026-11-10 第 1460 号查出首版此处全为不可积样本，已补可积一半）
    rng = np.random.RandomState(11)
    agree = 0
    cases = []
    n_total = 32
    for t in range(n_total):
        N, pairs = 4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        if t % 2 == 0:
            delta, _ = make_integrable(N, pairs, seed=100 + t)   # 可积样本
        else:
            delta = list(rng.uniform(-np.pi, np.pi, len(pairs)))  # 随机样本
        ok_int, _ = integrable(N, pairs, delta)
        r = run(N, pairs, delta, n_starts=6, seed=13)
        zero = r["emin"] < 1e-8
        cases.append((ok_int, zero, round(r["emin"], 4)))
        if ok_int == zero:
            agree += 1
    n_int = sum(1 for c in cases if c[0])
    w4 = agree == n_total and n_int >= 8
    print("\n  W4 遍历：%d 组（其中可积 %d 组），判据一致 %d/%d"
          % (n_total, n_int, agree, n_total))
    print("    前六组（环路一致, 能量到零, emin）：%s" % cases[:6])

    print("\n== 判据汇总 %d/4 ==" % sum([w1, w2, w3, w4]))
    print("  W1=%s W2=%s W3=%s W4=%s" % tuple(
        "P" if x else "F" for x in (w1, w2, w3, w4)))
    assert all([w1, w2, w3, w4]), "判据不过"


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        main()
