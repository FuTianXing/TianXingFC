r"""第 1460 号：复合体锁定的动力学稳定性——Hessian 即图 Laplacian。

上游：第 1452 号证明了锁定构型的存在与唯一（环路一致性，W1 至 W4 4/4），
      但没验它是不是稳定的极小。本轮补稳定性一侧。

解析：E(theta) = sum_{i<j} J_ij [1 - cos(theta_i - theta_j - delta_ij)] 的 Hessian

    H_ii =  sum_j J_ij cos(theta_i - theta_j - delta_ij)
    H_ij = -J_ij cos(theta_i - theta_j - delta_ij)

在可积锁定点（theta_i - theta_j = delta_ij，cos=1）处退化为带权图 Laplacian L。
故锁定刚度只依赖耦合图与强度，不依赖目标相位差本身。

判据：
  V1 可积锁定点处 H = 图 Laplacian（多个 delta 逐一验证，偏差 < 1e-12）
  V2 连通图：零空间维数 1（整体平移），次小本征值 lambda_2 > 0
  V3 不连通图：零空间维数 = 连通分量数
  V4 lambda_2 与耦合强度 J 成正比（J -> 2J 时 lambda_2 -> 2 lambda_2）
  V5 读数（不作门）：不可积 delta 的数值极小点处 Hessian 是否仍半正定（亚稳）

--selftest：N=2 单边 Hand 手算（H = J[[1,-1],[-1,1]]，本征值 0 与 2J）。
"""
import sys

import numpy as np
from scipy.optimize import minimize


def energy(theta, pairs, delta, J):
    e = 0.0
    for (i, j), d, Jij in zip(pairs, delta, J):
        e += Jij * (1.0 - np.cos(theta[i] - theta[j] - d))
    return float(e)


def grad(theta, pairs, delta, J):
    g = np.zeros_like(theta)
    for (i, j), d, Jij in zip(pairs, delta, J):
        s = Jij * np.sin(theta[i] - theta[j] - d)
        g[i] += s
        g[j] -= s
    return g


def hessian(theta, N, pairs, delta, J):
    H = np.zeros((N, N))
    for (i, j), d, Jij in zip(pairs, delta, J):
        c = Jij * np.cos(theta[i] - theta[j] - d)
        H[i, i] += c
        H[j, j] += c
        H[i, j] -= c
        H[j, i] -= c
    return H


def laplacian(N, pairs, J):
    L = np.zeros((N, N))
    for (i, j), Jij in zip(pairs, J):
        L[i, i] += Jij
        L[j, j] += Jij
        L[i, j] -= Jij
        L[j, i] -= Jij
    return L


def integrable_theta(N, pairs, delta):
    """可积 delta 的锁定构型（BFS 传播，约定 theta_i - theta_j = delta_ij）。

    支持不连通图：每个连通分量各从自己的第一个未访问站点起传播。
    """
    adj = {i: [] for i in range(N)}
    for idx, (i, j) in enumerate(pairs):
        adj[i].append((j, -delta[idx]))   # theta_j = theta_i - delta_ij
        adj[j].append((i, +delta[idx]))
    th = np.full(N, np.nan)
    for start in range(N):
        if not np.isnan(th[start]):
            continue
        th[start] = 0.0
        stack = [start]
        while stack:
            i = stack.pop()
            for (j, d) in adj[i]:
                if np.isnan(th[j]):
                    th[j] = th[i] + d
                    stack.append(j)
    return th


def spectrum(H):
    w = np.linalg.eigvalsh(H)
    return w


def null_dim(w, tol=1e-9):
    return int(np.sum(np.abs(w) < tol))


def _selftest():
    pairs, delta, J = [(0, 1)], [0.4], [1.0]
    th = integrable_theta(2, pairs, delta)
    H = hessian(th, 2, pairs, delta, J)
    w = spectrum(H)
    assert abs(w[0]) < 1e-12 and abs(w[1] - 2.0) < 1e-12, w
    print("selftest PASS：N=2 本征值 0 与 2J（%.2e, %.4f）" % (w[0], w[1]))


def main():
    print("== 第 1460 号：锁定稳定性（Hessian = 图 Laplacian）==")
    graphs = [
        ("完全图N3", 3, [(0, 1), (0, 2), (1, 2)]),
        ("环N4", 4, [(0, 1), (1, 2), (2, 3), (3, 0)]),
        ("链N4", 4, [(0, 1), (1, 2), (2, 3)]),
        ("不连通2+2", 4, [(0, 1), (2, 3)]),
        ("完全图N5", 5, [(i, j) for i in range(5) for j in range(i + 1, 5)]),
    ]
    rng = np.random.RandomState(3)
    v1, v2, v3, rows = True, True, True, []
    for name, N, pairs in graphs:
        n_edges = len(pairs)
        for trial in range(3):
            # 用可积 delta（从随机 theta* 生成），锁定点才是真极小
            th_true = rng.uniform(-np.pi, np.pi, N)
            delta = [float(th_true[i] - th_true[j]) for (i, j) in pairs]
            J = [1.0] * n_edges
            th = integrable_theta(N, pairs, delta)
            H = hessian(th, N, pairs, delta, J)
            L = laplacian(N, pairs, J)
            dev = float(np.max(np.abs(H - L)))
            if dev > 1e-12:
                v1 = False
            w = spectrum(H)
            nd = null_dim(w)
        rows.append((name, w, nd))
        print("  %-9s 本征值 %s  零空间维数 %d"
              % (name, np.array2string(w, precision=3), nd))
    # V2 连通图零模 1；V3 不连通图零模 = 分量数
    conn = [r for r in rows if r[0] != "不连通2+2"]
    v2 = all(r[2] == 1 for r in conn)
    v3 = rows[-2][2] == 2 if rows[-2][0] == "不连通2+2" else False
    # V4 线性标度
    pairs = [(0, 1), (1, 2), (2, 0)]
    delta = list(rng.uniform(-np.pi, np.pi, 3))
    th = integrable_theta(3, pairs, delta)
    lam1 = spectrum(hessian(th, 3, pairs, delta, [1.0] * 3))
    lam2 = spectrum(hessian(th, 3, pairs, delta, [2.0] * 3))
    ratio = lam2[1] / lam1[1]
    v4 = abs(ratio - 2.0) < 1e-10

    # V5 读数：不可积 delta 的极小点 Hessian（三站环，自建 delta，不复用上面的）
    pairs3 = [(0, 1), (1, 2), (2, 0)]
    th3 = rng.uniform(-np.pi, np.pi, 3)
    d3 = [float(th3[i] - th3[j]) for (i, j) in pairs3]
    d_f = list(d3)
    d_f[0] += 0.7
    res = minimize(energy, rng.uniform(-np.pi, np.pi, 3),
                   args=(pairs3, d_f, [1.0] * 3), jac=grad, method="BFGS")
    w_f = spectrum(hessian(res.x, 3, pairs3, d_f, [1.0] * 3))
    print("  V5 不可积极小：E=%.4f 本征值 %s" % (res.fun, np.array2string(w_f, precision=3)))

    print("\n== 判据汇总 %d/4 ==" % sum([v1, v2, v3, v4]))
    print("  V1=%s V2=%s V3=%s V4=%s" % tuple(
        "P" if x else "F" for x in (v1, v2, v3, v4)))
    print("  lambda_2 标度比 %.6f（应 2）" % ratio)
    assert all([v1, v2, v3, v4]), "判据不过"


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        main()
