r"""第 1494 号：复合体构成规则的三维推广——环路一致性、Laplacian 稳定性与余维数随体积增长。

上游：第 1452 号把组装规则形式化为「耦合锁定相位差」E = sum J[1-cos(theta_i-theta_j-delta_ij)]，
      给出「零能组装当且仅当 delta 在每条基本环路上和为零（模 2*pi）」；第 1460 号给出
      锁定点的 Hessian 即带权图 Laplacian。两轮都只到 N <= 5 的抽象图。

本轮把它放到三维立方格上，坐标取自体系的实际几何（最近邻、周期边界）。

判据（五条）：
  H1 三维可积 delta 的锁定构型存在且唯一（模整体平移）：从源 theta 生成 delta，
     用 BFS 重建，重建值与源值之差的所有分量相等
  H2 锁定点 Hessian = J * 图 Laplacian（三维立方格，L=2,3,4）
  H3 Laplacian 谱对上解析式 lambda = 6 - 2cos(kx) - 2cos(ky) - 2cos(kz)，
     k 取 2*pi*n/L（周期边界），零模数为 1
  H4 最软非零模 lambda_2 按 L^-2 标度：lambda_2 * L^2 -> 2*pi^2（连续极限）
  H5 余维数 = E - V + 1 = 2L^3 + 1 随体积增长；随机 delta 的不可积率为 100%

H5 是本轮的主结论：可积 delta 构成 R^E 的一个 (V-1) 维子空间，故「随机局域相位差
在热力学极限下几乎必然不可积」不是概率大，是**测度零**——余维数随体积线性增长。

--selftest：L=2 的立方格 V=8、E=24、余维 17；解析谱与构造的 Laplacian 对角一致。
"""
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def cubic(L):
    """周期立方格：返回 V 与边列表。E = 3L^3（每个方向 L^3 条边）。"""
    def idx(x, y, z):
        return (x % L) * L * L + (y % L) * L + (z % L)

    edges = []
    for x in range(L):
        for y in range(L):
            for z in range(L):
                i = idx(x, y, z)
                edges.append((i, idx(x + 1, y, z)))
                edges.append((i, idx(x, y + 1, z)))
                edges.append((i, idx(x, y, z + 1)))
    return L ** 3, edges


def graph_laplacian(V, edges, J=1.0):
    A = np.zeros((V, V))
    for (i, j) in edges:
        A[i, i] += J
        A[j, j] += J
        A[i, j] -= J
        A[j, i] -= J
    return A


def reconstruct(V, edges, delta, tol=1e-9):
    """从 delta_ij = theta_i - theta_j 用 BFS 重建 theta，并检查环路一致性。"""
    adj = {i: [] for i in range(V)}
    for k, (i, j) in enumerate(edges):
        adj[i].append((j, -delta[k]))
        adj[j].append((i, +delta[k]))
    th = np.full(V, np.nan)
    th[0] = 0.0
    stack = [0]
    while stack:
        i = stack.pop()
        for (j, d) in adj[i]:
            if np.isnan(th[j]):
                th[j] = th[i] + d
                stack.append(j)
    ok = True
    for k, (i, j) in enumerate(edges):
        r = th[i] - th[j] - delta[k]
        r = (r + np.pi) % (2.0 * np.pi) - np.pi
        if abs(r) > tol:
            ok = False
    return ok, th


def hessian_numeric(V, edges, delta, theta, J=1.0):
    """锁定点处的数值 Hessian：E = sum J[1-cos(theta_i - theta_j - delta)]。"""
    Hm = np.zeros((V, V))
    for k, (i, j) in enumerate(edges):
        ph = theta[i] - theta[j] - delta[k]
        c = J * np.cos(ph)
        Hm[i, i] += c
        Hm[j, j] += c
        Hm[i, j] -= c
        Hm[j, i] -= c
    return Hm


def spectrum_analytic(L):
    ks = 2.0 * np.pi * np.arange(L) / L
    out = []
    for a in ks:
        for b in ks:
            for c in ks:
                out.append(6.0 - 2.0 * np.cos(a) - 2.0 * np.cos(b) - 2.0 * np.cos(c))
    return np.sort(np.array(out))


def _selftest():
    V, E = cubic(2)
    assert V == 8 and len(E) == 24
    assert len(E) - V + 1 == 17
    Lm = graph_laplacian(V, E)
    num = np.sort(np.linalg.eigvalsh(Lm))
    ana = spectrum_analytic(2)
    assert np.max(np.abs(num - ana)) < 1e-12
    print("selftest PASS：L=2 给 V=8、E=24、余维 17；谱对上解析式")


def main():
    print("== 第 1494 号：复合体构成规则的三维推广 ==")

    # H1 可积 delta 的锁定构型唯一
    rng = np.random.RandomState(41)
    e1 = 0.0
    for L in (2, 3, 4):
        V, edges = cubic(L)
        for _ in range(6):
            src = rng.uniform(-np.pi, np.pi, V)
            delta = np.array([src[i] - src[j] for (i, j) in edges])
            ok, th = reconstruct(V, edges, delta)
            assert ok, "可积 delta 被判不可积"
            diff = (th - src + np.pi) % (2.0 * np.pi) - np.pi
            e1 = max(e1, float(np.max(np.abs(diff - diff[0]))))
    print("  H1 三维可积 delta 的锁定构型唯一（模平移）：18 组 max 散布 = %.2e（门 1e-9）" % e1)

    # H2 Hessian = J * Laplacian
    e2 = 0.0
    for L in (2, 3, 4):
        V, edges = cubic(L)
        src = rng.uniform(-np.pi, np.pi, V)
        delta = np.array([src[i] - src[j] for (i, j) in edges])
        Hn = hessian_numeric(V, edges, delta, src)
        Hl = graph_laplacian(V, edges)
        e2 = max(e2, float(np.max(np.abs(Hn - Hl))))
    print("  H2 锁定点 Hessian = J*Laplacian：L=2,3,4 的 max|dev| = %.2e（门 1e-13）" % e2)

    # H3 谱对上解析式，零模 1
    e3, nzero = 0.0, []
    for L in (2, 3, 4):
        V, edges = cubic(L)
        num = np.sort(np.linalg.eigvalsh(graph_laplacian(V, edges)))
        ana = spectrum_analytic(L)
        e3 = max(e3, float(np.max(np.abs(num - ana))))
        nzero.append(int(np.sum(np.abs(num) < 1e-10)))
    print("  H3 Laplacian 谱 = 6-2cos(kx)-2cos(ky)-2cos(kz)：max|dev| = %.2e（门 1e-12）；"
          "零模数 %s（应全为 1）" % (e3, nzero))

    # H4 lambda_2 按 L^-2 标度：lambda_2 = 2 - 2cos(2*pi/L) -> 4*pi^2/L^2
    rows = []
    for L in (4, 6, 8):
        V, edges = cubic(L)
        Lm = sp.csr_matrix(graph_laplacian(V, edges))
        vals = spla.eigsh(Lm, k=2, which="SM", return_eigenvectors=False)
        vals = np.sort(vals)
        lam2 = float(vals[1])
        rows.append((L, lam2, lam2 * L * L / (4.0 * np.pi ** 2)))
    print("  H4 lambda_2 按 L^-2 标度（归一取 4*pi^2）：" + "；".join(
        "L=%d lam2=%.5f 归一=%.4f" % (L, v, r) for (L, v, r) in rows)
        + "（门：单调增且 L=8 归一 > 0.90）")

    # H5 余维数与随机不可积率
    e5, n5 = 0.0, 0
    for L in (2, 3, 4, 5):
        V, edges = cubic(L)
        for _ in range(20):
            delta = rng.uniform(-np.pi, np.pi, len(edges))
            ok, _ = reconstruct(V, edges, delta)
            if not ok:
                n5 += 1
        # 余维数
        assert len(edges) - V + 1 == 2 * L ** 3 + 1
    tot = 20 * 4
    print("  H5 随机 delta 不可积率 %d/%d = %.0f%%（门 100%%）；余维数 E-V+1 = 2L^3+1 "
          "（L=2..5 给 %s）" % (n5, tot, 100.0 * n5 / tot,
                              [2 * L ** 3 + 1 for L in (2, 3, 4, 5)]))
    e5 = 1.0 - n5 / tot

    ok = [
        e1 < 1e-9,
        e2 < 1e-13,
        e3 < 1e-12 and all(n == 1 for n in nzero),
        rows[-1][2] > 0.90 and rows[0][2] < rows[1][2] < rows[2][2],
        e5 < 1e-12,
    ]
    print("\n== 判据汇总 %d/5 ==" % sum(ok))
    print("  H1=%s H2=%s H3=%s H4=%s H5=%s" % tuple("P" if x else "F" for x in ok))
    assert all(ok), "判据不过"


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        main()
