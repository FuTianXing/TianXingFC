r"""第 1445 号：公理 4 哈密顿量的相位结构——整体平移是精确对称性。

上游：源文档《元相子几何动力学——束缚振荡修订整合版》§232 的哈密顿量
      H = sum_i (hbar t_P/2) d theta_i^2 - sum_{i<j} hbar K_ij cos(theta_j-theta_i)
          - H_异类 + H_束缚
      同类耦合 cos(theta_j-theta_i)、异类耦合 cos(theta_p^a-theta_p^b)、
      束缚项 V_rep(|z_i - z_{i±1}|) 不含相位——相位只以差出现。
      §808 原文「H 只依赖相位与相位差」，§805 把 U(1) 整体相位列为诺特对称性。

本脚本检验这个结构在格点模型上的三条后果（截断傅里叶基，每站 m_i）：
  U1 整体平移是对称性：[N_total, H] = 0
  U2 单站相位不是好量子数：[N_i, H] != 0
  U3 相对相位差是动力学量：[N_i - N_j, H] != 0
  U4 拓扑无关：两站链与三站环给出同向结论

--selftest：M=1 手算（4 站维度小，判据方向对表）。
"""
import sys

import numpy as np


def build(M, n_sites=2, ring=False, K=1.0):
    basis = []
    for m in np.ndindex(*([2 * M + 1] * n_sites)):
        basis.append(tuple(int(x) - M for x in m))
    idx = {b: i for i, b in enumerate(basis)}
    dim = len(basis)
    H = np.zeros((dim, dim))
    for i, b in enumerate(basis):
        H[i, i] = 0.5 * sum(x * x for x in b)      # 动能 m_i^2/2
    pairs = [(i, i + 1) for i in range(n_sites - 1)]
    if ring and n_sites > 2:
        pairs.append((n_sites - 1, 0))
    for s, (i, j) in enumerate(pairs):
        for n, b in enumerate(basis):
            for sign in (1, -1):
                t = list(b)
                t[i] -= sign
                t[j] += sign
                tt = tuple(t)
                if tt in idx:
                    H[idx[tt], n] += -0.5 * K
    N = [np.diag([float(b[i]) for b in basis]) for i in range(n_sites)]
    return H, N, dim


def frob(X):
    return float(np.sqrt(np.sum(np.abs(X) ** 2)))


def comm(A, B):
    return A @ B - B @ A


def check(M, n_sites=2, ring=False):
    H, N, dim = build(M, n_sites, ring)
    Ntot = sum(N)
    Ndiff = N[0] - N[1] if n_sites > 1 else None
    return dict(M=M, n=n_sites, ring=ring, dim=dim,
                U1=frob(comm(Ntot, H)),
                U2=frob(comm(N[0], H)),
                U3=frob(comm(Ndiff, H)) if Ndiff is not None else None)


def _selftest():
    r = check(1, 2, False)
    assert r["U1"] < 1e-12, r
    assert r["U2"] > 1e-3, r
    assert r["U3"] > 1e-3, r
    print("selftest PASS：U1=%.1e U2=%.3f U3=%.3f（M=1 两站）"
          % (r["U1"], r["U2"], r["U3"]))


def main():
    print("== 第 1445 号：公理 4 哈密顿量的相位结构 ==")
    rows = []
    for M, n, ring in ((2, 2, False), (3, 2, False), (2, 3, True), (3, 3, True)):
        r = check(M, n, ring)
        rows.append(r)
        print("  M=%d %d站%s dim=%4d U1=%.1e U2=%.4f U3=%.4f"
              % (r["M"], r["n"], "环" if r["ring"] else "链", r["dim"],
                 r["U1"], r["U2"], r["U3"]))
    ok1 = all(r["U1"] < 1e-12 for r in rows)
    ok2 = all(r["U2"] > 1e-3 for r in rows)
    ok3 = all(r["U3"] > 1e-3 for r in rows)
    ok4 = ok1 and ok2 and ok3
    print("\n== 判据汇总 %d/4 ==" % sum([ok1, ok2, ok3, ok4]))
    print("  U1=%s U2=%s U3=%s U4=%s" % tuple(
        "P" if x else "F" for x in (ok1, ok2, ok3, ok4)))
    assert all([ok1, ok2, ok3, ok4]), "判据不过"


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        main()
