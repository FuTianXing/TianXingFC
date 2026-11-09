r"""第 1429 号：写入选算符的外部相位与内部相对相位——单站 f 与差分 f 的代数分工。

上游：第 1427 号（快照投影的目标像空间，整体平移入核）；记录机制 §2.2 原式
      H_int = g f(theta) (a^dag c + a c^dag)，f = exp[-(1-cos theta)/(2w^2)]，
      其中 theta 是**单站**指针相位。

问题：上一轮报告曾判断「单站 f 会立刻推翻 L4」，本轮检验这个判断。
判据（三条代数恒等式）：
  T1 单站写入选对内部整体平移敏感：[N1+N2, cos(theta1)] != 0
  T2 差分写入选对内部整体平移不变：[N1+N2, cos(theta1-theta2)] = 0
  T3 差分写入选对相对平移敏感：[N1-N2, cos(theta1-theta2)] != 0
  T4 截断稳定：T2 的零在 M=4/6/8/10 四档精确成立（内部移位不改变 m+n）。

装置：相位空间 T^2 的截断傅里叶基 |m,n>，N_i 对角（本征值 m、n），
      cos(theta1) 连接 (m,n)->(m+1,n) 与 (m-1,n)，
      cos(theta1-theta2) 连接 (m,n)->(m+1,n-1) 与 (m-1,n+1)。
"""
import sys

import numpy as np


def build(M):
    basis = [(m, n) for m in range(-M, M + 1) for n in range(-M, M + 1)]
    dim = len(basis)
    idx = {b: i for i, b in enumerate(basis)}
    N1 = np.zeros((dim, dim))
    N2 = np.zeros((dim, dim))
    for i, (m, n) in enumerate(basis):
        N1[i, i] = m
        N2[i, i] = n

    def shift_op(dm, dn):
        """cos of a phase combination: 0.5*(|m+dm,n+dn><m,n| + |m-dm,n-dn><m,n|)."""
        A = np.zeros((dim, dim))
        for i, (m, n) in enumerate(basis):
            j = idx.get((m + dm, n + dn))
            k = idx.get((m - dm, n - dn))
            if j is not None:
                A[j, i] += 0.5
            if k is not None:
                A[k, i] += 0.5
        return A

    cos1 = shift_op(1, 0)
    cos12 = shift_op(1, -1)
    return dict(basis=basis, N1=N1, N2=N2, cos1=cos1, cos12=cos12, dim=dim)


def comm(A, B):
    return A @ B - B @ A


def frob(X):
    return float(np.sqrt(np.sum(np.abs(X) ** 2)))


def check(M):
    g = build(M)
    Nin = g["N1"] + g["N2"]
    Nrel = g["N1"] - g["N2"]
    T1 = frob(comm(Nin, g["cos1"]))
    T2 = frob(comm(Nin, g["cos12"]))
    T3 = frob(comm(Nrel, g["cos12"]))
    return dict(M=M, T1=T1, T2=T2, T3=T3, dim=g["dim"])


def _selftest():
    r = check(2)
    # 解析值：cos1 的移位使 m 变 1，对易子模方 = sum 0.25*(1)^2 每对 -> 解析 = 0.5*sqrt(内部配对数*2)
    assert r["T1"] > 0.5, r
    assert r["T2"] < 1e-12, r
    assert r["T3"] > 0.5, r
    print("selftest PASS：T1=%.3f T2=%.1e T3=%.3f（M=2）"
          % (r["T1"], r["T2"], r["T3"]))


def main():
    print("== 第 1429 号：写入选算符的外部相位与内部相对相位 ==")
    rows = []
    for M in (4, 6, 8, 10):
        r = check(M)
        rows.append(r)
        print("  M=%2d dim=%3d  T1=%.4f  T2=%.1e  T3=%.4f"
              % (r["M"], r["dim"], r["T1"], r["T2"], r["T3"]))
    ok1 = all(r["T1"] > 0.5 for r in rows)
    ok2 = all(r["T2"] < 1e-12 for r in rows)
    ok3 = all(r["T3"] > 0.5 for r in rows)
    ok4 = ok2  # 截断稳定即 T2 四档全零
    print("\n== 判据汇总 %d/4 ==" % sum([ok1, ok2, ok3, ok4]))
    print("  T1=%s T2=%s T3=%s T4=%s" % tuple(
        "P" if x else "F" for x in (ok1, ok2, ok3, ok4)))
    assert all([ok1, ok2, ok3, ok4]), "判据不过"


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        main()
