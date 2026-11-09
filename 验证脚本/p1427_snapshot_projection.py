r"""第 1427 号：快照抄写投影 P_snap 的显式构造与 C1/C2 代数检验（纸笔轮的可执行部分）。

装置：两个束缚模式的相位空间 T^2，截断傅里叶基 |m,n>（m,n in [-M,M]）。
P_snap 定义为「对整体平移群做群平均」的投影：
    P = (1/2pi) int_0^{2pi} d alpha  exp(i alpha (N1+N2))
在傅里叶基下等价于对角投影 P = diag(1 if m+n==0 else 0)，
即像空间 = 只依赖相对相位 theta1-theta2 的子空间。

判据（对应攻坚计划 §四的 C1/C2 与 P11 的 PB-5）：
  S1 幂等与群平均一致：P^2 = P，且数值群平均与对角投影逐位一致。
  S2 整体平移不可读（PB-5 第 3、4 条）：P U_alpha P = P，
     U_alpha = exp(i alpha (N1+N2))，对多档 alpha。
  S3 相对平移可读（PB-5 第 2 条）：P V_beta P != P，
     V_beta = exp(i beta (N1-N2))，对多档 beta。
  S4 单模式退化（C1）：冻结模式 2 后像空间维数为一，且相位零点平移不变。
  S5 像空间非平凡：像空间上 |N1-N2| 的最大值非零（排除零投影冒充 S2）。
  S0 反例检验（判据有鉴别力）：P 取恒等时 S2 应 FAIL，P 取零时 S4/S5 应 FAIL。

--selftest：M=2 手算值与解析秩对表。
"""
import sys

import numpy as np

NPASS = 64          # 群平均的 alpha 采样数
TOL = 1e-12


def build(M):
    """截断傅里叶基与对角算符。"""
    basis = [(m, n) for m in range(-M, M + 1) for n in range(-M, M + 1)]
    P = np.array([1.0 if m + n == 0 else 0.0 for (m, n) in basis])
    Nsum = np.array([m + n for (m, n) in basis], dtype=float)
    Ndif = np.array([m - n for (m, n) in basis], dtype=float)
    return basis, P, Nsum, Ndif


def group_average(Nsum, npass=NPASS):
    """数值群平均 (1/2pi) int exp(i alpha Nsum) d alpha，梯形求和。"""
    alphas = np.linspace(0.0, 2.0 * np.pi, npass, endpoint=False)
    acc = np.zeros_like(Nsum, dtype=complex)
    for a in alphas:
        acc += np.exp(1j * a * Nsum)
    return acc / npass


def check(M, verbose=False):
    basis, P, Nsum, Ndif = build(M)
    out = {}
    # S1 幂等与群平均一致
    out["S1_idem"] = float(np.max(np.abs(P * P - P)))
    avg = group_average(Nsum)
    out["S1_avg_dev"] = float(np.max(np.abs(avg - P)))
    # S2 整体平移不可读
    s2 = []
    for a in (0.1, 0.7, 1.9, np.pi, 2.7):
        U = np.exp(1j * a * Nsum)
        s2.append(float(np.max(np.abs(P * U * P - P))))
    out["S2_max"] = max(s2)
    # S3 相对平移可读
    s3 = []
    for b in (0.1, 0.7, 1.9):
        V = np.exp(1j * b * Ndif)
        s3.append(float(np.max(np.abs(P * V * P - P))))
    out["S3_min"] = min(s3)
    # S4 单模式退化：冻结 n=0 子空间
    sub = np.array([i for i, (m, n) in enumerate(basis) if n == 0])
    dim_img = int(np.sum(P[sub] > 0.5))
    # 相位零点平移在像上：像只有 m=0，U_alpha 给 exp(i alpha * 0)=1
    dev = 0.0
    for a in (0.3, 1.4):
        U = np.exp(1j * a * Nsum)[sub]
        dev = max(dev, float(np.max(np.abs(P[sub] * U - P[sub]))))
    out["S4_dim"] = dim_img
    out["S4_dev"] = dev
    # S5 像空间非平凡
    img = P > 0.5
    out["S5_ndif_max"] = float(np.max(np.abs(Ndif[img]))) if np.any(img) else 0.0
    out["dim"] = len(basis)
    out["rank"] = int(np.sum(img))
    if verbose:
        print("  M=%d dim=%d rank=%d" % (M, out["dim"], out["rank"]))
    return out


def _selftest():
    # M=2: 基 25 个，rank 应为 2M+1 = 5
    r = check(2)
    assert r["rank"] == 5, r["rank"]
    assert r["S1_idem"] == 0.0 and r["S1_avg_dev"] < TOL, r
    assert r["S2_max"] < TOL, r
    assert r["S3_min"] > 0.1, r
    assert r["S4_dim"] == 1 and r["S4_dev"] < TOL, r
    assert r["S5_ndif_max"] == 4.0, r["S5_ndif_max"]
    # S0 反例：P 取恒等，S2 必须 FAIL
    basis, P, Nsum, Ndif = build(2)
    one = np.ones_like(P)
    a = 0.7
    U = np.exp(1j * a * Nsum)
    assert float(np.max(np.abs(one * U * one - one))) > 0.1
    # S0 反例：P 取零，S4/S5 必须 FAIL
    zero = np.zeros_like(P)
    sub = np.array([i for i, (m, n) in enumerate(basis) if n == 0])
    assert int(np.sum(zero[sub] > 0.5)) == 0
    assert not np.any(zero > 0.5)
    print("selftest PASS：秩 5、幂等/群平均/整体平移/相对平移/单模式/非平凡六项"
          "与两条反例鉴别力")


def main():
    print("== 第 1427 号：快照抄写投影 P_snap 的代数检验 ==")
    rows = []
    for M in (4, 6, 8, 12):
        r = check(M, verbose=True)
        rows.append((M, r))
        print("  S1 幂等 %.1e 群平均偏差 %.1e" % (r["S1_idem"], r["S1_avg_dev"]))
        print("  S2 整体平移 max|PUP-P| %.1e（门 1e-12）" % r["S2_max"])
        print("  S3 相对平移 min|PVP-P| %.3f（门 0.1）" % r["S3_min"])
        print("  S4 单模式像维 %d 相位零点偏差 %.1e" % (r["S4_dim"], r["S4_dev"]))
        print("  S5 像上 |N1-N2| 最大 %.1f（应 = 2M = %d）" % (r["S5_ndif_max"], 2 * M))
    ok_s1 = all(r["S1_idem"] == 0.0 and r["S1_avg_dev"] < TOL for _, r in rows)
    ok_s2 = all(r["S2_max"] < TOL for _, r in rows)
    ok_s3 = all(r["S3_min"] > 0.1 for _, r in rows)
    ok_s4 = all(r["S4_dim"] == 1 and r["S4_dev"] < TOL for _, r in rows)
    ok_s5 = all(r["S5_ndif_max"] == 2.0 * M for M, r in rows)
    print("\n== 判据汇总 %d/5 ==" % sum([ok_s1, ok_s2, ok_s3, ok_s4, ok_s5]))
    print("  S1=%s S2=%s S3=%s S4=%s S5=%s" % tuple(
        "P" if x else "F" for x in (ok_s1, ok_s2, ok_s3, ok_s4, ok_s5)))
    assert all([ok_s1, ok_s2, ok_s3, ok_s4, ok_s5]), "判据不过，禁止读数"


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        main()
