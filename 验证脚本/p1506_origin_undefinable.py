r"""第 1506 号：原点不可定的显式对应——格点均匀与相位无零刻度是同型论证。

上游：第 1505 号核读源文档 §7，把「语义缺口」重新定位为「缺『格点均匀 ⟹ 原点不可定』
      这一步的显式对应」。本轮把这一步做成判据。

论证的两个扇区：

    相位扇区（第 1445 号已判据化）      位置扇区（本轮）
    群：U(1)，theta_i -> theta_i + a     Z_N，theta_i -> theta_{i+1}
    不变性：H 只依赖 theta_i - theta_j   H 只依赖 theta_{i+1} - theta_i
    结论：绝对相位不是动力学量          绝对位置不是动力学量
    可读量：相位差                        格点间距

位置扇区的一步要单独证明：**「原点」不能在平移不变的代数里被构造出来**。形式化：设位置
权重向量 x（局域量 e_i 的线性组合 X = sum x_i e_i），若 X 在格点重标记下不变，则 x 必须是
常数向量——即 X 与 e_i 的具体取值无关，只是总量。故「哪一个点是原点」不产生任何可区分的
可观测后果，原点只能由约定给出。

判据（四条）：
  V1 相位扇区 U(1)：H(theta + a) = H(theta)（8 档 a）
  V2 位置扇区 Z_N：H(roll(theta,k)) = H(theta)（k = 0..N-1 全档）
  V3 局域量在两群下行为不同：e_i 在 U(1) 下不变、在 Z_N 下协变（循环移位）
  V4 T-不变子空间维数为 1 且基向量为常数——非平凡位置原点不可构造

V4 是本轮的主判据：它把「原点不可定」从语义陈述变成一条线性代数事实（置换矩阵 1-本征空间
只含常数向量），这是 1505 号点名缺的那一步。

--selftest：N=6 时能量在 U(1) 与 Z_6 下都不变；T-不变子空间维数为 1。
"""
import sys

import numpy as np

N = 6
DELTA = 0.3


def energy(theta, delta=DELTA):
    """H = sum_i [1 - cos(theta_{i+1} - theta_i - delta)]，周期边界。"""
    return float(np.sum(1.0 - np.cos(np.roll(theta, -1) - theta - delta)))


def local_energy(theta, delta=DELTA):
    """局域能量密度 e_i。"""
    return 1.0 - np.cos(np.roll(theta, -1) - theta - delta)


def shift_perm(n=N):
    """格点重标记算符：theta_i -> theta_{i+1}，即 theta -> roll(theta, -1)。"""
    P = np.zeros((n, n))
    for i in range(n):
        P[i, (i + 1) % n] = 1.0
    return P


def inv_subspace_dim(P, tol=1e-12):
    """T-不变子空间（P 的本征值 1 的本征空间）的维数与基。"""
    w, v = np.linalg.eigh(P + P.T)          # 对称化只为取实基
    # 直接用 SVD 求 (P - I) 的零空间更稳
    M = P - np.eye(P.shape[0])
    u, s, vt = np.linalg.svd(M)
    null_dim = int(np.sum(s < tol))
    basis = vt[-null_dim:] if null_dim else np.zeros((0, P.shape[1]))
    return null_dim, basis


def _selftest():
    rng = np.random.RandomState(7)
    th = rng.uniform(-np.pi, np.pi, N)
    assert abs(energy(th + 0.7) - energy(th)) < 1e-12
    assert abs(energy(np.roll(th, 3)) - energy(th)) < 1e-12
    P = shift_perm()
    d, b = inv_subspace_dim(P)
    assert d == 1, "selftest：T-不变子空间应为 1 维"
    assert np.std(b[0]) < 1e-12, "selftest：基向量应为常数"
    print("selftest PASS：U(1) 与 Z_6 下能量不变；T-不变子空间 1 维且为常数向量")


def main():
    print("== 第 1506 号：原点不可定的显式对应 ==")
    rng = np.random.RandomState(11)
    thetas = [rng.uniform(-np.pi, np.pi, N) for _ in range(5)]

    # V1 相位扇区 U(1)
    e1 = 0.0
    for th in thetas:
        h0 = energy(th)
        for a in (0.1, 0.5, 1.0, 2.0, np.pi, -0.7, 3.9, 6.1):
            e1 = max(e1, abs(energy(th + a) - h0))
    print("  V1 相位扇区 U(1)：5 组乘 8 档 a 的 max|dH| = %.2e（门 1e-12）" % e1)

    # V2 位置扇区 Z_N
    e2 = 0.0
    for th in thetas:
        h0 = energy(th)
        for k in range(N):
            e2 = max(e2, abs(energy(np.roll(th, k)) - h0))
    print("  V2 位置扇区 Z_6：5 组乘 k=0..5 的 max|dH| = %.2e（门 1e-12）" % e2)

    # V3 局域量在两群下行为不同
    e3a, e3b = 0.0, 0.0
    for th in thetas:
        e0 = local_energy(th)
        for a in (0.3, 1.1, 2.7):
            e3a = max(e3a, float(np.max(np.abs(local_energy(th + a) - e0))))
        for k in range(N):
            e3b = max(e3b, float(np.max(np.abs(local_energy(np.roll(th, k))
                                              - np.roll(e0, k)))))
    print("  V3 局域量 e_i：U(1) 下 max|de| = %.2e（门 1e-12）；"
          "Z_6 下 max|e_i(T^k theta) - e_{i+k}(theta)| = %.2e（门 1e-12）" % (e3a, e3b))

    # V4 T-不变子空间
    P = shift_perm()
    d, basis = inv_subspace_dim(P)
    spread = float(np.std(basis[0] / np.abs(basis[0]).max())) if d == 1 else 1.0
    print("  V4 T-不变子空间：维数 %d（门 =1）；基向量相对散布 %.2e（门 1e-12）——"
          "非平凡位置权重不可构造" % (d, spread))

    ok = [
        e1 < 1e-12,
        e2 < 1e-12,
        e3a < 1e-12 and e3b < 1e-12,
        d == 1 and spread < 1e-12,
    ]
    print("\n== 判据汇总 %d/4 ==" % sum(ok))
    print("  V1=%s V2=%s V3=%s V4=%s" % tuple("P" if x else "F" for x in ok))
    assert all(ok), "判据不过"


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        main()
