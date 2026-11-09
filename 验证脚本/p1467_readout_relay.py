r"""第 1467 号：读数算子的接力学构造——P_snap 的动力学历出（一步）。

上游：第 1427 号的 P_snap 是「目标像空间」（指定），§五 声明「从 H_int 导出」
      是薄弱处；第 1452/1460 号补齐了 P1 的唯一性与稳定性。
      本轮补中间一步：快照是局域的，比较两次快照必须经过**接力**，
      而接力传递的是相位差。

读数模型（两站 + 单程接力）：
    站 1 相位 theta_1，站 2 相位 theta_2，信号从 1 传到 2 用时 tau，
    读数 Delta = theta_1 - theta_2 - omega * tau   (mod 2pi)

判据：
  R1 整体平移不可读：theta_i -> theta_i + alpha 时 Delta 不变
  R2 单站平移可读：theta_1 -> theta_1 + beta 时 Delta 改变 beta
  R3 传播相位可标定：tau -> tau + dtau 时 Delta 改变 omega*dtau（线性、可算）
  R4 对照：单站读数 R1 = theta_1 在整体平移下改变（说明「读单站」不是 R1）
  R5 读数（不作门）：往返接力的累积相位 = -omega*(tau12+tau21)，
      对称传播时不为零但可标定；不对称时不可由单程标定抵消。

--selftest：解析值对表（Delta 对 alpha/beta/tau 的线性响应）。
"""
import sys

import numpy as np

OMEGA = 1.3


def delta_read(theta1, theta2, tau):
    """单程接力读数（模 2pi）。"""
    return (theta1 - theta2 - OMEGA * tau) % (2.0 * np.pi)


def wrap(x):
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def _selftest():
    t1, t2, tau = 0.7, -0.4, 0.35
    d0 = delta_read(t1, t2, tau)
    assert abs(wrap(delta_read(t1 + 1.1, t2 + 1.1, tau) - d0)) < 1e-12
    assert abs(wrap(delta_read(t1 + 0.3, t2, tau) - d0) - 0.3) < 1e-12
    assert abs(wrap(delta_read(t1, t2, tau + 0.2) - d0) + OMEGA * 0.2) < 1e-12
    print("selftest PASS：整体平移不变、单站平移 +0.3、传播相位 -omega*0.2")


def main():
    print("== 第 1467 号：读数算子的接力学构造 ==")
    rng = np.random.RandomState(5)
    r1, r2, r3 = [], [], []
    for _ in range(200):
        t1, t2 = rng.uniform(-np.pi, np.pi, 2)
        tau = rng.uniform(0.0, 2.0)
        alpha = rng.uniform(-3.0, 3.0)
        beta = rng.uniform(-1.0, 1.0)
        dtau = rng.uniform(-0.5, 0.5)
        d0 = delta_read(t1, t2, tau)
        r1.append(abs(wrap(delta_read(t1 + alpha, t2 + alpha, tau) - d0)))
        r2.append(abs(wrap(delta_read(t1 + beta, t2, tau) - d0) - beta))
        r3.append(abs(wrap(delta_read(t1, t2, tau + dtau) - d0) + OMEGA * dtau))
    R1 = max(r1)
    R2 = max(r2)
    R3 = max(r3)
    print("  R1 整体平移不变：max|dev| = %.1e（门 1e-12）" % R1)
    print("  R2 单站平移响应：max|dev - beta| = %.1e（门 1e-12）" % R2)
    print("  R3 传播相位响应：max|dev + omega*dtau| = %.1e（门 1e-12）" % R3)
    # R4 对照：单站读数在整体平移下改变
    t1, alpha = 0.4, 1.0
    R4 = abs(wrap((t1 + alpha) - t1) - alpha)
    print("  R4 对照（单站读数整体平移下改变 alpha）：dev = %.1e" % R4)
    # R5 读数：往返累积只依赖总传播时间，不依赖两程的分配
    trip_sym = wrap(delta_read(0.0, 0.0, 0.35) + delta_read(0.0, 0.0, 0.35))
    trip_asym = wrap(delta_read(0.0, 0.0, 0.25) + delta_read(0.0, 0.0, 0.45))
    trip_other = wrap(delta_read(0.0, 0.0, 0.30) + delta_read(0.0, 0.0, 0.50))
    print("  R5 往返累积：对称(0.35,0.35)=%.6f 不对称(0.25,0.45)=%.6f "
          "另一和(0.30,0.50)=%.6f" % (trip_sym, trip_asym, trip_other))
    print("     和相同（0.70）时两者一致 => 单向不对称不可由往返接力测出；"
          "和变到 0.80 时累积改变 %.6f" % wrap(trip_other - trip_sym))

    ok1 = R1 < 1e-12
    ok2 = R2 < 1e-12
    ok3 = R3 < 1e-12
    ok4 = abs(R4) < 1e-12
    print("\n== 判据汇总 %d/4 ==" % sum([ok1, ok2, ok3, ok4]))
    print("  R1=%s R2=%s R3=%s R4=%s" % tuple(
        "P" if x else "F" for x in (ok1, ok2, ok3, ok4)))
    assert all([ok1, ok2, ok3, ok4]), "判据不过"


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        main()
