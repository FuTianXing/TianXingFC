r"""第 1473 号：再生中继的累加读数——1469 号「全局同步不可能」的修正。

上游：第 1469 号把「再生式（每站用本地相位重发）」与「透明式」对比，得出
      「再生中继使全局同步物理上不可能」。本轮检查这个对比是否公平：
      ``relay_regen`` 只取**最后一跳**的一次读数，``relay_trans`` 取**整链**累积
      ——两者比的其实是「单次读数 vs 累积读数」，不是「再生 vs 透明」。

本轮的模型：再生中继下观测者记录**每一跳**的读数并相加。

    每跳读数  Delta_k = theta_k - theta_{k+1} - omega*tau_k
    累加      sum_k Delta_k = theta_0 - theta_{N-1} - omega*sum_k tau_k
    透明式    theta_0 - theta_{N-1} - omega*sum_k tau_k

两者是同一个表达式——累加后再生与透明不可区分。

判据：
  N1 再生累加读数 = 透明读数（恒等，多档 N 与随机参数）
  N2 单次（最后一跳）读数 != 累加读数（N > 2）
  N3 时间补偿可重建同一时刻的差：measured + omega*sum(tau) = theta_0(t) - theta_{N-1}(t)
  N4 N3 对任意链长成立（N=2,3,5,8）

--selftest：N=2 时累加与单次相同（只有一跳）。
"""
import sys

import numpy as np

OMEGA = 1.3


def wrap(x):
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def regen_sum(theta, tau):
    """再生中继：每跳读数相加。"""
    s = 0.0
    for k in range(len(tau)):
        s += theta[k] - theta[k + 1] - OMEGA * tau[k]
    return s % (2.0 * np.pi)


def regen_single(theta, tau):
    """再生中继：只取最后一跳的一次读数。"""
    k = len(tau) - 1
    return (theta[k] - theta[k + 1] - OMEGA * tau[k]) % (2.0 * np.pi)


def trans(theta, tau):
    """透明中继：首站相位一路携带到底。"""
    return (theta[0] - theta[-1] - OMEGA * float(np.sum(tau))) % (2.0 * np.pi)


def same_time_diff(theta, tau):
    """同一时刻（t0）两端的相位差，作为重建目标。"""
    return (theta[0] - theta[-1]) % (2.0 * np.pi)


def _selftest():
    th = np.array([0.4, -0.2])
    tau = np.array([0.35])
    assert abs(wrap(regen_sum(th, tau) - regen_single(th, tau))) < 1e-12
    assert abs(wrap(regen_sum(th, tau) - trans(th, tau))) < 1e-12
    print("selftest PASS：N=2 时累加 = 单次 = 透明")


def main():
    print("== 第 1473 号：再生中继的累加读数 ==")
    rng = np.random.RandomState(17)
    n1, n2, n3, n4 = [], [], [], []
    for N in (2, 3, 5, 8):
        for _ in range(50):
            theta = rng.uniform(-np.pi, np.pi, N)
            tau = rng.uniform(0.05, 0.5, N - 1)
            a = regen_sum(theta, tau)
            b = trans(theta, tau)
            n1.append(abs(wrap(a - b)))
            if N > 2:
                n2.append(abs(wrap(regen_single(theta, tau) - a)))
            # 时间补偿：measured + omega*sum(tau) 应等于同一时刻的差
            rebuilt = wrap(a + OMEGA * float(np.sum(tau)))
            target = same_time_diff(theta, tau)
            n3.append(abs(wrap(rebuilt - target)))
            if N > 2:
                n4.append(abs(wrap(rebuilt - target)))
    N1 = max(n1)
    # N2 不能用 min：个别随机参数下最后一跳恰好接近累加（前置各跳之和碰巧≈0）
    n2_frac = sum(1 for x in n2 if x > 0.1) / len(n2) if n2 else 0.0
    N2 = min(n2) if n2 else 0.0
    N3 = max(n3)
    N4 = max(n4) if n4 else 0.0
    print("  N1 再生累加 = 透明：max|dev| = %.1e（门 1e-12）" % N1)
    print("  N2 单次 != 累加：非零样本占比 %.1f%%（门 90%%），最小偏差 %.3f"
          % (100 * n2_frac, N2))
    print("  N3 时间补偿重建同一时刻差：max|dev| = %.1e（门 1e-12）" % N3)
    print("  N4 对 N>=3 同样成立：max|dev| = %.1e" % N4)
    ok = [N1 < 1e-12, n2_frac > 0.9, N3 < 1e-12, N4 < 1e-12]
    print("\n== 判据汇总 %d/4 ==" % sum(ok))
    print("  N1=%s N2=%s N3=%s N4=%s" % tuple("P" if x else "F" for x in ok))
    assert all(ok), "判据不过"


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        main()
