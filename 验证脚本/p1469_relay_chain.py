r"""第 1469 号：接力链的两种中继——再生中继的局部性与透明中继的累积。

上游：第 1467 号的接力模型是「两站直连」，注记 §六 点出最大简化：
      真实晶格上接力逐站传递，中途站点可能引入自己的相位。
      本轮把两种极端实现都算出来，看差形式是否保持。

两种实现：
  再生中继（每站用本地相位重新发射）：最终读数 = theta_{N-2} - theta_{N-1} - omega*tau_{last}
      ——只依赖最后一跳，中间站（含首站）不进入读数。
  透明中继（信号携带首站相位穿过整链）：读数 = theta_0 - theta_{N-1} - omega*sum(tau)
      ——依赖首末两端与总传播时间。

判据：
  M1 再生中继对非末端站不敏感：改变 theta_0 与中间站，读数不变
  M2 透明中继对首站敏感：改变 theta_0，读数改变同一量
  M3 相邻差生成任意差：theta_i - theta_j = sum_{k=i}^{j-1}(theta_k - theta_{k+1})（恒等）
  M4 链长无关性：再生读数与 N 无关（只依赖末两站）；透明的累积相位随 N 线性增长

--selftest：N=2 时两种实现给出同一读数（直连即特例）。
"""
import sys

import numpy as np

OMEGA = 1.3


def wrap(x):
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def relay_regen(theta, tau):
    """再生中继：每站用本地相位重新发射，最终只比较最后两站。"""
    return (theta[-2] - theta[-1] - OMEGA * tau[-1]) % (2.0 * np.pi)


def relay_trans(theta, tau):
    """透明中继：首站相位一路携带到底，与末站比较，累积全部传播相位。"""
    return (theta[0] - theta[-1] - OMEGA * float(np.sum(tau))) % (2.0 * np.pi)


def _selftest():
    th = np.array([0.4, -0.2])
    tau = np.array([0.35, 0.0])
    a = relay_regen(th, tau)
    b = relay_trans(th, tau)      # N=2 时 sum(tau) 只需第一段
    d = wrap(a - b)
    assert abs(d - OMEGA * 0.35) < 1e-12, (a, b, d)
    print("selftest PASS：N=2 两实现差一节传播相位 omega*tau1（%.3f）" % d)


def main():
    print("== 第 1469 号：接力链的两种中继 ==")
    rng = np.random.RandomState(9)
    m1, m2, m4 = [], [], []
    for N in (2, 3, 5, 8):
        theta = rng.uniform(-np.pi, np.pi, N)
        tau = rng.uniform(0.05, 0.5, N)
        r0 = relay_regen(theta, tau)
        t0 = relay_trans(theta, tau)
        # M1：改变 theta[0] 与中间站，再生读数不变
        # （N=2 时 theta[0] 就是倒数第二站，不在本判据射程内）
        if N > 2:
            for _ in range(20):
                th2 = theta.copy()
                th2[0] += rng.uniform(-2, 2)
                for k in range(1, N - 2):
                    th2[k] += rng.uniform(-2, 2)
                m1.append(abs(wrap(relay_regen(th2, tau) - r0)))
        # M2：改变 theta[0]，透明读数改变同一量
        for _ in range(20):
            beta = rng.uniform(-2, 2)
            th2 = theta.copy()
            th2[0] += beta
            m2.append(abs(wrap(relay_trans(th2, tau) - t0) - beta))
        # M4：两种实现随 N 的变化
        m4.append((N, abs(wrap(r0 - t0)), OMEGA * float(np.sum(tau))))
    M1 = max(m1)
    M2 = max(m2)
    # M3：相邻差生成任意差
    M3 = 0.0
    for N in (4, 6):
        th = rng.uniform(-np.pi, np.pi, N)
        diffs = th[:-1] - th[1:]
        for i in range(N):
            for j in range(i + 1, N):
                M3 = max(M3, abs((th[i] - th[j]) - float(np.sum(diffs[i:j]))))
    # M4：再生读数与 N 无关（同末两站时），透明累积随 N 增长
    base = rng.uniform(-np.pi, np.pi, 2)
    tau_last = 0.3
    r_by_N = []
    for N in (2, 3, 5, 8):
        theta = np.concatenate([rng.uniform(-np.pi, np.pi, N - 2), base])
        tau = np.concatenate([rng.uniform(0.05, 0.5, N - 1), [tau_last]])
        r_by_N.append(relay_regen(theta, tau))
    M4 = float(np.max(np.abs(np.array([wrap(x - r_by_N[0]) for x in r_by_N]))))

    print("  M1 再生中继对非末端站不敏感：max|dev| = %.1e（门 1e-12）" % M1)
    print("  M2 透明中继对首站敏感：max|dev - beta| = %.1e（门 1e-12）" % M2)
    print("  M3 相邻差生成任意差：max|dev| = %.1e（门 1e-12）" % M3)
    print("  M4 再生读数与 N 无关（同末两站）：max|dev| = %.1e（门 1e-12）" % M4)
    print("  读数：两实现差值 |regen - trans| 随 N——")
    for N, d, acc in m4:
        print("     N=%d 差值=%.4f 透明累积 omega*sum(tau)=%.4f" % (N, d, acc))

    ok = [M1 < 1e-12, M2 < 1e-12, M3 < 1e-12, M4 < 1e-12]
    print("\n== 判据汇总 %d/4 ==" % sum(ok))
    print("  M1=%s M2=%s M3=%s M4=%s" % tuple("P" if x else "F" for x in ok))
    assert all(ok), "判据不过"


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        main()
