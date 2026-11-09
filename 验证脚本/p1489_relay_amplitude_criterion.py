r"""第 1489 号：中继方式的振幅判据——透明到再生是连续过渡，不是模型二选一。

上游：第 1469 号把中继分成「再生式（每站用本地相位重发）」与「透明式（相位一路携带）」
      两种极端，第 1473 号证明累加后两者不可区分。但「选哪一种」一直是模型选择，
      1448 报告 §八之四 与第 1487 号都把它登记为「最后一个假设层」。

本轮把它换成物理判据。模型是相量层面的分束器链（相干态振幅的线性变换，不是完整
量子化）：首站把相位 theta_1 写入信号，信号依次穿过中途站，末态信号振幅

    c' = c*cos(phi) - i*a*sin(phi),      c = r_1*exp(i*theta_1),  a = r_2*exp(i*theta_2)

定义**透明度** S = d(arg c')/d(theta_1)：末态信号相位对首站相位的灵敏度。

    S = 1  ：透明（末态相位 = 首站相位）
    S = 0  ：再生（末态相位被中途站锁定）

解析结果（theta 只以差 delta = theta_2 - theta_1 出现，令 rho = (r_2/r_1)*tan(phi)）：

    S = 1 - (rho^2 + rho*sin(delta)) / (1 + 2*rho*sin(delta) + rho^2)

故 rho -> 0 给 S -> 1、rho -> inf 给 S -> 0、rho = 1 且 delta = 0 给 S = 1/2。
**1469 的两种极端是同一个连续量的两端，控制参数是中途站振幅与耦合强度之比。**

判据（五条）：
  F1 透明极限：中途站真空（r_2 = 0）时 S = 1（多档 phi 与 delta）
  F2 再生极限：r_2 大时 S -> 0，且末态相位对 theta_2 的灵敏度 -> 1
  F3 过渡与解析式一致：随机 (rho, delta) 的数值灵敏度对上闭式（门 1e-9）
  F4 链长：中途站全真空时 S = 1 对任意链长；全有源时 S < 0.05
  F5 信息去向：S < 1 时 theta_1 的信息进了中途站（d(arg a')/d(theta_1) != 0），故「重置」
     是信息转移，不是信息消失

--selftest：rho->0 给 S=1；rho=1 且 delta=0 给 S=0.5；rho 大给 S->0。
"""
import sys

import numpy as np

R1 = 1.0
H = 1.0e-6


def bs(c, a, phi):
    """分束器对两个相干态振幅的作用（相量层面）。"""
    cp, sp = np.cos(phi), np.sin(phi)
    return c * cp - 1j * a * sp, a * cp - 1j * c * sp


def chain(theta1, thetas, rs, phis, r1=R1):
    """链：首站相位写入信号，信号依次穿过中途站。返回末态 c 与各中途站 a。"""
    c = r1 * np.exp(1j * theta1)
    amps = []
    for th, r, ph in zip(thetas, rs, phis):
        a = r * np.exp(1j * th)
        c, a2 = bs(c, a, ph)
        amps.append(a2)
    return c, amps


def sens_c(theta1, thetas, rs, phis, step=H):
    """S = d(arg c')/d theta_1，中心差分。"""
    cp, _ = chain(theta1 + step, thetas, rs, phis)
    cm, _ = chain(theta1 - step, thetas, rs, phis)
    return (np.angle(cp) - np.angle(cm)) / (2.0 * step)


def sens_a(theta1, thetas, rs, phis, idx=0, step=H):
    """d(arg a_idx')/d theta_1。"""
    _, ap = chain(theta1 + step, thetas, rs, phis)
    _, am = chain(theta1 - step, thetas, rs, phis)
    return (np.angle(ap[idx]) - np.angle(am[idx])) / (2.0 * step)


def sens_analytic(rho, delta):
    num = rho * rho + rho * np.sin(delta)
    den = 1.0 + 2.0 * rho * np.sin(delta) + rho * rho
    return 1.0 - num / den


def _selftest():
    assert abs(sens_analytic(0.0, 0.3) - 1.0) < 1e-15
    assert abs(sens_analytic(1.0, 0.0) - 0.5) < 1e-15
    # 收敛是 1/rho 而非指数：rho=1e6、delta=0.3 给 S ~ sin(delta)/rho = 3e-7
    assert abs(sens_analytic(1e6, 0.3) - np.sin(0.3) / 1e6) < 1e-12
    s = sens_c(0.7, [1.1], [0.0], [0.4])
    assert abs(s - 1.0) < 1e-8
    print("selftest PASS：rho=0 给 S=1、rho=1 delta=0 给 S=0.5、rho 大发 S~sin(delta)/rho")


def main():
    print("== 第 1489 号：中继方式的振幅判据 ==")

    # F1 透明极限：中途站真空
    e1 = 0.0
    for phi in (0.1, 0.3, 0.6, 0.9):
        for th1 in (0.0, 0.7, 2.1):
            for th2 in (-1.0, 0.5, 1.9):
                s = sens_c(th1, [th2], [0.0], [phi])
                e1 = max(e1, abs(s - 1.0))
    print("  F1 透明极限（r_2=0）：max|S-1| = %.2e（门 1e-7，12 组）" % e1)

    # F2 再生极限：中途站振幅大
    e2a, e2b, e2s = 0.0, 0.0, 0.0
    for phi in (0.1, 0.3, 0.6):
        for th1 in (0.0, 0.9):
            for th2 in (-0.8, 0.4, 1.6):
                s1 = sens_c(th1, [th2], [1.0e5], [phi])
                e2a = max(e2a, abs(s1))
                # 末态相位对 theta_2 的灵敏度（改 theta_2，看 arg c'）
                step = H
                cp, _ = chain(th1, [th2 + step], [1.0e5], [phi])
                cm, _ = chain(th1, [th2 - step], [1.0e5], [phi])
                s2 = (np.angle(cp) - np.angle(cm)) / (2.0 * step)
                e2b = max(e2b, abs(abs(s2) - 1.0))
                e2s = max(e2s, abs(s1 + s2 - 1.0))
    print("  F2 再生极限（r_2=1e5）：max|S_1| = %.2e（门 1e-3）；"
          "max||S_2|-1| = %.2e（门 1e-3）；恒等 S_1+S_2 = 1 的 max|dev| = %.2e"
          % (e2a, e2b, e2s))

    # F3 过渡对上闭式
    rng = np.random.RandomState(31)
    e3 = 0.0
    for _ in range(60):
        rho_t = 10.0 ** rng.uniform(-1.5, 1.5)
        delta = rng.uniform(-np.pi / 2, np.pi / 2)
        phi = rng.uniform(0.1, 0.9)
        r2 = rho_t / np.tan(phi) * R1
        th1 = rng.uniform(-1.0, 1.0)
        th2 = th1 + delta
        s = sens_c(th1, [th2], [r2], [phi])
        e3 = max(e3, abs(s - sens_analytic(rho_t, delta)))
    print("  F3 过渡对上闭式：60 组随机 (rho, delta) 的 max|dev| = %.2e（门 1e-9）" % e3)

    # F4 链长：全真空 vs 全有源
    e4a, e4b = 0.0, 0.0
    for n in (1, 2, 4, 7):
        phis = [0.3] * n
        thetas = list(np.linspace(-1.0, 1.0, n))
        e4a = max(e4a, abs(sens_c(0.4, thetas, [0.0] * n, phis) - 1.0))
        e4b = max(e4b, abs(sens_c(0.4, thetas, [1.0e3] * n, phis)))
    print("  F4 链长：全真空 n=1,2,4,7 时 max|S-1| = %.2e（门 1e-7）；"
          "全有源时 max|S| = %.2e（门 0.05）" % (e4a, e4b))

    # F5 信息去向：S<1 时首站相位信息在中途站里
    e5 = 0.0
    for th1 in (0.0, 0.6, 1.4):
        for r2 in (0.5, 2.0, 8.0):
            sa = sens_a(th1, [th1 + 0.4], [r2], [0.5])
            e5 = max(e5, abs(sa))
    print("  F5 信息去向：S<1 时 max|d(arg a')/d theta_1| = %.3f（门 >= 0.05）" % e5)

    ok = [
        e1 < 1e-7,
        e2a < 1e-3 and e2b < 1e-3 and e2s < 1e-6,
        e3 < 1e-9,
        e4a < 1e-7 and e4b < 0.05,
        e5 > 0.05,
    ]
    print("\n== 判据汇总 %d/5 ==" % sum(ok))
    print("  F1=%s F2=%s F3=%s F4=%s F5=%s" % tuple("P" if x else "F" for x in ok))
    assert all(ok), "判据不过"


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        main()
