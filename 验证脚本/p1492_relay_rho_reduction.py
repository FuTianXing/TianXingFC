r"""第 1492 号：中继比值的归约——rho 化为单一混合角，写入配平把它定死在 0.001 的残留上。

上游：第 1489 号把「再生 vs 透明」消解为同一个连续量

    S = 1 - (rho^2 + rho*sin(delta)) / (1 + 2*rho*sin(delta) + rho^2),
    rho = (r_中 / r_1) * tan(phi),

但 rho 的物理取值没给。本轮归约到 phi 并核源文档。

两步归约：
  其一，振幅比。首站与中途站是同类型元相子，故 r_中 = r_1，rho = tan(phi)。
  其二，混合角 phi 由**写入配平**给出。记录机制 §2.2 的读数：写一次转移一个激发，
       寄存器布居 0.999、站点剩余 0.001（守恒到 1e-9）。分束器下转移概率 = sin^2(phi)，
       故 sin^2(phi) = 0.999。

由此得一个恒等式：在 sin(delta) = 0（相邻站同相或反相）时

    S = 1 / (1 + tan^2 phi) = cos^2(phi) = 未转移布居 = 0.001。

即**首站相位对末端的残留灵敏度，恰好等于写入时站点没转走的那部分布居**。

判据（五条）：
  G1 r_中 = r_1 时 rho = tan(phi)（数值灵敏度对上用 tan 构造的 rho，5 档 phi）
  G2 S = cos^2(phi) 在 delta = 0 与 delta = pi 精确（8 档 phi，门 1e-12）
  G3 写入配平给 phi：sin^2 phi = 0.999 -> phi = 1.5394、rho = 31.6、S = 1.0e-3
  G4 delta = pi/2 时 S = 1/(1+rho)（不是 cos^2），给出 delta 依赖的量级
  G5 对 1469 的定量含义：再生式近似误差 = S*2*pi 弧度，给出门

--selftest：phi=pi/4 时 S=cos^2(pi/4)=0.5；sin^2 phi=0.999 时 S=0.001。
"""
import sys

import numpy as np

R1 = 1.0
H = 1.0e-6
P_WRITE = 0.999          # 记录机制 §2.2 读数：写一次转移一个激发时的寄存器布居


def bs(c, a, phi):
    cp, sp = np.cos(phi), np.sin(phi)
    return c * cp - 1j * a * sp, a * cp - 1j * c * sp


def chain(theta1, thetas, rs, phis, r1=R1):
    c = r1 * np.exp(1j * theta1)
    amps = []
    for th, r, ph in zip(thetas, rs, phis):
        a = r * np.exp(1j * th)
        c, a2 = bs(c, a, ph)
        amps.append(a2)
    return c, amps


def sens_c(theta1, thetas, rs, phis, step=H):
    cp, _ = chain(theta1 + step, thetas, rs, phis)
    cm, _ = chain(theta1 - step, thetas, rs, phis)
    return (np.angle(cp) - np.angle(cm)) / (2.0 * step)


def sens_analytic(rho, delta):
    num = rho * rho + rho * np.sin(delta)
    den = 1.0 + 2.0 * rho * np.sin(delta) + rho * rho
    return 1.0 - num / den


def cos2(phi):
    return np.cos(phi) ** 2


def _selftest():
    assert abs(sens_analytic(1.0, 0.0) - cos2(np.pi / 4)) < 1e-15
    phi = np.arcsin(np.sqrt(P_WRITE))
    assert abs(sens_analytic(np.tan(phi), 0.0) - 0.001) < 1e-9
    assert abs(np.tan(phi) - 31.6070) < 1e-3
    assert abs(cos2(phi) - 0.001) < 1e-12
    print("selftest PASS：rho=1 给 S=cos^2(pi/4)=0.5；sin^2=0.999 给 S=0.001、rho=31.6")


def main():
    print("== 第 1492 号：中继比值的归约 ==")

    # G1 r_中 = r_1 时 rho = tan(phi)
    e1 = 0.0
    for phi in (0.2, 0.5, 0.8, 1.2, 1.5):
        for delta in (0.0, 0.7, np.pi / 2, 2.4):
            th1 = 0.3
            s = sens_c(th1, [th1 + delta], [R1], [phi])
            rho = np.tan(phi)
            e1 = max(e1, abs(s - sens_analytic(rho, delta)))
    print("  G1 r_中=r_1 时 rho=tan(phi)：20 组 max|dev| = %.2e（门 1e-8）" % e1)

    # G2 S = cos^2(phi) 在 sin(delta)=0 处
    e2 = 0.0
    for phi in (0.1, 0.3, 0.6, 0.9, 1.2, 1.4, 1.5, 1.55):
        for delta in (0.0, np.pi):
            s = sens_analytic(np.tan(phi), delta)
            e2 = max(e2, abs(s - cos2(phi)))
    print("  G2 S = cos^2(phi)（delta=0 与 pi）：8 档 max|dev| = %.2e（门 1e-12）" % e2)

    # G3 写入配平
    phi_w = np.arcsin(np.sqrt(P_WRITE))
    rho_w = np.tan(phi_w)
    s0 = sens_analytic(rho_w, 0.0)
    s_pi = sens_analytic(rho_w, np.pi)
    print("  G3 写入配平 sin^2(phi)=%.3f：phi = %.4f rad、rho = %.2f、S(0) = %.4f、"
          "S(pi) = %.4f、cos^2 = %.4f" % (P_WRITE, phi_w, rho_w, s0, s_pi, cos2(phi_w)))
    e3 = max(abs(s0 - 1.0 + P_WRITE), abs(s_pi - 1.0 + P_WRITE))

    # G4 delta = pi/2 的 delta 依赖
    s_half = sens_analytic(rho_w, np.pi / 2)
    pred = 1.0 / (1.0 + rho_w)
    e4 = abs(s_half - pred)
    print("  G4 delta=pi/2：S = %.4f，闭式 1/(1+rho) = %.4f（dev %.2e）；"
          "比 delta=0 档大 %.0f 倍" % (s_half, pred, e4, s_half / s0))

    # G5 对 1469 的定量含义
    err1396_max = s_half * 2.0 * np.pi
    print("  G5 再生式近似的最大误差：S*2pi = %.4f rad（取 delta=pi/2 档）；"
          "取反相基态 delta=pi 时 %.2e rad" % (err1396_max, s_pi * 2.0 * np.pi))

    ok = [
        e1 < 1e-8,
        e2 < 1e-12,
        e3 < 1e-9,
        e4 < 1e-12,
        err1396_max < 0.2,
    ]
    print("\n== 判据汇总 %d/5 ==" % sum(ok))
    print("  G1=%s G2=%s G3=%s G4=%s G5=%s" % tuple("P" if x else "F" for x in ok))
    assert all(ok), "判据不过"


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        main()
