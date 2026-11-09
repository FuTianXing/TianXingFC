r"""第 1487 号：接力计时的格点色散导出——tau 不是自由参数，omega*tau = k*L 只在光轴上成立。

上游：第 1467 号把接力读数写成 Delta = theta_1 - theta_2 - omega*tau，第 1469/1473 号
      沿用。**tau 一直是输入参数**：1469 注记 §六 自认「omega*tau_last 只依赖最后一跳的
      传播时间，是模型的直接后果」，1448 报告 §八之四 把它列为「技术缺口一的动力学层」。

本轮的判据对象：tau 的性质能不能由格点色散定死，以及「定死之后」读数模型要不要改。

体系口径（作者已裁定，本轮当前提使用，非本轮所证）：
  其一，接力几何第三条（螺旋阶梯几何 补充注释，2026-09-21 作者裁定）：传播一步即摆程
        完成，历时 t_P，位移 l_P，速度值与耦合强度无关，属 z = lambda*theta/(2*pi) 的
        几何恒等。取 l_P = t_P = 1，则 c = 1。
  其二，双轴分裂（核心洞见速览第 30 条与第 402 条）：紧致相位轴承载物质，色散
        omega = sqrt(1 + p^2)、p = 2*sin(k/2)，布里渊边界群速回落为零；非紧致法线轴
        承载光，色散严格线性、群速恒定无回落。

判据（六条）：
  E1 光轴群速恒为 c（8 档 k，数值微分与解析交叉校验）
  E2 物质轴群速在布里渊边界 k=pi 为零、内部严格小于 1（回落）
  E3 光轴上 omega*tau = k*L（tau 由**数值群速度**给出，8 档 k x n=1..8）
  E4 tau = n*t_P 精确离格；以物质轴为对照，tau 偏离整数到 O(0.1)
  E5 物质轴上 omega*tau != k*L，偏差在 k->0 发散（低频谱模式不能传信号）
  E6 去耦引理的前提核对：弹簧项内部无结构时块对易精确零，含内部结构时破坏

E3 的设计要点：tau 不写成 L，而写成 L / vg_numeric(k)，vg_numeric 用中心差分求 omega 的
导数。若把 tau 写死成 L，E3 会退化成恒真；这样写之后，E3 实际在检验「光轴色散确实给出
v_g = c」。E5 是同一装置换成物质轴的对照，两者构成正例/反例对。

--selftest：光轴 v_g(1.0)=1；物质轴 v_g(pi)=0；两轴在 k=1、L=4 处 omega*tau 不等。
"""
import sys

import numpy as np

LP = 1.0
TP = 1.0
C = LP / TP          # 光速，接力几何第三条给 c = l_P / t_P
KS = np.array([0.10, 0.30, 0.60, 0.90, 1.20, 1.80, 2.40, 3.00])


def omega_photon(k):
    """光轴（非紧致法线轴）：严格线性、无能隙。"""
    return C * np.abs(k)


def omega_matter(k):
    """物质轴（紧致相位轴）：有能隙，p = 2 sin(k/2) 为格点动量变量。"""
    p = 2.0 * np.sin(k / 2.0)
    return np.sqrt(1.0 + p * p)


def vg_numeric(omega, k, h=1.0e-7):
    """中心差分群速度。不写解析式，是 E3 不沦为恒真的关键。"""
    return (omega(k + h) - omega(k - h)) / (2.0 * h)


def vg_photon(k):
    return C + 0.0 * k


def vg_matter(k):
    p = 2.0 * np.sin(k / 2.0)
    w = np.sqrt(1.0 + p * p)
    return np.cos(k / 2.0) * p / w


def tau_of(omega, k, L):
    """传播时延 = 距离 / 群速度。tau 由色散给出，不是自由参数。"""
    return L / vg_numeric(omega, k)


def blocks(Nx=4, M=None):
    """一维最近邻弹簧二次型的算符 D^T D (x) M。"""
    D = np.zeros((Nx - 1, Nx))
    for i in range(Nx - 1):
        D[i, i] = -1.0
        D[i, i + 1] = 1.0
    L = D.T @ D
    if M is None:
        M = np.eye(3)
    return np.kron(L, M), L, M


def _selftest():
    assert abs(vg_numeric(omega_photon, 1.0) - C) < 1e-9
    assert abs(vg_matter(np.pi)) < 1e-15
    a = omega_photon(1.0) * tau_of(omega_photon, 1.0, 4.0)
    b = omega_matter(1.0) * tau_of(omega_matter, 1.0, 4.0)
    assert abs(a - 4.0) < 1e-7 and abs(a - b) > 1.0
    print("selftest PASS：光轴 v_g=1、物质轴 v_g(pi)=0、两轴读数在 k=1 处不相近")


def main():
    print("== 第 1487 号：接力计时的格点色散导出 ==")

    # E1 光轴群速恒定
    e1 = max(abs(vg_numeric(omega_photon, k) - C) for k in KS)
    e1x = max(abs(vg_numeric(omega_photon, k) - vg_photon(k)) for k in KS)
    print("  E1 光轴 v_g = c：数值对解析 max|dev| = %.2e；对常数 c 的偏差 %.2e（门 1e-8）"
          % (e1x, e1))

    # E2 物质轴回落
    vg_in = np.array([vg_matter(k) for k in KS])
    e2b = max(abs(vg_numeric(omega_matter, k) - vg_matter(k)) for k in KS)
    h = 1.0e-7
    one_sided = (omega_matter(np.pi) - omega_matter(np.pi - h)) / h
    e2c = max(vg_in)
    print("  E2 物质轴回落：v_g(pi) = %.2e（解析，门 1e-14）；单侧差分 %.2e（O(h)，门 1e-6）；"
          "内部最大 v_g = %.4f < 1（门 1-1e-3）；数值对解析 %.2e（门 1e-8）"
          % (vg_matter(np.pi), one_sided, e2c, e2b))

    # E3 光轴上 omega*tau = k*L（tau 由数值群速度给出）
    e3 = 0.0
    for k in KS:
        for n in range(1, 9):
            L = n * LP
            lhs = omega_photon(k) * tau_of(omega_photon, k, L)
            rhs = k * L
            e3 = max(e3, abs(lhs - rhs) / abs(rhs))
    print("  E3 光轴 omega*tau = k*L：8 档 k x n=1..8 的 max 相对偏差 %.2e（门 1e-7）" % e3)

    # E4 tau 离格
    e4_ph = 0.0
    for k in KS:
        for n in range(1, 9):
            t = tau_of(omega_photon, k, n * LP)
            e4_ph = max(e4_ph, abs(t - round(t)) / n)
    e4_mt = 0.0
    for k in KS:
        t = tau_of(omega_matter, k, 4.0 * LP)
        e4_mt = max(e4_mt, abs(t - round(t)))
    print("  E4 tau 离格：光轴 |tau-n|/n <= %.2e（门 1e-7）；物质轴偏离最近整数 <= %.3f（门 >= 0.05）"
          % (e4_ph, e4_mt))

    # E5 物质轴上 omega*tau != k*L，且偏差在 k->0 发散
    kk = np.array([1.0e-3, 3.0e-3, 1.0e-2, 3.0e-2, 1.0e-1])
    devs = []
    for k in kk:
        L = 4.0 * LP
        lhs = omega_matter(k) * tau_of(omega_matter, k, L)
        devs.append(lhs - k * L)
    devs = np.array(devs)
    monotone = bool(np.all(np.diff(devs) < 0))     # k 增大偏差减小
    print("  E5 物质轴 omega*tau - k*L：k=1e-3 处 %.1f、k=1e-2 处 %.1f、k=1e-1 处 %.2f"
          "（单调递减 %s，门：k=1e-2 处 > 10）" % (devs[0], devs[2], devs[4], monotone))
    # 读数（不作门）：物质轴 omega*tau*k/L 应趋于 1，即 omega*tau -> L/k 而标准值是 k*L，
    # 故误用物质轴把传播相位放大 1/k^2 倍。
    ratios = []
    for k in kk:
        L = 4.0 * LP
        ratios.append(omega_matter(k) * tau_of(omega_matter, k, L) * k / L)
    print("      读数：omega*tau*k/L = %.4f / %.4f / %.4f（趋于 1，即偏差标度 L/k）"
          % (ratios[0], ratios[2], ratios[4]))

    # E6 去耦引理的前提核对
    A, Lx, M0 = blocks()
    rng = np.random.RandomState(23)
    e6a = 0.0
    for _ in range(8):
        Q, _ = np.linalg.qr(rng.randn(3, 3))
        O = Q if np.linalg.det(Q) > 0 else Q * np.array([1.0, 1.0, -1.0])
        e6a = max(e6a, float(np.max(np.abs(A @ np.kron(np.eye(4), O)
                                           - np.kron(np.eye(4), O) @ A))))
    e6b = 0.0
    for _ in range(8):
        Mr = rng.randn(3, 3)
        Mr = Mr + Mr.T + 3.0 * np.eye(3)
        Bm, _, _ = blocks(M=Mr)
        Q, _ = np.linalg.qr(rng.randn(3, 3))
        e6b = max(e6b, float(np.max(np.abs(Bm @ np.kron(np.eye(4), Q)
                                         - np.kron(np.eye(4), Q) @ Bm))))
    print("  E6 去耦引理：M = I 时 max|[A,I(x)O]| = %.2e（门 1e-12）；"
          "M 含内部结构时 %.3f（门 > 1e-2）" % (e6a, e6b))

    ok = [
        e1 < 1e-8,
        abs(vg_matter(np.pi)) < 1e-14 and one_sided < 1e-6 and e2c < 1.0 - 1e-3 and e2b < 1e-8,
        e3 < 1e-7,
        e4_ph < 1e-7 and e4_mt > 0.05,
        devs[2] > 10.0 and monotone,
        e6a < 1e-12 and e6b > 1e-2,
    ]
    print("\n== 判据汇总 %d/6 ==" % sum(ok))
    print("  E1=%s E2=%s E3=%s E4=%s E5=%s E6=%s" % tuple("P" if x else "F" for x in ok))
    assert all(ok), "判据不过"


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        main()
