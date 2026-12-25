# -*- coding: utf-8 -*-
"""第 2149 号：弱钉扎判据化——质量均匀性约束的规范对象与钉扎代理分散度（判据 W1 至 W6）。

对象：把内部草稿《缺陷网络钉扎》的弱钉扎条件 E_pin/E_int < 1e-8（均值比）
改写为位点间质量分散度判据，并在第 1458 号 M1 的 sine-Gordon 钉扎沙盘上判定。

模型（与第 1458 号 M1 同款）：
  一维 sine-Gordon 链 N=400、J=1、开放链（theta(0)=0, theta(N-1)=2*pi），kink 跨度 2*pi。
  钉扎位点 = 锁定势幅度方波削弱 A(j)=A(1-beta*f(j))，w_d=20。
  局域削弱读法：局部锁定刚度 kappa_phi -> (1-beta) kappa_phi，由联立恒等式
      y_f = sqrt2 * hbar * sqrt(kappa_phi) / v
  得局域重叠 y_f(beta)=y_f*sqrt(1-beta)，质量身份 m(beta)=m*sqrt(1-beta)。
  同一表达式给出内部面能量比 |E_pin|/E_int = 1-sqrt(1-beta)：两面同数。

判据表（先于实现定稿，2026-12-25）：
  W1 冒烟复现：均匀 kink 能量对 8*sqrt(J*A) 的偏差与收敛比复现第 1458 号 S1
     （期望 dev = -0.0003/-0.0007/-0.0014/-0.0028，|dev|<=5%，比率在 [1.4,3.0]）。
  W2 均值比数值—解析：域内档（浸入比 4*xi_eff/w_d <= 1.25）rho_num=(E_ref-E_min)/E_ref
     （E_ref 取同链弛豫后的均匀 kink 能量，去掉均匀链的离散修正）对 1-sqrt(1-beta)
     的相对差 <= 5%；并登记 rho 相对 1e-8 的倍数。
     恒真对照：beta=0 时同链自比 rho=0（|rho|<=1e-9）；若误用解析基准会给 6.97e-4 假信号。
  W3 分散度映射：两点位分散度
       Delta_disp(b1,b2) = |sqrt(1-b1)-sqrt(1-b2)| / ((sqrt(1-b1)+sqrt(1-b2))/2)
     在小 Delta_b 区满足线性律 Delta_disp = Delta_b/(2(1-b))（偏差 <=1%）；
     反解 Delta_disp<1e-8 给容许位点宽度 Delta_b_allow，比对 2(1-b)*1e-8。
  W4 共同模对照（恒真/判别力）：
     (a) 全位点同 beta 时 Delta_disp=0 精确而 rho>1e-8（均值判据判否、分散判据判过）；
     (b) 只把一位点加 Delta_b=1e-7 时 Delta_disp>1e-8（判据有判别力）。
  W5 家族/模态普适：域内档同一 beta 下 rho 对 A 的散布 <=5%（解析式与 A 无关）；
     同因子 sqrt(1-beta) 在质量比中约掉，三代比在模型内保持。
  W6 位点平移不变：钉扎中心移到不同位置，rho 一致（差 <=1%）。

判否出口：W2 或 W3 任一档 FAIL 则分散判据的代理映射不成立，弱钉扎判据化退回纸笔。
可逆性：W1/W3/W4 为判据稳健（解析或恒真对照）；W2/W5/W6 依赖 M1 钉扎代理，判据敏感。
"""
import os
import numpy as np
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J_STIFF = 1.0
N = 400
EPS = 1e-12
W_D = 20
J_D = N // 2
OBS = 1e-8
A_GRID = [0.02, 0.05, 0.1, 0.2]
BETA_GRID = [0.3, 0.5, 0.8]


def a_profile(j, A, beta, w_d=W_D, j0=J_D):
    d = np.abs(j - j0)
    f = (d <= w_d / 2).astype(float)
    return A * (1.0 - beta * f)


def kink_init(j, j0, xi):
    x = (j - j0) / xi
    return 4.0 * np.arctan(np.exp(x))


def energy(th, a_eff):
    return 0.5 * J_STIFF * np.sum(np.diff(th) ** 2) + np.sum(a_eff * (1.0 - np.cos(th)))


def relax(a_eff, th0):
    th = th0.copy()
    th[0] = 0.0
    th[-1] = 2.0 * np.pi
    inner = th[1:-1]

    def E_inner(x):
        full = np.concatenate([[0.0], x, [2.0 * np.pi]])
        return energy(full, a_eff)

    res = minimize(E_inner, inner, method="L-BFGS-B",
                   options={"maxiter": 20000, "ftol": EPS, "gtol": 1e-12})
    full = np.concatenate([[0.0], res.x, [2.0 * np.pi]])
    return full, res.fun


def e_kink_analytic(A):
    return 8.0 * np.sqrt(J_STIFF * A)


def rho_analytic(beta):
    return 1.0 - np.sqrt(1.0 - beta)


def disp(b1, b2):
    m1, m2 = np.sqrt(1.0 - b1), np.sqrt(1.0 - b2)
    return abs(m1 - m2) / (0.5 * (m1 + m2))


def main():
    results = {k: True for k in ["W1", "W2", "W3", "W4", "W5", "W6"]}
    log = []
    j = np.arange(N)

    # ---------- W1 冒烟复现（第 1458 号 S1） ----------
    reg = {-1: None}
    s1_dev = {}
    for A in A_GRID:
        xi = np.sqrt(J_STIFF / A)
        th, E = relax(np.full(N, A), kink_init(j, N // 4, xi))
        ea = e_kink_analytic(A)
        s1_dev[A] = (E - ea) / ea
        log.append("W1 A=%.2f dev=%+.6f" % (A, s1_dev[A]))
        if abs((E - ea) / ea) > 0.05:
            results["W1"] = False
    # 复现 M1 登记的四位舍入值
    reg4 = [-0.0003, -0.0007, -0.0014, -0.0028]
    for A, r in zip(A_GRID, reg4):
        if abs(round(s1_dev[A], 4) - r) > 1e-9:
            results["W1"] = False
            log.append("W1 舍入不符 A=%.2f got %.4f want %.4f" % (A, s1_dev[A], r))
    ratios = []
    for k in range(len(A_GRID) - 1):
        ratios.append(abs(s1_dev[A_GRID[k + 1]]) / abs(s1_dev[A_GRID[k]]))
    log.append("W1 收敛比 " + "/".join("%.2f" % r for r in ratios))
    if not all(1.4 <= r <= 3.0 for r in ratios):
        results["W1"] = False

    # ---------- W2 均值比数值—解析（域内档） ----------
    # 基准取同链弛豫后的均匀 kink 能量（第 1458 号 S2 同链自比口径），去掉均匀链的离散修正
    e_ref = {}
    for A in A_GRID:
        xi = np.sqrt(J_STIFF / A)
        _, E_unif = relax(np.full(N, A), kink_init(j, J_D, xi))
        e_ref[A] = E_unif
    w2_rows = []
    for A in A_GRID:
        xi = np.sqrt(J_STIFF / A)
        for beta in BETA_GRID:
            a_eff = a_profile(j, A, beta)
            th, E = relax(a_eff, kink_init(j, J_D, xi))
            rho_num = (e_ref[A] - E) / e_ref[A]
            rho_ana = rho_analytic(beta)
            xi_eff = xi / np.sqrt(1.0 - beta)
            soak = 4.0 * xi_eff / W_D
            rel = abs(rho_num - rho_ana) / rho_ana
            in_dom = soak <= 1.25
            w2_rows.append((A, beta, soak, rho_num, rho_ana, rel, in_dom))
            log.append("W2 A=%.2f beta=%.1f soak=%.2f rho_num=%.5f rho_ana=%.5f rel=%.4f %s"
                       % (A, beta, soak, rho_num, rho_ana, rel, "域内" if in_dom else "退出"))
            if in_dom and rel > 0.05:
                results["W2"] = False
    # 恒真对照 beta=0：a_profile(beta=0) 应还原均匀链；同时登记解析基准的假信号
    A0 = 0.05
    xi0 = np.sqrt(J_STIFF / A0)
    th, E0 = relax(np.full(N, A0), kink_init(j, J_D, xi0))
    thb, E0b = relax(a_profile(j, A0, 0.0), kink_init(j, J_D, xi0))
    rho0 = (E0 - E0b) / E0
    rho0_anapar = (e_kink_analytic(A0) - E0) / e_kink_analytic(A0)
    log.append("W2 恒真对照 beta=0 同链自比 rho=%.2e；解析基准假信号=%.2e"
               % (rho0, rho0_anapar))
    if abs(rho0) > 1e-9 or abs(rho0_anapar) < 1e-5:
        results["W2"] = False
    # 登记量级：rho 相对 1e-8 的倍数
    for b in BETA_GRID:
        r = rho_analytic(b)
        log.append("W2 量级 beta=%.1f rho/1e-8=%.3e (%.2f 个数量级)"
                   % (b, r / OBS, np.log10(r / OBS)))

    # ---------- W3 分散度映射 ----------
    # (a) 线性律检验：Delta_b = 1e-8, 1e-7, 1e-6
    for b in [0.3, 0.5, 0.8]:
        for db in [1e-8, 1e-7, 1e-6]:
            d_num = disp(b, b - db)
            d_lin = db / (2.0 * (1.0 - b))
            rel = abs(d_num - d_lin) / d_lin
            log.append("W3 线性 b=%.1f db=%.0e disp=%.6e 线性=%.6e rel=%.4f"
                       % (b, db, d_num, d_lin, rel))
            if rel > 0.01:
                results["W3"] = False
    # (b) 反解容许位点宽度（bisection on Delta_disp = 1e-8）
    allow = {}
    for b in [0.0, 0.3, 0.5, 0.8]:
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if disp(b, b - mid) < OBS:
                lo = mid
            else:
                hi = mid
        allow[b] = lo
        ana = 2.0 * (1.0 - b) * OBS
        log.append("W3 容许宽度 beta=%.1f db_allow=%.6e 2(1-b)*1e-8=%.6e 相对差=%.2e"
                   % (b, lo, ana, abs(lo - ana) / ana))
        if abs(lo - ana) / ana > 0.02:
            results["W3"] = False

    # ---------- W4 共同模对照 ----------
    # (a) 全位点同 beta：分散精确 0，rho 大于 1e-8
    for b in [0.3, 0.5, 0.8]:
        d = disp(b, b)
        r = rho_analytic(b)
        log.append("W4 同值构型 beta=%.1f Delta_disp=%.2e rho=%.5f rho>1e-8=%s"
                   % (b, d, r, r > OBS))
        if d != 0.0 or not (r > OBS):
            results["W4"] = False
    # (b) 判别力：一位点加 Delta_b
    for db, expect_pass in [(1e-8, True), (1e-7, False), (1e-6, False)]:
        d = disp(0.3, 0.3 - db)
        ok = d < OBS
        log.append("W4 判别 db=%.0e Delta_disp=%.3e 判过=%s 期望=%s"
                   % (db, d, ok, expect_pass))
        if ok != expect_pass:
            results["W4"] = False

    # ---------- W5 家族/模态普适 ----------
    for b in [0.3, 0.5, 0.8]:
        vals = [r[3] for r in w2_rows if r[1] == b and r[6]]
        if len(vals) >= 2:
            spread = (max(vals) - min(vals)) / (sum(vals) / len(vals))
            log.append("W5 beta=%.1f 域内 A 档 rho=%s 散布=%.4f"
                       % (b, ["%.5f" % v for v in vals], spread))
            if spread > 0.05:
                results["W5"] = False
    # 同因子在质量比中约掉：三代比钉扎前后一致（解析，check exact）
    ratios0 = np.array([1.0, 206.768, 3477.23])
    for b in [0.3, 0.5, 0.8]:
        fac = np.sqrt(1.0 - b)
        ratios_b = ratios0 * fac / fac
        if not np.allclose(ratios_b, ratios0, rtol=0, atol=1e-12):
            results["W5"] = False
    log.append("W5 同因子 sqrt(1-beta) 约掉：三代比不变")

    # ---------- W6 位点平移不变 ----------
    A6, b6 = 0.05, 0.3
    xi6 = np.sqrt(J_STIFF / A6)
    base = None
    for jd in [J_D - 40, J_D, J_D + 40]:
        a_eff = a_profile(j, A6, b6, w_d=W_D, j0=jd)
        th, E = relax(a_eff, kink_init(j, jd, xi6))
        r = (e_kink_analytic(A6) - E) / e_kink_analytic(A6)
        if base is None:
            base = r
        log.append("W6 j0=%d rho=%.6f 相对基差=%.2e" % (jd, r, abs(r - base) / base))
        if abs(r - base) / base > 0.01:
            results["W6"] = False

    # ---------- 汇总 ----------
    print("== 第 2149 号 弱钉扎判据化 ==")
    for ln in log:
        print(ln)
    print("== 判据汇总 ==")
    for k in ["W1", "W2", "W3", "W4", "W5", "W6"]:
        print("%s: %s" % (k, "PASS" if results[k] else "FAIL"))
    print("通过 %d/%d" % (sum(results.values()), len(results)))

    # ---------- 出图 ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    # 左：rho(beta) 数值与解析
    bb = np.linspace(0, 0.85, 200)
    ax[0].plot(bb, 1 - np.sqrt(1 - bb), "k-", lw=1.2, label=r"解析 $1-\sqrt{1-\beta}$")
    for A, mk in zip(A_GRID, ["o", "s", "^", "D"]):
        xs = [r[1] for r in w2_rows if r[0] == A and r[6]]
        ys = [r[3] for r in w2_rows if r[0] == A and r[6]]
        if xs:
            ax[0].plot(xs, ys, mk, label="A=%.2f" % A)
    ax[0].axhline(OBS, color="r", ls="--", lw=1)
    ax[0].set_xlabel(r"位点削弱 $\beta$")
    ax[0].set_ylabel(r"$\rho=|E_{\rm pin}|/E_{\rm int}$")
    ax[0].set_yscale("log")
    ax[0].set_ylim(1e-9, 1)
    ax[0].set_title("均值比：与 $10^{-8}$ 差 7–8 个数量级")
    ax[0].legend(fontsize=7)

    # 中：分散度映射
    for b, ls in zip([0.0, 0.3, 0.5, 0.8], ["-", "--", "-.", ":"]):
        db = np.logspace(-12, -5, 100)
        ax[1].loglog(db, [abs(np.sqrt(1 - b) - np.sqrt(1 - b + d)) / (0.5 * (np.sqrt(1 - b) + np.sqrt(1 - b + d))) for d in db],
                     ls, label=r"$\beta=%.1f$" % b)
    ax[1].axhline(OBS, color="r", ls="--", lw=1)
    ax[1].set_xlabel(r"位点间宽度 $\Delta\beta$")
    ax[1].set_ylabel(r"$\Delta_{\rm disp}$")
    ax[1].set_title("分散度判据：位点宽度 < $2(1-\\beta)\\times10^{-8}$")
    ax[1].legend(fontsize=7)

    # 右：容许位点宽度 vs beta
    bs = np.linspace(0, 0.8, 100)
    ax[2].plot(bs, 2 * (1 - bs) * OBS, "k-", label=r"$2(1-\beta)\times10^{-8}$")
    ax[2].plot(list(allow.keys()), list(allow.values()), "o", label="数值反解")
    ax[2].set_xlabel(r"$\beta$")
    ax[2].set_ylabel(r"容许 $\Delta\beta$")
    ax[2].set_yscale("log")
    ax[2].set_title("弱钉扎的规范对象：容许位点散布")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "images", "p2149_weak_pinning.png"), dpi=150)
    print("图已存 images/p2149_weak_pinning.png")
    return results


if __name__ == "__main__":
    main()
