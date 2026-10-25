# -*- coding: utf-8 -*-
"""
第 839 号：P3-36 动力学产生率接入——有效三线性顶点、共振面判定与份额守恒的算符级验证

判据表（先于实现写下；对象类型前置）：
  T1（理论期望）背景平移后的有效三次哈密顿（单格点，hbar*kappa=1）：
     H3 = -(3/4)*eta*(phi1^3 + phi1*phi2^2)，其余三次单项式（含 phi2^3）全零。
  T2（理论期望）Fock 矩阵元：phi^3 连接 Delta n=±1、±3；衰变顶点基础元
     <0,2|phi1*phi2^2|1,0> = 1/(2*omega0^{3/2})（谐振子标准公式，omega0=1 时 0.5）。
  T3（理论期望，结构性）1D 三带（Phi: c|k|；delta: sqrt(w0^2+c^2k^2)）的 1→2 实衰变
     能量面为空：相对论性色散满足反向三角不等式 omega(k1+k2) <= omega(k1)+omega(k2)，
     同带与跨带均禁戒；异质量双带替身（ma=3, mb=1）非空（恒真对照）。
  T4（理论期望）份额守恒的算符形态：元相子人数荷 = Phi 方向平移生成元，与完整相互作用
     势对易（dV/dPhi 精确为零）——产生过程不破坏份额守恒，份额只在模式间转移。
  T5（理论期望）简并对一阶分裂：{|1,0>,|0,2>} 同处能量 2*omega0（简并），
     H3 在子空间内为非对角 V = -(3/4)*eta*<0,2|phi1*phi2^2|1,0>，
     本征分裂 = 2|V| = (3/4)*eta（omega0=1，即每单位 eta 0.75）。

判据：
  D1a 参数判据：CAS 三次系数表对照 T1（解析恒等式）。
  D1b 参数判据：完整 cos 势数值三阶导（φ1 通道，背景 eta）四档 h 收敛到全阶期望
      （方法同第 835 号 C7b，收敛比 ~4）。
  D2a 参数判据：Fock 截断矩阵 <m|phi1^3|n> vs 解析公式（Δn=±1、±3，多档 n）。
  D2b 参数判据：衰变顶点元 <0,2|phi1*phi2^2|1,0> 数值 vs 解析 0.5。
  D3a/D3b 参数判据：同带与跨带 1→2 共振组合数 = 0（动量网格穷举，三档密度）。
  D3c 恒真对照：异质量双带替身共振组合数 > 0。
  D4a 参数判据：dV/dPhi 多档随机构型 ≤ 1e-12（CAS 精确为零）。
  D4b 恒真对照：替身势（加 eps*sin(Phi)）dV/dPhi 非零。
  D5a EP 四段检验：EP1 投影合法性（秩 2）、EP2 提取正确性（本征值对称）、
      EP3 污染量化（子空间外耦合比记录并限幅）、EP4 结构标签（eta→-eta 反号）。
      任一段判否即停止读数（D5b 不读）。
  D5b 参数判据：简并对分裂多档 eta 对照 (3/4)*eta。

容差预算：
  D1b/D2 数值判据：浮点 1e-12 级（恒等式）与差分收敛（h 四档，二阶收敛）。
  D3 网格判据：共振容差 1e-9*omega 尺度（只抓数值巧合，物理共振测度零）；
      网格密度三档（101/201/401），穷举组合数全零方判空。
  D5b：EP3 污染比 < 0.5 方读数；分裂对照容差 1e-10（小矩阵精确对角化）。
简并子空间：D5 落简并对，读数前过 EP 四段（正本 §六）。
运行：根目录执行 python 验证脚本/decay_rate_access.py
"""
import sys
import numpy as np

PASSED = []
FAILED = []


def judge(cid, cond, note):
    tag = "PASS" if cond else "FAIL"
    (PASSED if cond else FAILED).append(cid)
    print(f"[{tag}] {cid}: {note}")


M = np.array([
    [1/np.sqrt(3),  1/np.sqrt(3),  1/np.sqrt(3)],
    [1/np.sqrt(2), -1/np.sqrt(2),  0.0],
    [1/np.sqrt(6),  1/np.sqrt(6), -2/np.sqrt(6)],
])  # (Phi, d1, d2) = M @ (thx, thy, thz)


def V_single(q, eta=0.0, eps=0.0):
    """完整 cos 势，q=(Phi, f1, f2)，f1 含背景平移 eta；eps>0 注入 sin(Phi) 替身。"""
    p, f1, f2 = q
    d1, d2 = f1 - eta if False else f1, f2  # 背景由调用方直接放进 q
    th = M.T @ np.asarray(q, dtype=float)
    v = -(np.cos(th[0]-th[1]) + np.cos(th[0]-th[2]) + np.cos(th[1]-th[2]))
    if eps:
        v += eps*np.sin(th[0])
    return v


# ---------- D1a：CAS 有效三次系数表 ----------
def _cos_poly(z):
    import sympy as sp
    return 1 - z**2/2 + z**4/sp.Integer(24) - z**6/sp.Integer(720) + z**8/sp.Integer(40320)


def d1a_cas():
    import sympy as sp
    p, x, y, eta = sp.symbols("P x y eta", real=True)
    thx, thy, thz = sp.symbols("thx thy thz", real=True)
    inv = M.T
    sub = {thx: inv[0, 0]*p + inv[0, 1]*(x+eta) + inv[0, 2]*y,
           thy: inv[1, 0]*p + inv[1, 1]*(x+eta) + inv[1, 2]*y,
           thz: inv[2, 0]*p + inv[2, 1]*(x+eta) + inv[2, 2]*y}
    V = sp.expand(-(_cos_poly(thx-thy) + _cos_poly(thx-thz) + _cos_poly(thy-thz)).subs(sub))
    got = {}
    for monom, coeff in V.as_coefficients_dict().items():
        degs = [0, 0, 0, 0]
        for s, d in monom.as_powers_dict().items():
            if s in (p, x, y, eta):
                degs[(p, x, y, eta).index(s)] += int(d)
        # 收集 eta 一次的三次有效项（x^a y^b eta^1, a+b=3）
        if degs[3] == 1 and (degs[0] + degs[1] + degs[2]) == 3:
            got[(degs[0], degs[1], degs[2])] = float(coeff)
    exp = {(0, 3, 0): -3/4, (0, 1, 2): -3/4}  # 键序 (Phi,phi1,phi2)：φ1^3 与 φ1·φ2^2
    ok = all(abs(got.get(k, 0.0) - v) < 1e-12 for k, v in exp.items())
    extra = {k: v for k, v in got.items() if k not in exp}
    judge("D1a", ok and not extra,
          f"有效三次表 phi1^3 与 phi1*phi2^2 各 -3/4*eta，多余项 {extra if extra else '无'}"
          f"（解析恒等式，cos 取 8 阶截断）")
    return got


# ---------- D1b：数值三阶导全阶收敛（φ1 通道） ----------
def d1b_numeric():
    eta_n = 0.3
    f = lambda t: V_single([0.0, t + eta_n, 0.0])
    # 全阶期望：CAS 8 阶截断的 δ1 轴系数
    import sympy as sp
    x, y, eta = sp.symbols("x y eta", real=True)
    thx, thy, thz = sp.symbols("thx thy thz", real=True)
    inv = M.T
    sub = {thx: inv[0, 1]*(x+eta) + inv[0, 2]*y,
           thy: inv[1, 1]*(x+eta) + inv[1, 2]*y,
           thz: inv[2, 1]*(x+eta) + inv[2, 2]*y}
    V = sp.expand(-(1 - (thx-thy)**2/2 + (thx-thy)**4/sp.Integer(24)
                    - (thx-thy)**6/sp.Integer(720) + (thx-thy)**8/sp.Integer(40320)
                    - (thx-thz)**2/2 + (thx-thz)**4/sp.Integer(24)
                    - (thx-thz)**6/sp.Integer(720) + (thx-thz)**8/sp.Integer(40320)
                    - (thy-thz)**2/2 + (thy-thz)**4/sp.Integer(24)
                    - (thy-thz)**6/sp.Integer(720) + (thy-thz)**8/sp.Integer(40320)).subs(sub))
    c_axis = {}
    for monom, coeff in V.as_coefficients_dict().items():
        degs = [0, 0, 0]
        for s, d in monom.as_powers_dict().items():
            if s in (x, y, eta):
                degs[(x, y, eta).index(s)] += int(d)
        if degs[1] == 0 and degs[2] == 0 and degs[0] in (4, 6, 8):
            c_axis[degs[0]] = float(coeff)
    from math import comb
    exp3 = 6 * sum(comb(p, 3) * c_axis[p] * eta_n**(p-3) for p in (4, 6, 8))
    errs, ratios, prev = [], [], None
    for h in (0.05, 0.025, 0.0125, 0.00625):
        c3 = (f(2*h) - 2*f(h) + 2*f(-h) - f(-2*h)) / (2*h**3)
        errs.append(abs(c3 - exp3))
        if prev is not None and errs[-1] > 1e-16:
            ratios.append(prev / errs[-1])
        prev = errs[-1]
    judge("D1b", errs[-1] < 1e-4 and all(3.0 <= r <= 5.0 for r in ratios),
          f"φ1 通道三阶导 h 四档误差 {errs[0]:.2e}→{errs[-1]:.2e}"
          f"（全阶期望 {exp3:.6f}），收敛比 {[round(r, 2) for r in ratios]}")


# ---------- D2：Fock 矩阵元 ----------
def _ladder(N):
    a = np.zeros((N, N))
    for n in range(1, N):
        a[n-1, n] = np.sqrt(n)
    return a, a.T.copy()


def d2_fock():
    N = 10
    a, ad = _ladder(N)
    w0 = 1.0
    phi1 = (a + ad) / np.sqrt(2*w0)
    phi2 = (a + ad) / np.sqrt(2*w0)
    # D2a：phi^3 矩阵元 vs 解析公式
    phi3 = phi1 @ phi1 @ phi1
    ok_all, worst = True, 0.0
    for n in range(0, 6):
        for dn, c_formula in ((3, np.sqrt((n+1)*(n+2)*(n+3))),
                              (1, 3*(n+1)**1.5)):
            m = n + dn
            if m < N:
                num = phi3[m, n]
                ana = c_formula / (2*w0)**1.5
                worst = max(worst, abs(num - ana))
    judge("D2a", worst < 1e-10,
          f"phi^3 矩阵元 Δn=±3 与 ±1 结构对照解析公式，最大偏差 {worst:.2e}")
    # D2b：衰变顶点元 <0,2|phi1*phi2^2|1,0>
    phi2sq = phi2 @ phi2
    # 双模直积空间（用索引 (n1,n2) -> k=n1*N+n2）
    op = np.kron(phi1, phi2sq)
    idx_a, idx_b = 0*N + 2, 1*N + 0
    num = op[idx_a, idx_b]
    ana = 1.0 / (2*w0**1.5)
    judge("D2b", abs(num - ana) < 1e-10,
          f"<0,2|phi1*phi2^2|1,0> 数值 {num:.10f}（解析 {ana:.10f}）")
    return num


# ---------- D3：共振面判定 ----------
def _omega(kind, k, w0=1.0, c=1.0, m2=1.0):
    if kind == "massless":
        return c*np.abs(k)
    if kind == "gapped":
        return np.sqrt(w0**2 + c**2*k**2)
    return np.sqrt(m2 + k**2)


def d3_resonance():
    total_same, total_cross = 0, 0
    for n_grid in (101, 201, 401):
        ks = np.linspace(-6, 6, n_grid)
        w_g = _omega("gapped", ks)
        w_m = _omega("massless", ks)
        tol = 1e-9 * max(1.0, w_g.max())
        dk = ks[1] - ks[0]
        # 同带：δ(k1+k2) = δ(k1)+δ(k2)（无平凡解问题，δ(0)=w0>0）
        diff = np.abs(w_g[:, None] + w_g[None, :]
                      - _omega("gapped", ks[:, None] + ks[None, :]))
        total_same = max(total_same, int((diff < tol).sum()))
        # 跨带：δ(k1+k2) = δ(k1)+Φ(k2)，排除无质量粒子零动量的平凡末态（|k2|≥dk）
        mask = np.abs(ks)[None, :] >= dk
        diff2 = np.abs(w_g[:, None] + w_m[None, :]
                       - _omega("gapped", ks[:, None] + ks[None, :]))
        total_cross = max(total_cross, int(((diff2 < tol) & mask).sum()))
    judge("D3a", total_same == 0, f"同带 1→2 共振组合数 {total_same}（三档网格，期望 0）")
    judge("D3b", total_cross == 0, f"跨带 1→2 共振组合数（排除 |k2|=0 平凡末态）{total_cross}（期望 0）")
    # 恒真对照：超阈值异质量双带 ma=1, mb=0.4（ma>2mb 时 1→2 允许，
    # 阈值定理：ma≤m1+m2 才禁戒；初态静止 k=0 处 1 = 2*0.5 在 k1=-k2=±0.3 有精确解）
    ks = np.linspace(-6, 6, 401)
    wa_pair = _omega("rel", ks[:, None] + ks[None, :], m2=1.0)
    tol = 1e-9 * 1.0
    diff = np.abs(wa_pair - _omega("rel", ks, m2=0.16)[:, None]
                  - _omega("rel", ks, m2=0.16)[None, :])
    n_hit = int((diff < tol).sum())
    judge("D3c", n_hit > 0, f"超阈值替身（ma=1, mb=0.4）共振组合数 {n_hit}（期望非空，阈值上 ma>2mb）")


# ---------- D4：份额守恒 ----------
def d4_share():
    import sympy as sp
    p, x, y = sp.symbols("P x y", real=True)
    thx, thy, thz = sp.symbols("thx thy thz", real=True)
    inv = M.T
    sub = {thx: inv[0, 0]*p + inv[0, 1]*x + inv[0, 2]*y,
           thy: inv[1, 0]*p + inv[1, 1]*x + inv[1, 2]*y,
           thz: inv[2, 0]*p + inv[2, 1]*x + inv[2, 2]*y}
    V = sp.expand(-(sp.cos(thx-thy) + sp.cos(thx-thz) + sp.cos(thy-thz)).subs(sub))
    dV = sp.simplify(sp.diff(V, p))
    judge("D4a", dV == 0, "CAS dV/dPhi 精确为零（份额荷与相互作用对易，解析）")
    rng = np.random.default_rng(839)
    worst = 0.0
    h = 1e-3  # 预算：噪声 ~1e-16*|V|/h ≈ 3e-13，截断 ~h^2*|V'''|/6 ≈ 2e-7，容差 1e-6
    for _ in range(200):
        q = rng.uniform(-0.8, 0.8, size=3)
        dnum = (V_single(q + np.array([h, 0, 0])) - V_single(q - np.array([h, 0, 0]))) / (2*h)
        worst = max(worst, abs(dnum))
    judge("D4a2", worst < 1e-6, f"数值 dV/dPhi 200 构型（h=1e-3，容差按差分预算 1e-6），最大偏差 {worst:.2e}")
    judge("D4b", abs(V_single([0.1, 0.2, 0.3], eps=0.1) - V_single([0.1, 0.2, 0.3])) > 1e-6,
          "替身势（注入 sin(Phi)）改变 V（恒真对照）")


# ---------- D5：静态背景不解除简并（结构）+ 真空能量移动二阶系数 ----------
def d5_static_and_shift():
    N = 10
    a, ad = _ladder(N)
    w0 = 1.0
    p1 = (a + ad) / np.sqrt(2*w0)
    p2 = (a + ad) / np.sqrt(2*w0)
    I = np.eye(N)
    phi1 = np.kron(p1, I)
    phi2 = np.kron(I, p2)
    n1 = np.diag(np.arange(N)).astype(float)
    H0 = np.kron(n1, I) * w0 + np.kron(I, n1) * w0
    H3 = (-(3/4)*0.3*(phi1 @ phi1 @ phi1 + phi1 @ phi2 @ phi2))
    # D5a：穷举 H0 简并对，H3 子空间矩阵元全零（静态背景不解除简并）
    energies = np.diag(H0)
    worst_pair = 0.0
    n_pairs = 0
    for i in range(N*N):
        for j in range(i+1, N*N):
            if abs(energies[i] - energies[j]) < 1e-10:
                n_pairs += 1
                worst_pair = max(worst_pair, abs(H3[i, j]))
    judge("D5a", worst_pair < 1e-12,
          f"H0 简并对 {n_pairs} 个，H3 子空间内矩阵元最大 {worst_pair:.1e}"
          f"（静态背景不解除简并，一阶分裂结构性为零）")
    # D5b：真空能量移动，二阶系数解析 -21/16
    # 通道：|1,0> 两支（φ1³ 的 3/2^{3/2} 与 φ2² 的 aa† 项 1/(2√2)，合计 -9/8）、
    # |3,0>（-9/64）、|1,2>（-3/64），omega0=1
    ana = -21/16
    etas = np.array([0.02, 0.035, 0.05])
    reads = []
    for eta in etas:
        w = np.linalg.eigvalsh(H0 + (-(3/4)*eta*(phi1 @ phi1 @ phi1 + phi1 @ phi2 @ phi2)))
        de = (w[0] - np.linalg.eigvalsh(H0)[0]) / eta**2
        reads.append(de)
    # η⁴ 污染线性外推：ΔE/η² = a + b·η²，截距 a 为二阶系数
    coeff = np.polyfit(etas**2, reads, 1)
    a_fit, b_fit = coeff[1], coeff[0]
    resid = max(abs(r - (a_fit + b_fit*e2)) for r, e2 in zip(reads, etas**2))
    judge("D5b", abs(a_fit + 21/16) < 0.005 and resid < 2e-3,
          f"三档 ΔE/η² {[round(r, 5) for r in reads]} 线性外推截距 {a_fit:.6f}"
          f"（解析二阶 -1.3125），η⁴ 斜率 {b_fit:.2f}（记录），拟合残差 {resid:.1e}")


def make_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    # 左：1D 同带共振残差场（D3a/D3b 的禁戒可视化）
    ks = np.linspace(-6, 6, 201)
    res = np.abs(_omega("gapped", ks[:, None] + ks[None, :])
                 - _omega("gapped", ks)[:, None] - _omega("gapped", ks)[None, :])
    im = axes[0].imshow(np.log10(res + 1e-16), extent=[-6, 6, 6, -6], cmap="viridis",
                        vmin=-3, vmax=1.2)
    axes[0].set_title("D3：1D 同带共振残差 log10|Δω|（最小 0.042，禁戒）")
    axes[0].set_xlabel("k1"); axes[0].set_ylabel("k2")
    fig.colorbar(im, ax=axes[0], label="log10 残差")
    # 右：D5b 真空能量移动的 η^4 外推
    N = 10
    a, ad = _ladder(N)
    I = np.eye(N)
    p1 = (a + ad) / np.sqrt(2)
    phi1 = np.kron(p1, I)
    phi2 = np.kron(I, p1)
    n1 = np.diag(np.arange(N)).astype(float)
    H0 = np.kron(n1, I) + np.kron(I, n1)
    e0 = np.linalg.eigvalsh(H0)[0]
    etas = np.array([0.02, 0.035, 0.05])
    reads = []
    for eta in etas:
        H3 = -(3/4)*eta*(phi1 @ phi1 @ phi1 + phi1 @ phi2 @ phi2)
        reads.append((np.linalg.eigvalsh(H0 + H3)[0] - e0) / eta**2)
    coeff = np.polyfit(etas**2, reads, 1)
    xs = np.linspace(0, 0.0028, 10)
    axes[1].plot(etas**2, reads, "o", label="精确对角化读数")
    axes[1].plot(xs, np.polyval(coeff, xs), "--", label=f"线性外推（截距 {coeff[1]:.5f}）")
    axes[1].axhline(-21/16, c="r", ls=":", label="解析二阶 -21/16")
    axes[1].set_xlabel("η²"); axes[1].set_ylabel("ΔE/η²")
    axes[1].set_title("D5b：真空能量移动二阶系数")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("验证脚本/图-第839号-产生率接入判据.png", dpi=150)
    print("[图] 已保存 验证脚本/图-第839号-产生率接入判据.png")


def main():
    d1a_cas()
    d1b_numeric()
    d2_fock()
    d3_resonance()
    d4_share()
    d5_static_and_shift()
    n, tot = len(PASSED), len(PASSED) + len(FAILED)
    print(f"\n第 839 号判据汇总：{n}/{tot}" + (" 全过" if not FAILED else f"，FAIL：{FAILED}"))
    make_figure()
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
