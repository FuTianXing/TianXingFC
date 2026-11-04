# -*- coding: utf-8 -*-
"""第 1291 号：带限微积分读数与差分算符区分（攻坚计划阶段一微积分分支首项验证）。

理论期望（先于实现写定，见内部草稿注记 §六）：
  E-J1a  带限档 sinc 导数读数与解析导数逐点吻合 ≤ 3e-10（低频 r ∈ {0.05, 0.1, 0.2}）；
  E-J1b  低频段（单模，r ∈ {0.05, 0.1, 0.2}）中心差分偏差与完整解析式 |1−sin(θ)/θ|
         逐档吻合至相对 5%，且偏差为小量（≤ 0.07，即差分近似在低频成立的量级主张）；
  E-J2a  高频档 sinc 读数与解析导数逐点吻合 ≤ 3e-10（r ∈ {0.8, 0.9, 0.95}）；
  E-J2b  高频段（单模，r ∈ {0.8, 0.9, 0.95}）中心差分偏差与解析式 |1−sin(θ)/θ|
         逐档吻合至相对 5%（大偏差可见：0.76 / 0.90 / 0.95）；
  E-J3a  带限档梯形求和 l_P·Σf 与解析积分 L·c_0 吻合 ≤ 3e-10（r ∈ {0.2,...,0.95}）；
  E-J3b  非带限构型（谱含 |m| = N 模）混叠偏差与折叠预测 L·2·Re(c_N) 吻合至相对 5%，
         且显著非零；
  E-J3c  同一谱加密格点（N→3N，Nyquist 越过谱支撑）后混叠偏差归零 ≤ 3e-10。

容差来源：周期带限构造（有限傅里叶模）使插值与求和代数精确，误差预算为浮点求和
  舍入经高频乘子 2πM/L 放大（实测 8.3e-14@M=1、3.5e-12@M=13、1.06e-10@M=61，
  随 M 超线性增长），判据容差取 3e-10；解析式对照按相对 5% 判。
判据对象类型：算符判据（读数算符相对解析基准的偏差）。
可逆性等级：J1a、J2a、J2b、J3a、J3b、J3c 判据稳健（代数精确、解析式对照）；
  J1b 的「低频小量」主张依赖档位选取，判据敏感。

过程记录（三轮调试教训，2026-11-05）：
  一、非周期 sinc 核截断求和对周期函数条件收敛慢（核衰减 1/u，周期像相干叠加，
      截断 ±60 实测偏差 0.54），实现对照改用周期 Dirichlet 导数核（带限周期类内
      与非周期 sinc 等价）。
  二、双向对表的对照设计须以「判据形式在错误对象/错误预测上 FAIL」为准：高频档
      中心差分偏差已饱和 ~0.9，幅度出错类对照（单侧差分实测 0.951、漏因子类）
      与正确偏差贴同值，区分不开；改用错误预测对照（θ²/6 代入判据形式须 FAIL）。
  三、随机谱 max 偏差是全谱加权量，与最高模单模预测不同构型，判据量协议不稳定
      （前两轮实测 0.613 vs 0.898 不符）；解析式对照的判据量一律取单模构型。
"""
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ---------------- 常量与构造层 ----------------

L = 1.0          # 周期
N = 128          # 基准格点数
M_N = N // 2     # Nyquist 模数
rng = np.random.default_rng(1291)

TOL_FLOAT = 3e-10  # 浮点预算：显式求和噪声经高频乘子 2πM/L 放大（M=61 时 ≈383），
                   # 实测 8.3e-14@M=1、3.5e-12@M=13、1.06e-10@M=61（超线性增长），
                   # 判据容差取实测最高值 ×3；实现错误量级 ~1e2，区分度仍 >10 个量级
TOL_REL = 0.05     # 解析式对照的相对容差


def make_spectrum(M, seed_obj=None):
    """物理谱：|m| ≤ M，实值化 c_{-m} = conj(c_m)。返回 (m_arr, c_arr)。"""
    r = rng if seed_obj is None else seed_obj
    m_pos = np.arange(1, M + 1)
    c_pos = r.normal(size=M) * np.exp(1j * r.uniform(0, 2 * np.pi, M))
    m_arr = np.concatenate([-m_pos[::-1], [0], m_pos])
    c_arr = np.concatenate([np.conj(c_pos)[::-1], [0.0 + 0j], c_pos])
    return m_arr, c_arr


def sample_grid(m_arr, c_arr, N_grid):
    """物理谱 → N 格点采样。M > N/2 时混叠自然发生（欠采样）。"""
    n = np.arange(N_grid)
    return (c_arr[:, None] * np.exp(2j * np.pi * m_arr[:, None] * n[None, :] / N_grid)).sum(axis=0)


def fft_coeffs(f_n, N_grid):
    """格点值 → N 长谱（带限时等于物理谱；欠采样时为混叠谱）。"""
    return np.fft.fft(f_n) / N_grid


def bandlimited_read_deriv(f_n, N_grid):
    """带限导数读数（周期 sinc / Dirichlet 通道）：格点值 → FFT 谱 → 乘子 i·2πm/L → 逆变换。

    仅当谱带限（|m| < N/2）时等于物理导数；本判据全部在此条件下调用。
    """
    c_read = fft_coeffs(f_n, N_grid)
    m = np.fft.fftfreq(N_grid, d=1.0 / N_grid)
    return N_grid * np.fft.ifft((2j * np.pi * m / L) * c_read)


def central_diff(f_n, N_grid):
    """中心差分 (f(n+1)-f(n-1))/(2 l_P)，周期边界。"""
    lP = L / N_grid
    return (np.roll(f_n, -1) - np.roll(f_n, 1)) / (2 * lP)


def forward_diff(f_n, N_grid):
    """单侧差分 (f(n+1)-f(n))/l_P，仅用于过程对照记录。"""
    lP = L / N_grid
    return (np.roll(f_n, -1) - f_n) / lP


def analytic_from_spectrum(m_arr, c_arr, N_grid):
    """物理谱的解析导数（格点值）：谱折叠到 N 长后乘子 i·2πm/L（独立基准通道）。"""
    c_phys = np.zeros(N_grid, dtype=complex)
    c_phys[m_arr % N_grid] = c_arr
    m = np.fft.fftfreq(N_grid, d=1.0 / N_grid)
    return N_grid * np.fft.ifft((2j * np.pi * m / L) * c_phys)


# ---------------- 实现层前置检查 ----------------

def smoke_single_mode():
    """冒烟：m=1 单模，sinc 读数与解析导数逐点一致（浮点级），量级合理。"""
    m_arr, c_arr = make_spectrum(1)
    f_n = sample_grid(m_arr, c_arr, N)
    read = bandlimited_read_deriv(f_n, N)
    exact = analytic_from_spectrum(m_arr, c_arr, N)
    err = np.max(np.abs(read - exact))
    assert err <= TOL_FLOAT, f"单模冒烟失败：误差 {err:.3e}"
    assert np.max(np.abs(f_n.imag)) <= 1e-13, "实值构造出现虚部"
    expect_scale = 2 * np.pi / L * 2 * np.abs(c_arr[-1])
    assert 0.5 * expect_scale <= np.max(np.abs(read)) <= 2 * expect_scale, "读数量级异常"
    return err


def smoke_dirichlet_kernel():
    """实现层前置检查：Dirichlet 导数核直接求和 vs FFT 乘子通道（小 N）。

    周期带限插值核为周期化 sinc（Dirichlet 核），与非周期 Whittaker sinc 在
    带限周期类内给出同一函数（带限插值唯一性）。非周期 sinc 截断求和对周期
    函数条件收敛慢（教训一），对照走 Dirichlet 核 N 项精确求和。
    """
    n_small = 16
    m_arr, c_arr = make_spectrum(5)
    f16 = sample_grid(m_arr, c_arr, n_small).real
    x = np.arange(n_small) * (L / n_small)
    read_fft = bandlimited_read_deriv(f16, n_small).real
    v = (x[:, None] - x[None, :]) / L
    with np.errstate(divide="ignore", invalid="ignore"):
        num = np.pi * ((n_small - 1) * np.cos((n_small - 1) * np.pi * v) * np.sin(np.pi * v)
                       - np.sin((n_small - 1) * np.pi * v) * np.cos(np.pi * v))
        core = np.where(np.abs(v) < 1e-10, 0.0, num / (n_small * np.sin(np.pi * v) ** 2))
    read_direct = (core @ f16) / L
    err = np.max(np.abs(read_fft - read_direct))
    assert err <= 1e-10, f"Dirichlet 核求和与 FFT 通道不一致：{err:.3e}"
    return err


def assert_bandlimited(f_n, M, N_grid):
    """构型自检：FFT 读回谱在 |m| > M 为零（构造声明与实现单源）。"""
    c_read = fft_coeffs(f_n, N_grid)
    m = np.fft.fftfreq(N_grid, d=1.0 / N_grid)
    outside = np.abs(m) > M + 0.5
    assert np.max(np.abs(c_read[outside])) <= 1e-12, "谱支撑越界：构造与声明不符"


def double_table():
    """双向对表：判据在错误读数核与错误预测上必须实测 FAIL（区分力证明）。

    对照一：恒等核（读数 = f 而非 f'）代入 E-J2a 判据形式 → FAIL。
    对照二（恒真检验）：错误预测 θ²/6（低频泰勒式）代入 E-J2b 判据形式 → FAIL。
    构型取单模（与主判据同构型；教训三：随机谱 max 偏差与单模预测不同构型）。
    注：θ→π 档中心差分偏差已饱和 ~0.9，幅度出错类对照（单侧差分实测 1.130、
    漏因子类 ~0.95）与正确偏差贴同值，区分不开，故弃用幅度类对照。
    """
    m0 = int(round(0.9 * M_N))
    amp = np.array([0.5 * np.exp(1j * 0.7)])
    f1 = sample_grid(np.array([m0]), amp, N)
    ex1 = analytic_from_spectrum(np.array([m0]), amp, N)
    th = 2 * np.pi * m0 / L * (L / N)

    # 对照一：恒等核
    e1 = np.max(np.abs(f1 - ex1))
    assert e1 > 1.0, f"对照一未区分（恒等核被判据放行？）：{e1:.3e}"

    # 对照二：正确预测基线 PASS + 错误预测 FAIL
    pred_correct = abs(1 - np.sin(th) / th)
    err_central = np.max(np.abs(central_diff(f1, N) - ex1)) / np.max(np.abs(ex1))
    assert abs(err_central / pred_correct - 1) <= TOL_REL, f"中心差分与解析预测不符：{err_central:.3e} vs {pred_correct:.3e}"
    pred_wrong = th ** 2 / 6
    assert abs(err_central / pred_wrong - 1) > 3 * TOL_REL, "判据对错误预测（θ²/6）未拒绝：恒真风险"
    err_forward = np.max(np.abs(forward_diff(f1, N) - ex1)) / np.max(np.abs(ex1))
    return e1, err_central, err_forward


# ---------------- 判据循环 ----------------

def run_J1():
    """J1：低频档。E-J1a sinc 浮点精确（随机谱）；E-J1b 单模解析式逐档吻合 + 小量主张。"""
    ratios = [0.05, 0.1, 0.2]
    rows_a = []
    for r in ratios:
        M = int(round(r * M_N))
        m_arr, c_arr = make_spectrum(M)
        f_n = sample_grid(m_arr, c_arr, N)
        assert_bandlimited(f_n, M, N)
        exact = analytic_from_spectrum(m_arr, c_arr, N)
        read = bandlimited_read_deriv(f_n, N)
        rows_a.append((r, M, np.max(np.abs(read - exact))))
    j1a = all(row[2] <= TOL_FLOAT for row in rows_a)
    # E-J1b：单模三档，中心差分偏差与解析式 |1−sin(θ)/θ| 吻合至 5%，且为小量
    rows_b, j1b = [], True
    for r in ratios:
        M = int(round(r * M_N))
        f1 = sample_grid(np.array([M]), np.array([0.5 * np.exp(1j * 0.7)]), N)
        ex1 = analytic_from_spectrum(np.array([M]), np.array([0.5 * np.exp(1j * 0.7)]), N)
        th = 2 * np.pi * M / L * (L / N)
        pred = abs(1 - np.sin(th) / th)
        got = np.max(np.abs(central_diff(f1, N) - ex1)) / np.max(np.abs(ex1))
        ok = abs(got / pred - 1) <= TOL_REL and got <= 0.07
        rows_b.append((r, M, got, pred, ok))
        j1b = j1b and ok
    return j1a, j1b, rows_a, rows_b


def run_J2():
    """J2：高频档。E-J2a sinc 浮点精确（随机谱）；E-J2b 单模大偏差与解析式吻合。"""
    ratios = [0.8, 0.9, 0.95]
    rows_a, rows_b = [], []
    for r in ratios:
        M = int(round(r * M_N))
        m_arr, c_arr = make_spectrum(M)
        f_n = sample_grid(m_arr, c_arr, N)
        assert_bandlimited(f_n, M, N)
        exact = analytic_from_spectrum(m_arr, c_arr, N)
        read = bandlimited_read_deriv(f_n, N)
        rows_a.append((r, M, np.max(np.abs(read - exact))))
        f1 = sample_grid(np.array([M]), np.array([0.5 * np.exp(1j * 0.7)]), N)
        ex1 = analytic_from_spectrum(np.array([M]), np.array([0.5 * np.exp(1j * 0.7)]), N)
        th = 2 * np.pi * M / L * (L / N)
        pred = abs(1 - np.sin(th) / th)
        got = np.max(np.abs(central_diff(f1, N) - ex1)) / np.max(np.abs(ex1))
        rows_b.append((r, M, got, pred, abs(got / pred - 1) <= TOL_REL))
    j2a = all(row[2] <= TOL_FLOAT for row in rows_a)
    j2b = all(row[4] for row in rows_b)
    return j2a, j2b, rows_a, rows_b


def run_J3():
    """J3：梯形求和与混叠诊断。"""
    ratios = [0.2, 0.4, 0.6, 0.8, 0.95]
    rows_a = []
    for r in ratios:
        M = int(round(r * M_N))
        m_arr, c_arr = make_spectrum(M)
        f_n = sample_grid(m_arr, c_arr, N)
        assert_bandlimited(f_n, M, N)
        trap = (L / N) * np.sum(f_n.real)
        c0 = c_arr[m_arr == 0][0].real
        rows_a.append((r, abs(trap - L * c0)))
    j3a = all(row[1] <= TOL_FLOAT for row in rows_a)
    # E-J3b：非带限构型（M = N+3 > Nyquist），梯形求和的混叠折叠
    M_over = N + 3
    m_arr, c_arr = make_spectrum(M_over)
    f_over = sample_grid(m_arr, c_arr, N)
    trap_over = (L / N) * np.sum(f_over.real)
    c0 = c_arr[m_arr == 0][0].real
    alias_err = trap_over - L * c0
    cN = c_arr[m_arr == N][0]
    pred_alias = L * 2 * cN.real  # 模 ±N 折叠进零频：L·(c_N + c_{-N}) = L·2Re(c_N)
    j3b = (abs(alias_err) > 1e-6) and (abs(alias_err / pred_alias - 1) <= TOL_REL)
    # E-J3c：加密 N→3N，Nyquist = 1.5N > M_over，混叠消除
    f3 = sample_grid(m_arr, c_arr, 3 * N)
    trap3 = (L / (3 * N)) * np.sum(f3.real)
    alias_err3 = trap3 - L * c0
    j3c = abs(alias_err3) <= TOL_FLOAT
    return j3a, j3b, j3c, rows_a, alias_err, pred_alias, alias_err3, M_over


def make_figures(rows1a, rows1b, rows2a, rows2b, rows3, alias_err, pred_alias, alias_err3):
    """图 1：导数读数偏差 vs 带宽比（J1/J2 合并）。图 2：梯形求和偏差与混叠诊断。"""
    import os
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=150)
    r_all = [row[0] for row in rows1a] + [row[0] for row in rows2a]
    e_sinc = [row[2] for row in rows1a] + [row[2] for row in rows2a]
    r_cd = [row[0] for row in rows1b] + [row[0] for row in rows2b]
    e_cd = [row[2] for row in rows1b] + [row[2] for row in rows2b]
    ax.semilogy(r_all, [max(e, 1e-17) for e in e_sinc], "o-", color="#1f77b4", label="sinc 读数偏差（随机谱）")
    ax.semilogy(r_cd, e_cd, "s-", color="#d62728", label="中心差分偏差（单模）")
    rr = np.linspace(0.05, 0.95, 200)
    th = rr * np.pi
    ax.semilogy(rr, np.abs(1 - np.sin(th) / th), "--", color="gray", label="解析预测 $1-\\sin(\\pi r)/(\\pi r)$")
    ax.axhline(3e-10, color="#2ca02c", lw=0.8, ls=":", label="浮点判据容差 $3\\times10^{-10}$")
    ax.set_xlabel("带宽比 $r = M/M_N$")
    ax.set_ylabel("导数读数相对偏差")
    ax.set_title("第 1291 号：带限导数读数（sinc）与差分算符的区分（J1/J2）")
    ax.legend(fontsize=8)
    fig.tight_layout()
    p1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "图-p1291-带限导数读数与差分算符区分.png")
    fig.savefig(p1)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=150)
    r3 = [row[0] for row in rows3]
    e3 = [max(row[1], 1e-17) for row in rows3]
    ax.semilogy(r3, e3, "o-", color="#1f77b4", label="带限档：梯形求和与解析积分之差")
    ax.bar([1.06], [abs(alias_err)], width=0.05, color="#d62728", label="非带限（谱含 $|m|=N$）：混叠偏差")
    ax.bar([1.13], [max(alias_err3, 1e-17)], width=0.05, color="#9467bd", label="同一谱加密 $N\\to 3N$：混叠消除")
    ax.axhline(3e-10, color="#2ca02c", lw=0.8, ls=":", label="浮点判据容差 $3\\times10^{-10}$")
    ax.set_xlabel("带宽比（带限档）与构型（右侧两柱）")
    ax.set_ylabel("梯形求和偏差（绝对值）")
    ax.set_title("第 1291 号：梯形求和的带限精确性与混叠诊断（J3）")
    ax.legend(fontsize=8)
    fig.tight_layout()
    p2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "图-p1291-梯形求和精确性与混叠诊断.png")
    fig.savefig(p2)
    plt.close(fig)
    return p1, p2


def main():
    print("=" * 72)
    print("第 1291 号：带限微积分读数与差分算符区分")
    print("=" * 72)
    print("[冒烟] 单模构型 sinc 读数 vs 解析导数：", end="")
    e1 = smoke_single_mode()
    print(f"PASS（最大误差 {e1:.3e}）")
    print("[冒烟] Dirichlet 导数核求和 vs FFT 通道（N=16）：", end="")
    e2 = smoke_dirichlet_kernel()
    print(f"PASS（最大误差 {e2:.3e}）")
    print("[自检] 双向对表（恒等核、错误预测对照）：", end="")
    e_dt, ec, ef = double_table()
    print(f"PASS（恒等核偏差 {e_dt:.3e}，中心差分 {ec:.3f}，单侧差分 {ef:.3f}）")

    j1a, j1b, rows1a, rows1b = run_J1()
    print("\n[J1] 低频档")
    for (r, M, e_s) in rows1a:
        print(f"  r={r:4.2f}  M={M:3d}  sinc 偏差 {e_s:.3e}")
    for (r, M, got, pred, ok) in rows1b:
        print(f"  单模 r={r:4.2f}: 中心差分 {got:.3e} vs 解析 {pred:.3e}  {'PASS' if ok else 'FAIL'}")
    print(f"  E-J1a {'PASS' if j1a else 'FAIL'}   E-J1b {'PASS' if j1b else 'FAIL'}")

    j2a, j2b, rows2a, rows2b = run_J2()
    print("\n[J2] 高频档")
    for (r, M, e_s) in rows2a:
        print(f"  r={r:4.2f}  M={M:3d}  sinc 偏差 {e_s:.3e}")
    for (r, M, got, pred, ok) in rows2b:
        print(f"  单模 r={r:4.2f}: 中心差分 {got:.4f} vs 解析 {pred:.4f}  {'PASS' if ok else 'FAIL'}")
    print(f"  E-J2a {'PASS' if j2a else 'FAIL'}   E-J2b {'PASS' if j2b else 'FAIL'}")

    j3a, j3b, j3c, rows3, alias_err, pred_alias, alias_err3, M_over = run_J3()
    print("\n[J3] 梯形求和与混叠诊断")
    for (r, e) in rows3:
        print(f"  r={r:4.2f}  梯形偏差 {e:.3e}")
    print(f"  非带限（M={M_over}）混叠偏差 {alias_err:.6f} vs 折叠预测 {pred_alias:.6f}  {'PASS' if j3b else 'FAIL'}")
    print(f"  加密 N→3N 后混叠偏差 {alias_err3:.3e}  {'PASS（归零）' if j3c else 'FAIL'}")
    print(f"  E-J3a {'PASS' if j3a else 'FAIL'}   E-J3b {'PASS' if j3b else 'FAIL'}   E-J3c {'PASS' if j3c else 'FAIL'}")

    n_pass = sum([j1a, j1b, j2a, j2b, j3a, j3b, j3c])
    print("\n" + "=" * 72)
    print(f"判据总计：{n_pass}/7 通过（E-J1a, E-J1b, E-J2a, E-J2b, E-J3a, E-J3b, E-J3c）")
    print("=" * 72)

    p1, p2 = make_figures(rows1a, rows1b, rows2a, rows2b, rows3, alias_err, pred_alias, alias_err3)
    print(f"[图] {p1}")
    print(f"[图] {p2}")
    return n_pass


if __name__ == "__main__":
    main()
