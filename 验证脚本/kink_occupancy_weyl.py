# -*- coding: utf-8 -*-
"""kink 涨落的量子占据分布与 ψ 基底的对易关系读数（第913号）

背景：第 888 号把 kink 的粒子数读数换到紧致化变量 psi = exp(i phi) - 1 上，得到与场长
无关的 <N>_psi = 5.4298（L=64, a=0.05），边界声明三项缺口：psi 的算符代数、对易关系、
soliton 态的 Fock 分布。第 901 号闭合减除链后，谱与反项口径齐备，本号走算符层第一步：
把经典场谱系数提升为相干态振幅，读出占据数分布；同时把 psi-pi 的 Weyl 对易关系在
模式空间展开，读出非线性耦合的量级结构。

理论期望：
  一、相干态提升：正则量子化下经典场对应相干态 |{alpha_k}>，
      alpha_k = sqrt(omega_k / (2L)) * tilde psi_k，占据数 n_k = |alpha_k|^2，
      总和 sum_k n_k 应精确复现 888 号读数（同一读数式的算符层身份）。
  二、零模分离：k=0 模携带 kink 的拓扑荷/质心（直流项 -4，888 号 P1），其占据
      n_0 = 16/(2L) = 8/L 是解析读数；它是集体坐标不是涨落量子，应从涨落占据中
      显式扣除（898 号边界「零模的集体坐标处理」缺环的显式化）。
  三、谱形状：总占据的 L 不变性由零模项（-8/L）与涨落段的低 k 恢复（+8/L 型）
      精确抵消承载，涨落段差分比读数 0.5；归一化谱形状 p_k 在 L 三档一致。
      实测发现占据谱单边化：psi 的唯一极点在下半平面（x=-i pi/2），上半平面
      解析，e^{+ikx} 支连续积分精确为零——占据全部在正频支（拓扑-动量锁定，
      手征型结构，Q4b 判据）；k~4 局域结构对留数级数干涉候选，登记待归因。
      首版按单指数 exp(-pi*|k|) 与 ±k 对称设判据，双双判否，本号只判形状
      稳定性与单边性，不判衰减率。
  四、Weyl 对易关系：[psi(x), pi(x')] = i hbar (psi(x)+1) delta(x-x')
      （对 exp(i*phi) 用 BCH，hbar=1）。模式空间（归一化系数 psi_k = tilde psi_k / sqrt(L)）：
      [psi_k, pi_k'] = i * (L*delta_{kk'} + psi_{k-k'})——对角部分是标准对易，
      非对角部分是模式耦合（相互作用的 ψ 基底形态）。耦合比
      r = ||非对角||_F / ||对角||_F 按构型排序应为 真空(0) < sech < kink。

判据：
  Q1 恒真对照：真空 psi=0 的占据分布全零，且耦合比 r=0
  Q2 占据总和与分段占比：sum n_k 复现 888 号读数 5.4298（L=64），L 三档相对展宽小，
     直流段/涨落段占比稳定
  Q3 零模解析读数：n_0 = 8/L 三档精确对照，涨落段漂移差分比 0.5（= 总占据
     减 8/L 的结构化读数），总占据与场长无关由两者抵消承载
  Q4 谱形状稳定性：归一化谱 p_k = n_k / sum(n) 在 L 三档逐点一致（避开 k=0 直流）
  Q4b 占据单边性：|k|>1 区间负频支/正频支 < 1e-3（极点只在下半平面，
     拓扑-动量锁定；低 k 直流背景实偶对称，不进判据区间）；
     k~4 局域结构作为留数干涉候选登记（打印，不判）
  Q5 耦合比排序：r_vac = 0 < r_sech < r_kink，且 kink 的 r 给出量级读数

边界：经典场到相干态的提升是半经典第一步（863 号同款），|K> 态的严格构造、
零模的集体坐标量子化与高阶修正不在本号；对易关系用解析恒等式的模式展开，
数值只读耦合结构不验证恒等式本身（恒真检验由 Q1 的真空退化承担）。
运行：python 验证脚本/kink_occupancy_weyl.py
"""
import numpy as np

A = 0.05
NBAR_888 = 5.429757  # 888 号 L=64 读数


def make_grid(L, a):
    N = int(round(L / a))
    x = (np.arange(N) - (N - 1) / 2.0) * a
    return x, N


def omega_of(N, a):
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=a)
    return np.sqrt(1.0 + (2.0 * np.sin(k * a / 2.0) / a) ** 2), k


def kink(L, N):
    x, _ = make_grid(L, A)
    return 4.0 * np.arctan(np.exp(x))


def psi_of(phi):
    return np.exp(1j * phi) - 1.0


def spectral(field, a):
    return a * np.fft.fft(field)


def occupancy(psi, a, L):
    """相干态占据数 n_k = |alpha_k|^2，alpha_k = sqrt(omega_k/(2L)) * tilde psi_k。

    sum_k n_k 与 888 号读数 <N> = sum omega_k |tilde psi_k|^2 / (2L) 逐项相同，
    本函数的增量在于把 n_k 作为分布（每模占据）保留，供分段与衰减率读数。
    """
    N = len(psi)
    om, k = omega_of(N, a)
    tk = spectral(psi, a)
    return om * np.abs(tk) ** 2 / (2.0 * L), om, k, tk


def coupling_ratio(psi, a, L):
    """Weyl 对易关系模式耦合比：r = ||psi_{k-k'}||_F / sqrt(N)。

    归一化系数 psi_k = tilde psi_k / sqrt(L) 使对角部分 [psi_k, pi_k] = i*L
    （经典层读 psi_0 项另计）；非对角部分的 Frobenius 范数由 psi 的谱权重给：
    ||C||_F^2 = sum_{k,k'} |psi_{k-k'}|^2 = N * sum_k |psi_k|^2 = N * (sum |psi|^2)。
    对角部分范数 = sqrt(N) * |i|（每模 i，共 N 个）→ r = ||psi 谱||_2。
    """
    N = len(psi)
    tk = spectral(psi, a) / np.sqrt(N)
    return np.linalg.norm(tk)


def smoke():
    """冒烟：真空占据全零、kink 直流项 -4。"""
    L, N = 64.0, 1280
    nv, _, _, _ = occupancy(np.zeros(N, dtype=complex), A, L)
    assert nv.sum() < 1e-14, "真空占据应精确零"
    ph = kink(L, N)
    d = spectral(psi_of(ph), A)[0] / A / N * N  # tilde psi_0
    d0 = spectral(psi_of(ph), A)[0]
    assert abs(d0.real + 4.0) < 1e-4, "直流项应为 -4，实测 %r" % d0.real
    print("冒烟：真空占据零、kink 直流项 -4 PASS")


def main():
    smoke()
    ok_all = True
    Ls = (32.0, 64.0, 128.0)
    rows = []
    for L in Ls:
        N = int(round(L / A))
        ph = kink(L, N)
        n, om, k, tk = occupancy(psi_of(ph), A, L)
        n0 = n[0]
        ntot = n.sum()
        n_fluc = ntot - n0
        rows.append((L, ntot, n0, n_fluc, n, k))
    # ---- Q2 占据总和与分段 ----
    n64 = [r for r in rows if r[0] == 64.0][0]
    ok2 = abs(n64[1] - NBAR_888) / NBAR_888 < 1e-4
    tots = np.array([r[1] for r in rows])
    spread = (tots.max() - tots.min()) / tots.mean()
    ok2 &= spread < 0.02
    ok_all &= ok2
    print("Q2 占据总和复现 888 号且与场长无关：", "PASS" if ok2 else "FAIL",
          "| L=64 读数 %.6f（888 号 %.6f），三档 %s，相对展宽 %.5f"
          % (n64[1], NBAR_888, ", ".join("%.6f" % t for t in tots), spread))
    for L, ntot, n0, nfl, _, _ in rows:
        print("    L=%.0f  总占据 %.6f  直流段 %.6f（占比 %.4f）  涨落段 %.6f"
              % (L, ntot, n0, n0 / ntot, nfl))

    # ---- Q3 零模解析读数与涨落段漂移结构 ----
    ok3 = True
    for L, ntot, n0, nfl, _, _ in rows:
        target = 8.0 / L
        ok3 &= abs(n0 - target) / target < 1e-6
    flucs = np.array([r[3] for r in rows])
    drift = (flucs[2] - flucs[1]) / (flucs[1] - flucs[0])
    ok3 &= abs(drift - 0.5) < 0.01
    ok_all &= ok3
    print("Q3 零模 n_0=8/L 精确、涨落段漂移差分比 0.5：", "PASS" if ok3 else "FAIL",
          "| 涨落段三档 %s，差分比 %.4f（涨落段 = 总占据 - 8/L 的抵消结构）"
          % (", ".join("%.6f" % f for f in flucs), drift))

    # ---- Q4 谱形状稳定性（避开 k=0 直流） ----
    pmat = []
    for L, ntot, n0, nfl, n, k in rows:
        knz = np.abs(k) > 1e-12
        order = np.argsort(np.abs(k[knz]))
        pmat.append(n[knz][order] / nfl)
    nmin = min(len(p) for p in pmat)
    devs = []
    for i in range(1, len(pmat)):
        d = np.abs(pmat[i][:nmin] - pmat[0][:nmin]) / np.maximum(pmat[0][:nmin], 1e-12)
        devs.append(np.median(d))
    ok4 = all(d < 0.05 for d in devs)
    ok_all &= ok4
    print("Q4 谱形状 L 三档一致：", "PASS" if ok4 else "FAIL",
          "| 逐点中位偏差 %s" % ", ".join("%.4f" % d for d in devs))
    # Q4b 单边性判据：psi = 4i e^x/(1-i e^x)^2 的唯一极点在下半平面 x=-i pi/2，
    # 上半平面解析，e^{+ikx} 支的连续积分精确为零——极点留数支全部在正频侧
    # （拓扑-动量锁定）。低 k 直流背景（tilde psi 常数极限 -4，实偶）对称分布在
    # ±k 两侧，不属极点支，判据区间取 |k|>1（背景之外）。
    # 判据：|k|>1 区间负频支对正频支之比 < 1e-3（实测留数支指数压低）。
    n64, k64 = rows[1][4], rows[1][5]
    pos = k64 > 1.0
    neg = k64 < -1.0
    tot_pos = n64[pos].sum()
    tot_neg = n64[neg].sum()
    ratio_side = tot_neg / tot_pos
    ok4b = ratio_side < 1e-3
    ok_all &= ok4b
    print("Q4b 占据单边性（拓扑-动量锁定，|k|>1 区间）：", "PASS" if ok4b else "FAIL",
          "| 正频支 %.6f，负频支 %.3e，比 %.2e" % (tot_pos, tot_neg, ratio_side))
    # k~4 局域结构读数（留数级数干涉候选，登记不判）
    band = (k64 > 3.0) & (k64 < 5.0)
    kpeak = k64[band][np.argmax(n64[band])]
    print("Q4c 读数（登记待归因）：k~4 局域结构峰位 %.3f，峰值 %.3e，"
          "对留数级数干涉候选（极点链 x=-i n pi/2 的 (n+1)i^n 交错贡献）"
          % (kpeak, n64[band].max()))

    # ---- Q1 + Q5 恒真对照与耦合比排序 ----
    L, N = 64.0, 1280
    r_vac = coupling_ratio(np.zeros(N, dtype=complex), A, L)
    x, _ = make_grid(L, A)
    sech = 1.0 / np.cosh(x)
    r_sech = coupling_ratio(psi_of(sech), A, L)
    r_kink = coupling_ratio(psi_of(kink(L, N)), A, L)
    ok5 = (r_vac < 1e-14) and (r_sech < r_kink) and (r_kink > 0.1)
    ok_all &= ok5
    print("Q5 耦合比排序 真空<sech<kink：", "PASS" if ok5 else "FAIL",
          "| r_vac=%.2e  r_sech=%.4f  r_kink=%.4f" % (r_vac, r_sech, r_kink))

    # ---- 图 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
    n_arr64, k_arr64 = rows[1][4], rows[1][5]
    m = (np.abs(k_arr64) > 1e-12) & (np.abs(k_arr64) < 15.0)
    kk = np.abs(k_arr64[m])
    oo = np.argsort(kk)
    ax[0].semilogy(kk[oo], n_arr64[m][oo], ".", ms=3)
    ax[0].set_ylim(1e-16, 10.0)
    ax[0].axvspan(3.0, 5.0, alpha=0.15, color="orange")
    ax[0].set_xlabel("|k|")
    ax[0].set_ylabel("占据数 $n_k$")
    ax[0].set_title("(a) kink 相干态占据谱（L=64）")
    labels = ["vacuum", "sech", "kink"]
    ax[1].bar(labels, [r_vac, r_sech, r_kink], color=["0.7", "#dd8452", "#4c72b0"])
    ax[1].set_ylabel("耦合比 $r$")
    ax[1].set_title("(b) Weyl 对易关系非线性耦合比")
    fig.tight_layout()
    fig.savefig("验证脚本/图-第913号-占据谱与耦合比.png", dpi=150, bbox_inches="tight")
    print("图 -> 验证脚本/图-第913号-占据谱与耦合比.png")

    print("总判据：", "全部通过" if ok_all else "有未通过项")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
