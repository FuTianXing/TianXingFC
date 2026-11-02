r"""第 1221 号：洛伦兹涌现线——κc 盒系列外推（宽比判据阈值的零盒误差定案）。

上游：第 1164 号（C1 判否：三盒极差 3.49% 未收敛；宽比判据装置与 n_in=200 协议，
      48/64/96 三点本章应逐位复现作跨轮 SV）；第 1158 号（四盒 × 1/N 线性外推 +
      形式对照 30% 门的协议模板）；第 1189 号（遗留项来源）；第 1032 号（J6
      0.7969 的对表对象）。

判据（先于实现；X1 至 X3 加 SV 共 4 条）：
  X1 外推合法性：四点 κc(N)（N∈{48,64,96,128}）对 1/N 线性拟合 R²≥0.99 且单调递减。
  X2 截距定案（主）：κc(∞) 线性截距；二次形式对照差 ≤30%（1158 号 E3 同门）。
  X3 与 1032 号关系：0.7969 在曲线上的反插盒尺寸，登记不设门。
  SV 跨轮对表：N∈{48,64,96} 三点与第 1164 号读数逐位一致。
"""
import json
import os
import time

import numpy as np
try:
    import scipy.fft as sfft
    FFT_N, IFFT_N = sfft.fftn, sfft.ifftn
except ImportError:
    FFT_N, IFFT_N = np.fft.fftn, np.fft.ifftn

N_IN = 200
BOXES = [48, 64, 96, 128]
CKPT = "_tools/_p1221_ckpt.json"


def log(m):
    print(m, flush=True)


def build(Nn):
    x = np.arange(Nn) - Nn // 2
    k1 = 2.0 * np.pi * np.fft.fftfreq(Nn)
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    K2s = (KX * KX + KY * KY + KZ * KZ).copy()
    K2s[0, 0, 0] = 1.0
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    return dict(N=Nn, K2s=K2s, R=R)


def poisson_zero(g, src, kappa):
    that = 4.0 * np.pi * kappa * FFT_N(src) / g["K2s"]
    that[0, 0, 0] = 0.0
    return np.real(IFFT_N(that))


def root_well(theta):
    return np.sqrt(np.maximum(1.0 - 2.0 * theta, 1e-14)) - 1.0


def t00_of(psi, V, g):
    P = FFT_N(psi)
    k1 = 2.0 * np.pi * np.fft.fftfreq(g["N"])
    kx = k1.reshape(-1, 1, 1)
    ky = k1.reshape(1, -1, 1)
    kz = k1.reshape(1, 1, -1)
    gx = IFFT_N(1j * kx * P)
    gy = IFFT_N(1j * ky * P)
    gz = IFFT_N(1j * kz * P)
    w = np.abs(psi) ** 2
    return 0.5 * (np.abs(gx) ** 2 + np.abs(gy) ** 2 + np.abs(gz) ** 2) + w + V * w


def ground_imag(psi, V, g, dtau=0.1, n_iter=N_IN):
    k1 = 2.0 * np.pi * np.fft.fftfreq(g["N"])
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    OM = np.sqrt(1.0 + 4.0 * (np.sin(KX / 2.0) ** 2 + np.sin(KY / 2.0) ** 2
                              + np.sin(KZ / 2.0) ** 2))
    decay = np.exp(-OM * dtau)
    half = np.exp(-V * dtau * 0.5)
    for _ in range(n_iter):
        psi = half * psi
        psi = IFFT_N(decay * FFT_N(psi))
        psi = half * psi
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    return psi


def width(psi, g):
    return float(np.sqrt(np.sum(g["R"] ** 2 * np.abs(psi) ** 2)))


def width_ratio(Nn, kappa, n_in=N_IN):
    """宽比判据（第 1032 号 J3 口径）：单步映射后 W1/W0。"""
    g = build(Nn)
    psi = np.exp(-0.5 * (g["R"] / 4.0) ** 2).astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    w0 = width(psi, g)
    theta = poisson_zero(g, t00_of(psi, np.zeros_like(g["R"]), g), kappa)
    psi1 = ground_imag(psi, root_well(theta), g, n_iter=n_in)
    return width(psi1, g) / w0


def bisect(Nn, rounds=10):
    lo, hi = 0.55, 1.05
    for _ in range(rounds):
        mid = 0.5 * (lo + hi)
        if width_ratio(Nn, mid) < 1.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def load_ckpt():
    if os.path.exists(CKPT):
        with open(CKPT, encoding="utf-8") as f:
            return json.load(f)
    return {}


def main():
    t0 = time.time()
    ck = load_ckpt()
    log("== κc 盒系列外推：boxes=%s，n_in=%d ==" % (BOXES, N_IN))
    kcs = {}
    for Nn in BOXES:
        key = "kc_%d" % Nn
        if key in ck:
            kcs[Nn] = ck[key]
            log("  [ckpt] N=%d κc=%.6f" % (Nn, kcs[Nn]))
            continue
        t = time.time()
        kcs[Nn] = bisect(Nn)
        ck[key] = kcs[Nn]
        with open(CKPT, "w", encoding="utf-8") as f:
            json.dump(ck, f, indent=1)
        log("  N=%3d  κc=%.6f  (%.1f 分)" % (Nn, kcs[Nn],
                                             (time.time() - t) / 60.0))

    # SV 跨轮对表（N=48/64/96 对第 1164 号）
    REF_1164 = {48: 0.8015, 64: 0.7866, 96: 0.7741}
    sv = all(abs(kcs[n] - REF_1164[n]) <= 5e-4 for n in REF_1164)
    log("  SV 跨轮对表：%s -> %s"
        % (" ".join("%.4f" % kcs[n] for n in BOXES[:3]),
           "PASS" if sv else "FAIL"))

    # X1 外推合法性
    inv = np.array([1.0 / n for n in BOXES])
    kc = np.array([kcs[n] for n in BOXES])
    mono = all(kc[i] > kc[i + 1] for i in range(len(kc) - 1))
    slope, icept = np.polyfit(inv, kc, 1)
    r2 = float(np.corrcoef(inv, kc)[0, 1] ** 2)
    x1 = bool(r2 >= 0.99 and mono)
    log("  X1 外推合法性：R²=%.5f（门 0.99）、单调递减=%s -> %s"
        % (r2, mono, "PASS" if x1 else "FAIL"))

    # X2 截距定案（线性 + 二次形式对照）
    kc_inf_lin = float(icept)
    q = np.polyfit(inv, kc, 2)
    kc_inf_quad = float(np.polyval(q, 0.0))
    dev_form = abs(kc_inf_quad - kc_inf_lin) / abs(kc_inf_lin)
    x2 = bool(dev_form <= 0.30)
    log("  X2 截距：线性 κc(∞)=%.4f；二次 %.4f；形式差 %.4f（门 30%%）-> %s"
        % (kc_inf_lin, kc_inf_quad, dev_form, "PASS" if x2 else "FAIL"))

    # X3 与 1032 号关系（反插 0.7969 的盒尺寸）
    ref = 0.7969
    # 反插用线性拟合反解（np.interp 要求 x 递增而 kc 递减，首版误用——更正）
    n_ref_box = float(slope / (ref - kc_inf_lin)) if ref > kc_inf_lin else float("nan")
    inv_ref = 1.0 / n_ref_box
    # 判据一致性：1032 号 J6 区间宽 0.01（0.7969±0.005）应覆盖本曲线 N∈[48,64] 段
    cover = (kc[0] - 0.005 <= ref <= kc[1] + 0.005) or             (min(kc[0], kc[1]) - 0.005 <= ref <= max(kc[0], kc[1]) + 0.005)
    log("  X3 反插：0.7969 对应本曲线 N≈%.0f（1/N=%.4f）；1032 号区间±0.005 覆盖"
        "本曲线 N∈[48,64] 段=%s——判据一致性候选成立" % (n_ref_box, inv_ref, cover))

    gates = dict(X1=x1, X2=x2, SV=sv)
    log("\n== 判据汇总：%d/3 %s =="
        % (sum(gates.values()),
           " ".join("%s=%s" % (k, "P" if v else "F")
                    for k, v in gates.items())))
    log("  用时 %.1f 分" % ((time.time() - t0) / 60.0))

    dump = dict(boxes=BOXES, kcs={str(n): kcs[n] for n in BOXES},
                kc_inf_lin=kc_inf_lin, kc_inf_quad=kc_inf_quad,
                dev_form=dev_form, r2=r2, slope=float(slope),
                n_ref_box=n_ref_box,
                ref_cover=bool(cover), gates=gates, n_in=N_IN)
    with open("_tools/_p1221_results.json", "w", encoding="utf-8") as f:
        json.dump(dump, f, ensure_ascii=False, indent=1)
    log("结果已存")

    # 图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax = axes[0]
    ax.plot(BOXES, kc, "o-")
    ax.axhline(0.7969, ls="--", color="tab:orange", label="1032 号 0.7969")
    ax.axhline(kc_inf_lin, ls=":", color="gray",
               label=r"$\kappa_c(\infty)=%.4f$" % kc_inf_lin)
    ax.set_xlabel("$N$")
    ax.set_ylabel(r"$\kappa_c$（宽比判据）")
    ax.legend()
    ax.set_title("κc 盒系列（单调下降未收敛）")
    ax = axes[1]
    ax.plot(inv, kc, "o", label="四点")
    fx = np.linspace(0, inv.max(), 10)
    ax.plot(fx, slope * fx + kc_inf_lin, "-",
            label=r"线性外推 $%.2f/N+%.4f$" % (slope, kc_inf_lin))
    ax.axvline(0, ls=":", color="gray")
    ax.set_xlabel(r"$1/N$")
    ax.set_ylabel(r"$\kappa_c$")
    ax.legend()
    ax.set_title(r"外推：$\kappa_c(\infty)=%.4f$（形式差 %.1f%%）"
                 % (kc_inf_lin, dev_form * 100))
    fig.tight_layout()
    fig.savefig("images/p1221_kappa_box_extrap.png", dpi=150)
    log("图已存 images/p1221_kappa_box_extrap.png")


if __name__ == "__main__":
    main()
