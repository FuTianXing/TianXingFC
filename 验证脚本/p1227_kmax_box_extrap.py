r"""第 1227 号：κmax 盒系列——有效域上界的零盒误差定案（与第 1221 号 κc(∞)=0.7477 配对）。

上游：第 1164 号（κmax=1.419@N=64 单盒，判据 θ_max>0.5 越界）；第 1221 号（κc 盒系列
      协议：四盒 1/N 线性外推、形式对照 30% 门、逐盒检查点）。
装置：与 p1221 逐字同源（宽比判据装置、n_in=200、scipy.fft）。判据对象换成 κmax 的
      二分判别：K=40 次映射中 θ_max>0.5（根式钳平越界，第 1042 号 K4 口径）判界外。

判据（先于实现；Y1 至 Y2 加 SV 共 3 条）：
  Y1 外推合法性：四盒 κmax(N)（N∈{48,64,96,128}）对 1/N 线性拟合 R²≥0.99。
  Y2 截距定案（主）：κmax(∞) 线性截距；二次形式对照差 ≤30%（1158 号 E3 同门）。
  SV 跨轮对表：N=64 与第 1164 号 κmax=1.419 对表（区间中值差 ≤0.03，二分精度 0.06/2）。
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
K_MAP = 40
BOXES = [48, 64, 96, 128]
CKPT = "_tools/_p1227_ckpt.json"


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


def outside(Nn, kappa, K=K_MAP):
    """K 次映射中 θ_max>0.5 判界外（第 1042 号 K4 口径）。"""
    g = build(Nn)
    psi = np.exp(-0.5 * (g["R"] / 4.0) ** 2).astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    V = np.zeros_like(g["R"])
    tmax = 0.0
    for _ in range(K):
        theta = poisson_zero(g, t00_of(psi, V, g), kappa)
        V = root_well(theta)
        psi = ground_imag(psi, V, g)
        tmax = max(tmax, float(theta.max()))
    return bool(tmax > 0.5), tmax


def bisect_kmax(Nn, rounds=8):
    lo, hi = 1.20, 2.20
    for _ in range(rounds):
        mid = 0.5 * (lo + hi)
        if outside(Nn, mid)[0]:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def main():
    t0 = time.time()
    ck = load_ckpt()
    log("== κmax 盒系列：boxes=%s，K=%d ==" % (BOXES, K_MAP))
    kms = {}
    for Nn in BOXES:
        key = "km_%d" % Nn
        if key in ck:
            kms[Nn] = ck[key]
            log("  [ckpt] N=%d κmax=%.6f" % (Nn, kms[Nn]))
            continue
        t = time.time()
        kms[Nn] = bisect_kmax(Nn)
        ck[key] = kms[Nn]
        with open(CKPT, "w", encoding="utf-8") as f:
            json.dump(ck, f, indent=1)
        log("  N=%3d  κmax=%.6f  (%.1f 分)" % (Nn, kms[Nn],
                                               (time.time() - t) / 60.0))

    ref = 1.419   # 第 1164 号 N=64 读数
    sv = abs(kms[64] - ref) <= 0.03
    log("  SV 对表：N=64 κmax=%.4f 对 1164 号 %.3f（门 0.03）-> %s"
        % (kms[64], ref, "PASS" if sv else "FAIL"))

    inv = np.array([1.0 / n for n in BOXES])
    km = np.array([kms[n] for n in BOXES])
    mono = all(km[i] < km[i + 1] for i in range(len(km) - 1))
    slope, icept = np.polyfit(inv, km, 1)
    r2 = float(np.corrcoef(inv, km)[0, 1] ** 2)
    y1 = bool(r2 >= 0.99 and mono)
    log("  Y1 外推合法性：R²=%.5f（门 0.99）、单调递增=%s -> %s"
        % (r2, mono, "PASS" if y1 else "FAIL"))

    km_inf_lin = float(icept)
    q = np.polyfit(inv, km, 2)
    km_inf_quad = float(np.polyval(q, 0.0))
    dev_form = abs(km_inf_quad - km_inf_lin) / abs(km_inf_lin)
    y2 = bool(dev_form <= 0.30)
    log("  Y2 截距：线性 κmax(∞)=%.4f；二次 %.4f；形式差 %.4f（门 30%%）-> %s"
        % (km_inf_lin, km_inf_quad, dev_form, "PASS" if y2 else "FAIL"))

    gates = dict(Y1=y1, Y2=y2, SV=sv)
    log("\n== 判据汇总：%d/3 %s =="
        % (sum(gates.values()),
           " ".join("%s=%s" % (k, "P" if v else "F")
                    for k, v in gates.items())))
    log("  用时 %.1f 分" % ((time.time() - t0) / 60.0))

    dump = dict(boxes=BOXES, kms={str(n): kms[n] for n in BOXES},
                km_inf_lin=km_inf_lin, km_inf_quad=km_inf_quad,
                dev_form=dev_form, r2=r2, gates=gates)
    with open("_tools/_p1227_results.json", "w", encoding="utf-8") as f:
        json.dump(dump, f, ensure_ascii=False, indent=1)
    log("结果已存")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(inv, km, "o", label="四盒")
    fx = np.linspace(0, inv.max(), 10)
    ax.plot(fx, slope * fx + km_inf_lin, "-",
            label=r"线性外推 $%.2f/N+%.4f$" % (slope, km_inf_lin))
    ax.axvline(0, ls=":", color="gray")
    ax.set_xlabel(r"$1/N$")
    ax.set_ylabel(r"$\kappa_{\max}$")
    ax.legend()
    ax.set_title(r"κmax 盒系列外推：$\kappa_{\max}(\infty)=%.4f$（形式差 %.1f%%）"
                 % (km_inf_lin, dev_form * 100))
    fig.tight_layout()
    fig.savefig("images/p1227_kmax_box_extrap.png", dpi=150)
    log("图已存 images/p1227_kmax_box_extrap.png")


def load_ckpt():
    if os.path.exists(CKPT):
        with open(CKPT, encoding="utf-8") as f:
            return json.load(f)
    return {}


if __name__ == "__main__":
    main()
