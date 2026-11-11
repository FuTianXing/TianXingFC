# -*- coding: utf-8 -*-
"""
第 1741 号：跨帧差场的动态谱结构（第 1736 号的动态延伸，PB-4 跨帧一关收口）

对象：同一行波源 rho_dust(x,t)=gamma^2 rho'(gamma(x-vt), y, z)
  参考（动态真解，第 1092 号振幅约定）：theta_ref = gamma^2 theta_0(gamma(x-vt), y, z)
  候选甲（动态）：wave 方程 d_t^2 theta - lap theta = 4 pi kappa rho_dust（零初值，行波源开启）
  候选乙（静态）：瞬时泊松 -lap theta = 4 pi kappa rho_dust（同一源同一时刻）

理论期望（闭式，谱域）：
  甲的残差 -> 0（行波源驱动行波解；地板由装置给出）
  乙的残差谱 = -v^2 cos^2(Theta) * hat{theta_ref}
    （由第 1736 号 (gamma^2-1) sin^2 对 theta_img 的差与第 1092 号振幅 gamma^2 合成：
      theta_st - gamma^2 theta_img = -(gamma^2-1)cos^2 theta_img = -v^2 cos^2 theta_ref）
  一维极限 cos^2=1，残差 = v^2，即第 1099 号 N5 的读数。

判据：
  D1  四档 v 的动态残差 <= 3e-3，且四档极差 < 20%（与 v 无关的地板）
  D2  静态残差随 v^2 线性：四档「残差/v^2」的散布 < 20%
  D3  静态残差的谱分箱 = -v^2 cos^2(Theta)：与箱中角度处的闭式绝对差 < 0.01（v=0.3）
  D4  恒真对照：静态档在 D1 的门下 FAIL（残差 > 3e-3），且静态/动态比 >= 10（v>=0.3）
  D5  空间离散对照：动态残差三档 N 的极差 < 10%（地板不是空间离散）

装置：三维周期盒 L=128，sigma=3，T=48，dt=0.3，源谱用非网格 DFT 精确构造
（与解析压缩源一致到 1e-14），参考用同一路径。残差为源区球 r<10 的相对 L2。
"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

KAPPA = 1.0
FOUR_PI_K = 4.0 * np.pi
OUT_IMG = "images/p1741_dynamic_spectrum.png"
OUT_JSON = "_tools/_p1741_results.json"


def build(N, L, sigma):
    h = L / N
    x = -L / 2 + (np.arange(N) + 0.5) * h
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    th0 = np.exp(-R * R / (2.0 * sigma * sigma))
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=h)
    KX, KY, KZ = np.meshgrid(k, k, k, indexing="ij")
    K2 = KX * KX + KY * KY + KZ * KZ
    K2s = K2.copy()
    K2s[0, 0, 0] = 1.0
    rho = np.real(np.fft.ifftn(K2 * np.fft.fftn(th0))) / FOUR_PI_K
    rho -= rho.mean()
    return dict(N=N, L=L, h=h, x=x, X=X, Y=Y, Z=Z, K2=K2, K2s=K2s, th0=th0,
                rho=rho, Fyz=np.fft.fftn(rho, axes=(1, 2)),
                Fyz_th=np.fft.fftn(th0, axes=(1, 2)), k=k, KX=KX, KY=KY, KZ=KZ)


def make_q(g, gamma, which):
    """hat{f}(k_par/gamma, k_perp) 的索引谱；which='rho' 或 'th'。"""
    N = g["N"]
    kappa = 2.0 * np.pi * np.fft.fftfreq(N)
    Et = np.exp(-1j * np.outer(kappa / gamma, np.arange(N, dtype=float)))
    Fyz = g["Fyz"] if which == "rho" else g["Fyz_th"]
    Fq = (Et @ Fyz.reshape(N, -1)).reshape(N, N, N)
    mc = g["L"] / (2.0 * g["h"]) - 0.5
    Fq *= np.exp(-1j * kappa * mc * (1.0 - 1.0 / gamma))[:, None, None]
    return Fq


def source_spec(g, gamma, v, t, amp):
    Fq = make_q(g, gamma, "rho")
    return FOUR_PI_K * amp * Fq * np.exp(-1j * g["KX"] * v * t)


def ref_field(g, gamma, v, t):
    return np.real(np.fft.ifftn(gamma * make_q(g, gamma, "th") * np.exp(-1j * g["KX"] * v * t)))


def evolve(g, gamma, v, T, dt, static=False):
    N = g["N"]
    K2 = g["K2"]
    if static:
        F = source_spec(g, gamma, v, T, gamma) / g["K2s"]
        F[0, 0, 0] = 0.0
        return np.real(np.fft.ifftn(F))
    nsteps = int(round(T / dt))
    dt = T / nsteps
    F = 0.5 * dt * dt * source_spec(g, gamma, v, 0.0, gamma)
    Fprev = np.zeros_like(F)
    for n in range(1, nsteps):
        Fnext = 2.0 * F - Fprev - dt * dt * K2 * F + dt * dt * source_spec(g, gamma, v, n * dt, gamma)
        Fnext[0, 0, 0] = 0.0
        Fprev, F = F, Fnext
    return np.real(np.fft.ifftn(F))


def run_case(N=128, L=128.0, sigma=3.0, v=0.3, T=48.0, dt=0.3, static=False, keep=False):
    g = build(N, L, sigma)
    gamma = 1.0 / np.sqrt(1.0 - v * v)
    th = evolve(g, gamma, v, T, dt, static=static)
    ref = ref_field(g, gamma, v, T)
    th = th - th.mean()
    ref = ref - ref.mean()
    xc = v * T
    Rc = np.sqrt((g["X"] - xc) ** 2 + g["Y"] ** 2 + g["Z"] ** 2)
    m = Rc < 10.0
    res = float(np.sqrt(np.mean((th[m] - ref[m]) ** 2)) / np.sqrt(np.mean(ref[m] ** 2)))
    # 谱分箱：残差谱 / 参考谱，按 sin^2 分箱
    Fe = np.fft.fftn(th - ref)
    Fi = np.fft.fftn(ref)
    s2 = np.where(g["K2"] > 0, (g["KY"] ** 2 + g["KZ"] ** 2) / np.maximum(g["K2"], 1e-300), 0.0)
    hi = np.abs(Fi) > 1e-3 * np.max(np.abs(Fi))
    mask = (g["K2"] > 0) & hi & (s2 > 0.1)
    ratio = Fe[mask] / Fi[mask]
    ang = s2[mask]
    bins = np.linspace(0, 1, 6)
    med, cens = [], []
    for a, b in zip(bins[:-1], bins[1:]):
        sel = (ang >= a) & (ang < b)
        if sel.sum() > 20:
            med.append(float(np.median(ratio.real[sel])))
            cens.append(float(np.median(ang[sel])))
    out = dict(N=N, v=v, gamma=gamma, g2m1=gamma * gamma - 1.0, T=T, dt=dt,
               static=static, residual=res,
               bins=med, cens=cens, n_modes=int(mask.sum()))
    if keep:
        out["fields"] = (th, ref, med, cens)
    return out


def main():
    res = {}
    vs = [0.2, 0.3, 0.45, 0.6]
    for v in vs:
        res[f"dyn{v}"] = run_case(v=v, static=False)
        res[f"st{v}"] = run_case(v=v, static=True)
        print(f"v={v}: dyn={res[f'dyn{v}']['residual']:.3e} "
              f"static={res[f'st{v}']['residual']:.3e} "
              f"ratio={res[f'dyn{v}']['residual']/res[f'st{v}']['residual']:.4f}")
    for N in [96, 160]:
        res[f"dynN{N}"] = run_case(N=N, v=0.3, static=False, dt=0.3 * 128.0 / N)
        print(f"N={N}: dyn={res[f'dynN{N}']['residual']:.3e}")

    # 静态分箱与闭式 -v^2 cos^2 的对照（v=0.3）
    st = res["st0.3"]
    v2 = 0.09
    pred = [-v2 * (1.0 - c) for c in st["cens"]]
    dev = [abs(a - b) for a, b in zip(st["bins"], pred)]
    st["pred"] = pred
    st["bin_dev"] = dev
    print("静态分箱实测:", [round(x, 4) for x in st["bins"]])
    print("闭式 -v^2 cos^2:", [round(x, 4) for x in pred])

    dyn_res = [res[f"dyn{v}"]["residual"] for v in vs]
    st_res = [res[f"st{v}"]["residual"] for v in vs]
    rv2 = [res[f"st{v}"]["residual"] / (v * v) for v in vs]

    crit = {}
    crit["D1"] = dict(ok=bool(all(r <= 3e-3 for r in dyn_res) and (max(dyn_res) - min(dyn_res)) / np.mean(dyn_res) < 0.2,
                      ), val=dyn_res)
    crit["D2"] = dict(ok=bool((max(rv2) - min(rv2)) / np.mean(rv2) < 0.2), val=rv2)
    crit["D3"] = dict(ok=bool(max(dev) < 1e-2), val=dev)
    crit["D4"] = dict(ok=bool(all(s > 3e-3 for s in st_res)
                      and all(res[f"st{v}"]["residual"] / res[f"dyn{v}"]["residual"] >= 10 for v in vs[1:])),
                      val=[res[f"st{v}"]["residual"] / res[f"dyn{v}"]["residual"] for v in vs])
    dN = [res[f"dynN{N}"]["residual"] for N in [96, 160]] + [res["dyn0.3"]["residual"]]
    crit["D5"] = dict(ok=bool((max(dN) - min(dN)) / np.mean(dN) < 0.1), val=dN)

    print("\n判据表：")
    for k in ["D1", "D2", "D3", "D4", "D5"]:
        print(f"  {k}: {'PASS' if crit[k]['ok'] else 'FAIL'}")

    # 图
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.6))
    a0 = ax[0, 0]
    a0.semilogy(vs, dyn_res, "o-", color="steelblue", label="动态残差")
    a0.semilogy(vs, st_res, "s-", color="darkorange", label="静态残差")
    a0.axhline(3e-3, color="r", ls="--", lw=1, label="D1 门 3e-3")
    a0.set_xlabel("v")
    a0.set_ylabel("相对 L2 残差")
    a0.set_title("(a) 动态贴地板，静态随 $v$ 涨")
    a0.legend(fontsize=8)
    a0.grid(alpha=0.3, which="both")

    a1 = ax[0, 1]
    a1.plot([res[f"st{v}"]["g2m1"] for v in vs], [r / v ** 2 for r, v in zip(st_res, vs)], "s",
            color="darkorange", label=r"静态残差$/v^2$")
    a1.plot([res[f"dyn{v}"]["g2m1"] for v in vs], [r / v ** 2 for r, v in zip(dyn_res, vs)], "o",
            color="steelblue", label=r"动态残差$/v^2$")
    a1.set_xlabel(r"$\gamma^2-1$")
    a1.set_ylabel(r"残差$/v^2$")
    a1.set_title("(b) 静态残差即 $v^2$ 标度")
    a1.legend(fontsize=8)
    a1.grid(alpha=0.3)

    a2 = ax[1, 0]
    a2.plot(st["cens"], st["bins"], "s-", color="darkorange", label="静态（实测）")
    a2.plot(st["cens"], st["pred"], "k--", lw=1.2, label=r"闭式 $-v^2\cos^2\Theta$")
    a2.set_xlabel(r"$\sin^2\Theta$")
    a2.set_ylabel(r"$\hat e/\hat\theta_{\rm ref}$")
    a2.set_title("(c) 静态残差的谱 = $-v^2\\cos^2\\Theta$（$v=0.3$）")
    a2.legend(fontsize=8)
    a2.grid(alpha=0.3)

    a3 = ax[1, 1]
    a3.plot(vs, [st / dy for st, dy in zip(st_res, dyn_res)], "o-", color="seagreen")
    a3.axhline(10, color="r", ls="--", lw=1, label="D4 门 10")
    a3.set_yscale("log")
    a3.set_xlabel("v")
    a3.set_ylabel("静态残差 / 动态残差")
    a3.set_title("(d) 动态-静态区分度随 $v$ 增大")
    a3.legend(fontsize=8)
    a3.grid(alpha=0.3, which="both")

    fig.suptitle("第 1741 号：动态差场为零，静态差场 = $-v^2\\cos^2\\Theta$ × 真解", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT_IMG), exist_ok=True)
    fig.savefig(OUT_IMG, dpi=160)
    print(f"\n图已保存：{OUT_IMG}")

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(dict(cases={k: {kk: vv for kk, vv in v.items() if kk != "fields"}
                             for k, v in res.items()},
                       crit={k: crit[k]["ok"] for k in crit}), fh, ensure_ascii=False, indent=1,
                  default=float)
    print(f"读数已保存：{OUT_JSON}")
    return crit


if __name__ == "__main__":
    main()
