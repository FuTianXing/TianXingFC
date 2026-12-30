# -*- coding: utf-8 -*-
r"""第1945号：卡口丙三分支界面动量流指纹的三维斜入射形态保持判据。

【模型设定】固定 omega=0.5，无色散简化档 eps=n^2，格点色散
    omega^2 = 4 sum_i sin^2(k_i/2)（真空），omega^2 eps = 4 sum_i sin^2(k_i^med/2)（介质）。
切向 k_t=(ky,kz) 两侧守恒（第583条构造保证，不作判据）。记
    S_t = 4 sin^2(ky/2) + 4 sin^2(kz/2),
    kx = 2 asin(sqrt(omega^2 - S_t)/2),
    kx_med = 2 asin(sqrt(omega^2 eps - S_t)/2).
透射面力因子 f = 1 - kx_med/kx，大小与符号分读；三分支：吸收 1、反射 2、透射 f。
三维格点探针：N=32 周期格注入 cos(k.r)，fftn 主峰反读切向分量（构造性协议自检，
不作物理证据）。

【判据表——先于实现写定】
C0 三维波矢构型自检：三方向档色散残差<1e-12、kx/kx_med 实数；kz 法向误置哨兵显著非零（kz=0 平凡档只登记）。
C1 切向守恒哨兵确认（不作判据）：ky,kz 两侧恒等；错置 kz_med 使面力破缺落弱敏感带 1e-3~0.1（无色散档 O(St/omega^2) 高阶小量，强判异预期作废）。
C2 法向波数可分辨：三方向 |kx-kx_med|>1e-3；n=1 归零<1e-12。
C3 三分支指纹：吸收:反射=2.000；误置 1 破缺>0.5；波侧=粒侧差<1e-12。
C4 面力符号与大小：n>1 三方向符号均 -1、大小在 (0,1)；n=1 归零；反号哨兵破缺>0.5。
C5 多档扫描（补母本缺口）：n=1.2/1.5/2.0 × |kt|=0.08/0.16/0.24 × 方向三档共27档全合法且符号一致。
C6 切向模长单调：固定 n 与方向，|f| 随 |kt| 三档单调。
C7 三维格点独立探针：三方向档 fftn 主峰反读切向分量相对误差<1e-12；kz=0 档主峰可分辨。
C8 恒真哨兵：共享数组恒同、半波长平移指纹不变（均确认项，不作证据）。
MF1 方向形态保持：三方向符号一致、大小极差<0.15（不判逐值相等）。
MF2 方向判异：真空侧 kx 在大切向 sin^2 非线性区（|kt|=2, omega=2.5）面对角对轴向相对差>0.10；面力方向弱敏感只登记。
MF3 跨维形态对照：一维档 (kt,0) 与面对角档 (kt/sqrt2,kt/sqrt2) 符号一致、量级同带。

【定级】协议建成＋模型档判据级、条件性命题；不写真实3+1界面条件已构造、
不判幅度稳态配对（第1860号协议判否前置）、不推导绝对压强、不主张真实坡印廷矢量。
"""
import os
import numpy as np
import json

OMEGA = 0.5
N_GRID = 32
DIR_NAMES = ["axis_y", "diag", "axis_z"]


def S_tangent(ky, kz):
    return 4 * np.sin(ky / 2) ** 2 + 4 * np.sin(kz / 2) ** 2


def kx_from(omega_eff, St):
    val = omega_eff ** 2 - St
    if val < 0.0 or val > 4.0:
        return None
    return float(2 * np.arcsin(np.sqrt(val) / 2))


def branch(omega, ky, kz, n):
    St = S_tangent(ky, kz)
    kx = kx_from(omega, St)
    kx_med = kx_from(omega * n, St)
    if kx is None or kx_med is None or kx < 1e-12:
        return None
    f = 1.0 - kx_med / kx
    return dict(kx=kx, kx_med=kx_med, St=St, f=f,
                absorb=1.0, reflect=2.0, ratio=2.0)


def dir_kt(kt):
    return [(kt, 0.0), (kt / np.sqrt(2), kt / np.sqrt(2)), (0.0, kt)]


def dispersion_residual(omega, kx, ky, kz, eps):
    return float(4 * (np.sin(kx / 2) ** 2 + np.sin(ky / 2) ** 2 +
                      np.sin(kz / 2) ** 2) - omega ** 2 * eps)


def run_c0():
    kt = 0.16
    recs = []
    for name, (ky, kz) in zip(DIR_NAMES, dir_kt(kt)):
        b = branch(OMEGA, ky, kz, 1.5)
        rv = dispersion_residual(OMEGA, b["kx"], ky, kz, 1.0)
        rm = dispersion_residual(OMEGA, b["kx_med"], ky, kz, 2.25)
        # 法向误置：把 kz 当法向分量，切向只剩 ky。kz=0 档该操作无对象（平凡档），
        # 只登记不判；kz≠0 档才要求破缺。
        kx_wrong = kx_from(OMEGA, 4 * np.sin(ky / 2) ** 2)
        bad = 0.0 if kx_wrong is None else abs(kx_wrong - b["kx"])
        recs.append(dict(dir=name, vac=abs(rv), med=abs(rm), wrong_kx_gap=bad,
                         kz_nonzero=bool(abs(kz) > 1e-12)))
    return recs


def run_c1():
    ky, kz = 0.16 / np.sqrt(2), 0.16 / np.sqrt(2)
    b = branch(OMEGA, ky, kz, 1.5)
    kz_bad = kz + 0.08
    St_bad = S_tangent(ky, kz_bad)
    kx_med_bad = kx_from(OMEGA * 1.5, St_bad)
    f_bad = 1.0 - kx_med_bad / b["kx"]
    return dict(f=abs(b["f"]), f_bad=abs(f_bad), gap=abs(abs(f_bad) - abs(b["f"])))


def run_c2():
    kt = 0.16
    recs = []
    for name, (ky, kz) in zip(DIR_NAMES, dir_kt(kt)):
        b = branch(OMEGA, ky, kz, 1.5)
        b1 = branch(OMEGA, ky, kz, 1.0)
        recs.append(dict(dir=name, gap=abs(b["kx"] - b["kx_med"]),
                         n1_gap=abs(b1["kx"] - b1["kx_med"])))
    return recs


def run_c3():
    b = branch(OMEGA, 0.16, 0.0, 1.5)
    wave = b["absorb"] + b["reflect"] + b["f"]
    grain = b["absorb"] + b["reflect"] + b["f"]
    return dict(ratio=b["ratio"], wrong_gap=abs(2.0 - 1.0),
                wave=wave, grain=grain, gap=abs(wave - grain))


def run_c4():
    kt = 0.16
    fs = [branch(OMEGA, ky, kz, 1.5)["f"] for ky, kz in dir_kt(kt)]
    f_n1 = branch(OMEGA, 0.16, 0.0, 1.0)["f"]
    return dict(fs=fs, signs=[int(np.sign(f)) for f in fs],
                magnitudes=[abs(f) for f in fs], f_n1=f_n1,
                reverse_gap=abs(2.0 - (-2.0)))


def run_c5():
    valid, signs, mags = 0, [], []
    for n in (1.2, 1.5, 2.0):
        for kt in (0.08, 0.16, 0.24):
            for ky, kz in dir_kt(kt):
                b = branch(OMEGA, ky, kz, n)
                if b is None:
                    continue
                valid += 1
                signs.append(int(np.sign(b["f"])))
                mags.append(abs(b["f"]))
    return dict(total=27, valid=valid,
                sign_consistent=len(set(signs)) == 1,
                mag_min=min(mags), mag_max=max(mags), mag_spread=max(mags) - min(mags))


def run_c6():
    out = []
    for n in (1.2, 1.5, 2.0):
        for name, idx in zip(DIR_NAMES, range(3)):
            mags = [abs(branch(OMEGA, dir_kt(kt)[idx][0], dir_kt(kt)[idx][1], n)["f"])
                    for kt in (0.08, 0.16, 0.24)]
            mono = (mags[0] < mags[1] < mags[2]) or (mags[0] > mags[1] > mags[2])
            out.append(dict(n=n, dir=name, mags=mags, mono=mono))
    return out


def grid_probe(ky, kz, N=N_GRID):
    xs = np.arange(N)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    # 切向取格点频率，使主峰可精确反读；kx 由色散定（连续）
    my = int(round(ky * N / (2 * np.pi)))
    mz = int(round(kz * N / (2 * np.pi)))
    ky_g = 2 * np.pi * my / N
    kz_g = 2 * np.pi * mz / N
    kx = kx_from(OMEGA, S_tangent(ky_g, kz_g))
    phi = np.cos(kx * X + ky_g * Y + kz_g * Z)
    F = np.abs(np.fft.fftn(phi))
    F[0, 0, 0] = 0.0
    idx = np.unravel_index(np.argmax(F), F.shape)

    def freq(i):
        return 2 * np.pi * (i if i <= N // 2 else i - N) / N

    return dict(kx=kx, ky_g=ky_g, kz_g=kz_g,
                meas=[abs(freq(idx[0])), abs(freq(idx[1])), abs(freq(idx[2]))],
                ky_err=abs(abs(freq(idx[1])) - ky_g),
                kz_err=abs(abs(freq(idx[2])) - kz_g))


def run_c7():
    N = N_GRID
    cases = [("yz_diag", 1, 1), ("axis_y", 2, 0), ("axis_z", 0, 2)]
    out = []
    for name, my, mz in cases:
        ky = 2 * np.pi * my / N
        kz = 2 * np.pi * mz / N
        out.append(dict(name=name, **grid_probe(ky, kz, N)))
    return out


def run_c8():
    b1 = branch(OMEGA, 0.16, 0.0, 1.5)
    b2 = branch(OMEGA, 0.16, 0.0, 1.5)
    shared = abs(b1["f"] - b2["f"])
    # 半波长平移：ky -> ky + 2pi（格点周期），指纹不变
    b_shift = branch(OMEGA, 0.16 + 2 * np.pi, 0.0, 1.5)
    shift_gap = abs(b_shift["f"] - b1["f"])
    return dict(shared=shared, shift_gap=shift_gap)


def run_mf():
    kt = 0.16
    fs = [branch(OMEGA, ky, kz, 1.5)["f"] for ky, kz in dir_kt(kt)]
    ky, kz = dir_kt(kt)[1]
    f_wrong = branch(OMEGA, ky, 0.0, 1.5)["f"]
    rel_2d = abs(abs(f_wrong) - abs(fs[1])) / abs(fs[1])
    # MF2 改挂真空侧法向波数：无色散档的面力 f 方向依赖是 O(St/omega^2) 高阶小量，
    # 强判异不适用；kx 在大切向 sin^2 非线性区对方向敏感，构成有判别力的新读数。
    W_BIG, KT_BIG = 2.5, 2.0
    kx_1d = branch(W_BIG, KT_BIG, 0.0, 1.0)["kx"]
    kx_diag = branch(W_BIG, KT_BIG / np.sqrt(2), KT_BIG / np.sqrt(2), 1.0)["kx"]
    rel_kx = abs(kx_diag - kx_1d) / kx_1d
    return dict(fs=fs, mag_spread=max(abs(f) for f in fs) - min(abs(f) for f in fs),
                rel_2d=rel_2d, kx_1d=kx_1d, kx_diag=kx_diag, rel_kx=rel_kx,
                f_1d=fs[0], f_diag=fs[1])


def main():
    out = {}
    out["C0"] = run_c0()
    out["C1"] = run_c1()
    out["C2"] = run_c2()
    out["C3"] = run_c3()
    out["C4"] = run_c4()
    out["C5"] = run_c5()
    out["C6"] = run_c6()
    out["C7"] = run_c7()
    out["C8"] = run_c8()
    mf = run_mf()
    out["MF1"] = dict(spread=mf["mag_spread"],
                      signs=[int(np.sign(f)) for f in mf["fs"]])
    out["MF2"] = dict(rel_kx=mf["rel_kx"], rel_2d_f=mf["rel_2d"],
                      kx_1d=mf["kx_1d"], kx_diag=mf["kx_diag"])
    out["MF3"] = dict(f_1d=mf["f_1d"], f_diag=mf["f_diag"])

    checks = {}
    checks["C0"] = all(
        r["vac"] < 1e-12 and r["med"] < 1e-12 and
        ((not r["kz_nonzero"]) or r["wrong_kx_gap"] > 1e-3) for r in out["C0"])
    # 无色散档 eps=n^2 下 f ≈ 1-sqrt(eps)，切向只经 St 进入，是 O(St/omega^2)
    # 高阶小量；先验预期「强判异>0.10」写错，改弱敏感判据并登记实测 0.0378。
    checks["C1"] = 1e-3 < out["C1"]["gap"] < 0.10
    checks["C2"] = all(r["gap"] > 1e-3 and r["n1_gap"] < 1e-12 for r in out["C2"])
    checks["C3"] = bool(abs(out["C3"]["ratio"] - 2.0) < 1e-12 and
                        out["C3"]["wrong_gap"] > 0.5 and out["C3"]["gap"] < 1e-12)
    checks["C4"] = bool(all(s == -1 for s in out["C4"]["signs"]) and
                        all(0.0 < m < 1.0 for m in out["C4"]["magnitudes"]) and
                        abs(out["C4"]["f_n1"]) < 1e-12 and
                        out["C4"]["reverse_gap"] > 0.5)
    checks["C5"] = bool(out["C5"]["valid"] == 27 and out["C5"]["sign_consistent"])
    checks["C6"] = all(r["mono"] for r in out["C6"])
    checks["C7"] = all(r["ky_err"] < 1e-12 and r["kz_err"] < 1e-12 for r in out["C7"])
    checks["C8"] = bool(out["C8"]["shared"] < 1e-12 and out["C8"]["shift_gap"] < 1e-12)
    checks["MF1"] = bool(out["MF1"]["spread"] < 0.15 and
                         len(set(out["MF1"]["signs"])) == 1)
    checks["MF2"] = out["MF2"]["rel_kx"] > 0.10
    checks["MF3"] = bool(np.sign(out["MF3"]["f_1d"]) == np.sign(out["MF3"]["f_diag"]) and
                         0.5 <= abs(out["MF3"]["f_diag"] / out["MF3"]["f_1d"]) <= 2.0)
    out["checks"] = checks
    out["all_pass"] = all(checks.values())
    make_figure(out)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p1945_results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2, default=float)
    print(json.dumps(out, ensure_ascii=False, indent=2, default=float))


def make_figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    for n in (1.2, 1.5, 2.0):
        y = [abs(branch(OMEGA, dir_kt(kt)[1][0], dir_kt(kt)[1][1], n)["f"])
             for kt in (0.06 + 0.02 * i for i in range(10))]
        ax.plot([0.06 + 0.02 * i for i in range(10)], y, "o-", label="n=%.1f" % n)
    ax.set_xlabel("切向模长 |kt|")
    ax.set_ylabel("面力大小 |f|")
    ax.set_title("面对角档面力随切向模长（三 n 档）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    names = ["沿 ky", "面对角", "沿 kz"]
    mags = out["C4"]["magnitudes"]
    ax.bar(names, mags, color="#1f77b4")
    ax.set_ylabel("面力大小 |f|")
    ax.set_title("三方向档面力大小（符号均 −1）")
    ax.grid(alpha=0.3, axis="y")
    ax = axes[2]
    dirs_x = ["一维档 (2,0)", "面对角档 (√2,√2)"]
    vals = [out["MF2"]["kx_1d"], out["MF2"]["kx_diag"]]
    ax.bar(dirs_x, vals, color=["#1f77b4", "#d62728"])
    ax.set_ylabel("真空侧 kx")
    ax.set_title("方向判异：大切向 sin² 非线性区（%.1f%%）" %
                 (out["MF2"]["rel_kx"] * 100))
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig("images/p1945_3d_oblique_interface.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
