# -*- coding: utf-8 -*-
"""第 2128 号 份额开方像可导性侦察：固定模单体集合 + 相位分布能否导出 |psi| ∝ sqrt(N_a/N)。

对象：N 个模固定（模 1）单体，分成块，块 a 含 N_a 个；单体相位独立同分布 von Mises
      f_kappa(theta) = exp(kappa cos theta) / (2 pi I_0(kappa))，其圆均值 r = I_1(kappa)/I_0(kappa)
      （r=0 为均匀相位 = 完全去相干，r→1 为全相干）。
      块复场 E_a = sum_{i in a} e^{i theta_i}，总场 E = sum_i e^{i theta_i}。

理论期望（先于实现写下，见注记-份额开方像可导性侦察）：
  (T1) 强度式（独立同分布）：<|E_a|^2> = N_a + N_a (N_a-1) r^2，<|E|^2> = N + N (N-1) r^2。
       该式与振幅合成轮 AMP-4 的二次律 N + N(N-1) q^2 同式（q 换 r），本轮复现。
  (T2) 均方根场比：R_rms(r) = sqrt( <|E_a|^2> / <|E|^2> )
        = sqrt( s_a [1 + (N_a-1) r^2] / [1 + (N-1) r^2] )，s_a = N_a/N。
        r=0 时 R_rms = sqrt(s_a)（份额开方）；r=1 时 R_rms = s_a（份额本身）；中间严格小于 sqrt(s_a)。
  (T3) 平均场比：R_mean = |<E_a>| / |<E>| = s_a（与 r 无关，r>0）。
  (T4) 逐实现比 |E_a|/|E| 随机散布，r=0 时不恒等于 sqrt(s_a)（离散度 O(s_a^{-1/2}) 量级）。

判据（J1 至 J9）：
J1 强度式：对 kappa in {0,0.5,1,2,4}，|实测-预测| <= 5 SE（20 批标准误）。
J2 完全退相干可导：kappa=0（主档 N=200, N_a=50）R_rms = sqrt(s_a) 在 5 SE 内。
J3 一般相干度偏离：kappa in {0.25,0.5,1,2,4,8}，R_rms 与 T2 预测在 5 SE 内；
   R_rms 显著 < sqrt(s_a)（差 > 3 SE）；序列相对 r 非增（相邻差 <= 3 SE），首末差 > 0.2。
J4 平均场比与全相干极限：kappa>=0.5 各档 R_mean = s_a 在 5 SE 内；
   全同相位构型的 |E_a|/|E| = s_a（1e-12）；kappa=64 档 R_rms 与 T2 预测在 5 SE 内
   （近全相干，与 s_a 差 2.7e-5，属有限集中度偏差）。
J5 异相干度两块（同分布假设必要性）：N1=N2=100，kappa1=0，kappa2=4；
   含交叉项的强度式与 R_rms 预测在 5 SE 内；R_rms 与 sqrt(s_1)=0.5^0.5 偏离 > 10 SE。
J6 逐实现不可导：kappa=0 时 std(|E_a|/|E|)/sqrt(s_a) > 0.5；kappa=4 时 < 0.05。
J7 多档扫描：(N,N_a) in {(200,50),(200,100),(100,25),(400,100)}，
   每档 kappa=0 判 R_rms=sqrt(s_a)，kappa=1 判 R_rms=预测（均 5 SE）。
J8 恒真对照（判别力）：kappa=0 下把每实现 |theta| 最小的 N_a 个选为偏置块（违背独立划分），
   R_rms 应偏离 sqrt(s_a) 超过 10 SE 且方向向上。
J9 协议稳定性：换三个随机种子（主档 kappa=0），各 R_rms 均在 5 SE 内等于 sqrt(s_a)，
   三者极差 < 0.01。

可逆性等级：判据稳健（解析恒等式 + 大样本；换种子/换档不翻，见 J9）。
"""
import json
import os
import numpy as np
from scipy.special import i0, i1
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 20261221
K = 200000
NB = 20


def kappa_to_r(kappa):
    """von Mises 分布的第一圆矩 r = I1(kappa)/I0(kappa)；kappa=0 给 0。"""
    if kappa == 0:
        return 0.0
    return float(i1(kappa) / i0(kappa))


def draw_phases(kappa, size, rng):
    if kappa == 0:
        return rng.uniform(0.0, 2.0 * np.pi, size)
    return rng.vonmises(0.0, kappa, size)


def block_run(N, Na, kappa, rng, Ks=K, NB_=NB):
    """一次块模型采样，返回批统计量。块 a 取前 Na 个单体。"""
    th = draw_phases(kappa, (Ks, N), rng)
    z = np.exp(1j * th)
    Ea = z[:, :Na].sum(axis=1)
    E = z.sum(axis=1)
    a2 = np.abs(Ea) ** 2
    t2 = np.abs(E) ** 2
    ab = a2.reshape(NB_, -1).mean(axis=1)
    tb = t2.reshape(NB_, -1).mean(axis=1)
    m2a, se_m2a = float(ab.mean()), float(ab.std(ddof=1) / np.sqrt(NB_))
    m2, se_m2 = float(tb.mean()), float(tb.std(ddof=1) / np.sqrt(NB_))
    Rb = np.sqrt(ab / tb)
    R, se_R = float(Rb.mean()), float(Rb.std(ddof=1) / np.sqrt(NB_))
    eab = Ea.reshape(NB_, -1).mean(axis=1)
    eb = E.reshape(NB_, -1).mean(axis=1)
    Rmb = np.abs(eab) / np.abs(eb)
    Rm, se_Rm = float(Rmb.mean()), float(Rmb.std(ddof=1) / np.sqrt(NB_))
    per = np.abs(Ea) / np.abs(E)
    out = dict(kappa=kappa, r=kappa_to_r(kappa), N=N, Na=Na, sa=Na / N,
               m2a=m2a, se_m2a=se_m2a, m2=m2, se_m2=se_m2,
               R=R, se_R=se_R, Rm=Rm, se_Rm=se_Rm,
               per_mean=float(per.mean()), per_std=float(per.std()),
               per=per[:20000])
    return out


def test_one(out):
    """单档是否满足 T1 强度式与 T2 均方根式（5 SE）。"""
    Na, N, r, sa = out["Na"], out["N"], out["r"], out["sa"]
    pa = Na + Na * (Na - 1) * r ** 2
    pt = N + N * (N - 1) * r ** 2
    pR = np.sqrt(sa * (1 + (Na - 1) * r ** 2) / (1 + (N - 1) * r ** 2))
    ok_a = abs(out["m2a"] - pa) <= 5 * out["se_m2a"] + 1e-6
    ok_t = abs(out["m2"] - pt) <= 5 * out["se_m2"] + 1e-6
    ok_R = abs(out["R"] - pR) <= 5 * out["se_R"] + 1e-6
    out["pred_m2a"] = pa
    out["pred_m2"] = pt
    out["pred_R"] = pR
    return ok_a, ok_t, ok_R


def main():
    rng = np.random.default_rng(SEED)
    results = {}
    allout = {}

    # ---- 主档 kappa 扫描 ----
    main_specs = [(200, 50, k) for k in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 64.0)]
    for (N, Na, kappa) in main_specs:
        key = f"main_k{kappa:g}"
        out = block_run(N, Na, kappa, rng)
        test_one(out)
        allout[key] = out
        print(f"{key}: r={out['r']:.4f} Rrms={out['R']:.5f} (pred {out['pred_R']:.5f}, sqrt(sa)={np.sqrt(out['sa']):.5f}) "
              f"Rmean={out['Rm']:.5f} per_std={out['per_std']:.4f}")

    # J1 强度式（kappa 0,0.5,1,2,4）
    j1_keys = [f"main_k{k:g}" for k in (0.0, 0.5, 1.0, 2.0, 4.0)]
    j1_flags = []
    for key in j1_keys:
        o = allout[key]
        a_ok, t_ok, _ = test_one(o)
        j1_flags.append(a_ok and t_ok)
        print(f"J1 {key}: m2a {o['m2a']:.2f} vs {o['pred_m2a']:.2f} (SE {o['se_m2a']:.2f}); "
              f"m2 {o['m2']:.2f} vs {o['pred_m2']:.2f} (SE {o['se_m2']:.2f})")
    results["J1"] = all(j1_flags)

    # J2 完全退相干 R = sqrt(sa)
    o = allout["main_k0"]
    j2_ok = abs(o["R"] - np.sqrt(o["sa"])) <= 5 * o["se_R"] + 1e-6
    print(f"J2 kappa=0: R={o['R']:.5f} vs sqrt(sa)={np.sqrt(o['sa']):.5f} diff={o['R']-np.sqrt(o['sa']):+.5f} "
          f"(SE {o['se_R']:.5f}) -> {'PASS' if j2_ok else 'FAIL'}")
    results["J2"] = bool(j2_ok)

    # J3 一般相干度偏离
    j3_keys = [f"main_k{k:g}" for k in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)]
    j3_ok = True
    Rseq = [allout["main_k0"]["R"]]
    rseq = [allout["main_k0"]["r"]]
    for key in j3_keys:
        o = allout[key]
        ok1 = abs(o["R"] - o["pred_R"]) <= 5 * o["se_R"] + 1e-6
        ok2 = o["R"] < np.sqrt(o["sa"]) - 3 * o["se_R"]
        j3_ok = j3_ok and ok1 and ok2
        Rseq.append(o["R"])
        rseq.append(o["r"])
        print(f"J3 {key}: R={o['R']:.5f} pred={o['pred_R']:.5f} diff<sqrt(sa)={np.sqrt(o['sa'])-o['R']:+.5f} "
              f"SE={o['se_R']:.5f} ok1={ok1} ok2={ok2}")
    Rs = np.array(Rseq)
    se_Rs = np.array([allout["main_k0"]["se_R"]] + [allout[key]["se_R"] for key in j3_keys])
    mono = np.all(np.diff(Rs) <= 3 * se_Rs[1:])
    span = Rs[0] - Rs[-1]
    j3_ok = j3_ok and mono and (span > 0.2)
    print(f"J3 单调非增(含容差)={mono}, 首末差={span:.5f} (>0.2) -> {'PASS' if j3_ok else 'FAIL'}")
    results["J3"] = bool(j3_ok)

    # J4 平均场比 + 全相干极限
    j4a_ok = True
    for key in [f"main_k{k:g}" for k in (0.5, 1.0, 2.0, 4.0, 8.0)]:
        o = allout[key]
        ok = abs(o["Rm"] - o["sa"]) <= 5 * o["se_Rm"] + 1e-6
        j4a_ok = j4a_ok and ok
        print(f"J4a {key}: Rmean={o['Rm']:.5f} vs sa={o['sa']:.5f} SE={o['se_Rm']:.5f} ok={ok}")
    th = np.full(200, 0.3 + 0j)
    z = np.exp(1j * th)
    ratio_eq = abs(z[:50].sum()) / abs(z.sum())
    j4b_ok = abs(ratio_eq - 0.25) < 1e-12
    o64 = allout["main_k64"]
    j4c_ok = abs(o64["R"] - o64["pred_R"]) <= 5 * o64["se_R"] + 1e-6
    j4_ok = j4a_ok and j4b_ok and j4c_ok
    print(f"J4b 全同相位 |Ea|/|E|={ratio_eq:.12f} (sa=0.25) ok={j4b_ok}")
    print(f"J4c kappa=64: R={o64['R']:.5f} pred={o64['pred_R']:.5f} sa={o64['sa']:.5f} SE={o64['se_R']:.6f} ok={j4c_ok}")
    results["J4"] = bool(j4_ok)

    # J5 异相干度两块
    N1, N2 = 100, 100
    k1, k2 = 0.0, 4.0
    r1, r2 = kappa_to_r(k1), kappa_to_r(k2)
    th1 = draw_phases(k1, (K, N1), rng)
    th2 = draw_phases(k2, (K, N2), rng)
    z1, z2 = np.exp(1j * th1), np.exp(1j * th2)
    E1, E2 = z1.sum(axis=1), z2.sum(axis=1)
    E = E1 + E2
    a2b = np.abs(E1) ** 2
    b2b = np.abs(E2) ** 2
    t2b = np.abs(E) ** 2
    ab = a2b.reshape(NB, -1).mean(axis=1)
    bb = b2b.reshape(NB, -1).mean(axis=1)
    tb = t2b.reshape(NB, -1).mean(axis=1)
    m2a1, se1 = float(ab.mean()), float(ab.std(ddof=1) / np.sqrt(NB))
    m2a2, se2 = float(bb.mean()), float(bb.std(ddof=1) / np.sqrt(NB))
    m2t, set_ = float(tb.mean()), float(tb.std(ddof=1) / np.sqrt(NB))
    Rb = np.sqrt(ab / tb)
    R5, se_R5 = float(Rb.mean()), float(Rb.std(ddof=1) / np.sqrt(NB))
    p1 = N1 + N1 * (N1 - 1) * r1 ** 2
    p2 = N2 + N2 * (N2 - 1) * r2 ** 2
    pt = p1 + p2 + 2 * N1 * N2 * r1 * r2
    pR5 = np.sqrt(p1 / pt)
    j5_ok = (abs(m2a1 - p1) <= 5 * se1 and abs(m2a2 - p2) <= 5 * se2 and
             abs(m2t - pt) <= 5 * set_ and abs(R5 - pR5) <= 5 * se_R5 and
             abs(R5 - np.sqrt(0.5)) > 10 * se_R5)
    print(f"J5 异相干度：m2_1={m2a1:.2f}({p1:.2f}) m2_2={m2a2:.2f}({p2:.2f}) m2={m2t:.2f}({pt:.2f}) "
          f"R={R5:.5f}({pR5:.5f}) vs sqrt(0.5)={np.sqrt(0.5):.4f} SE={se_R5:.5f} -> {'PASS' if j5_ok else 'FAIL'}")
    results["J5"] = bool(j5_ok)

    # J6 逐实现不可导
    o0, o4 = allout["main_k0"], allout["main_k4"]
    s6 = o0["per_std"] / np.sqrt(o0["sa"])
    s6b = o4["per_std"] / np.sqrt(o4["sa"])
    j6_ok = (s6 > 0.5) and (s6b < 0.05)
    print(f"J6 逐实现 std/sqrt(sa): k0={s6:.3f}(>0.5) k4={s6b:.4f}(<0.05); per_mean k0={o0['per_mean']:.4f} -> {'PASS' if j6_ok else 'FAIL'}")
    results["J6"] = bool(j6_ok)

    # J7 多档扫描
    j7_ok = True
    for (N, Na) in [(200, 100), (100, 25), (400, 100)]:
        oA = block_run(N, Na, 0.0, rng, Ks=100000)
        test_one(oA)
        okA = abs(oA["R"] - np.sqrt(oA["sa"])) <= 5 * oA["se_R"] + 1e-6
        oB = block_run(N, Na, 1.0, rng, Ks=100000)
        test_one(oB)
        okB = abs(oB["R"] - oB["pred_R"]) <= 5 * oB["se_R"] + 1e-6
        j7_ok = j7_ok and okA and okB
        print(f"J7 N={N} Na={Na}: k0 R={oA['R']:.5f} vs {np.sqrt(oA['sa']):.5f} ok={okA}; "
              f"k1 R={oB['R']:.5f} vs pred {oB['pred_R']:.5f} ok={okB}")
    results["J7"] = bool(j7_ok)

    # J8 恒真对照（偏置选块）
    th0 = draw_phases(0.0, (K, 200), rng)
    z0 = np.exp(1j * th0)
    wrap = (th0 + np.pi) % (2 * np.pi) - np.pi
    d = np.abs(wrap)
    idx = np.argpartition(d, 50, axis=1)[:, :50]
    Ea_b = np.take_along_axis(z0, idx, axis=1).sum(axis=1)
    E_b = z0.sum(axis=1)
    a2b = np.abs(Ea_b) ** 2
    t2b = np.abs(E_b) ** 2
    ab = a2b.reshape(NB, -1).mean(axis=1)
    tb = t2b.reshape(NB, -1).mean(axis=1)
    Rbb = np.sqrt(ab / tb)
    R8, se_R8 = float(Rbb.mean()), float(Rbb.std(ddof=1) / np.sqrt(NB))
    j8_ok = (R8 > np.sqrt(0.25)) and (abs(R8 - np.sqrt(0.25)) > 10 * se_R8)
    print(f"J8 恒真对照 偏置块 R={R8:.4f} vs sqrt(sa)=0.5 (SE {se_R8:.4f}) diff={R8-0.5:+.4f} -> {'PASS' if j8_ok else 'FAIL'}")
    results["J8"] = bool(j8_ok)

    # J9 种子稳定
    j9_vals = []
    j9_ok = True
    for j, sd in enumerate((SEED, SEED + 11, SEED + 23)):
        rng2 = np.random.default_rng(sd)
        o = block_run(200, 50, 0.0, rng2, Ks=100000)
        ok = abs(o["R"] - np.sqrt(0.25)) <= 5 * o["se_R"] + 1e-6
        j9_ok = j9_ok and ok
        j9_vals.append(o["R"])
        print(f"J9 seed={sd}: R={o['R']:.5f} SE={o['se_R']:.5f} ok={ok}")
    spread = max(j9_vals) - min(j9_vals)
    j9_ok = j9_ok and (spread < 0.01)
    print(f"J9 极差={spread:.5f} (<0.01) -> {'PASS' if j9_ok else 'FAIL'}")
    results["J9"] = bool(j9_ok)

    print("\n=== 汇总 ===")
    for k in ("J1", "J2", "J3", "J4", "J5", "J6", "J7", "J8", "J9"):
        print(f"{k}: {'PASS' if results[k] else 'FAIL'}")
    npass = sum(1 for v in results.values() if v)
    print(f"判据通过 {npass}/9")

    # ---- 出图 ----
    os.makedirs("验证脚本/images", exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.0))
    ks = [allout[f"main_k{k:g}"] for k in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 64.0)]
    rs = np.array([o["r"] for o in ks])
    Rsamp = np.array([o["R"] for o in ks])
    prs = np.array([o["pred_R"] for o in ks])
    ax = axes[0]
    ax.plot(rs, prs, "-", color="#1a5fb4", lw=1.2, label=r"预测 $R_{\rm rms}(r)$")
    ax.plot(rs, Rsamp, "o", color="#c2570f", ms=5, label="实测")
    ax.axhline(np.sqrt(0.25), color="gray", ls="--", lw=1, label=r"$\sqrt{s_a}$")
    ax.axhline(0.25, color="green", ls=":", lw=1.2, label=r"$s_a$")
    ax.set_xlabel(r"相干度 $r=I_1(\kappa)/I_0(\kappa)$")
    ax.set_ylabel(r"$R_{\rm rms}=|E_a|_{\rm rms}/|E|_{\rm rms}$")
    ax.set_title(r"(a) 均方根场比从 $\sqrt{s_a}$ 降到 $s_a$")
    ax.legend(fontsize=8)

    ax = axes[1]
    ks2 = [allout[f"main_k{k:g}"] for k in (0.0, 0.5, 1.0, 2.0, 4.0)]
    rs2 = np.array([o["r"] for o in ks2])
    m2a_s = np.array([o["m2a"] for o in ks2])
    m2a_p = np.array([o["pred_m2a"] for o in ks2])
    m2_s = np.array([o["m2"] for o in ks2])
    m2_p = np.array([o["pred_m2"] for o in ks2])
    ax.plot(rs2, m2_p, "-", color="#7a3e9d", lw=1.2, label=r"预测 $\langle|E|^2\rangle$")
    ax.plot(rs2, m2_s, "o", color="#7a3e9d", ms=5)
    ax.plot(rs2, m2a_p, "--", color="#c2570f", lw=1.2, label=r"预测 $\langle|E_a|^2\rangle$")
    ax.plot(rs2, m2a_s, "s", color="#c2570f", ms=5)
    ax.set_yscale("log")
    ax.set_xlabel(r"$r$")
    ax.set_ylabel("系综平均强度")
    ax.set_title(r"(b) 强度式 (T1) 实测与预测")
    ax.legend(fontsize=8)

    ax = axes[2]
    bins = np.logspace(-2, 1.3, 70)
    ax.hist(o0["per"], bins=bins, density=True, alpha=0.5, color="#1a5fb4", label=r"$\kappa=0$")
    ax.hist(o4["per"], bins=bins, density=True, alpha=0.5, color="#c2570f", label=r"$\kappa=4$")
    ax.axvline(np.sqrt(0.25), color="black", ls="--", lw=1.2, label=r"$\sqrt{s_a}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"逐实现 $|E_a|/|E|$")
    ax.set_ylabel("密度")
    ax.set_title(r"(c) 逐实现比值散布（$r=0$ 不恒等于 $\sqrt{s_a}$）")
    ax.legend(fontsize=8)
    fig.tight_layout()
    outp = "验证脚本/images/p2128_amplitude_sqrt_derivability.png"
    fig.savefig(outp, dpi=150)
    print(f"\n图已存：{outp}")

    # ---- 存 JSON（去掉大数组）----
    def pack():
        d = {}
        for key, o in allout.items():
            d[key] = {k: v for k, v in o.items() if k != "per"}
        d["J5"] = dict(m2a1=m2a1, m2a2=m2a2, m2t=m2t, R=R5, pR=pR5, se_R=se_R5)
        d["J8"] = dict(R=R8, se_R=se_R8)
        d["J9"] = j9_vals
        d["results"] = results
        return d
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2128_results.json"), "w", encoding="utf-8") as f:
        json.dump(pack(), f, ensure_ascii=False, indent=1)

    if npass != 9:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
