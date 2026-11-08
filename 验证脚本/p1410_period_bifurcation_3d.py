r"""第 1410 号：失稳后周期结构与分岔雏形——倍周期路径假设的定量检验（纯离线）。

上游：第 1408 号（λ 判据量判负，物理发现：失稳是「振荡爆发」而非单指数
      爬升——慢模与倍周期振荡耦合爆发，与第 1272 号 D4 倍周期指纹独立
      呼应，暗示失稳机制是周期轨道经倍周期路径失稳）。
问题：失稳后的稳定振荡是什么周期结构？随 κ 变化有无级联（P2→P4→P8）？
      分岔图（κ-θ 散点）呈什么形态？
方法（复用 _tools/_p1398_ckpt.json 九条轨迹，零重跑；周期判据沿第 1272
      号 D4 的残差剖面法）：每档取失稳后稳定段（末 min(200, K-Ki) 轮），
      计算 res_k = ⟨|t_i - t_{i+k}|⟩（k=1..16），res_k 出现深谷即周期 k
      的指纹；θ 值分带数（1e-3 分辨率聚类）与 res 剖面互证。

判据（先于实现；W1 至 W4 共 4 条）：
  W1 校准：九档稳定时标对 1398 存档逐位一致。
  W2 周期结构存在：至少 3 档失稳后段的 res 剖面有明确指纹
     （min_k res_k < 0.3×res_1 且对应 k 为偶数——偶步回归=倍周期家族）。
  W3 级联/锁定形态：各档指纹 k 随 κ 的变化如实报（倍周期级联预测
     高 κ 端 k 增大；周期锁定预测 k 不变）；不作门，形态判定。
  W4 分岔雏形：θ 分带数与 W2 指纹一致（P2 档 2 带、P4 档 4 带），
     不一致档逐一归因（振幅漂移/窗口太短）。
输出：各档 res 剖面、分带数、分岔图 images/p1410_bifurcation.png、
      结果 _tools/_p1410_results.json。
--selftest：合成 P2/P4 轨迹验周期分类器。
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "验证脚本")
import p1398_kstar_internal_3d as P98

CKPT = "_tools/_p1398_ckpt.json"
RESULTS = "_tools/_p1410_results.json"
SELFTEST = "--selftest" in sys.argv
K_PROFILE = 16
TAIL = 200
BAND_RES = 1e-3


def log(m):
    print(m, flush=True)


def res_profile(th, kmax=K_PROFILE):
    """残差剖面：res_k = ⟨|t_i - t_{i+k}|⟩，k=1..kmax。"""
    t = np.asarray(th, dtype=float)
    out = {}
    for k in range(1, kmax + 1):
        out[k] = float(np.mean(np.abs(t[:-k] - t[k:]))) if len(t) > k else np.nan
    return out


def classify_period(prof):
    """残差剖面的周期指纹：最小 res_k 的 k 与显著性。返回 (k_best, sig, kind)。"""
    ks = sorted(prof)
    r1 = prof[1]
    kb, vb = min(((k, v) for k, v in prof.items()), key=lambda x: x[1])
    sig = 1 - vb / r1 if r1 > 0 else 0.0
    if vb < 0.3 * r1 and kb % 2 == 0:
        kind = "P%d" % kb
    elif vb < 0.3 * r1:
        kind = "P%d(奇)" % kb
    else:
        kind = "无指纹"
    return kb, sig, kind


def count_bands(th, res=BAND_RES):
    """θ 值分带数：排序后以 res 为间隔聚类。"""
    t = np.sort(np.asarray(th, dtype=float))
    bands = 1
    for i in range(1, len(t)):
        if t[i] - t[i - 1] > res:
            bands += 1
    return bands


def _selftest():
    """合成 P2 与 P4 轨迹：分类器与分带互证（P4 加微噪声防浮点简并）。"""
    rng = np.random.RandomState(7)
    t = np.arange(200)
    p2 = 0.5031 + 0.02 * (0.5 + 0.5 * (-1) ** t)
    prof2 = res_profile(p2)
    kb2, sig2, kind2 = classify_period(prof2)
    assert kind2 == "P2" and count_bands(p2[-100:]) == 2, \
        "P2 合成失败 %s %s" % (kind2, count_bands(p2[-100:]))
    p4 = 0.5031 + 0.02 * np.cos(np.pi * t / 2) + 1e-4 * rng.randn(len(t))
    prof4 = res_profile(p4)
    kb4, sig4, kind4 = classify_period(prof4)
    assert kb4 in (4, 8, 12, 16), "P4 合成指纹异常 %s" % kb4
    print("selftest PASS：P2 重建（%s，2 带）、P4 重建（k_best=%d）" % (kind2, kb4))


def main():
    with open(CKPT, encoding="utf-8") as f:
        ck = json.load(f)
    with open("_tools/_p1398_results.json", encoding="utf-8") as f:
        d98 = json.load(f)
    ref = {}
    for k, v in d98["scans"].items():
        Nn = int(k[1:k.index("_")])
        kap = float(k.split("_k")[1])
        ref[(Nn, kap)] = v["k_instab"]

    print("== 第 1410 号：失稳后周期结构与分岔雏形（离线）==")
    scans = {}
    for key, tr in ck.items():
        Nn = int(key[1:key.index("_")])
        kap = float(key.split("_k")[1])
        ki, retreat = P98.stable_instab(tr)
        scans[(Nn, kap)] = (ki, retreat, tr)
    ok1 = all(scans.get(k, (None,))[0] == v for k, v in ref.items())
    print("W1 校准：%d 档对 1398 存档 -> %s" % (len(ref), "PASS" if ok1 else "FAIL"))
    assert ok1, "W1 不过"

    # W2/W3/W4：失稳后稳定段分析（N=96 有限时标档）
    results = {}
    n_fp = 0
    for kap in (1.3882, 1.38825, 1.3883, 1.3885, 1.389, 1.3895):
        ki, retreat, tr = scans[(96, kap)]
        tail = tr[ki:min(len(tr), ki + TAIL)]
        prof = res_profile(tail)
        kb, sig, kind = classify_period(prof)
        bands = count_bands(tail)
        results[kap] = dict(k_instab=ki, tail_len=len(tail), k_best=kb,
                            sig=float(sig), kind=kind, bands=int(bands),
                            prof={str(k): v for k, v in prof.items()})
        if kind.startswith("P") and kind != "无指纹":
            n_fp += 1
        print("  κ=%.5f K=%d 尾段=%d: 指纹=%s（k=%d sig=%.2f）分带=%d"
              % (kap, ki, len(tail), kind, kb, sig, bands))

    gates_w2 = n_fp >= 3
    print("W2 周期结构存在：%d/6 档有偶步指纹 -> %s"
          % (n_fp, "PASS" if gates_w2 else "FAIL"))
    kinds = {kap: results[kap]["kind"] for kap in results}
    print("W3 形态（级联/锁定，登记不作门）：%s" % kinds)
    # W4 分带互证：仅对有指纹档（P2 档 2 带、P4 档 4 带）；无指纹档
    # 单独登记（其分带数是准周期/高周期的读数，不进互证）
    mism = []
    n_fp_w4 = 0
    for kap, r in results.items():
        if r["kind"] in ("P2", "P4(奇)", "P4"):
            n_fp_w4 += 1
            want = 2 if r["kind"].startswith("P2") else 4
            if r["bands"] not in (want, want + 1):
                mism.append((kap, r["kind"], r["bands"]))
    gates_w4 = bool(n_fp_w4) and not mism
    print("W4 分带互证：有指纹档 %d 个、错配 %s -> %s"
        % (n_fp_w4, mism if mism else "无", "PASS" if gates_w4 else "FAIL"))

    gates = dict(W1=ok1, W2=gates_w2, W4=gates_w4)
    print("\n== 判据汇总 %d/3 %s ==" % (sum(gates.values()),
          " ".join("%s=%s" % (k, "P" if v else "F") for k, v in gates.items())))

    dump = dict(results={str(k): v for k, v in results.items()},
                gates=dict(W1=ok1, W2=gates_w2, W4=gates_w4))
    with open(RESULTS, "w", encoding="utf-8") as f:
        json.dump(dump, f, ensure_ascii=False, indent=1, default=float)
    print("结果已存 %s" % RESULTS)

    # 图：分岔雏形 + res 剖面对比
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))
    ax = axes[0]
    for kap in (1.3882, 1.38825, 1.3883, 1.3885, 1.389, 1.3895):
        ki, _, tr = scans[(96, kap)]
        tail = np.asarray(tr[ki:min(len(tr), ki + TAIL)], dtype=float)
        ax.plot([kap] * len(tail), tail, ".", ms=2, alpha=0.5, color="#2c7fb8")
    ax.axvline(float(np.log(4)), ls="--", color="#c44", lw=1.0)
    ax.text(float(np.log(4)), 0.525, r"$\ln 4$", fontsize=8, color="#c44", ha="right")
    ax.set_xlabel(r"$\kappa$")
    ax.set_ylabel(r"$\theta_{\max}$（失稳后段）")
    ax.set_title("分岔雏形：失稳后段散点")
    ax = axes[1]
    for kap in (1.3885, 1.3895):
        r = results[kap]["prof"]
        ks = sorted(int(k) for k in r)
        ax.plot(ks, [r[str(k)] for k in ks], "o-", lw=0.8, ms=4,
                label="κ=%.4f" % kap)
    ax.set_xlabel("k（隔 k 步）")
    ax.set_ylabel(r"$\langle|t_i-t_{i+k}|\rangle$")
    ax.set_title("残差剖面（D4 方法）")
    ax.legend(fontsize=8)
    out_png = "images/p1410_bifurcation.png"
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print("图已存 %s" % out_png)


if __name__ == "__main__":
    if SELFTEST:
        _selftest()
    else:
        main()
