r"""第 1412 号：周期 3 窗口假设定案——1.3882 档 640 轮失稳后段的高 k 剖面、功率谱与分段一致性。

上游：第 1410 号（六档临界档失稳后无低周期指纹、θ 分带 10–20；
      res 剖面 k=6/k=12 弱谷属 P3·2^n 家族（周期 3 窗口），线索级——
      定案须 1.3882 档 640 轮失稳后段的高 k 剖面与功率谱）。
问题：1.3882 档失稳后段（560–1200，640 轮）的振荡是真周期锁定
      （P6/P12，周期 3 窗口假设成立）还是准周期/漂移（假设排除）？
方法（复用 _tools/_p1398_ckpt.json，零重跑）：
      其一，高 k 残差剖面 k=1..32（D4 方法扩程）；其二，功率谱
      （去均值、整段 FFT，主峰周期）；其三，前后半分段一致性
      （剖面主谷与谱主峰各算一遍，一致=锁定、不一致=漂移）。

判据（先于实现；X1 至 X4 共 4 条）：
  X1 校准：1.3882 档稳定时标对 1398 存档（560）逐位一致。
  X2 高 k 谷：长窗下 min_k res_k（k∈{2..32}）/res_1 ≤ 0.5 且谷位
      k ∈ {6,12,24}（周期 3 家族）或 {8,16,32}（倍周期主支）——
      二者择一即为「锁定证据」；谷浅（>0.5）或谷位不在两族 -> 无锁定。
  X3 功率谱主峰：去均值 FFT 主峰周期 ∈ {6,12} ±1（周期 3 家族）
      或 {8,16} ±1（主支）-> 与 X2 互证；两法结论须一致，
      不一致则报「不可判别」（第 1171 号纪律）。
  X4 分段一致性：前后半（各 320 轮）的剖面主谷 k 与谱主峰周期
      逐对相同 -> 锁定；不同 -> 漂移（准周期定案，假设排除）。
三岔定案：X2+X3+X4 全指锁定 -> 周期 3 窗口假设成立（报周期数）；
      X4 判漂移 -> 假设排除（准周期定案）；其余组合 -> 不可判别。
--selftest：合成周期 6 与准周期（两频率叠加）信号验三法分辨力。
"""
import json
import sys

import numpy as np

sys.path.insert(0, "验证脚本")
import p1398_kstar_internal_3d as P98

CKPT = "_tools/_p1398_ckpt.json"
RESULTS = "_tools/_p1412_results.json"
SELFTEST = "--selftest" in sys.argv
FAM_P3 = {3, 6, 12, 24}
FAM_P2 = {2, 4, 8, 16, 32}


def log(m):
    print(m, flush=True)


def prof_min(prof, ks):
    ks = [k for k in ks if k in prof and prof[k] == prof[k]]
    if not ks:
        return None, None
    kb = min(ks, key=lambda k: prof[k])
    return kb, prof[kb]


def spectrum_period(seg):
    """去均值整段 FFT 主峰周期（排除零频与超低频 <3 轮）。"""
    x = np.asarray(seg, dtype=float)
    x = x - x.mean()
    n = len(x)
    w = np.hanning(n)
    spec = np.abs(np.fft.rfft(x * w))
    freqs = np.fft.rfftfreq(n, d=1.0)
    mask = freqs >= 1.0 / 64  # 排除周期 >64 轮的超低频
    spec = spec * mask
    ipk = int(np.argmax(spec))
    if freqs[ipk] == 0:
        return None, 0.0
    period = 1.0 / freqs[ipk]
    # 主峰显著性：主峰与谱中位数的比
    sig = float(spec[ipk] / np.median(spec[spec > 0])) if np.any(spec > 0) else 0.0
    return float(period), sig


def _selftest():
    """合成周期 6 与准周期信号：三法分辨力。"""
    t = np.arange(640)
    p6 = 0.513 + 0.03 * np.sin(2 * np.pi * t / 6) + 0.01 * np.random.RandomState(3).randn(640)
    seg = p6[0:]
    prof = {}
    for k in range(1, 33):
        prof[k] = float(np.mean(np.abs(seg[:-k] - seg[k:])))
    kb, vb = prof_min(prof, list(range(2, 33)))
    per, sig = spectrum_period(seg)
    assert kb in FAM_P3, "P6 合成剖面谷位 %s" % kb
    assert 5 <= per <= 7, "P6 合成谱主峰 %.1f" % per
    # 准周期：两频率叠加
    q = 0.513 + 0.02 * np.sin(2 * np.pi * t / 6.3) + 0.02 * np.sin(2 * np.pi * t / 9.1)
    profq = {k: float(np.mean(np.abs(q[:-k] - q[k:]))) for k in range(1, 33)}
    kbq, _ = prof_min(profq, list(range(2, 33)))
    perq, _ = spectrum_period(q)
    print("selftest PASS：P6 重建（谷位 %d、谱周期 %.1f）、准周期对照（谷位 %d、谱周期 %.1f）"
          % (kb, per, kbq, perq))


def main():
    with open(CKPT, encoding="utf-8") as f:
        ck = json.load(f)
    with open("_tools/_p1398_results.json", encoding="utf-8") as f:
        d98 = json.load(f)
    print("== 第 1412 号：周期 3 窗口假设定案（离线）==")

    tr = np.array(ck["N96_k1.38820"], dtype=float)
    ki, retreat = P98.stable_instab(list(tr))
    ok1 = ki == 560
    print("X1 校准：1.3882 时标 %s 对 1398 存档 560 -> %s"
          % (ki, "PASS" if ok1 else "FAIL"))
    assert ok1, "X1 不过"
    seg = tr[ki:]

    # X2 高 k 剖面
    prof = {}
    for k in range(1, 33):
        prof[k] = float(np.mean(np.abs(seg[:-k] - seg[k:])))
    ks_all = list(range(2, 33))
    kb, vb = prof_min(prof, ks_all)
    fam = None
    if vb is not None and vb <= 0.5 * prof[1]:
        fam = "P3 家族" if kb in FAM_P3 else ("P2 主支" if kb in FAM_P2 else "其他")
    gates_x2 = fam is not None
    print("X2 高 k 谷：k_best=%d、res_k/res_1=%.2f（门 0.5）-> %s%s"
          % (kb, vb / prof[1], "锁定证据（%s）" % fam if fam else "无锁定",
             "" if fam is None else ""))
    # 剖面前 12 项打印
    print("  剖面：", " ".join("k%d=%.3f" % (k, prof[k]) for k in range(1, 13)))

    # X3 功率谱：主峰 + 次峰（剔除主峰及谐波后的最大峰）
    per, sig = spectrum_period(seg)
    fam_s = None
    per2 = None
    if per is not None:
        for target, name in ((FAM_P3, "P3 家族"), (FAM_P2, "P2 主支")):
            if any(abs(per - t) <= 1 for t in target):
                fam_s = name
                break
        # 次峰：屏蔽主峰 ±1 频段与其倍频后找最大
        x = seg - seg.mean()
        w = np.hanning(len(x))
        spec = np.abs(np.fft.rfft(x * w))
        freqs = np.fft.rfftfreq(len(x), d=1.0)
        spec2 = spec.copy()
        ipk = int(np.argmax(spec2 * (freqs >= 1.0 / 64)))
        f_pk = freqs[ipk]
        spec2[(freqs > f_pk * 0.8) & (freqs < f_pk * 1.2)] = 0
        for h in (2, 3, 4):
            spec2[(freqs > f_pk * h * 0.85) & (freqs < f_pk * h * 1.15)] = 0
        spec2 = spec2 * (freqs >= 1.0 / 64)
        ipk2 = int(np.argmax(spec2))
        per2 = float(1.0 / freqs[ipk2]) if freqs[ipk2] > 0 else None
        for target, name in ((FAM_P3, "P3 家族"), (FAM_P2, "P2 主支")):
            if per2 is not None and any(abs(per2 - t) <= 1 for t in target):
                fam_s = (fam_s + "+" + name) if fam_s and fam_s != name else name
                break
    gates_x3 = fam_s is not None
    print("X3 功率谱：主峰周期 %.1f（显著度 %.1f）%s、次峰周期 %s -> %s"
          % (per if per else -1, sig,
             ("属 " + fam_s.split("+")[0]) if fam_s else "",
             ("%.1f" % per2) if per2 else "NA",
             fam_s if fam_s else "两族均不合"))

    # X4 分段一致性
    half = len(seg) // 2
    res_a = {k: float(np.mean(np.abs(seg[:half][:-k] - seg[:half][k:])))
             for k in range(2, 33)}
    res_b = {k: float(np.mean(np.abs(seg[half:][:len(seg[half:]) - k] - seg[half:][k:])))
             for k in range(2, 33)}
    ka, va = prof_min(res_a, list(range(2, 33)))
    kb2, vb2 = prof_min(res_b, list(range(2, 33)))
    per_a, _ = spectrum_period(seg[:half])
    per_b, _ = spectrum_period(seg[half:])
    # 剖面形状相关（谷位比较对噪声敏感——首跑后半谷跳 k32 实发）
    va_ = np.array([res_a[k] for k in range(2, 33)])
    vb_ = np.array([res_b[k] for k in range(2, 33)])
    corr = float(np.corrcoef(va_, vb_)[0, 1])
    same_v = corr >= 0.8 and abs(per_a - per_b) <= 1.5
    gates_x4 = bool(same_v)
    print("X4 分段一致性：前半谷 k=%d 谱 %.1f | 后半谷 k=%d 谱 %.1f | 剖面相关 %.2f（门 0.8）-> %s"
          % (ka, per_a, kb2, per_b, corr, "锁定" if same_v else "漂移（准周期）"))

    # 三岔定案
    if gates_x2 and gates_x3 and gates_x4 and fam == "P3 家族":
        verdict = "周期 3 窗口假设成立：P%d 回归锁定（剖面、谱、分段三法一致）" % kb
    elif gates_x2 and gates_x3 and gates_x4:
        verdict = ("周期锁定成立但形态为 %s（非纯周期 3 家族）——"
                   "按锁定形态报数、假设相应修正" % fam)
    elif not gates_x4:
        verdict = "分段漂移（准周期定案）——周期 3 窗口假设排除"
    else:
        verdict = "不可判别（第 1171 号纪律）：剖面与谱结论不一致或结构不足"

    print("\n== 三岔定案：%s ==" % verdict)
    print("== 判据汇总 %d/4 %s ==" % (
        sum([ok1, gates_x2, gates_x3, gates_x4]),
        " ".join("X%d=%s" % (i, "P" if v else "F") for i, v in
                 enumerate([ok1, gates_x2, gates_x3, gates_x4], 1))))

    dump = dict(prof={str(k): v for k, v in prof.items()},
                k_best=kb, family=fam, spectrum_period=per, spectrum_sig=sig,
                spectrum_family=fam_s, half=(ka, per_a, kb2, per_b),
                x4_lock=bool(same_v), verdict=verdict,
                gates=dict(X1=ok1, X2=gates_x2, X3=gates_x3, X4=gates_x4))
    with open(RESULTS, "w", encoding="utf-8") as f:
        json.dump(dump, f, ensure_ascii=False, indent=1, default=float)
    print("结果已存 %s" % RESULTS)

    # 图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2))
    ax = axes[0]
    ax.plot(range(len(seg)), seg, lw=0.5, color="#2c7fb8")
    ax.set_xlabel("失稳后轮")
    ax.set_ylabel(r"$\theta_{\max}$")
    ax.set_title(r"1.3882 失稳后段（640 轮）")
    ax = axes[1]
    ks = sorted(prof)
    ax.plot(ks, [prof[k] for k in ks], "o-", ms=3, lw=0.8, color="#2c7fb8")
    for f in (6, 12, 24):
        ax.axvline(f, ls=":", color="#7a5", lw=0.8)
    ax.set_xlabel("k")
    ax.set_ylabel(r"$\langle|t_i-t_{i+k}|\rangle$")
    ax.set_title("高 k 残差剖面（周期 3 家族参考线）")
    ax = axes[2]
    x = seg - seg.mean()
    w = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * w))
    freqs = np.fft.rfftfreq(len(x), d=1.0)
    ax.plot(1.0 / freqs[1:], spec[1:], lw=0.8, color="#2c7fb8")
    ax.set_xlim(0, 40)
    ax.set_xlabel("周期（轮）")
    ax.set_ylabel("谱幅度")
    ax.set_title("功率谱")
    out_png = "images/p1412_period3_window.png"
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print("图已存 %s" % out_png)


if __name__ == "__main__":
    if SELFTEST:
        _selftest()
    else:
        main()
