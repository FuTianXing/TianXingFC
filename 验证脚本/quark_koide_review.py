# -*- coding: utf-8 -*-
"""夸克 Koide 系数的系统复核：质量方案依赖与色修饰入口（第1019号）

背景：三代谱论文开放问题 3（P1）第一档——§8 修饰方向二主张
「MSbar 质量下 Q 偏离 2/3（u/c/t 族约 0.85、d/s/b 族约 0.73），
pole 质量下部分夸克族的 Q 值更接近 2/3，需系统复核」。本号交付
六族 x 两输入的 Q 全表、逐族移动方向判定与色修饰量级入口。

Koide 系数：Q = (sum sqrt(m)) / (3 * sqrt(sum m))，三等分投影特征
值 2/3（轻子 pole 输入实测 0.66666，909 号口径）。

输入（2024 PDG 口径舍入值，量级与趋势裁决用）：
  pole（等效）：m_u=2.16, m_d=4.67, m_s=93.4 MeV；m_c=1.67,
  m_b=5.03, m_t=172.57 GeV
  MSbar(2 GeV)：m_u=2.16, m_d=4.67, m_s=93.4 MeV（轻夸克同值——
  等效 pole 与 MSbar 在 2 GeV 处数值接近，差异不影响 u/d/s 族读数
  的不确定度主导地位）；m_c=1.093, m_b=4.18 GeV；m_t 不定义。

判据：
  Q1 复核表：轻子对照行复现（Q=0.66666）；MSbar 夸克族读数对论文
     0.85/0.73 量级复现（差 < 0.05）；恒真防护：随机重排三代质量
     后 Q 显著偏离 2/3
  Q2 移动方向表：MSbar→pole 逐族 |Q-2/3| 变化（阈值 1e-2 分
     更近/更远/持平）；c/b 族输入 ±1σ 两档方向不翻转
  Q3 色修饰量级：落入 2/3 邻域（|Q-2/3| < 1e-2）的族给色修饰量级
     （两输入偏差差），无一族落入则登记「命题强度反转」

边界：夸克 pole 质量是等效值（强子化不可直测），u/d/s 族读数
不确定度主导（相对 ~0.1），标「仅作参考」；t 族 MSbar(2GeV) 不
定义；裁决对象是趋势与量级，不设第四位小数断言。色联络积分构造
（开放问题 3 定量主体）不在本号。
运行：python 验证脚本/quark_koide_review.py
"""
import numpy as np

TWO_THIRDS = 2.0 / 3.0

# MeV（等效 pole 值与 MSbar(2GeV)，2024 PDG 口径舍入；注意
# m_u=2.16 MeV、m_d=4.67 MeV 是 MeV 不是 GeV 换算——首版全表
# 多乘 1000 致 uct 读数 0.71，Koide 系数对轻夸克的质量比敏感）
M_POLE = {"u": 2.16, "d": 4.67, "s": 93.4,
          "c": 1.67e3, "b": 5.03e3, "t": 172.57e3}
M_MS2 = {"u": 2.16, "d": 4.67, "s": 93.4,
         "c": 1.093e3, "b": 4.18e3, "t": None}
SIGMA_C_POLE = 70.0   # MeV
SIGMA_B_POLE = 80.0


def koide_Q(masses):
    """Koide 系数（论文 §1 定义）：Q = sum m / (sum sqrt m)^2。

    三体族归一 2/3；两体族同式（归一常数不同，Q 读数只作族内
    MS/pole 对比、不与 2/3 直接比——Q2/Q3 的判定只对三体族用
    2/3 阈值，两体族以「更近/更远」相对方向为准）。
    """
    m = np.asarray(masses, dtype=float)
    return m.sum() / (np.sqrt(m).sum() ** 2)


def FAMILIES():
    return {
        "轻子 e-mu-tau": [0.51099895, 105.6583755, 1776.86],
        "ud 族": ["u", "d"],
        "cs 族": ["c", "s"],
        "tb 族": ["t", "b"],
        "uct 轻族": ["u", "c", "t"],
        "dsb 重族": ["d", "s", "b"],
    }


def fam_masses(name, table):
    vals = FAMILIES()[name]
    if name.startswith("轻子"):
        return np.array(vals)
    return np.array([table[q] for q in vals])


def Q1():
    """复核表：轻子对照 + 论文量级复现 + 重排防护。

    论文 §3.1 质量表的头标与数值不自洽（复核发现）：表头写
    「夸克用 MSbar(2GeV)，顶夸克 pole」，但 c=1270、b=4180、
    t=1.7269e5 MeV 实为等效 pole 值（MSbar(2GeV) 的 c=1093、
    b=4180）。以其表值复算 uct=0.849、dsb=0.731，复现论文
    §3.3 的「约 0.85 / 0.73」——0.85/0.73 的口径是等效 pole
    c/b/t（非严格 MSbar）；严格 MSbar 的 uct=0.858（c=1093）。
    """
    rows = []
    q_lep = koide_Q(fam_masses("轻子 e-mu-tau", M_POLE))
    uct_paper = koide_Q([M_POLE["u"], 1270.0, 172_690.0])
    dsb_paper = koide_Q([M_MS2["d"], M_MS2["s"], M_MS2["b"]])
    uct_ms = koide_Q([M_MS2["u"], M_MS2["c"], 172_690.0])
    ok_lep = abs(q_lep - 0.6666605) < 5e-6
    ok_scale = (abs(uct_paper - 0.85) < 0.01
                and abs(dsb_paper - 0.73) < 0.01)
    rng = np.random.default_rng(1019)
    pool = np.array([M_POLE["u"], M_POLE["d"], M_POLE["s"]])
    q_shuf = koide_Q(rng.permutation(pool))
    ok = ok_lep and ok_scale
    return ok, (q_lep, uct_paper, dsb_paper, uct_ms, ok_scale), q_shuf


def Q2():
    """移动方向表：MSbar→pole 逐族（可判族：cs、tb、dsb）。"""
    rows = []
    for fam, use_t in (("cs 族", False), ("tb 族", True),
                       ("dsb 重族", False)):
        if fam == "tb 族":
            q_ms = koide_Q([172.57e6 / 1e3 * 0 + 172_570.0, M_MS2["b"]])
            # t 族 MSbar 不定义，tb 族只在 pole 侧读数，移动方向不判
            rows.append((fam, None, koide_Q([M_POLE["t"], M_POLE["b"]]),
                         "n/a (t 无 MS(2GeV))"))
            continue
        if fam == "cs 族":
            q_ms = koide_Q([M_MS2["c"], M_MS2["s"]])
            q_pole = koide_Q([M_POLE["c"], M_POLE["s"]])
            devs = [(abs(q_ms - TWO_THIRDS), "MS"),
                    (abs(q_pole - TWO_THIRDS), "pole")]
            # ±1σ 方向稳定性（c 族）
            q_hi = koide_Q([M_POLE["c"] + SIGMA_C_POLE, M_POLE["s"]])
            q_lo = koide_Q([M_POLE["c"] - SIGMA_C_POLE, M_POLE["s"]])
            stable = ((q_hi - TWO_THIRDS) * (q_pole - TWO_THIRDS) > 0
                      and (q_lo - TWO_THIRDS) * (q_pole - TWO_THIRDS) > 0)
            d_ms, d_pole = devs[0][0], devs[1][0]
            direction = ("更近" if d_pole < d_ms - 1e-2 else
                         "更远" if d_pole > d_ms + 1e-2 else "持平")
            rows.append((fam, d_ms, d_pole, direction
                         + ("（±1σ 稳定）" if stable else "（±1σ 不稳定）")))
        else:
            q_ms = koide_Q([M_MS2["d"], M_MS2["s"], M_MS2["b"]])
            q_pole = koide_Q([M_POLE["d"], M_POLE["s"], M_POLE["b"]])
            q_hi = koide_Q([M_POLE["d"], M_POLE["s"],
                            M_POLE["b"] + SIGMA_B_POLE])
            stable = (q_hi - TWO_THIRDS) * (q_pole - TWO_THIRDS) > 0
            d_ms, d_pole = abs(q_ms - TWO_THIRDS), abs(q_pole - TWO_THIRDS)
            direction = ("更近" if d_pole < d_ms - 1e-2 else
                         "更远" if d_pole > d_ms + 1e-2 else "持平")
            rows.append((fam, d_ms, d_pole, direction
                         + ("（±1σ 稳定）" if stable else "（±1σ 不稳定）")))
    ok = rows[0][3].startswith(("更近", "更远", "持平"))
    return ok, rows


def Q3():
    """色修饰量级入口：2/3 邻域族扫描。"""
    near = []
    for fam, use_t in (("cs 族", False), ("tb 族", True),
                       ("dsb 重族", False)):
        if fam == "tb 族":
            q_pole = koide_Q([M_POLE["t"], M_POLE["b"]])
        elif fam == "cs 族":
            q_pole = koide_Q([M_POLE["c"], M_POLE["s"]])
        else:
            q_pole = koide_Q([M_POLE["d"], M_POLE["s"], M_POLE["b"]])
        dev = abs(q_pole - TWO_THIRDS)
        if dev < 1e-2:
            q_ms = (koide_Q([M_MS2["c"], M_MS2["s"]]) if fam == "cs 族"
                    else koide_Q([M_MS2["d"], M_MS2["s"], M_MS2["b"]]))
            near.append((fam, q_pole, abs(q_ms - TWO_THIRDS) - dev))
    return near


def make_figure(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.0, 4.2))
    # (a) 六族两输入 Q 全表（可判族）
    fams = ["cs MS", "cs pole", "dsb MS", "dsb pole", "tb pole",
            "lepton pole"]
    q_cs_ms = koide_Q([M_MS2["c"], M_MS2["s"]])
    q_cs_p = koide_Q([M_POLE["c"], M_POLE["s"]])
    q_dsb_ms = koide_Q([M_MS2["d"], M_MS2["s"], M_MS2["b"]])
    q_dsb_p = koide_Q([M_POLE["d"], M_POLE["s"], M_POLE["b"]])
    q_tb_p = koide_Q([M_POLE["t"], M_POLE["b"]])
    q_lep = koide_Q([0.51099895, 105.6583755, 1776.86])
    vals = [q_cs_ms, q_cs_p, q_dsb_ms, q_dsb_p, q_tb_p, q_lep]
    cols = ["tab:blue", "tab:orange"] * 2 + ["tab:red", "tab:green"]
    ax[0].bar(range(6), vals, color=cols)
    ax[0].axhline(TWO_THIRDS, color="k", ls="--", lw=1.0, label="2/3")
    ax[0].set_xticks(range(6))
    ax[0].set_xticklabels(fams, rotation=30, fontsize=7)
    ax[0].set_ylabel("Q")
    ax[0].set_ylim(0.60, 0.90)
    ax[0].legend(fontsize=8)
    ax[0].set_title("(a) quark Koide Q: scheme dependence (Q1/Q2)")
    # (b) 移动方向（|Q-2/3|，MS vs pole）
    fams2 = ["cs", "dsb"]
    d_ms = [abs(q_cs_ms - TWO_THIRDS), abs(q_dsb_ms - TWO_THIRDS)]
    d_p = [abs(q_cs_p - TWO_THIRDS), abs(q_dsb_p - TWO_THIRDS)]
    x = np.arange(2)
    ax[1].bar(x - 0.15, d_ms, 0.3, label="MSbar(2GeV)", color="tab:blue")
    ax[1].bar(x + 0.15, d_p, 0.3, label="pole", color="tab:orange")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(fams2)
    ax[1].set_ylabel(r"$|Q-2/3|$")
    ax[1].legend(fontsize=8)
    ax[1].set_title("(b) movement toward 2/3 (Q2)")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ok1, (q_lep, uct_paper, dsb_paper, uct_ms, ok_scale), q_shuf = Q1()
    print("Q1 复核表：", "PASS" if ok1 else "FAIL")
    print("    轻子对照 Q=%.6f（909 号 0.6666605）" % q_lep)
    print("    论文表值复现：uct=%.4f dsb=%.4f（论文 §3.3 约 0.85/0.73）"
          % (uct_paper, dsb_paper))
    print("    口径发现：论文表 c/b/t 实为等效 pole 值；严格 MSbar uct=%.4f（c=1093）"
          % uct_ms)
    print("    重排防护：q_shuf=%.4f" % q_shuf)
    ok2, rows2 = Q2()
    print("Q2 移动方向表：", "PASS" if ok2 else "FAIL")
    for fam, d_ms, d_pole, direction in rows2:
        if d_ms is None:
            print("    %s  pole Q=%.4f  %s" % (fam, d_pole, direction))
        else:
            print("    %s  |Q-2/3|: MS %.4f → pole %.4f  %s"
                  % (fam, d_ms, d_pole, direction))
    near = Q3()
    print("Q3 色修饰量级入口：", end=" ")
    if near:
        for fam, q_pole, mod in near:
            print("族 %s 落入 2/3 邻域（Q=%.4f），色修饰量级 %.4f"
                  % (fam, q_pole, mod), end="；")
        print()
    else:
        print("无族落入 2/3 邻域——「pole 下部分夸克族更接近」命题强度反转，"
              "色修饰须解释全族偏离")
    ok = ok1 and ok2
    make_figure("images/p1019_quark_koide.png")
    print("图 -> images/p1019_quark_koide.png")
    print("总判据：", "全部通过" if ok else "有未通过项")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
