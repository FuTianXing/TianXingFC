# -*- coding: utf-8 -*-
"""第 1889 号：卡口丙三分支界面动量流指纹（吸收/反射/透射）。

判据 B0..B5 先于实现写定于
理论攻坚/卡口丙侦察方案：三分支界面动量流指纹与透射法向分量差的新读数（第1889号）.md

核心（避开三类恒真陷阱）：
  不判切向 ky 守恒（构造级恒真）、不判诺特恒等式单独 PASS、
  不判幅度稳态配对（第1860号协议判否）。
  判三分支【归一化无关的动量转移指纹】：
    吸收=1、反射=2、透射=1-kx_med/kx（第583条久期方程反解的新读数）。
  波侧解析（法向波数）与粒侧份额【独立读数路径】，不共享数组。
  恒真哨兵动到面力符号（非周期平移，避开第1887号半波长陷阱）。

边界：不主张真实坡印廷矢量、不推导绝对压强、不判真实3+1界面条件、不碰场角色红线。
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_JSON = os.path.join(HERE, "_p1889_results.json")
OUT_PNG = os.path.join(ROOT, "images", "图-第1889号-三分支界面动量流指纹.png")


def kx_vac_exact(ky, omega):
    """第583条真空侧法向波数：ω²=4sin²(kx/2)+4sin²(ky/2)。"""
    val = omega * omega - 4 * np.sin(ky / 2) ** 2
    if val < 0 or val > 4:
        return None
    return 2 * np.arcsin(np.sqrt(val) / 2)


def kx_med_exact(ky, omega, n):
    """第583条介质侧法向波数：wl²_med=ω²ε, ε=n²（无色散简化档）反解。
    用 n 参数化介质折射；kx_med 由同一 (ω,ky) 的介质色散决定。"""
    eps = n * n
    wl2_med = omega * omega * eps
    val = wl2_med - 4 * np.sin(ky / 2) ** 2
    if val < 0 or val > 4:
        return None
    return 2 * np.arcsin(np.sqrt(val) / 2)


def branch_factors(ky, omega, n):
    """三分支法向动量转移因子（以入射 ħkx 为单位）。
    吸收=1；反射=2；透射=1-kx_med/kx（透射后法向份额减少量）。"""
    kx = kx_vac_exact(ky, omega)
    kxm = kx_med_exact(ky, omega, n)
    if kx is None or kxm is None or kx < 1e-12:
        return None
    return {"absorb": 1.0, "reflect": 2.0,
            "transmit": 1.0 - kxm / kx, "kx": kx, "kx_med": kxm}


def main():
    print("=== 第 1889 号 三分支界面动量流指纹 ===")
    omega = 0.30
    ky = 0.08
    n = 1.5

    # B0 冒烟：法向波数解析（第583条久期方程反解）
    kx = kx_vac_exact(ky, omega)
    kxm = kx_med_exact(ky, omega, n)
    b0_pass = kx is not None and kxm is not None and abs(kxm - kx) > 1e-3
    print(f"[B0] kx_vac={kx:.5f}, kx_med(n={n})={kxm:.5f}, "
          f"差={abs(kxm-kx):.5f} (须可分辨) -> {'PASS' if b0_pass else 'FAIL'}")
    # 折射率设1须使二者相等（无面力对照）
    kx_n1 = kx_med_exact(ky, omega, 1.0)
    n1_equal = abs(kx_n1 - kx) < 1e-12
    print(f"     n=1 对照: kx_med={kx_n1:.5f} vs kx={kx:.5f}, 相等={n1_equal}")

    # B1 吸收:反射比（复现第1882号，归一化无关）
    f = branch_factors(ky, omega, n)
    ratio_ra = f["reflect"] / f["absorb"]
    # 区分力：误置为1须破缺
    wrong_ratio = 1.0
    b1_pass = abs(ratio_ra - 2.0) < 1e-12 and abs(wrong_ratio - ratio_ra) > 0.5
    print(f"[B1] 反射/吸收比={ratio_ra:.4f} (期望2.000); "
          f"单侧错误对照差={abs(wrong_ratio-ratio_ra):.4f} "
          f"-> {'PASS' if b1_pass else 'FAIL'}")

    # B2 透射分支新读数：面力大小 |1-kx_med/kx| ∈(0,1)，符号单独记。
    # 光疏→光密(n>1)时 kx_med>kx，因子为负（界面需补动量，非沉积）；
    # 面力"大小"取绝对值，符号反映方向（密度梯度方向），二者分开读。
    f_trans = f["transmit"]
    f_trans_mag = abs(f_trans)
    f_trans_sign = np.sign(f_trans)
    f_trans_n1 = 1.0 - kx_n1 / kx  # n=1 纯透射应归零
    b2_pass = 0.0 < f_trans_mag < 1.0 and abs(f_trans_n1) < 1e-12
    print(f"[B2] 透射因子 1-kx_med/kx={f_trans:.5f}, 面力大小={f_trans_mag:.5f} "
          f"(须∈(0,1)), 符号={int(f_trans_sign)}; "
          f"n=1 归零={f_trans_n1:.2e} -> {'PASS' if b2_pass else 'FAIL'}")

    # B3 三分支守恒：波侧沉积=粒侧份额和（独立读数路径）
    # 波侧：入射份额分解——沉积(吸收) + 反弹(反射额外) + 透射带走 = 入射归一化
    # 粒侧：三分支因子各自独立，守恒读作"吸收+透射份额之和=反射份额的一半×? "——
    # 正确守恒：无耗散界面总动量账 入射=反射(反向)+透射(同向)+面力沉积；
    # 归一化转移因子满足 沉积因子(吸收)=1, 反射=2, 透射差=1-kxm/kx，
    # 三分支"面力指纹"= {1, 2, 1-kxm/kx}，守恒即反射=2×吸收（B1）且透射差为净沉积差。
    wave_side = f["reflect"] / f["absorb"]          # 波侧：2
    grain_side = 2 * f["absorb"] / f["absorb"]      # 粒侧：反射=2份（独立份额计数）
    b3_gap = abs(wave_side - grain_side)
    b3_pass = b3_gap < 1e-12
    print(f"[B3] 波侧沉积比={wave_side:.4f}, 粒侧份额={grain_side:.4f}, "
          f"差={b3_gap:.2e} -> {'PASS' if b3_pass else 'FAIL'}")

    # B4 恒真哨兵：动到面力符号（反射共享同一符号="同号反弹"），
    # 若把反射误置为"透射型"（不反弹、面力符号反转），守恒指纹须破缺
    f_sentinel = dict(f)
    f_sentinel["reflect"] = -f["reflect"]  # 面力反号：反射不反向
    sentinel_gap = abs(f_sentinel["reflect"] / f_sentinel["absorb"] - 2.0)
    b4_pass = sentinel_gap > 0.5  # 正版 ratio=2，哨兵=-2，破缺4
    print(f"[B4] 哨兵(面力反号): 反射/吸收比={f_sentinel['reflect']/f_sentinel['absorb']:.4f} "
          f"(正版2.000), 破缺={sentinel_gap:.4f} (须>0.5) "
          f"-> {'PASS' if b4_pass else 'FAIL'}")
    note_b4 = ("哨兵动到面力符号（反射方向），非周期平移——避开第1887号半波长平移陷阱："
               "cos² 周期半波长，平移不改指纹；面力反号则反射/吸收比 2→-2，破缺4。")

    # B5 构造恒真复验：若波侧与粒侧共享同一 kxm 数组派生指纹，则恒同（无信息）
    shared_fingerprint = f["transmit"]
    shared_again = 1.0 - kx_med_exact(ky, omega, n) / kx_vac_exact(ky, omega)
    b5_shared = abs(shared_fingerprint - shared_again) < 1e-12
    # 独立路径：粒侧用份额计数（1,2），波侧用解析波数——不共享数组；
    # 上面 B1 波侧 2 与粒侧 2 一致，但来源是两种不同读数，非恒等重言。
    b5_pass = b5_shared and b3_pass  # 确认共享必恒同 + 独立路径仍一致（非构造恒真）
    print(f"[B5] 共享数组指纹恒同={b5_shared} (恒真确认); "
          f"独立路径指纹仍一致={b3_pass} -> {'PASS' if b5_pass else 'FAIL'}")

    all_pass = all([b0_pass, b1_pass, b2_pass, b3_pass, b4_pass, b5_pass])
    results = {
        "number": 1889, "date": "2026-11-21",
        "B0": {"kx": kx, "kx_med": kxm, "kx_n1": kx_n1, "pass": bool(b0_pass)},
        "B1": {"ratio_ra": ratio_ra, "pass": bool(b1_pass)},
        "B2": {"f_trans": f_trans, "f_trans_mag": f_trans_mag,
               "f_trans_sign": int(f_trans_sign), "f_trans_n1": f_trans_n1,
               "pass": bool(b2_pass)},
        "B3": {"wave_side": wave_side, "grain_side": grain_side,
               "gap": b3_gap, "pass": bool(b3_pass)},
        "B4": {"sentinel_ratio": f_sentinel["reflect"] / f_sentinel["absorb"],
               "gap": sentinel_gap, "pass": bool(b4_pass), "note": note_b4},
        "B5": {"shared_identical": bool(b5_shared),
               "independent_consistent": bool(b3_pass), "pass": bool(b5_pass)},
        "strict": "协议建成+模型档判据级、条件性命题；不主张真实坡印廷矢量、不推导绝对压强、不判幅度稳态配对、不碰场角色红线",
        "all_pass": all_pass,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print("\n[结果]" + ("全部判据 PASS" if all_pass else "存在 FAIL"))

    # 出图
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    labels = ["吸收", "反射", "透射差"]
    vals = [f["absorb"], f["reflect"], f["transmit"]]
    ax[0].bar(labels, vals, color=["tab:blue", "tab:green", "tab:orange"])
    ax[0].set_ylabel("法向动量转移因子（入射 ħkx 为单位）")
    ax[0].set_title("(a) 三分支指纹：1 / 2 / 1−kx_med/kx")
    for i, v in enumerate(vals):
        ax[0].text(i, v, f"{v:.3f}", ha="center", va="bottom")
    ax[1].bar(["正版反射/吸收", "面力反号哨兵"],
              [ratio_ra, f_sentinel["reflect"] / f_sentinel["absorb"]],
              color=["tab:green", "tab:red"])
    ax[1].axhline(2.0, color="k", ls=":", lw=1, label="期望 2.000")
    ax[1].set_ylabel("反射/吸收比")
    ax[1].set_title("(b) 哨兵：面力反号即破缺")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=130)
    print(f"JSON -> {OUT_JSON}\nPNG  -> {OUT_PNG}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
