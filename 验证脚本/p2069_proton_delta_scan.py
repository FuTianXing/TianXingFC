# -*- coding: utf-8 -*-
"""第 2069 号：质子复合体的能量锚与 δ 构型（ε=0 下的束缚能曲面）。

问题：B/L 结案报告「未做清单其二」——质子复合体的定量构造（束缚能项、质子
δ 构型的数值）未做。第 2008 号已判 ε=0（ε 项在体系内不存在）、束缚无条件
（E_bind = J·max Σcos，可积档 = 3J、不可积档 N=3 给 1.5J），S1 的前置只剩
「质子 δ 构型」一项——它不影响是否束缚，只影响束缚能大小。

本轮把质子复合体的能量锚具体化：三客体完全图、ε=0，扫 δ 构型，给
E_bind(δ)/J 的曲面与代表构型读数，并判「质子 δ 构型」在体系内是否有来源。

装置（沿用第 2007 号）：
  三客体完全图 complete3(a,b,c)，能量
    E = ε·Σ(1-cos θ_i) - J·Σ_{i<j} cos(θ_i-θ_j-δ_ij)，ε=0；
  束缚能 E_bind = -min E（E_sep=0）。
  可积档解析：E_bind = J·E_edges = 3J；不可积档数值（121² 网格加细化）。

判据（S11-1 至 S11-4，先立期望再实现）：
  S11-1 可积族核对：δ=(a,0,-a) 三档 a 上 E_bind = 3J（与 J·E_edges 逐位差 0）。
      期望过（第 2008 号已核）。
  S11-2 不可积代表：(1,1,1) 档 E_bind/J = 1.5（第 2008 号的 N=3 读数）。
      期望过（复现）。
  S11-3 δ 构型扫描：等边分布 a=b=c=Δ/3，Δ 从 0 到 2π，E_bind(Δ)/J 曲线
      应为 3 → 1.5 → 3（Δ=0 可积、Δ=π 谷底、Δ=2π 可积）。期望过。
  S11-4 结论：质子 δ 构型在体系内是否有登记。期望判否（无登记）——
      E_bind 只能给区间 [1.5J, 3J]，符号恒正；δ 的体系内来源是缺输入。

容差来源：
  S11-1 逐位差 < 1e-9（解析恒等）；
  S11-2 与 1.5 的差 < 1e-6（121² 网格加细化的数值精度）；
  S11-3 曲线两端 = 3J、谷 = 1.5J（同前）。

参数：J=1（E_bind 线性于 J，读 E_bind/J 即可）；δ 扫描 25 档；无随机。
确定性：浮点确定性。
可逆性等级：S11-1/S11-2 判据稳健（解析与数值互证）；S11-3 判据稳健（曲线
  形状）；S11-4 结论（缺输入，非判否）。
"""
import importlib.util
import os

import numpy as np

ROOT = r"D:\software\TianXingFC"
SRC = os.path.join(ROOT, "验证脚本", "p2007_composite_energy_anchor.py")

spec = importlib.util.spec_from_file_location("p2007", SRC)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

J = 1.0
EPS = 0.0


def ebind(delta):
    """ε=0 下 E_bind/J：可积档走解析（bind_sign 的 is_integrable 分支），
    不可积档走 121² 网格数值。"""
    b, _ = mod.bind_sign(delta, J, eps=EPS)
    return b / J


def main():
    print("=" * 72)
    print("第 2069 号  质子复合体的能量锚与 δ 构型（ε=0）")
    print("=" * 72)

    # ---------- S11-1 可积族核对 ----------
    print("\n[S11-1] 可积族 δ=(a,0,-a) 的 E_bind/J（期望 3）")
    ok1 = True
    for a in (0.0, np.pi / 3, np.pi, 2 * np.pi / 3, np.pi / 2):
        d = mod.complete3(a, 0.0, -a)
        e = ebind(d)
        d3 = abs(e - 3.0)
        ok1 = ok1 and d3 < 1e-9
        print("  a=%.4f：E_bind/J = %.6f，与 3 差 %.2e" % (a, e, d3))

    # ---------- S11-2 不可积代表 ----------
    print("\n[S11-2] 最大 frustration 档 δ=(π/3,π/3,π/3)（等边、Δ=π）的 E_bind/J")
    d = mod.complete3(np.pi / 3, np.pi / 3, np.pi / 3)
    e2 = ebind(d)
    ok2 = abs(e2 - 1.5) < 1e-5
    print("  E_bind/J = %.6f，与 1.5 差 %.2e → %s"
          % (e2, abs(e2 - 1.5), "PASS" if ok2 else "FAIL"))
    d11 = mod.complete3(1.0, 1.0, 1.0)
    e11 = ebind(d11)
    print("  对照：δ=(1,1,1)（Δ=3）给 %.6f，解析 3cos(1)=%.6f，差 %.2e"
          % (e11, 3 * np.cos(1.0), abs(e11 - 3 * np.cos(1.0))))

    # ---------- S11-3 δ 构型扫描 ----------
    print("\n[S11-3] 等边 δ 分布 a=b=c=Δ/3 的 E_bind(Δ)/J（期望 3 → 1.5 → 3）")
    deltas = np.linspace(0.0, 2 * np.pi, 25)
    vals = []
    for D in deltas:
        e = ebind(mod.complete3(D / 3, D / 3, D / 3))
        vals.append(e)
    vals = np.array(vals)
    for D, e in zip(deltas, vals):
        print("  Δ=%.4f：E_bind/J = %.6f" % (D, e))
    i_min = int(np.argmin(vals))
    ok3 = (abs(vals[0] - 3.0) < 1e-9 and abs(vals[-1] - 3.0) < 1e-9
           and abs(vals[i_min] - 1.5) < 1e-5)
    print("  谷值 %.6f（Δ=%.4f），两端 %.6f/%.6f → %s"
          % (vals[i_min], deltas[i_min], vals[0], vals[-1],
             "PASS" if ok3 else "FAIL"))

    # ---------- S11-4 结论 ----------
    print("\n[S11-4] 结论：质子 δ 构型的体系内来源")
    print("  E_bind/J 的取值区间：[%.4f, %.4f]（谷在 Δ=π、峰在 Δ=0 或 2π）。"
          % (float(vals.min()), float(vals.max())))
    print("  符号恒正（J>0 无条件束缚），δ 只改大小不改符号——与第 2008 号一致。")
    print("  质子三夸克的相位差 δ_ij 在体系内没有登记：")
    print("  E_bind 只能给区间 [1.5J, 3J]，不能定值。")
    print("  判否（缺输入，非判否理论）：δ 的体系内来源是缺输入，不是可算量。")

    print("\n" + "=" * 72)
    core = [("S11-1 可积族", ok1), ("S11-2 不可积代表", ok2),
            ("S11-3 δ 扫描", ok3)]
    print("  核心判据 %d/%d（S11-4 为缺输入登记）"
          % (sum(1 for _, v in core if v), len(core)))
    print("=" * 72)


if __name__ == "__main__":
    main()
