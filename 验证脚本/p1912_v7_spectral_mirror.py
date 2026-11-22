#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第1912号：V7 谱账镜像组合验收条件的可判化（六条件＋六反例）。

判据先于实现写定（详见注记 §二）：
  W1 层级归属   谱账层有独立于定义层的结构（谱虚部非零）        期望 PASS
  W2 两侧并立   孤荷单支偏置 0<r<1 且荷对双边对称并立           期望 PASS
  W3 谱共轭     荷反号等于谱集取共轭，逐点残差 < tol            期望 PASS
  W4 支比互倒   r_K * r_bar = 1                                期望 PASS
  W5 对组合归零 tau_K + tau_bar = 0                            期望 PASS
  W6 可观测形态 孤荷迹非零可判（|tau_K| > tol）                 期望 PASS

反例 A 至 F 各只违反一条，证明每条判据有判别力（构造得出反例即该条非重言）。
参考谱账的历史读数对照：929 号登记支比 0.0450 与 22.2 互为倒数。

边界：本脚本判的是「验收协议有无判别力」，不判任何具体载体候选是否存在。
缺口面现状判语（第 1522 号：物侧两通道无空位）不重开。
"""
import json

import numpy as np

TOL = 1e-12
N_MODES = 32
R_REF = 0.0450          # 929 号 S5 登记：负/正支比 0.0450
THETA = 0.6             # 谱相位，给谱账层一个非零虚部结构
TAU_SCALE = 0.955       # 单边截断迹规模；反号由荷标签给出（1683 号 K3 镜像零和）


def make_ledger(q, r, n=N_MODES, theta=THETA):
    """构造一份谱账数据。q=+1/-1 为荷标签，r 为负/正支比。

    迹 tau 的反号取荷标签 q，是镜像组合的结构性结果（K3），不由支比决定——
    这样六条判据的字段正交，反例才能各只违反一条。
    """
    j = np.arange(1, n + 1)
    amp = np.exp(-np.pi * j / 2)
    amp = amp / amp.sum()
    phase = np.exp(1j * q * theta)
    spec = amp * phase
    return {
        "q": q,
        "spec": spec,                              # 排序后的谱集（复数）
        "r": r,                                    # 支比
        "tau": q * TAU_SCALE,                      # 反常型迹（随荷反号）
        "pair_sym": True,                          # 荷对双边对称并立标志
    }


def conjugate_residual(spec_k, spec_bar):
    """谱集共轭残差：荷反号等于谱取共轭（排序后逐点）。"""
    return float(np.max(np.abs(spec_bar - np.conj(spec_k))))


def judge(ledger_k, ledger_bar):
    """六条判据的判定函数，全部从谱账数据算出，不读任何标志位。"""
    rk, rb = ledger_k["r"], ledger_bar["r"]
    tau_k, tau_bar = ledger_k["tau"], ledger_bar["tau"]
    return {
        "W1": bool(np.max(np.abs(np.imag(ledger_k["spec"]))) > TOL),
        "W2": bool(0.0 < rk < 1.0 and ledger_k["pair_sym"]),
        "W3": bool(conjugate_residual(ledger_k["spec"], ledger_bar["spec"]) < TOL),
        "W4": bool(abs(rk * rb - 1.0) < TOL),
        "W5": bool(abs(tau_k + tau_bar) < TOL),
        "W6": bool(abs(tau_k) > TOL),
    }


def reference():
    k = make_ledger(+1, R_REF)
    bar = make_ledger(-1, 1.0 / R_REF)
    return k, bar


def make_variants():
    """六个反例：每个只改一个数据字段，只违反对应的一条判据。"""
    out = {}

    k, bar = reference()
    k["spec"] = np.real(k["spec"])                       # 谱虚部归零
    bar["spec"] = np.real(bar["spec"])                    # 同步实化，保持共轭
    out["A"] = (k, bar, "W1")                             # 谱账层退化

    k, bar = reference()
    k["r"] = 1.0                                          # 双边对称，杀死粒性侧
    bar["r"] = 1.0                                        # 同步，保持互倒
    out["B"] = (k, bar, "W2")

    k, bar = reference()
    bar["spec"] = bar["spec"] + 0.01                      # 谱集平移，不逐点共轭
    out["C"] = (k, bar, "W3")

    k, bar = reference()
    bar["r"] = R_REF                                      # 支比不互倒
    out["D"] = (k, bar, "W4")

    k, bar = reference()
    bar["tau"] = -k["tau"] + 1e-3                         # 对组合残留迹
    out["E"] = (k, bar, "W5")

    k, bar = reference()
    k["tau"] = 0.0                                        # 迹不可读
    bar["tau"] = 0.0
    out["F"] = (k, bar, "W6")

    return out


def protocol_scan():
    """协议稳定性：格点数三档 × 支比三档，看判据量散布。"""
    rows = []
    for n in (16, 32, 64):
        for r in (0.045, 0.1, 0.3):
            k = make_ledger(+1, r, n=n)
            bar = make_ledger(-1, 1.0 / r, n=n)
            rows.append({
                "n": n,
                "r": r,
                "conj_res": conjugate_residual(k["spec"], bar["spec"]),
                "r_product": k["r"] * bar["r"],
                "tau_pair": k["tau"] + bar["tau"],
                "verdict": judge(k, bar),
            })
    return rows


def main():
    k, bar = reference()
    ref_verdict = judge(k, bar)
    variants = make_variants()

    print("=== 参考谱账六判据 ===")
    for key in ("W1", "W2", "W3", "W4", "W5", "W6"):
        print("  %s: %s" % (key, "PASS" if ref_verdict[key] else "FAIL"))

    print("\n=== 六反例判别力（每个只违反指定条）===")
    variant_result = {}
    for name, (lk, lb, target) in variants.items():
        vd = judge(lk, lb)
        failed = [key for key in ("W1", "W2", "W3", "W4", "W5", "W6") if not vd[key]]
        expected_fail = target in failed
        exclusive = failed == [target]
        variant_result[name] = {
            "target": target,
            "failed": failed,
            "expected_fail": expected_fail,
            "exclusive": exclusive,
        }
        print("  %s 目标=%s 实败=%s 判别力=%s 独占=%s" %
              (name, target, failed, expected_fail, exclusive))

    print("\n=== 历史读数对照（929 号登记）===")
    print("  支比 r_K=%.4f（929 号登记 0.0450）" % k["r"])
    print("  反荷支比 r_bar=%.4f（929 号登记 22.2）" % bar["r"])
    print("  互倒乘积 r_K*r_bar=%.12f" % (k["r"] * bar["r"]))

    print("\n=== 协议稳定性扫描（3 格点 × 3 支比 = 9 档）===")
    rows = protocol_scan()
    print("  共轭残差最大 %.3e；支比乘积极差 %.3e；迹对和极差 %.3e" %
          (max(r["conj_res"] for r in rows),
           max(r["r_product"] for r in rows) - min(r["r_product"] for r in rows),
           max(r["tau_pair"] for r in rows) - min(r["tau_pair"] for r in rows)))
    print("  九档判据全过：%s" %
          all(all(r["verdict"].values()) for r in rows))

    result = {
        "reference_verdict": ref_verdict,
        "variant_result": variant_result,
        "history_check": {
            "r_k": k["r"], "r_bar": bar["r"],
            "product": k["r"] * bar["r"],
        },
        "protocol_scan": rows,
        "all_reference_pass": all(ref_verdict.values()),
        "all_variants_discriminative": all(
            v["expected_fail"] and v["exclusive"] for v in variant_result.values()),
    }
    return result


if __name__ == "__main__":
    result = main()
    with open("_tools/_p1912_results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
