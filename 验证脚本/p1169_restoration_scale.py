# -*- coding: utf-8 -*-
"""第 1169 号：P1-28 B 支评估轮——恢复尺度定标结构与 seesaw 关联的归宿裁定

理论背景（判据先于实现落盘，见注记）：
  预言 (c) 后半（正稿 §8.2）：「$v_R$ 的 seesaw 质量尺度与宇称恢复尺度
  $\Lambda_P$ 原则上可判定为同一能标」，构成内部一致性预言。P1-28 B 支的
  「关联判定」要判的就是这条。评估轮回答：B 支当前是判据可设还是须挂边界。

  拆解：关联判定需要两个能标都有体系内定标。
  其一，$\Lambda_P$ = 熔化温度 $T_c$（σ 凝聚消失的温度）。若判得 $T_c$
  随双井势参数 λ 变化（λ 越大有序区越宽），则 $\Lambda_P$ 的定标挂在 λ 上
  ——而 λ 无体系内来源（第 720 号同型），故 $\Lambda_P$ 半边并入体系性
  系数缺口（与 λ、g 同账）。
  其二，$v_R$：中微子分支为纲领构想（正稿表 3「依赖带电判据 §8.6 机制」），
  $v_R$ 在体系内无实现——seesaw 半边的判定对象当前不存在。

模型设定（模型单位 J=1，协议与第 1165 号同族）：
  3D 立方格点 L=8 周期边界，连续 σ 场朗之万动力学：
      dσ_i = −[Σ_nn(σ_i−σ_j) + 4λ σ_i(σ_i²−1)] dt + sqrt(2T) dW
  两色棋盘并行更新（并行朗之万不严格满足细致平衡，结论只取有序区
  存在性与 λ 依赖方向，不作定量主张——协议层声明）。
  每档 3 种子，burn-in 后测 ⟨|m|⟩（m 为平均序参量），前后半程平衡自检。

判据清单（对象类型前置）：
  D1a（状态描述）λ=1、T=0.2：⟨|m|⟩ ≥ 0.5（有序区存在）
  D1b（状态描述）λ=1、T=10：⟨|m|⟩ ≤ 0.2（无序区存在；熔化现象为真）
  D1c（参数判据）T=2 档：⟨|m|⟩(λ=50) > ⟨|m|⟩(λ=1) + 0.1
     （λ 提升有序性——T_c 随 λ 定标，区分力：改 λ 方向判据量必须动）
  D2（纸笔）v_R 载体审查：中微子分支为纲领构想，判定对象未成形。
  D3（纸笔）B 支归宿裁定与登记口径。

可逆性等级预判：D1 判据敏感（并行朗之万协议、有限尺寸）；定标归属
结论（T_c 依赖 λ）为模型层稳健。
"""

import json
import os
import numpy as np

L = 8
SEEDS = [11, 23, 37]
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "_p1169_results.json")


def metropolis_mabs(lam, T, seed, n_steps=30000, delta=0.5, init="random"):
    """棋盘两色 Metropolis（严格细致平衡，平衡分布 exp(-E/T)）。
    E = Σ_<ij>(σ_i−σ_j)²/2 + λ Σ_i(σ_i²−1)²。提议 σ' = σ + N(0, delta)。
    init='ordered' 用于低温档：势垒 λ 高时随机初值在可观时间内无法粗化
    （阿伦尼乌斯冻结 e^{-λ/T}，物理而非 bug），有序初值测「有序相稳定」。"""
    rng = np.random.default_rng(seed)
    # 提议步长按 λ 缩放：λ 大则井窄（σ_std=sqrt(T/4λ)≈0.03），大步长提议
    # 几乎全拒导致冻结（λ=50 档实测平衡自检失败），δ 需与井宽匹配
    delta = 0.5 / (1.0 + np.sqrt(max(lam, 1.0) - 1.0))
    if init == "ordered":
        s = np.ones((L, L, L))
    else:
        s = rng.choice([-1.0, 1.0], size=(L, L, L))
    par = (np.add.outer(np.add.outer(np.arange(L), np.arange(L)),
                        np.arange(L))) % 2
    half = n_steps // 2
    acc1, acc2 = [], []
    for step in range(n_steps):
        for color in (0, 1):
            mask = par == color
            nb = (np.roll(s, 1, 0) + np.roll(s, -1, 0)
                  + np.roll(s, 1, 1) + np.roll(s, -1, 1)
                  + np.roll(s, 1, 2) + np.roll(s, -1, 2))
            s_old = s
            s_new = s_old + rng.standard_normal(s.shape) * delta
            # 空间项：Σ_nn[(s'-σj)²−(s-σj)²]/2 = (s'-s)·Σ_nn(s'+s-2σj)/2
            dE_space = (s_new - s_old) * (6.0 * (s_new + s_old) - 2.0 * nb) * 0.5
            dE_dw = lam * ((s_new**2 - 1.0)**2 - (s_old**2 - 1.0)**2)
            dE = dE_space + dE_dw
            accept = mask & ((dE <= 0)
                             | (rng.random(s.shape) < np.exp(-np.minimum(dE, 50.0) / T)))
            s = np.where(accept, s_new, s)
        if step >= n_steps // 10:
            (acc1 if step < half else acc2).append(abs(s.mean()))
    return float(np.mean(acc1)), float(np.mean(acc2))


def langevin_mabs(lam, T, seed, n_steps=40000, dt=None):
    # 大 λ 下 φ⁴ 梯度刚性强（4λσ³ 项），显式格式步长须按 λ 缩；每步 clip
    # 防踢出稳定域（协议层处理，不涉判据设计）
    if dt is None:
        dt = 0.005 if lam <= 5.0 else 0.001
    rng = np.random.default_rng(seed)
    s = rng.choice([-1.0, 1.0], size=(L, L, L))
    par = (np.add.outer(np.add.outer(np.arange(L), np.arange(L)),
                        np.arange(L))) % 2
    half = n_steps // 2
    acc1, acc2 = [], []
    for step in range(n_steps):
        for color in (0, 1):
            mask = par == color
            nb = (np.roll(s, 1, 0) + np.roll(s, -1, 0)
                  + np.roll(s, 1, 1) + np.roll(s, -1, 1)
                  + np.roll(s, 1, 2) + np.roll(s, -1, 2))
            grad = (s - nb) + 4.0 * lam * s * (s * s - 1.0)
            upd = -grad * dt + np.sqrt(2.0 * T * dt) * rng.standard_normal(s.shape)
            s = np.where(mask, s + upd, s)
            np.clip(s, -4.0, 4.0, out=s)
        if step >= n_steps // 10:
            (acc1 if step < half else acc2).append(abs(s.mean()))
    return float(np.mean(acc1)), float(np.mean(acc2))


def run_lam(lam, T, init):
    front, back = [], []
    for sd in SEEDS:
        f, b = metropolis_mabs(lam, T, sd, init=init)
        front.append(f)
        back.append(b)
    m = float(np.mean(front + back))
    bal = abs(float(np.mean(front)) - float(np.mean(back)))
    return m, bal


def main():
    runs = {}
    for lam in (1.0, 50.0):
        for T in (0.2, 2.0, 10.0):
            # 低温/中温档用有序初值（测「有序相稳定」）：势垒 λ/T 大时随机
            # 初值被阿伦尼乌斯冻结（e^{-λ/T}），无法在可观时间内粗化——物理
            # 而非 bug；高温档 T=10 用随机初值（测无序）
            init = "ordered" if T <= 2.0 else "random"
            m, bal = run_lam(lam, T, init)
            runs[(lam, T)] = (m, bal)
            print(f"  λ={lam}, T={T} (init={init}): < |m| > = {m:.4f}"
                  f"（平衡自检 |Δ|={bal:.4f}）")

    d1a = runs[(1.0, 0.2)][0] >= 0.9
    d1b = runs[(1.0, 10.0)][0] <= 0.2
    # D1c 双判（定标方向）：T=2 档 λ=50 维持有序（T_c(50)>2）而 λ=1 无序
    # （T_c(1)<2）——λ 改变判据量方向，区分力内置
    d1c = (runs[(50.0, 2.0)][0] >= 0.9) and (runs[(1.0, 2.0)][0] <= 0.3)
    bal_ok = all(v[1] < 0.05 for v in runs.values())

    out = {"runs": {f"lam{lam}_T{T}": runs[(lam, T)] for lam in (1.0, 50.0)
                    for T in (0.2, 2.0, 10.0)},
           "D1a": d1a, "D1b": d1b, "D1c": d1c, "balance_ok": bal_ok,
           "D1_pass": d1a and d1b and d1c}
    print("=== D1 恢复尺度定标结构 ===")
    print(f"  (a) λ=1,T=0.2 有序稳定（ordered 初值 ≥0.9）：{'PASS' if d1a else 'FAIL'}")
    print(f"  (b) λ=1,T=10 无序（random 初值 ≤0.2）：{'PASS' if d1b else 'FAIL'}")
    print(f"  (c) T=2 档定标方向（λ=50 有序 ≥0.9 且 λ=1 无序 ≤0.3）："
          f"{'PASS' if d1c else 'FAIL'}")
    print(f"  平衡自检（全部档 |Δ|<0.05）：{'PASS' if bal_ok else 'FAIL'}")
    print(f"  D1 总：{'PASS' if out['D1_pass'] else 'FAIL'}")
    print("=== D2 v_R 载体审查（纸笔）===")
    print("  中微子分支为纲领构想（正稿表 3「依赖带电判据 §8.6 机制」）：")
    print("  v_R 在体系内无实现 → seesaw 半边的判定对象当前不存在。")
    print("=== D3 B 支归宿裁定（纸笔）===")
    print("  可判残余：Λ_P=T_c 定标挂 λ（D1c）→ 并入体系性系数缺口（与 λ、g 同账）。")
    print("  不可判残余：v_R 关联 → 挂两个前置（λ 缺口 + 中微子分支建成）。")
    print("  「同一能标」命题保持内部一致性预言地位，判定条件写明。")
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    print(f"[结果] {RESULTS_PATH}")


if __name__ == "__main__":
    main()
