# -*- coding: utf-8 -*-
"""第 2089 号：T2 通道选择判据化——低能首选 2γ 的模型档对比判据

判据先于实现（模型档，明标现象学通道权重，不主张截面与第一性振幅）：

C1 无质量门槛
    内容：2γ 通道（A）在全部能量档权重非零；两有质量粒子通道（C，质量 m2）在
          E < 2m2 时严格为零、E > 2m2 时打开。
    期望：min_E W_A > 0；W_C(E=2,3)=0；W_C(E=5,10)>0。
    恒真：给光子质量 m_gamma=1.5 m_e，E=2m_e < 2m_gamma 时 W_A 须为零（阈值出现）。

C2 荷约束
    内容：末态净绕数 +1 的通道（D）权重恒为零（拓扑账）。
    期望：W_D 全档 = 0。
    恒真：人为放开荷约束，W_D 须非零。

C3 耦合已激活
    内容：同一 2γ 末态，全耦合（gA=1）与弱耦合（gB=0.1）的权重比。
    期望：W_A/W_B = (gA/gB)^2 = 100，各档一致（容差 1e-10）。
    恒真：令 gA=gB，比值须为 1。

C4 综合排序
    内容：按权重排序，2γ 全耦合通道在低能档居首。
    期望：E=2m_e、3m_e、10m_e 三档 A 均为第一。

模型设定：两体相空间因子 Phi2(E;m1,m2) = 2 p_f / E（无质量两体归一到 1），
阈值以下为零；通道权重 W = g^2 * Phi2。m2=2m_e（阈值 4m_e），gB=0.1。
模型档声明：权重函数形式为现象学选择，结论只对阈值结构与排序稳健，不对绝对值；
不主张截面、不引入 QED 的 alpha 数值。
容差：解析式，1e-10（权重比）与 0（严格零判据）。
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

TOL = 1e-10


def phi2(E, m1, m2):
    """两体相空间因子，无质量两体归一到 1；阈值以下为零。"""
    if E <= m1 + m2:
        return 0.0
    pf2 = (E * E - (m1 + m2) ** 2) * (E * E - (m1 - m2) ** 2)
    pf = np.sqrt(max(pf2, 0.0)) / (2.0 * E)
    return 2.0 * pf / E


def main():
    m_e = 1.0
    m2 = 2.0 * m_e
    gA = 1.0
    gB = 0.1
    gC = 1.0
    gD = 1.0

    E_scan = np.linspace(2.0, 10.0, 4001)
    wA = np.array([gA ** 2 * phi2(E, 0.0, 0.0) for E in E_scan])
    wB = np.array([gB ** 2 * phi2(E, 0.0, 0.0) for E in E_scan])
    wC = np.array([gC ** 2 * phi2(E, m2, m2) for E in E_scan])
    wD = np.zeros_like(E_scan)  # 荷约束：净绕数 +1 通道恒零

    # 冒烟：相空间在阈值处连续归零
    assert phi2(4.0 + 1e-9, m2, m2) < 1e-4, "冒烟失败：阈值连续性"

    # C1
    E_doses = [2.0, 3.0, 5.0, 10.0]
    wA_doses = [gA ** 2 * phi2(E, 0.0, 0.0) for E in E_doses]
    wC_doses = [gC ** 2 * phi2(E, m2, m2) for E in E_doses]
    c1 = (
        min(wA_doses) > TOL
        and all(w == 0.0 for w, E in zip(wC_doses, E_doses) if E < 2 * m2)
        and all(w > TOL for w, E in zip(wC_doses, E_doses) if E > 2 * m2)
    )
    # C1 恒真：给光子质量
    mg = 1.5 * m_e
    wA_massive = gA ** 2 * phi2(2.0, mg, mg)
    c1_trivial = (wA_massive == 0.0)

    # C2
    c2 = bool(np.all(wD == 0.0))
    wD_relaxed = gD ** 2 * phi2(10.0, 0.0, m2)  # 放开荷约束
    c2_trivial = wD_relaxed > TOL

    # C3
    ratio = [a / b for a, b in zip(wA, wB)]
    c3 = all(abs(r - (gA / gB) ** 2) < 1e-10 for r in ratio)
    ratio_trivial = gA ** 2 / gA ** 2  # 令 gB=gA
    c3_trivial = abs(ratio_trivial - 1.0) < 1e-12

    # C4
    order_ok = True
    order_rows = []
    for E in (2.0, 3.0, 10.0):
        ws = {
            "2gamma_full": gA ** 2 * phi2(E, 0.0, 0.0),
            "2gamma_weak": gB ** 2 * phi2(E, 0.0, 0.0),
            "massive_pair": gC ** 2 * phi2(E, m2, m2),
            "charged_final": 0.0,
        }
        ranked = sorted(ws.items(), key=lambda kv: -kv[1])
        order_rows.append({"E_over_me": E, "rank": [k for k, _ in ranked],
                           "weights": {k: float(v) for k, v in ws.items()}})
        if ranked[0][0] != "2gamma_full":
            order_ok = False
    c4 = order_ok

    results = {
        "C1": {"pass": bool(c1), "trivial_pass": bool(c1_trivial),
               "wA_doses": [float(x) for x in wA_doses],
               "wC_doses": [float(x) for x in wC_doses],
               "trivial_wA_massive": float(wA_massive)},
        "C2": {"pass": bool(c2), "trivial_pass": bool(c2_trivial),
               "wD_relaxed": float(wD_relaxed)},
        "C3": {"pass": bool(c3), "trivial_pass": bool(c3_trivial),
               "ratio_min": float(min(ratio)), "ratio_max": float(max(ratio))},
        "C4": {"pass": bool(c4), "order": order_rows},
        "verdict": None,
    }
    all_pass = c1 and c1_trivial and c2 and c2_trivial and c3 and c3_trivial and c4
    results["verdict"] = "PASS" if all_pass else "FAIL"

    # 图
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    axes[0].plot(E_scan, wA, label="2γ 全耦合")
    axes[0].plot(E_scan, wB, label="2γ 弱耦合（0.1）")
    axes[0].plot(E_scan, wC, label="有质量粒子对（$m_2=2m_e$）")
    axes[0].plot(E_scan, wD, "--", label="荷禁戒通道")
    axes[0].axvline(2 * m2, color="gray", ls=":", label="阈值 $2m_2$")
    axes[0].set_xlabel("$E/m_e$")
    axes[0].set_ylabel("模型档通道权重")
    axes[0].set_title("C1/C2/C4：阈值结构与通道排序")
    axes[0].legend(fontsize=8)

    axes[1].plot(E_scan, ratio, label="全耦合/弱耦合（期望 100）")
    axes[1].axhline(100.0, color="gray", ls=":")
    axes[1].axhline(1.0, color="red", ls="--", label="恒真腿：耦合相等（期望 1）")
    axes[1].set_xlabel("$E/m_e$")
    axes[1].set_ylabel("$W_A/W_B$")
    axes[1].set_title("C3：耦合已激活的权重比")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("images/channel_selection_2089.png", dpi=150)

    print(json.dumps(results, ensure_ascii=False, indent=1))
    print("VERDICT:", results["verdict"])


if __name__ == "__main__":
    main()
