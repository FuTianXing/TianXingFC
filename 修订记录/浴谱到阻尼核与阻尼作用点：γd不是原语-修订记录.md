# 浴谱到阻尼核与阻尼作用点：γd不是原语 修订记录

> 来源：[[浴谱到阻尼核与阻尼作用点：γd不是原语]]

- **2026-11-19 数学审查订正：记忆核漏因子、弛豫时间与平衡方差**（触发：全库逐篇数学审查，按 P1/P2/FDT 逐式复算）
    - §4 记忆核闭式漏 $\Omega^{1-s}$：由 P3 $J/\omega=a\Omega^{1-s}\omega^{s-1}e^{-\omega/\Omega}$ 与 $\int\omega^{s-1}e^{-\omega/\Omega}\cos\omega t=\Gamma(s)(\Omega^{-2}+t^2)^{-s/2}\cos(s\arctan\Omega t)$，闭式应含 $a\Omega^{1-s}\Gamma(s)$；数值比值恰为 $\Omega^{s-1}=\sqrt3$（$\Omega=3,s=1.5$），量纲亦要求该因子。就地补齐
    - §5.1 弛豫时间多一个质量因子：$\dot p=F-\eta m^{\alpha-1}p$ 衰减率 $1/(\eta m^{\alpha-1})$，故 $\tau=m/(\eta m^{\alpha})$（即 $m^{1-\alpha}/\eta$），原文 $m/(\eta m^{\alpha-1})=m^{2-\alpha}/\eta$ 错；与 §1「$\tau=M_{\rm tan}/\gamma$」及 $\alpha=1$ 质量无关一致
    - §6 平衡方差与 P1+P2+FDT 矛盾：Drude 核配 $\langle\xi\xi\rangle=TK$ 给出 $\langle p^2\rangle=MT$（能量均分，与 $\Omega$ 无关）；原文 $MT\Omega/(\Omega+\Gamma)$ 对应把核换成马尔可夫 $\Gamma\delta(t)$ 却保留 Drude 色噪声的不一致混合。就地改为 $MT$
  - **2026-11-09 初稿**（作者指令：执行最优下一步；依据第 1399 号判据轮 G1 至 G6 全过 6/6）
  - **2026-11-09 七维评审修复与转正**（评审报告：[[评审报告-浴谱阻尼核-2026-11-09]]，A 级 1 项、B 级 2 项、C 级 1 项，全部修复；修改报告见 [[修改报告-浴谱阻尼核-2026-11-09]]）
    - A1：补引 [5]（攻坚计划）
    - B1：摘要末补「体系内浴谱构造仍开放」射程限定；B2：检查器 wikilink 实名掩码修复留痕于修改报告
    - C1：§3.1 补 $\delta$ 系数 2 的来源
