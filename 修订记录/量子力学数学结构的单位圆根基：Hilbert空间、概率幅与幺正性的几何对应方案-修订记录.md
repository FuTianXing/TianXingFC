# 量子力学数学结构的单位圆根基：Hilbert 空间、概率幅与幺正性的几何对应方案 修订记录

> 来源：[[量子力学数学结构的单位圆根基：Hilbert空间、概率幅与幺正性的几何对应方案]]

- **2026-12-21 §4.1 补命题 4.1 射程注意（第 2128、2129 号）**
    - 命题 4.1 唯一确定映射形式 $f(x)=x^2$；不推出 $x=\sqrt{N_a/N}$（份额开方像立论层边界）

- **2026-11-19 数学审查订正：内积线性归属、概率流、Robertson 因子**（触发：全库逐篇数学审查，按本文一阶哈密顿量复算）
    - §2.2 引理 2.1 原写内积「对第一变元的线性」：定义式 $\langle\Psi|\Phi\rangle=\frac1{2\pi}\int\Psi^*\Phi\,d\theta$ 对第一变元共轭线性、对第二变元线性（Dirac 约定）。就地改为「对第二变元的线性」
    - §4.2 原写概率流 $j=(\hbar/m)\Im(\Psi^*\partial_\theta\Psi)$：本文 §3.2 哈密顿量 $H=-i\hbar\omega\partial_\theta$ 为一阶，方程给 $\partial_t\rho=-\omega\partial_\theta\rho$，正确流为 $j=\omega\rho$；原式属二阶哈密顿量 $H=-\hbar^2\partial_\theta^2/2m$ 之流且量纲 $L^2/T$ 非 $1/T$。就地更正流式与推导句
    - §8.3 原写 $\Delta J\,\Delta(e^{i\theta})\ge\hbar/2$：Robertson 关系给 $\Delta A\Delta B\ge\frac12|\langle[A,B]\rangle|$，本题右端为 $\frac\hbar2|\langle e^{i\theta}\rangle|$；Fourier 基态 $\Psi=e^{in\theta}$ 给 $\Delta J=0$、$\langle e^{i\theta}\rangle=0$，是原式反例。就地补因子并加反例注记
