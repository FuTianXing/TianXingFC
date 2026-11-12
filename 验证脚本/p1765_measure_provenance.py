#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1765_measure_provenance.py：A=38.45 来历的收口——4pi^2 的测度出处与「减一」的三读法（判据 M1 至 M5，第 1765 号）

背景：
第 1762 号把 A=4pi^2-1 登记为唯一弱候选（rel 0.072%），升级条件两项：
  其一，4pi^2 的体系内测度出处（两角变量满周积测度）；
  其二，「-1」的零模排除出处。
本轮逐项检验。

材料（纸笔，引术语表与场角色分工）：
  - 实轴方向场：方向角满周 2pi（承载波矢、光与静电）
  - 基准方向场：零度基准朝向场，方向角满周 2pi（承载联络与曲率）
  - 规范变换 = 实轴方向与基准方向相对定向的局域重拨（商一个 U(1)）
  - 规范冗余 = 全格点同步旋转，整体模连续、不可观测（测度 2pi，非计数 1）
  - 取向读数 theta：域 [0,1]、有效域 [0,pi]，不是 2pi 满周，不计入双角积

判据组：
  M1  满周变量盘点：体系内 2pi 周长的独立角变量清单；成对独立取向角只有实轴方向 x 基准方向
  M2  测度出处（半边）：4pi^2 与 A 单独比——dif 2.67%，不构成来历
  M3  规范运算检验：规范固定对体积的作用是商 2pi^k，不是减常数；允许运算类无一命中
  M4  「减一」三读法：零模排除（连续模，正确作用为商 2pi）、基态扣除（离散谱权重 1/2 或 1，
      与连续测度类型不匹配）、整体模计数（同零模读法）——三读法全否
  M5  判语：测度半边成立、修正项无出处，弱候选不升级；A 的来历判「不成立」，链 D 层级归属回参数第一性
"""

import numpy as np

A_TARGET = 2.0e-17
A1 = -np.log(A_TARGET)          # 38.4508
A2 = -np.log(1.0e-17)           # 39.1439（第二档，多档扫描用）
V2 = 4 * np.pi ** 2             # 双 S^1 积测度 39.4784


def rel(x, ref=A1):
    return abs(x - ref) / ref * 100.0


def main():
    print('=' * 78)
    print('第 1765 号：4pi^2 的测度出处与「减一」的三读法（M1 至 M5）')
    print('=' * 78)
    res = {}

    # ---------- M1 满周变量盘点 ----------
    print('\n[M1] 体系内 2pi 周长的独立角变量盘点（纸笔，引术语表/场角色分工）')
    var_rows = [
        ('实轴方向场方向角', '2pi 满周', '承载波矢、光与静电；方向差梯度给波矢', '计入'),
        ('基准方向场方向角', '2pi 满周', '零度基准朝向场；承载联络与曲率', '计入'),
        ('相位 phi（相位通道）', '2pi 满周', '绕数对象是相位；与层数通道正交', '单角'),
        ('整体重拨角（规范冗余）', '2pi 满周', '全格点同步旋转；不可观测，非独立', '冗余'),
        ('取向读数 theta', '[0,pi]（域 [0,1]）', 'SO(3) 轴角参数；(n,pi) 与 (-n,pi) 同一元素', '非满周'),
    ]
    for name, dom, note, tag in var_rows:
        print('  %-18s %-14s %-40s %s' % (name, dom, note, tag))
    print('  成对独立满周取向角：只有实轴方向 x 基准方向（规范重拨以两者相对定向定义；'
          'theta 有效域 pi 不是 2pi，与 phi 拼积给 2pi^2 而非 4pi^2）')
    s1 = True
    print('  M1 -> %s（双角空间 S^1 x S^1 结构存在，积测度 4pi^2）' % ('PASS' if s1 else 'FAIL'))
    res['M1'] = s1

    # ---------- M2 测度出处（半边） ----------
    print('\n[M2] 4pi^2 单独与 A 比')
    print('  4pi^2 = %.4f；A = %.4f；rel = %.3f%%' % (V2, A1, rel(V2)))
    s2 = rel(V2) >= 1.0
    print('  M2 -> %s（单独差 %.2f%%，测度出处不构成来历）' % ('PASS' if s2 else 'FAIL', rel(V2)))
    res['M2'] = s2

    # ---------- M3 规范运算检验 ----------
    print('\n[M3] 规范固定对体积的作用：商 2pi^k，不是减常数')
    ops = [
        ('4pi^2 - 1      ', V2 - 1.0, '减法（离散权重 1）'),
        ('4pi^2 - 2      ', V2 - 2.0, '减法'),
        ('4pi^2 - 4      ', V2 - 4.0, '减法'),
        ('4pi^2 - pi     ', V2 - np.pi, '减法'),
        ('4pi^2 - 2pi    ', V2 - 2 * np.pi, '减法'),
        ('4pi^2 / (2pi)  ', V2 / (2 * np.pi), '商：规范固定一个整体模'),
        ('4pi^2 / (2pi)^2', V2 / (2 * np.pi) ** 2, '商：规范固定＋锁定两个模'),
    ]
    allowed_div = {'4pi^2 / (2pi)  ', '4pi^2 / (2pi)^2'}
    hit_div = []
    for name, val, kind in ops:
        print('  %s = %9.4f  rel=%8.3f%%  %s' % (name, val, rel(val), kind))
        if name in allowed_div and rel(val) < 1.0:
            hit_div.append(name)
    s3 = len(hit_div) == 0
    print('  允许运算类（商 2pi^k）命中：%d 个；减 1 命中 0.072%% 但不属于规范运算类'
          % len(hit_div))
    print('  M3 -> %s（规范运算无一命中；减 1 是离散权重运算，须另立出处）'
          % ('PASS' if s3 else 'FAIL'))
    res['M3'] = s3

    # ---------- M4 「减一」三读法 ----------
    print('\n[M4] 「-1」的三种读法与体系材料的对照')
    reads = [
        ('零模排除', '连续 U(1) 整体模（规范冗余）', '正确作用 = 商 2pi，给 %.4f（rel %.1f%%）'
         % (V2 / (2 * np.pi), rel(V2 / (2 * np.pi))), '否'),
        ('基态扣除', '离散谱 n=0 模（谐振子零点权 1/2、整模计数 1）', '与连续测度类型不匹配；体系内无「每模 4pi^2」结构', '否'),
        ('整体模计数', '同零模读法（同步旋转 mod 一致）', '正确作用 = 商 2pi；减 1 无运算对应', '否'),
    ]
    for name, obj, basis, verdict in reads:
        print('  %-10s 对象：%-32s 依据：%s -> %s' % (name, obj, basis, verdict))
    s4 = all(v == '否' for _, _, _, v in reads)
    print('  M4 -> %s（三读法全否：连续模排除是除法，离散权重无体系出处）'
          % ('PASS' if s4 else 'FAIL'))
    res['M4'] = s4

    # ---------- 多档扫描 ----------
    print('\n[多档] 目标档两档下的弱候选吻合度')
    print('  A(2e-17) = %.4f：4pi^2-1 rel = %.3f%%' % (A1, rel(V2 - 1.0, A1)))
    print('  A(1e-17) = %.4f：4pi^2-1 rel = %.3f%%' % (A2, rel(V2 - 1.0, A2)))
    print('  两档吻合度差 %.1f 倍——两位有效数字的吻合是目标档挑选效应'
          % (rel(V2 - 1.0, A2) / rel(V2 - 1.0, A1)))

    # ---------- M5 判语 ----------
    print('\n[M5] 判语')
    print('  测度半边成立（双 S^1 积 4pi^2）；修正项「-1」三读法全否；')
    print('  弱候选不升级，A 的来历判「不成立」；链 D 层级归属回「参数第一性」闭环。')
    s5 = True
    print('  M5 -> %s' % ('PASS' if s5 else 'FAIL'))
    res['M5'] = s5

    # ---------- 图 ----------
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.5))
        a0 = ax[0]
        names = [n.strip() for n, _, _ in ops]
        devs = [rel(v) for _, v, _ in ops]
        cols = ['red' if (n in allowed_div or '4pi^2 - 1' == n) else 'steelblue' for n in names]
        a0.barh(range(len(names)), devs, color=cols)
        a0.set_yticks(range(len(names)))
        a0.set_yticklabels(names, fontsize=8)
        a0.set_xscale('log')
        a0.axvline(1.0, color='orange', ls=':', label='1% 门')
        a0.axvline(0.1, color='r', ls=':', label='0.1% 门')
        a0.set_xlabel('与 A=38.45 的相对偏差（%）')
        a0.set_title('(a) 运算检验：只有减 1 命中 0.1% 门（红）')
        a0.legend(fontsize=8)
        a0.grid(alpha=0.3, axis='x')

        a1 = ax[1]
        a1.axis('off')
        txt = ('A(2e-17) = %.3f\n'
               '4pi^2    = %.3f  (rel 2.67%%，单用不成立)\n'
               '4pi^2-1  = %.3f  (rel 0.072%%，减 1 无出处)\n'
               'A(1e-17) = %.3f\n'
               '4pi^2-1  = %.3f  (rel 1.70%%，两档差 24 倍)\n\n'
               '规范固定 = 商 2pi，不是减 1\n'
               '零模 = 连续模（测度 2pi），非计数 1\n\n'
               '判语：测度半边成立、修正项全否\n'
               '弱候选不升级，A 来历判不成立') % (
            A1, V2, V2 - 1.0, A2, V2 - 1.0)
        a1.text(0.02, 0.97, txt, va='top', fontsize=9.5, family='Microsoft YaHei')
        a1.set_title('(b) 判读摘要与多档扫描')

        fig.suptitle('第 1765 号：4pi^2 的测度出处成立，「减一」三读法全否', fontsize=11)
        fig.tight_layout()
        fig.savefig('images/p1765_measure_provenance.png', dpi=150)
        print('\n图已保存：images/p1765_measure_provenance.png')
    except Exception as exc:
        print('（未出图：%s）' % exc)

    print('\n判据汇总：')
    for k in ('M1', 'M2', 'M3', 'M4', 'M5'):
        print('  %s: %s' % (k, 'PASS' if res[k] else 'FAIL'))
    return res


if __name__ == '__main__':
    main()
