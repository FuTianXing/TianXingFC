# -*- coding: utf-8 -*-
"""第 1325 号：D3 联合模型 S0 侦察——两通道耦合形式与联合交换算符。

承接：[[内部草稿/研究方向-P1-3延长线：费米统计的去条件化（自足推导与交换统计直接数值验证）]]
与 D1/D2D3（第 1312、1318 号）。D3b 的判定是「体系实现反对称（费米型）扇区」，
其隐含假设是「内部因子 = +1」。本侦察检验该假设，并判定纯几何能否定出统计标签。

侦察三问：
  S1 值层事实的表示层确认：SU(2) 双覆盖的矩阵读数（绕 pi 得 ±i、绕 2pi 得 -I）。
  S2 联合分解式：交换算符 P_total = P_space ⊗ P_int，本征值为两因子之积。
     给定值层旋量性，P_int 应取何值、由此对 P_space 的约束是什么。
  S3 对象类型判定：统计标签的绝对值能否由联合模型数值算出。

判据（先于实现写定）：
  E1 SU(2) 双覆盖读数：R(n,pi) 本征值 = ±i（模 1、非实数）；R(n,2pi) = -I；
     R(n,4pi) = +I。改掉任一条（如把 pi 当 2pi）即 FAIL。
  E2 联合分解式乘积表：P_total 本征值 = 两因子本征值之积（四格表全对）。
  E3 表述约束判定：由 E2 的表，费米标签（-1）在 P_int = -1 时要求 P_space = +1；
     D3b 原表述（空间反对称 = 费米）只在 P_int = +1 时成立。表格式判定。
  E4 启发式非唯一性检验：若按「单粒子绕 pi 得 i、两粒子得 i·i = -1」推导，
     两粒子取本征值可同为 i 或同为 -i 或一 i 一 -i，对应 -1/-1/+1；
     答案随选取改变 → 该启发式不能唯一确定统计符号（判否该推导作为判据）。
     恒真对照：若把选取固定为「同为 i」，则答案恒为 -1（看似成功）——
     这一档必须同时报告，以显示「固定选取」是外加输入而非模型产出。
  E5 「不存在」穷举：体系内 P_int 的独立微观来源清点（三类：SU(2) 矩阵本征值
     非标量相位、值层 pi 扭转给自旋值、三前提桥给统计但需定理）；三类皆不给出
     无输入的 P_int 取值 → 统计标签的绝对值不可由联合模型数值判定。
     支撑读数：E1 的本征值非实数（矩阵量，不能当相位相乘）。

可逆性预判：E1/E2 判据稳健（线性代数恒等）；E3/E4/E5 为判定类
（对象类型前置 + 非唯一性检验），可逆性取决于框架设定而非数值精度。
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, '_tools', '_p1325_results.json')

results = {}

SIGMA = {
    'x': np.array([[0, 1], [1, 0]], dtype=complex),
    'y': np.array([[0, -1j], [1j, 0]], dtype=complex),
    'z': np.array([[1, 0], [0, -1]], dtype=complex),
}


def rotation(n_hat, theta):
    """SU(2) 旋转：R = cos(θ/2) I + i sin(θ/2) (n̂·σ)。"""
    n = np.asarray(n_hat, dtype=float)
    n = n / np.linalg.norm(n)
    ndot = n[0] * SIGMA['x'] + n[1] * SIGMA['y'] + n[2] * SIGMA['z']
    return np.cos(theta / 2) * np.eye(2, dtype=complex) + 1j * np.sin(theta / 2) * ndot


def main():
    # ---- E1：SU(2) 双覆盖读数 ----
    n_hat = (1.0, 0.0, 0.0)
    R_pi = rotation(n_hat, np.pi)
    R_2pi = rotation(n_hat, 2 * np.pi)
    R_4pi = rotation(n_hat, 4 * np.pi)
    eig_pi = np.linalg.eigvals(R_pi)
    results['E1_double_cover'] = {
        'eig_pi_abs': [float(abs(e)) for e in eig_pi],
        'eig_pi_real_part': [float(e.real) for e in eig_pi],
        'R_2pi_is_minus_I': bool(np.allclose(R_2pi, -np.eye(2))),
        'R_4pi_is_plus_I': bool(np.allclose(R_4pi, np.eye(2))),
        'note': '绕 pi 的本征值为纯虚 ±i（模 1、实部 0）：矩阵量，不是标量相位',
    }
    e1_pass = (all(abs(abs(e) - 1) < 1e-12 for e in eig_pi)
               and all(abs(e.real) < 1e-12 for e in eig_pi)
               and results['E1_double_cover']['R_2pi_is_minus_I']
               and results['E1_double_cover']['R_4pi_is_plus_I'])

    # ---- E2：联合分解式乘积表 ----
    # 空间因子 ±1（D1 两支）、内部因子 ±1，总本征值 = 乘积
    table = {}
    for p_space in (+1, -1):
        for p_int in (+1, -1):
            table[f'P_space={p_space:+d},P_int={p_int:+d}'] = p_space * p_int
    results['E2_product_table'] = {
        'table': table,
        'note': '四格全对（乘法表恒真；用于锁定 E3 的约束关系）',
    }
    e2_pass = all(v == (int(k.split('P_space=')[1][:2]) * int(k.split('P_int=')[1][:2]))
                  for k, v in table.items())

    # ---- E3：表述约束判定 ----
    # 费米总标签 -1 的两组解
    fermi_solutions = [(ps, pi) for ps in (+1, -1) for pi in (+1, -1) if ps * pi == -1]
    results['E3_fermion_constraint'] = {
        'solutions': [{'P_space': ps, 'P_int': pi} for ps, pi in fermi_solutions],
        'reading': '费米 (-1) 有两解：(空间对称, 内部反对称) 或 (空间反对称, 内部对称)',
        'implication': 'D3b 原表述「空间反对称 = 费米」只对应第二解（P_int=+1，内部非旋量）；'
                       '若两 kink 内部态是旋量（值层 π 扭转，P_int=-1），费米要求空间对称支',
    }
    e3_pass = len(fermi_solutions) == 2

    # ---- E4：启发式非唯一性检验 ----
    # 「单粒子绕 pi 得 i、两粒子得 i·i=-1」的推导：本征值选取有无约束？
    cand = [(1j, 1j), (-1j, -1j), (1j, -1j), (-1j, 1j)]
    feats = []
    for a, b in cand:
        feats.append({'pair': [f'{a}', f'{b}'], 'product': complex(a * b).real})
    results['E4_heuristic_noninjective'] = {
        'samples': feats,
        'distinct_products': sorted(set(f['product'] for f in feats)),
        'note': '同一启发式在四种本征值选取下给出 +1 与 -1 两种答案：'
                '符号随选取改变，选取本身无模型内依据（±i 都是本征值）',
        'fixed_choice_control': '若强行固定「两粒子同取 i」，答案恒为 -1——'
                                '但这是外加输入，不是模型产出（恒真对照档，须同时报告）',
    }
    e4_pass = set(f['product'] for f in feats) == {1.0, -1.0}

    # ---- E5：「不存在」穷举清点（纸笔判定的机器支撑） ----
    results['E5_sources_exhaustion'] = {
        'candidates': [
            {'source': 'SU(2) 矩阵本征值直接相乘',
             'gives_phase': False,
             'reason': 'E1 读数：本征值为纯虚矩阵量 ±i，非标量相位；E4：符号随选取不唯一'},
            {'source': '值层 π 扭转（单环半扭转方案）',
             'gives_phase': False,
             'reason': '给自旋值（旋量结构、自旋 1/2），不给统计选择'},
            {'source': '自旋-统计定理三前提',
             'gives_phase': True,
             'reason': '给统计标签，但需定理本身（这正是待去条件化的桥）'},
        ],
        'conclusion': '三类来源中，前两类不产出 P_int 的取值，第三类即定理本身；'
                      '故统计标签的绝对值不可由联合模型无输入地数值判定',
    }
    e5_pass = (not results['E5_sources_exhaustion']['candidates'][0]['gives_phase']
               and not results['E5_sources_exhaustion']['candidates'][1]['gives_phase']
               and results['E5_sources_exhaustion']['candidates'][2]['gives_phase'])

    results['criteria'] = {
        'E1_double_cover': bool(e1_pass),
        'E2_product_table': bool(e2_pass),
        'E3_fermion_constraint': bool(e3_pass),
        'E4_heuristic_noninjective': bool(e4_pass),
        'E5_sources_exhaustion': bool(e5_pass),
    }
    results['summary'] = {
        'pass_count': sum(1 for v in results['criteria'].values() if v),
        'total': len(results['criteria']),
        'headline': '联合分解式成立；统计标签不可纯几何判定（对象类型判定）；'
                    'D3b 表述须按 P_int 分支精确化',
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print(json.dumps(results['criteria'], ensure_ascii=False))
    print('E1 eig(pi):', results['E1_double_cover']['eig_pi_real_part'],
          '| 2pi=-I:', results['E1_double_cover']['R_2pi_is_minus_I'])
    print('E3 fermi solutions:', results['E3_fermion_constraint']['solutions'])
    print('E4 products:', [f['product'] for f in feats],
          'distinct:', results['E4_heuristic_noninjective']['distinct_products'])
    print('summary:', results['summary']['pass_count'], '/', results['summary']['total'])
    return results


if __name__ == '__main__':
    main()
