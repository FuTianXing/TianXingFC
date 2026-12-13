# -*- coding: utf-8 -*-
"""第 2098 号：五重法则双轴判定程序（法则轴 × 强度轴）

法则轴沿用第 1643 号：对象类型先判，性质走互斥/互补，存在者走主从/互根/互化，
另设同通道双描述与层面错位两条拦截。

强度轴新增：按支撑形态判 P（判据级）/ S（结构断言）/ H（纲领类比），
核心规则是「判据须有区分力才算 P」——同源恒真型判据只给 S。

判据 T1 至 T6，确定性，无随机数。
"""

import itertools

# ---------- 法则轴（第 1643 号） ----------

LAWS = ('互斥', '互补', '主从', '互根', '互化')
INTERCEPTS = ('同通道双描述', '层面错位')


def judge_law(a):
    """a: dict，含 obj_type / layer / channel / relation。"""
    obj = a['obj_type']
    # 第一步：对象类型
    if obj == '同通道':
        return '同通道双描述'
    if obj == '性质':
        # 性质只走互斥与互补
        if a['relation'] == '对立':
            return '互斥'
        if a['relation'] == '并立':
            return '互补'
        return '未判定'
    # 存在者
    if obj == '存在者':
        if a['layer'] == '未标' and a['relation'] == '主导从属':
            return '层面错位'
        if a['relation'] == '主导从属':
            return '主从'
        if a['relation'] == '互为条件':
            return '互根'
        if a['relation'] == '条件转化':
            return '互化'
    return '未判定'


# ---------- 强度轴（本轮新增） ----------

def judge_strength(a):
    """a: dict，含 has_judgment / judgment_discriminative / has_ruling / has_structure。

    规则：判据有区分力才算 P；同源恒真或构造恒真的判据不升档，退 S。
    有裁决或结构论证给 S；三者皆无给 H。
    """
    if a.get('has_judgment') and a.get('judgment_discriminative'):
        return 'P'
    if a.get('has_ruling') or a.get('has_structure'):
        return 'S'
    return 'H'


def judge(a):
    return (judge_law(a), judge_strength(a))


# ---------- 样本集 ----------
# 每条给：id、法则轴属性、强度轴属性、期望二元组

SAMPLES = [
    # --- P 档（判据有区分力）---
    dict(id='S1', obj_type='性质', layer='整体', channel='跨', relation='并立',
         has_judgment=True, judgment_discriminative=True,
         has_ruling=True, has_structure=True,
         expect=('互补', 'P'), note='两通道正交不重复计数'),
    dict(id='S2', obj_type='性质', layer='整体', channel='跨', relation='并立',
         has_judgment=True, judgment_discriminative=True,
         has_ruling=True, has_structure=True,
         expect=('互补', 'P'), note='AB 相位两通道不可互替'),
    dict(id='S3', obj_type='性质', layer='整体', channel='跨', relation='并立',
         has_judgment=True, judgment_discriminative=True,
         has_ruling=False, has_structure=True,
         expect=('互补', 'P'), note='温度即复相干无序度'),
    dict(id='S4', obj_type='性质', layer='整体', channel='跨', relation='并立',
         has_judgment=True, judgment_discriminative=True,
         has_ruling=True, has_structure=False,
         expect=('互补', 'P'), note='单实轴合并判负后的两向分立'),

    # --- S 档（有裁决或结构，无有区分力的判据）---
    dict(id='S5', obj_type='性质', layer='整体', channel='跨', relation='并立',
         has_judgment=False, judgment_discriminative=False,
         has_ruling=False, has_structure=True,
         expect=('互补', 'S'), note='互补为五重法则母型'),
    dict(id='S6', obj_type='性质', layer='整体', channel='跨', relation='并立',
         has_judgment=False, judgment_discriminative=False,
         has_ruling=False, has_structure=True,
         expect=('互补', 'S'), note='元相海波性海与粒性海双侧并存'),
    dict(id='S7', obj_type='性质', layer='整体', channel='跨', relation='并立',
         has_judgment=False, judgment_discriminative=False,
         has_ruling=True, has_structure=False,
         expect=('互补', 'S'), note='连续与离散同为基本层'),

    # --- H 档（三者皆无）---
    dict(id='S8', obj_type='性质', layer='整体', channel='跨', relation='并立',
         has_judgment=False, judgment_discriminative=False,
         has_ruling=False, has_structure=False,
         expect=('互补', 'H'), note='与玻尔五点对照'),
    dict(id='S9', obj_type='性质', layer='整体', channel='跨', relation='并立',
         has_judgment=False, judgment_discriminative=False,
         has_ruling=False, has_structure=False,
         expect=('互补', 'H'), note='封闭经自否定生开放'),
    dict(id='S10', obj_type='性质', layer='整体', channel='跨', relation='并立',
         has_judgment=False, judgment_discriminative=False,
         has_ruling=False, has_structure=False,
         expect=('互补', 'H'), note='心侧四象表'),

    # --- 第 1643 号三例 ---
    dict(id='S11', obj_type='性质', layer='整体', channel='跨', relation='并立',
         has_judgment=False, judgment_discriminative=False,
         has_ruling=False, has_structure=True,
         expect=('互补', 'S'), note='P4-55 连续与离散的正确读法'),
    dict(id='S12', obj_type='同通道', layer='整体', channel='同', relation='并立',
         has_judgment=False, judgment_discriminative=False,
         has_ruling=False, has_structure=True,
         expect=('同通道双描述', 'S'), note='第 859 号同通道双描述'),
    dict(id='S13', obj_type='存在者', layer='未标', channel='跨', relation='主导从属',
         has_judgment=False, judgment_discriminative=False,
         has_ruling=False, has_structure=False,
         expect=('层面错位', 'H'), note='主从未标层面，触发拦截'),

    # --- 区分力样本：有判据号但同源恒真 ---
    dict(id='S14', obj_type='性质', layer='整体', channel='跨', relation='并立',
         has_judgment=True, judgment_discriminative=False,
         has_ruling=True, has_structure=True,
         expect=('互补', 'S'), note='第 1892 号型：有判据号但同源恒真、零区分力'),

    # --- 四法则样本（检验跨法则可用性） ---
    dict(id='S15', obj_type='存在者', layer='整体', channel='跨', relation='主导从属',
         has_judgment=True, judgment_discriminative=True,
         has_ruling=True, has_structure=True,
         expect=('主从', 'P'), note='主从的整体层论述，局域层粒主波从'),
    dict(id='S16', obj_type='存在者', layer='整体', channel='跨', relation='互为条件',
         has_judgment=False, judgment_discriminative=False,
         has_ruling=False, has_structure=False,
         expect=('互根', 'H'), note='晶格存在依赖波性侧相干（速览自标纲领）'),
    dict(id='S17', obj_type='存在者', layer='整体', channel='跨', relation='条件转化',
         has_judgment=False, judgment_discriminative=False,
         has_ruling=False, has_structure=True,
         expect=('互化', 'S'), note='满周闭合凝聚为粒、粒子消解回归为波'),
    dict(id='S18', obj_type='性质', layer='整体', channel='跨', relation='对立',
         has_judgment=False, judgment_discriminative=False,
         has_ruling=True, has_structure=True,
         expect=('互斥', 'S'), note='单实轴两向不可合并（判负后的正面读法）'),
]

# 陷阱样本：用错规则时必须被检出
TRAP = dict(
    id='X1', obj_type='性质', layer='整体', channel='跨', relation='并立',
    has_judgment=True, judgment_discriminative=False,
    has_ruling=True, has_structure=True,
    expect=('互补', 'S'), note='把「有裁决」或「有判据号」直接当 P 的错规则会判成 P',
)


def judge_strength_wrong(a):
    """错误规则：有判据号即 P，有裁决即 P。用于恒真检验。"""
    if a.get('has_judgment') or a.get('has_ruling'):
        return 'P'
    if a.get('has_structure'):
        return 'S'
    return 'H'


def run():
    results = []
    # T1 法则轴集合
    got = set(judge_law(dict(obj_type='性质', layer='整体', channel='跨', relation='对立')) for _ in [0])
    t1 = (got == {'互斥'}) and (judge_law(dict(obj_type='性质', layer='整体', channel='跨', relation='并立')) == '互补')
    # 五法则可及性：构造五个输入各命中一条
    reach = {
        judge_law(dict(obj_type='性质', layer='整体', channel='跨', relation='对立')),
        judge_law(dict(obj_type='性质', layer='整体', channel='跨', relation='并立')),
        judge_law(dict(obj_type='存在者', layer='整体', channel='跨', relation='主导从属')),
        judge_law(dict(obj_type='存在者', layer='整体', channel='跨', relation='互为条件')),
        judge_law(dict(obj_type='存在者', layer='整体', channel='跨', relation='条件转化')),
    }
    t1 = t1 and (reach == set(LAWS))
    results.append(('T1', '法则轴五法则可及且集合完整', '五法则全命中' if t1 else '缺项', 'PASS' if t1 else 'FAIL'))

    # T2 强度轴三档回归
    ok2 = True
    for s in SAMPLES:
        if judge_strength(s) != s['expect'][1]:
            ok2 = False
    results.append(('T2', '强度轴三档回归（%d 条样本）' % len(SAMPLES), '全对' if ok2 else '有偏差', 'PASS' if ok2 else 'FAIL'))

    # T3 双轴合成：全部样本二元组一致
    ok3 = all(judge(s) == s['expect'] for s in SAMPLES)
    n3 = len(SAMPLES)
    results.append(('T3', '双轴合成一致（%d 条）' % n3, '全对' if ok3 else '有偏差', 'PASS' if ok3 else 'FAIL'))

    # T4 恒真检验：错规则必须 FAIL
    wrong = [(s['id'], judge_strength_wrong(s), s['expect'][1]) for s in SAMPLES + [TRAP]]
    diffs = [(i, g, e) for i, g, e in wrong if g != e]
    t4 = len(diffs) >= 1
    results.append(('T4', '错规则（有裁决即有判据号即 P）须被检出', '%d 条偏差' % len(diffs), 'PASS' if t4 else 'FAIL'))

    # T5 区分力样本：S14 须判 S 不判 P
    s14 = [s for s in SAMPLES if s['id'] == 'S14'][0]
    t5 = (judge_strength(s14) == 'S')
    results.append(('T5', '零区分力判据不升 P（第 1892 号型）', judge_strength(s14), 'PASS' if t5 else 'FAIL'))

    # T6 多档扫描：三档各不少于 3 条
    cnt = {k: sum(1 for s in SAMPLES if s['expect'][1] == k) for k in 'PSH'}
    t6 = all(v >= 3 for v in cnt.values())
    results.append(('T6', '多档扫描每档至少 3 条', str(cnt), 'PASS' if t6 else 'FAIL'))

    print('第 2098 号 五重法则双轴判定程序')
    print('-' * 62)
    for t, name, val, verdict in results:
        print('%s | %-32s | %-14s | %s' % (t, name, val, verdict))
    print('-' * 62)
    npass = sum(1 for r in results if r[3] == 'PASS')
    print('合计 %d/%d' % (npass, len(results)))
    return results


def draw():
    """双轴判定矩阵图：横轴档位，纵轴法则输出，格内标样本号。"""
    import os
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    rows = ['互斥', '互补', '主从', '互根', '互化', '同通道双描述', '层面错位']
    cols = ['P', 'S', 'H']
    cell = {}
    for s in SAMPLES:
        cell.setdefault((s['expect'][0], s['expect'][1]), []).append(s['id'])

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            ids = cell.get((r, c), [])
            val = judge_strength(dict(
                has_judgment=any(s['id'] in ids and s['has_judgment'] for s in SAMPLES),
                judgment_discriminative=any(s['id'] in ids and s['judgment_discriminative'] for s in SAMPLES),
                has_ruling=any(s['id'] in ids and s['has_ruling'] for s in SAMPLES),
                has_structure=any(s['id'] in ids and s['has_structure'] for s in SAMPLES),
            )) if ids else ''
            color = '#e8f4ea' if ids else '#fafafa'
            ax.add_patch(plt.Rectangle((j, len(rows) - 1 - i), 1, 1,
                                       facecolor=color, edgecolor='#999', lw=1.0))
            txt = '\n'.join(ids) if ids else '—'
            ax.text(j + 0.5, len(rows) - 1 - i + 0.5, txt, ha='center', va='center', fontsize=9)

    ax.set_xlim(0, len(cols))
    ax.set_ylim(0, len(rows))
    ax.set_xticks([j + 0.5 for j in range(len(cols))])
    ax.set_xticklabels(['P 判据级', 'S 结构断言', 'H 纲领类比'], fontsize=10)
    ax.set_yticks([len(rows) - 1 - i + 0.5 for i in range(len(rows))])
    ax.set_yticklabels(rows, fontsize=10)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title('五重法则双轴判定矩阵（第 2098 号）：同一法则输出可跨三档', fontsize=12, pad=12)
    fig.text(0.5, 0.02, '纵轴＝法则轴输出；横轴＝强度轴档位。格内为样本号，空档以「—」标出。',
             ha='center', fontsize=9, color='#444')

    os.makedirs('images', exist_ok=True)
    out = os.path.join('images', 'p2098_dual_axis_matrix.png')
    fig.savefig(out, dpi=160, bbox_inches='tight')
    print('图已保存：%s' % out)


if __name__ == '__main__':
    run()
    draw()
