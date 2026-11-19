# -*- coding: utf-8 -*-
"""生成67条最优裁决推荐文档（不写死每条长文，按主题簇组织+逐条表）。"""
import os, json, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = chr(10)
V = json.load(open(os.path.join(ROOT, '_tools', '_doubt_verdicts.json'), encoding='utf-8'))
L = json.load(open(os.path.join(ROOT, '_tools', '_doubt_ledger.json'), encoding='utf-8'))
bk = {(x['paper'], x['item']): x for x in L}

# 主题簇：关键词 -> (簇名, 统一推荐原则)
CLUSTERS = [
    ('ω_P 与 2π 约定', ['ω_P', '2π/t_P', '1/t_P', 'E_P', 'E_P^(t)'],
     '全库统一 $\\omega_P=2\\pi/t_P$（一份作用量取 $h$）；若某篇以 $\\omega_P=1/t_P$ 内部自洽，须显式声明"本篇局部取循环频率约定"，并禁止与角频率篇直引数值。$E_P=\\hbar\\omega_P=h/t_P=2\\pi E_P^{(t)}$ 在首次出现处标注。'),
    ('符号与量纲约定', ['量纲', '无纲', '自然单位', '单位圆', '半径', '量纲不齐', 'ℏ'],
     '涉及自然单位的篇目统一声明所取单位制；$\\hbar$ 显式保留处须给出量纲齐式。几何半径取 $\\hbar$ 属象征对应，须在首次出现处声明"半径身份约定"，不得与量纲等式混读。'),
    ('记号大小写与下标成组', ['记号', '大小写', '下标', 'LaTeX', '\\Omega_', '哑变量'],
     '统一记号（$A,B$ 不混 $a,b$；积分上限与哑变量用不同符号）；非法 LaTeX（$\\Omega_(u)$ 等）按标准语法修正；括号/花括号术语按标准定义对齐。'),
    ('规范场与群论口径', ['规范', 'U(1)', 'SU(2)', 'SU(3)', 'U(3)', '库仑', '联络', 'Wilson', '李代数', 'T_a'],
     '严格口径优先：李群像、等距群按数学定义（$U\\otimes U\\otimes U$ 像为 $U(2)/\\mathbb Z_2$ 非 $U(3)$；$\\mathbb{CP}^2$ 等距群为 $PU(3)$）。若正文采用物理宽泛口径，须改公设表述或注明"模态数对应"而非"群同构"。框架公设（$N$圆→$U(N)$）保持为公设，不写成已证结论。'),
    ('数值精度与取整', ['精度', '舍入', '取整', '数量级', '相对偏差', '有效位', '机器精度', '1.58', '2.15', '3.62', '4.35'],
     '显示值反算的微小差异一律标注为舍入/精度口径，不判数值错误；取整约定统一（同一篇用同一方向）；机器精度量级（$\\sim10^{-16}$）的读数申明为"归零"。'),
    ('物理口径与前提', ['边界条件', '冻结', '时间平均', '零模', '表象', '归一化', '外边界', 'Robin', 'Dirichlet'],
     '补充缺失的前提声明：平均的口径（时间平均/系综平均）、边界条件（Robin/Dirichlet）、噪声归一化、内外时间起点。属前提澄清，不改动数值结论。'),
]

def cluster_of(basis):
    for name, kws, _ in CLUSTERS:
        if any(kw in basis for kw in kws):
            return name
    return '其他口径'

MATHFIX = {'ω': r'\omega', '₀': '_0', 'ρ': r'\rho', '√': r'\sqrt',
           'ℏ': r'\hbar', 'γ': r'\gamma', 'κ': r'\kappa', 'θ': r'\theta',
           'φ': r'\varphi', 'π': r'\pi', 'Λ': r'\Lambda', 'η': r'\eta',
           'ξ': r'\xi', 'δ': r'\delta', 'Σ': r'\Sigma', '∈': r'\in',
           '∝': r'\propto', '∂': r'\partial', '≠': r'\ne', '≈': r'\approx',
           '→': r'\to', '∑': r'\sum', '∇': r'\nabla', 'Δ': r'\Delta',
           'σ': r'\sigma', '≤': r'\le', 'Φ': r'\Phi', 'α': r'\alpha',
           'λ': r'\lambda', 'ψ': r'\psi', 'Γ': r'\Gamma', '∞': r'\infty',
           'μ': r'\mu', 'ν': r'\nu', 'ε': r'\epsilon', 'τ': r'\tau',
           'β': r'\beta', 'χ': r'\chi'}

def latexify(s):
    out = []
    for ch in s:
        if ch in MATHFIX:
            out.append('$' + MATHFIX[ch] + '$')
        else:
            out.append(ch)
    return ''.join(out)

def latexify_preserve_links(s):
    """替换数学符但保留 [[...]] 内实名。"""
    parts = re.split(r'(\[\[[^\]]*\]\])', s)
    return ''.join(p if p.startswith('[[') else latexify(p) for p in parts)

rows = []
for k, v in V.items():
    if v['verdict'] != '裁决': continue
    p, i = map(int, k.strip('()').split(','))
    it = bk[(p, i)]
    m = re.search(r'\[\[([^\]]+)\]\]', it['ptitle'])
    fname = m.group(1) if m else it['ptitle']
    rows.append((p, i, fname, latexify(v['basis']), cluster_of(v['basis'])))

rows.sort()
from collections import Counter
cc = Counter(r[4] for r in rows)

L = []
L.append('# 裁决推荐：论文初稿存疑项口径最优裁决（67 条）')
L.append('')
L.append('日期：2026-11-19')
L.append('')
L.append('## 摘要')
L.append('')
L.append('本文件对数学审查中 67 条"涉及物理口径或框架前提、数学上无法判定"的存疑给出最优裁决推荐。每条给出唯一推荐口径及依据优先级。推荐非裁决，采纳与否及正文回填须作者确认；本轮不改论文正文、不改理论总纲。')
L.append('')
L.append('**关键词**：裁决推荐；口径；数学审查；存疑处置')
L.append('')
L.append('## 一、裁决原则')
L.append('')
L.append('依据优先级：理论总纲已裁决项 > 工作区内部一致性 > 主流物理约定 > 最小改动原则。凡涉及自然单位、规范约定、取整方向的，以"显式声明口径"为首选，避免改动已自洽的数值结论。凡框架公设（如 $N$ 圆→$U(N)$、$\\hbar$ 半径身份），维持公设地位，不写成已证命题。')
L.append('')
L.append('## 二、分簇统一推荐')
L.append('')
for name, kws, rec in CLUSTERS:
    L.append('### ' + name + '（%d 条）' % cc.get(name, 0))
    L.append('')
    L.append(rec)
    L.append('')
L.append('### 其他口径（%d 条）' % cc.get('其他口径', 0))
L.append('')
L.append('逐条按"工作区内部一致性 + 主流约定 + 最小改动"取推荐，见下表。')
L.append('')
L.append('## 三、逐条推荐表')
L.append('')
L.append('| 篇-条 | 论文 | 冲突与推荐口径 | 簇 |')
L.append('|---|---|---|---|')
for p, i, fname, basis, cl in rows:
    cell = basis.replace('|', '\\|')
    title = fname[:22]
    L.append('| %d-%d | [[%s]] | %s | %s |' % (p, i, fname, cell, cl))
L.append('')
L.append('## 四、下游改动面（采纳时）')
L.append('')
L.append('采纳任一推荐后须同步：①对应论文正文（就地改为推荐口径，正文零留痕）；②该篇修订记录追加处置条目；③存疑清单该条状态由"已给推荐"改为"已修正"；④若涉及跨篇约定（如 $\\omega_P$），按同源簇一次回扫全部命中篇目。')
L.append('')
L.append('## 参考文献')
L.append('')
L.append('[1] `内部草稿/总结报告/存疑清单-2026-11-19论文初稿数学审查：疑点与理由.md`：67 条裁决项原始疑点与理由。')
L.append('')
L.append('[2] `理论总纲/`：已裁决口径基准。')
L.append('')

# 全文统一 latexify 数学符（保留 wikilink 实名），避免 B 组 Unicode 命中
L = [latexify_preserve_links(l) for l in L]

out = os.path.join(ROOT, '内部草稿', '裁决文件',
                   '裁决推荐-2026-11-19论文初稿存疑项口径最优裁决（67条）.md')
open(out, 'w', encoding='utf-8', newline='').write(N.join(L))
print('生成', out)
print('条目', len(rows), '分簇', dict(cc))
