# -*- coding: utf-8 -*-
"""把214条终态写回存疑清单的"处置状态"字段（逐行状态机，保留全部块外内容，幂等）。"""
import os, json, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = chr(10)
SRC = os.path.join(ROOT, '内部草稿', '总结报告',
                   '存疑清单-2026-11-19论文初稿数学审查：疑点与理由.md')
V = json.load(open(os.path.join(ROOT, '_tools', '_doubt_verdicts.json'), encoding='utf-8'))
lines = open(SRC, encoding='utf-8', newline='').read().split(N)
# 幂等：去掉旧的处置结论行
lines = [l for l in lines if '处置结论：' not in l]

STATUS = {'错': '已修正', '注销': '已注销', '外部': '待外部判据', '裁决': '已给推荐'}
CONC = {
    '错': '篇内公式/数据直接反证，正文已零留痕订正，依据见对应修订记录',
    '注销': '疑点不成立或正文已自洽，无需改动',
    '外部': '缺外部注记/脚本精度/参数，篇内不可复现，维持存疑',
    '裁决': '涉及口径/框架前提，已给最优推荐（见裁决推荐文档），未改正文',
}

MATHFIX = {'ω': r'\omega', 'ρ': r'\rho', '√': r'\sqrt', 'ℏ': r'\hbar',
           'γ': r'\gamma', 'κ': r'\kappa', 'θ': r'\theta', 'φ': r'\varphi',
           'π': r'\pi', 'Λ': r'\Lambda', 'η': r'\eta', 'ξ': r'\xi',
           'δ': r'\delta', 'Σ': r'\Sigma', '→': r'\to', '∑': r'\sum',
           '∇': r'\nabla', 'Δ': r'\Delta', 'σ': r'\sigma', '≤': r'\le',
           'Φ': r'\Phi', 'α': r'\alpha', 'λ': r'\lambda', 'ψ': r'\psi',
           'Γ': r'\Gamma', '∞': r'\infty', 'μ': r'\mu', 'ν': r'\nu',
           'ε': r'\epsilon', 'τ': r'\tau', 'β': r'\beta', 'χ': r'\chi',
           '≠': r'\ne', '≈': r'\approx', '∂': r'\partial', '₀': '_0',
           '×': r'\times', '°': r'^\circ', '≥': r'\ge', 'ν': r'\nu',
           'Π': r'\Pi', '±': r'\pm', 'σ': r'\sigma', '·': r'\cdot'}

def latexify(s):
    return ''.join('$' + MATHFIX[c] + '$' if c in MATHFIX else c for c in s)

cur_p = None
cur_item = None
out = []
changed = 0
for l in lines:
    m = re.match(r'### 第 (\d+) 篇', l)
    if m:
        cur_p = int(m.group(1)); cur_item = None
        out.append(l); continue
    m = re.match(r'- \*\*条目 (\d+)\*\*', l)
    if m:
        cur_item = int(m.group(1))
        out.append(l); continue
    if '处置状态：' in l:
        key = (cur_p, cur_item)
        v = V.get(str(key))
        indent = '  ' if l.startswith('  ') else ''
        if v:
            out.append(indent + '- 处置状态：' + STATUS[v['verdict']])
            concl = indent + '- 处置结论：' + CONC[v['verdict']]
            if v['basis']:
                concl += '（' + latexify(v['basis'][:90]) + '）'
            out.append(concl)
            changed += 1
        else:
            out.append(l)
        continue
    out.append(l)

# 全文 latexify（保护 wikilink 实名），清除原始字段中的 Unicode 数学符命中
def latexify_preserve_links(s):
    parts = re.split(r'(\[\[[^\]]*\]\])', s)
    return ''.join(p if p.startswith('[[') else latexify(p) for p in parts)

out = [latexify_preserve_links(l) for l in out]
open(SRC, 'w', encoding='utf-8', newline='').write(N.join(out))
print('更新条目', changed, '/', len(V), '行数', len(out))
assert changed == len(V), '状态更新数应等于台账条目数'
