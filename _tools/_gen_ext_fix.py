# -*- coding: utf-8 -*-
"""生成外部判据订正落盘脚本：正文零留痕 + 修订记录外置。"""
import os, json, re
from collections import defaultdict
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = chr(10)
items = json.load(open(os.path.join(ROOT, '_tools', '_ext_oldnew_checked.json'), encoding='utf-8'))
by_file = defaultdict(list)
for it in items:
    by_file[it['file']].append(it)

def ps(s):
    return repr(s)

L = ['# -*- coding: utf-8 -*-', 'import os, re',
     'ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))', 'N = chr(10)']
tpl = open(os.path.join(ROOT, '.agents/skills/math-audit/scripts/fix_template.py'), encoding='utf-8').read().splitlines()
L.append(chr(10).join(tpl[next(i for i,l in enumerate(tpl) if l.startswith('def ')):]))
# 覆盖 append_rec（兼容来源行带路径前缀）
L.append(chr(10).join([
'def append_rec(rel, srcs, entry):',
'    p = os.path.join(ROOT, rel)',
'    s = open(p, encoding="utf-8", newline="").read()',
'    m = re.search(r"^> 来源：\\[\\[[^\\]]+\\]\\]$", s, re.M)',
'    if not m: raise AssertionError(("no source line", rel))',
'    if re.sub(r"\\s","",entry) in re.sub(r"\\s","",s):',
'        print("SKIP(rec already)", rel.split("/")[-1][:20]); return',
'    s = s[:m.end()] + N + N + entry + s[m.end():].lstrip(N)',
'    open(p,"w",encoding="utf-8",newline="").write(s)',
'    print("REC", rel.split("/")[-1][:20])',
]))
L += ['', '# 外部判据回查订正：正文零留痕，依据外置修订记录', '']

for fn in sorted(by_file):
    rel = '论文初稿/' + fn + '.md'; rec = '修订记录/' + fn + '-修订记录.md'
    L.append('# ==== %s ====' % fn[:30])
    if not os.path.exists(os.path.join(ROOT, rec)):
        hdr = 'N.join([' + ', '.join([ps('# '+fn+' 修订记录'), ps(''), ps('> 来源：[[%s]]'%fn), ps(''), ps('')]) + '])'
        L.append('newfile(%s, %s)' % (ps(rec), hdr))
        L.append('add_pointer(%s, %s)' % (ps(rel), ps(fn+'-修订记录')))
    ents = []
    for it in by_file[fn]:
        L.append('rep(%s, %s, %s)' % (ps(rel), ps(it['old']), ps(it['new'])))
        ents.append(ps('    - 外部判据 %s：回查注记/脚本后确认正文需订正，旧值改为新值，零留痕，依据见对应注记。' % it['key']))
    seen=set(); ded=[e for e in ents if not (e in seen or seen.add(e))]
    entry = 'N.join([' + ', '.join([ps('- **2026-11-19 外部判据回查订正：正文零留痕**（触发：待外部判据批量回查注记/脚本）')] + ded + [ps('')]) + '])'
    L.append('append_rec(%s, [%s, %s], %s)' % (ps(rec), ps(fn), ps(rel), entry))
    L.append('')
L.append("print('==== DONE ====')")
out = os.path.join(ROOT, '_tools', '_ext_apply.py')
open(out, 'w', encoding='utf-8', newline='').write(N.join(L))
print('生成', out, '替换对', len(items), '篇数', len(by_file))
