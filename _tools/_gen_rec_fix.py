# -*- coding: utf-8 -*-
"""生成裁决推荐落盘脚本：正文零留痕替换 + 修订记录外置。按篇分组。"""
import os, json, re
from collections import defaultdict
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = chr(10)
items = json.load(open(os.path.join(ROOT, '_tools', '_rec_oldnew.json'), encoding='utf-8'))
R = json.load(open(os.path.join(ROOT, '_tools', '_rec_optimized.json'), encoding='utf-8'))

def pystr(s):
    # 用 repr 生成字面量，自动处理引号/反斜杠/换行；Python 源码中用双引号包裹
    return repr(s)

# 按篇分组
by_file = defaultdict(list)
for it in items:
    by_file[it['file']].append(it)

L = []
L.append('# -*- coding: utf-8 -*-')
L.append('import os, re')
L.append('ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))')
L.append('N = chr(10)')
tpl = open(os.path.join(ROOT, '.agents', 'skills', 'math-audit', 'scripts', 'fix_template.py'), encoding='utf-8').read().splitlines()
fn_start = next(i for i, l in enumerate(tpl) if l.startswith('def '))
L.append(chr(10).join(tpl[fn_start:]))
L.append('')
# 覆盖 append_rec：不依赖具体来源实名，定位首个 '> 来源：[[' 行后插入（兼容带路径前缀的历史档案）
L.append(chr(10).join([
'def append_rec(rel, srcs, entry):',
'    p = os.path.join(ROOT, rel)',
'    s = open(p, encoding="utf-8", newline="").read()',
'    m = re.search(r"^> 来源：\\[\\[[^\\]]+\\]\\]$", s, re.M)',
'    if not m:',
'        raise AssertionError(("no source line", rel))',
'    if re.sub(r"\\s", "", entry) in re.sub(r"\\s", "", s):',
'        print("SKIP(rec already)", rel.split("/")[-1][:20]); return',
'    pos = m.end()',
'    s = s[:pos] + N + N + entry + s[pos:].lstrip(N)',
'    open(p, "w", encoding="utf-8", newline="").write(s)',
'    print("REC", rel.split("/")[-1][:20])',
]))
L.append('# 裁决推荐落盘：正文零留痕（直接替换），唯一推荐依据外置修订记录')
L.append('')

for fn in sorted(by_file):
    rel = '论文初稿/' + fn + '.md'
    rec = '修订记录/' + fn + '-修订记录.md'
    L.append('# ==== %s ====' % fn[:32])
    if not os.path.exists(os.path.join(ROOT, rec)):
        header = 'N.join([' + ', '.join([
            pystr('# ' + fn + ' 修订记录'), pystr(''),
            pystr('> 来源：[[%s]]' % fn), pystr(''), pystr(''),
        ]) + '])'
        L.append('newfile(%s, %s)' % (pystr(rec), header))
        L.append('add_pointer(%s, %s)' % (pystr(rel), pystr(fn + '-修订记录')))
    entries = []
    keys = sorted({it['key'].split('-')[0] + '-' + re.match(r'\d+', it['key'].split('-')[1]).group(0) for it in by_file[fn]})
    for it in by_file[fn]:
        L.append('rep(%s, %s, %s)' % (pystr(rel), pystr(it['old']), pystr(it['new'])))
        k = it['key'].split('-')[0] + '-' + re.match(r'\d+', it['key'].split('-')[1]).group(0)
        rv = R.get(k, {})
        entries.append(pystr('    - 裁决条目 %s：%s' % (it['key'], rv.get('rec', '')[:110])))
    # 去重 entries
    seen=set(); ded=[]
    for e in entries:
        if e in seen: continue
        seen.add(e); ded.append(e)
    entry = 'N.join([' + ', '.join([pystr('- **2026-11-19 裁决推荐落地：正文零留痕订正**（触发：存疑清单裁决项最优推荐采纳）')] + ded + [pystr('')]) + '])'
    L.append('append_rec(%s, [%s, %s], %s)' % (pystr(rec), pystr(fn), pystr(rel), entry))
    L.append('')

L.append("print('==== DONE ====')")
out = os.path.join(ROOT, '_tools', '_rec_apply.py')
open(out, 'w', encoding='utf-8', newline='').write(N.join(L))
print('生成', out, '替换对', len(items), '篇数', len(by_file))
