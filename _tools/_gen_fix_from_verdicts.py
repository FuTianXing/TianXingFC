# -*- coding: utf-8 -*-
"""生成正文零留痕修正脚本：从台账"错"类按篇分组。
正文 rep(old->new) 直接替换；依据写进修订记录档案（append_rec/newfile+add_pointer）。
"""
import os, json, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = chr(10)
ledger = json.load(open(os.path.join(ROOT, '_tools', '_doubt_ledger.json'), encoding='utf-8'))
V = json.load(open(os.path.join(ROOT, '_tools', '_doubt_verdicts.json'), encoding='utf-8'))
by_key = {(it['paper'], it['item']): it for it in ledger}

# 按篇分组错类
errs = {}
for k, v in V.items():
    if v['verdict'] != '错': continue
    p, i = map(int, k.strip('()').split(','))
    it = by_key[(p, i)]
    m = re.search(r'\[\[([^\]]+)\]\]', it['ptitle'])
    fname = m.group(1) if m else it['ptitle']
    errs.setdefault(p, {'fname': fname, 'items': []})['items'].append((i, v))

# 生成脚本内容
def pystr(s):
    """转成 Python r-string 字面量，用双引号包裹以容纳单引号。"""
    s = s.replace('"', '\\"')  # 双引号转义
    return 'r"' + s + '"'

L = []
L.append('# -*- coding: utf-8 -*-')
L.append('import os, re')
L.append('ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))')
L.append('N = chr(10)')
L.append('')
# 内联 fix_template 五函数（不用 exec，避免模板内 ROOT 反推覆盖本脚本 ROOT）
TPL = os.path.join(ROOT, '.agents', 'skills', 'math-audit', 'scripts', 'fix_template.py')
tpl = open(TPL, encoding='utf-8').read().splitlines()
# 抽取从第一个 def 到文件末尾的函数定义
fn_start = next(i for i, l in enumerate(tpl) if l.startswith('def '))
fn_src = chr(10).join(tpl[fn_start:])
L.append(fn_src)
L.append('')
L.append('# 本轮：存疑处置。正文零留痕（rep 直接替换），依据外置修订记录。')
L.append('')

total_rep = 0
for p in sorted(errs):
    info = errs[p]
    fname = info['fname']
    L.append('# ============ 第 %d 篇 %s ============' % (p, fname[:30]))
    rel = '论文初稿/' + fname + '.md'
    rec = '修订记录/' + fname + '-修订记录.md'
    # 档案不存在则先 newfile + add_pointer
    if not os.path.exists(os.path.join(ROOT, rec)):
        header = 'N.join([' + ', '.join([
            pystr('# ' + fname + ' 修订记录'),
            pystr(''),
            pystr('> 来源：[[%s]]' % fname),
            pystr(''),
            pystr(''),
        ]) + '])'
        L.append('newfile(%s, %s)' % (pystr(rec), header))
        L.append('add_pointer(%s, %s)' % (pystr(rel), pystr(fname + '-修订记录')))
    entry_lines = []
    for i, v in sorted(info['items']):
        old = v['old']; new = v['new']; basis = v['basis']
        L.append('rep(%s, %s, %s)' % (pystr(rel), pystr(old), pystr(new)))
        total_rep += 1
        entry_lines.append('    - 存疑条目 %d：%s。旧值改为新值，正文零留痕，依据外置。' % (i, basis))
    # 修订记录条目：每行都须是合法的 Python 字符串字面量
    entry_parts = [pystr('- **2026-11-19 存疑处置：正文零留痕订正**（触发：存疑清单逐条复算，篇内公式/数据直接反证）')]
    for i, v in sorted(info['items']):
        entry_parts.append(pystr('    - 存疑条目 %d：%s。旧值改为新值，正文零留痕，依据外置。' % (i, v['basis'])))
    entry_parts.append(pystr(''))
    entry = 'N.join([' + ', '.join(entry_parts) + '])'
    L.append('append_rec(%s, [%s, %s], %s)' % (
        pystr(rec), pystr(fname), pystr(rel), entry))
    L.append('')

L.append("print('==== ALL DONE ====')")
out = os.path.join(ROOT, '_tools', '_math_audit_doubt_fix.py')
open(out, 'w', encoding='utf-8', newline='').write(N.join(L))
print('生成脚本', out)
print('篇数', len(errs), 'rep 调用', total_rep)
for p in sorted(errs):
    print('  第%d篇 %d条' % (p, len(errs[p]['items'])))
