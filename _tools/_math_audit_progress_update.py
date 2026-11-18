# -*- coding: utf-8 -*-
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, '_tools', '_math_audit_progress.md')
N = chr(10)

DATA = {
164: ('已审-有错-已修正', '3条：作废链代数留痕/顶夸克偏转/压低量级'),
165: ('已审-无错', '0错'),
166: ('已审-无错', '0错；2存疑'),
167: ('已审-有错-已修正', '2条：群速度系数/地球质量'),
168: ('已审-有错-已修正', '1条：无穷小联络变换符号'),
169: ('已审-有错-已修正', '1条：引力子自能发散幂次'),
170: ('已审-无错', '0错；1存疑'),
171: ('已审-有错-已修正', '1条：软引力子Ward条件张量秩'),
172: ('已审-无错', '0错；1存疑'),
173: ('已审-无错', '0错；1存疑'),
174: ('已审-有错-已修正', '1条：群速上限闭式'),
175: ('已审-有错-已修正', '1条：终端速度上限数值'),
176: ('已审-无错', '0错；1存疑'),
177: ('已审-无错', '0错；3存疑'),
178: ('已审-无错', '0错；1存疑'),
179: ('已审-无错', '0错；2存疑'),
180: ('已审-无错', '0错'),
181: ('已审-有错-已修正', '3条：内积线性/概率流/Robertson因子'),
182: ('已审-无错', '0错'),
183: ('已审-无错', '0错；1存疑'),
184: ('已审-有错-已修正', '1条：抑制因子倒数'),
185: ('已审-有错-已修正', '1条：弱场h00符号'),
186: ('已审-无错', '0错；2存疑'),
187: ('已审-无错', '0错；4存疑'),
188: ('已审-无错', '0错；1存疑'),
189: ('已审-无错', '0错；1存疑'),
190: ('已审-有错-已修正', '1条：源项导数阶标注'),
191: ('已审-有错-已修正', '1条：精确势曲率对比数值'),
192: ('已审-无错', '0错'),
193: ('已审-无错', '0错；1存疑'),
194: ('已审-无错', '0错'),
195: ('已审-有错-已修正', '1条：通道核代入与CHSH值'),
}

s = open(P, encoding='utf-8', newline='').read()
lines = s.split(N)
changed = 0
for i, line in enumerate(lines):
    if not line.startswith('| '):
        continue
    parts = [x.strip() for x in line.split('|')]
    if len(parts) < 6:
        continue
    try:
        num = int(parts[1])
    except ValueError:
        continue
    if num not in DATA:
        continue
    status, finding = DATA[num]
    want = '| ' + ' | '.join([parts[1], parts[2], parts[3], status, finding]) + ' |'
    if line == want:
        continue
    lines[i] = want
    changed += 1
open(P, 'w', encoding='utf-8', newline='').write(N.join(lines))
print('更新行数', changed)

# 统计
import re
cnt_status = {}
total_err = 0
for line in lines:
    if not line.startswith('| '):
        continue
    parts = [x.strip() for x in line.split('|')]
    if len(parts) < 6:
        continue
    try:
        num = int(parts[1])
    except ValueError:
        continue
    st = parts[4]
    cnt_status[st] = cnt_status.get(st, 0) + 1
    m = re.match(r'(\d+)条', parts[5])
    if m:
        total_err += int(m.group(1))
print('状态统计', cnt_status)
print('修正错误总数', total_err)
