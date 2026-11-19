# -*- coding: utf-8 -*-
"""修正 188-1 推荐中被命令通道吞掉的 \\v 控制字符（VT, chr(11)）。"""
import os, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = os.path.join(ROOT, '_tools', '_rec_optimized.json')
R = json.load(open(p, encoding='utf-8'))
VT = chr(11)
rec = R['188-1']['rec']
bas = R['188-1']['basis']
# VT 后面跟 "arphi"，还原为 "\varphi"
R['188-1']['rec'] = rec.replace(VT + 'arphi', chr(92) + 'varphi').replace('n≤6', 'n$\\le$6')
R['188-1']['basis'] = bas.replace(VT + 'arphi', chr(92) + 'varphi')
# 顺带把 basis 里的全角 π 改为 LaTeX（避免 Unicode 命中）
R['188-1']['basis'] = R['188-1']['basis'].replace('2$π$', '2$\\pi$').replace('n≤6', 'n$\\le$6')
json.dump(R, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('rec:', repr(R['188-1']['rec'][:120]))
print('bas:', repr(R['188-1']['basis'][:120]))
