# -*- coding: utf-8 -*-
import os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
checks=[
 ('相属性', r'P_\pm=(I\pm J)/2'),
 ('相位耦合标度', r'量纲是频率平方'),
 ('洛伦兹符号', r'\Delta t/t_P = 2t_P'),
]
for fn,sub in checks:
    p=os.path.join(ROOT,'wiki',fn+'.md')
    for i,l in enumerate(open(p,encoding='utf-8').read().splitlines(),1):
        if sub in l: print('%s 行%d: %s'%(fn,i,l[:180]))
