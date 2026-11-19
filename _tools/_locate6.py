# -*- coding: utf-8 -*-
import os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
checks=[
 ('手征', r'P_{\pm} = \frac{1}{2}(I \pm J)'),
 ('换挡线', r"F'=F''=0"),
 ('时间', r'1-2\theta_{\rm obs}}{1-2\theta_{\rm em}'),
 ('标度约定', r'\mathcal{E}}{c^2}'),
 ('模态空间', r'后态空间为 $S^3$'),
 ('法线场', r'Hopf 丛，纤维同为'),
]
for fn,sub in checks:
    p=os.path.join(ROOT,'wiki',fn+'.md')
    s=open(p,encoding='utf-8').read()
    for i,l in enumerate(s.splitlines(),1):
        if sub in l:
            print('%s 行%d: %s'%(fn,i,l[:160]))
