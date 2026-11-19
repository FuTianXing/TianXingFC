# -*- coding: utf-8 -*-
import os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
checks=[
 ('螺旋度', r'P_{\pm} = \tfrac{1}{2}(I \pm J)'),
 ('纤维丛', r'联络的等价类由曲率决定'),
 ('超选择', r'基态简并 = $N^2$，与 L、N 无关'),
 ('退相干', r'\mathcal{V}(t)=\left|\left\langle \psi_0(0)'),
 ('键弹性', r'写作 $\ell^* \sim \sqrt{k/K}$'),
]
for fn,sub in checks:
    p=os.path.join(ROOT,'wiki',fn+'.md')
    if not os.path.exists(p): print(fn,'NO FILE'); continue
    for i,l in enumerate(open(p,encoding='utf-8').read().splitlines(),1):
        if sub in l: print('%s 行%d: %s'%(fn,i,l[:190]))
