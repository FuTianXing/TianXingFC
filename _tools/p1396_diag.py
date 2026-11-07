#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1396 号补跑：D1（DT 敏感性）与 D2（mu=0 对照）两个归因诊断。"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '验证脚本'))
import p1396_triplet_kink_dispersion as m

print('=== D1 DT 敏感性（mu=1, a=0.0125, v0=0.85, DT=0.1a）===')
r1, _, _, _ = m.measure(1.0, 0.0125, m.NP_TUBE, 'I2', v0_list=(0.85,),
                        dt_scale=0.1)
print('=== D2 mu=0 对照（a=0.0125, v0=0.62/0.85）===')
r2, _, _, _ = m.measure(0.0, 0.0125, m.NP_TUBE, 'I2', v0_list=(0.62, 0.85))
print('=== D 判读 ===')
print('  D1: d(v0=0.85) = %+.4e（主跑 DT=0.4a 为 +4.0875e-02）'
      % r1['rows'][0]['d'])
for row in r2['rows']:
    print('  D2: mu=0 v0=%.2f d = %+.4e' % (row['v0'], row['d']))
