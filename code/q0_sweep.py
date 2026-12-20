# Break-even analysis: how low can the rested inspector accuracy q0 go before the proposed rule stops helping?
import json, itertools, numpy as np, sys
sys.path.insert(0, 'code')
import phase1
from phase1 import Planner, POOLED, TEST, GRID, NF
from phase2 import outcome
P = Planner(*POOLED); res = []
for q0 in np.round(np.arange(0.98, 0.59, -0.02), 2):
    phase1.Q0 = q0
    for r, k, B, phi in itertools.product(*GRID.values()):
        pol = {m: P.plan(r, k, B, phi, m) for m in ['two', 'full']}
        for mode in ['random_ship', 'priority_ship']:
            c = {m: np.mean([(lambda o: (o[1] + r * o[0] + k * o[2]) / o[3])(outcome(*TEST[f], *pol[m], B, phi, mode, q0)) for f in range(NF)]) for m in pol}
            res.append(dict(q0=float(q0), mode=mode, r=r, k=k, B=B, phi=phi, two=c['two'], full=c['full'],
                            defer=float(((POOLED[0] >= pol['full'][0]) & (POOLED[0] < pol['full'][1])).mean())))
json.dump(res, open('q0_sweep.json', 'w'))
import pandas as pd
d = pd.DataFrame(res); d['sav'] = 1 - d.full / d.two
g = d.groupby(['q0', 'mode']).agg(beats=('sav', lambda s: (s > 0.01).mean() * 100), worse=('sav', lambda s: (s < -0.01).mean() * 100),
                                   median=('sav', lambda s: s.median() * 100), defer=('defer', 'mean')).unstack('mode').round(1)
print(g.to_string())
