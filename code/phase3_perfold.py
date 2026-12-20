# Paired bootstrap with per-fold calibration: each fold model gets thresholds chosen on its own out-of-fold scores.
import json, itertools, os, numpy as np, sys
sys.path.insert(0, 'code')
from phase1 import Planner, PERFOLD, TEST, GRID, NF
from phase3 import boot_cost
P = {f: Planner(*PERFOLD[f]) for f in range(NF)}; out = []
pols = ['two', 'naive', 'topB', 'cap', 'full', 'conformal']
for r, k, B, phi in itertools.product(*GRID.values()):
    th = {}
    for f in range(NF):
        t = {m: P[f].plan(r, k, B, phi, m) for m in ['two', 'naive', 'cap', 'full']}
        t['topB'] = P[f].topB(t['two'][0], B); b, a, _ = P[f].conf(B); t['conformal'] = (b, a); th[f] = t
    for mode in ['random_ship', 'priority_ship']:
        C = {m: np.mean([boot_cost(TEST[f][0], *th[f][m], B, phi, r, k, mode) for f in range(NF)], 0) for m in pols}
        row = dict(r=r, k=k, B=B, phi=phi, mode=mode)
        for m in pols:
            row[m] = float(C[m][0])
            if m != 'two':
                sv = 1 - C[m][1:] / C['two'][1:]
                row[f'{m}_vs_two'] = float(1 - C[m][0] / C['two'][0])
                row[f'{m}_vs_two_lo'], row[f'{m}_vs_two_hi'] = map(float, np.percentile(sv, [2.5, 97.5]))
                row[f'{m}_vs_two_p'] = float(min(1, 2 * min((sv <= 0).mean(), (sv >= 0).mean())))
        out.append(row)
json.dump(out, open(os.environ.get('OUT3', 'phase3_perfold.json'), 'w')); print('rows', len(out))
