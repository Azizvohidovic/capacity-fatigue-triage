# Cost-aware Mondrian conformal: separate error levels for the two classes, chosen on calibration data
# to minimise expected cost subject to calibration deferral <= B. Evaluated with the paired bootstrap.
import json, itertools, os, numpy as np, sys
sys.path.insert(0, 'code')
from phase1 import POOLED, TEST, GRID, NF, Q0
from phase3 import boot_cost
from analyze import conformal
pc, yc = POOLED; n = len(pc)
E = np.unique(np.concatenate([np.linspace(0.002, 0.05, 25), np.linspace(0.06, 0.5, 23)]))
pairs = [(e1, e0) for e1 in E for e0 in E]
TH = np.array([conformal(pc, yc, e1, e0) for e1, e0 in pairs])          # (b, a) for each pair
b, a = TH[:, 0][:, None], TH[:, 1][:, None]
acc = pc[None, :] < b; rej = pc[None, :] >= a; dfr = ~acc & ~rej
A1 = (acc & (yc == 1)).sum(1); A0 = (rej & (yc == 0)).sum(1); D1 = (dfr & (yc == 1)).sum(1); D0 = (dfr & (yc == 0)).sum(1)
d = (D1 + D0) / n
def cal_cost(B, phi, r, k):
    s = np.where(d > 0, np.minimum(1, B / np.maximum(d, 1e-12)), 1.0); q = np.maximum(0.5, Q0 - phi * np.minimum(d, B))
    FN = A1 + (1 - s) * D1 + s * (1 - q) * D1; FP = A0 + s * (1 - q) * D0
    return (FP + r * FN + k * s * (D1 + D0)) / n
out = []
two = {}
from phase1 import Planner
P = Planner(*POOLED)
for r, k, B, phi in itertools.product(*GRID.values()):
    C = np.where(d <= B + 1e-12, cal_cost(B, phi, r, k), np.inf); j = int(np.argmin(C)); bb, aa = TH[j]
    tb, ta = P.plan(r, k, B, phi, 'two')
    for mode in ['random_ship', 'priority_ship']:
        cc = np.mean([boot_cost(TEST[f][0], bb, aa, B, phi, r, k, mode) for f in range(NF)], 0)
        ct = np.mean([boot_cost(TEST[f][0], tb, ta, B, phi, r, k, mode) for f in range(NF)], 0)
        sv = 1 - cc[1:] / ct[1:]
        out.append(dict(r=r, k=k, B=B, phi=phi, mode=mode, eps1=float(pairs[j][0]), eps0=float(pairs[j][1]), cost=float(cc[0]),
                        two=float(ct[0]), sav=float(1 - cc[0] / ct[0]), lo=float(np.percentile(sv, 2.5)), hi=float(np.percentile(sv, 97.5))))
json.dump(out, open(os.environ.get('OUTC', 'conformal_cost.json'), 'w')); print('rows', len(out))
