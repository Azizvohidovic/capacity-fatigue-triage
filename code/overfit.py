# Optimism of threshold selection and two simple remedies: a coarser grid and bootstrap-averaged (bagged) calibration cost.
import json, itertools, os, numpy as np, sys
sys.path.insert(0, 'code')
import phase1
from phase1 import Planner, POOLED, TEST, GRID, NF, outcome
pc, yc = POOLED; rng = np.random.default_rng(11)
Pfine = Planner(pc, yc, 401); Pcoarse = Planner(pc, yc, 51)
G = Pfine.G
def mats_on(p, y):
    lt = lambda m: np.searchsorted(np.sort(p[m]), G, side='left').astype(float)
    P1, P0 = lt(y == 1), lt(y == 0); n = len(p); n0 = (y == 0).sum()
    return dict(FNa=np.repeat(P1[:, None], len(G), 1), FPa=np.repeat((n0 - P0)[None, :], len(G), 0), Dp=P1[None, :] - P1[:, None], Dn=P0[None, :] - P0[:, None], n=n)
BOOT = []
for _ in range(50):
    i = rng.integers(0, len(pc), len(pc)); BOOT.append(mats_on(pc[i], yc[i]))
def cost_m(M, B, phi, r, k):
    d = (M['Dp'] + M['Dn']) / M['n']; s = np.where(d > 0, np.minimum(1, B / np.maximum(d, 1e-12)), 1.0); q = np.maximum(0.5, phase1.Q0 - phi * np.minimum(d, B))
    FN = M['FNa'] + (1 - s) * M['Dp'] + s * (1 - q) * M['Dp']; FP = M['FPa'] + s * (1 - q) * M['Dn']
    return (FP + r * FN + k * s * (M['Dp'] + M['Dn'])) / M['n'], d
valid = np.triu(np.ones((len(G),) * 2, bool))
def bagged(r, k, B, phi):
    tot = 0; dmean = 0
    for M in BOOT:
        C, d = cost_m(M, B, phi, r, k); tot = tot + C; dmean = dmean + d
    C = np.where(valid & (dmean / len(BOOT) <= B + 1e-12), tot / len(BOOT), np.inf)
    i, j = np.unravel_index(np.argmin(C), C.shape); return G[i], G[j]
def test_cost(b, a, B, phi, r, k):
    return np.mean([(lambda o: (o['FP'] + r * o['FN'] + k * o['R']) / o['n'])(outcome(*TEST[f], b, a, B, phi, 'random_ship')) for f in range(NF)])
def cal_cost(b, a, B, phi, r, k):
    o = outcome(pc, yc, b, a, B, phi, 'random_ship'); return (o['FP'] + r * o['FN'] + k * o['R']) / o['n']
res = []
for r, k, B, phi in itertools.product(*GRID.values()):
    th = {'fine': Pfine.plan(r, k, B, phi, 'full'), 'coarse': Pcoarse.plan(r, k, B, phi, 'full'), 'bagged': bagged(r, k, B, phi), 'two': Pfine.plan(r, k, B, phi, 'two')}
    row = dict(r=r, k=k, B=B, phi=phi)
    for m, (b, a) in th.items():
        row[m + '_test'] = test_cost(b, a, B, phi, r, k); row[m + '_cal'] = cal_cost(b, a, B, phi, r, k)
    res.append(row)
json.dump(res, open('overfit.json', 'w'))
import pandas as pd
d = pd.DataFrame(res)
for m in ['two', 'fine', 'coarse', 'bagged']:
    opt = (d[m + '_test'] / d[m + '_cal'] - 1) * 100
    print(f"{m:7s} mean test {d[m+'_test'].mean():.4f}  mean cal {d[m+'_cal'].mean():.4f}  median optimism {opt.median():.1f}%  beats two(>1%) {((d[m+'_test'] < d.two_test*0.99).mean()*100):.1f}%  worse(>1%) {((d[m+'_test'] > d.two_test*1.01).mean()*100):.1f}%  median saving {((1-d[m+'_test']/d.two_test)*100).median():.1f}%")
