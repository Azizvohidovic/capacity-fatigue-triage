# Phase 1 of the revision: overflow rules, a simple budget baseline, per-fold calibration.
# Policies are planned on calibration scores and evaluated on test scores of the same fold model.
import json, itertools, numpy as np, sys
sys.path.insert(0, '.')
from analyze import conformal
Q0 = 0.98
import os
D = json.load(open(os.environ.get('SCORES', 'scores_cv.json')))
NF = len({r['fold'] for r in D if r['split'] == 'cal'})
PREV = float(os.environ.get('PREV', '0'))      # optional: subsample defectives to this prevalence
def keep_mask(recs):
    if PREV <= 0: return np.ones(len(recs), bool)
    y = np.array([r['label'] for r in recs]); g = np.random.default_rng(7)
    n0 = (y == 0).sum(); n1 = int(round(PREV * n0 / (1 - PREV))); pos = np.where(y == 1)[0]
    keep = np.ones(len(recs), bool); keep[pos] = False; keep[g.choice(pos, min(n1, len(pos)), replace=False)] = True
    return keep
def arr(rs): return np.array([r['p'] for r in rs]), np.array([r['label'] for r in rs])
CAL = [r for r in D if r['split'] == 'cal']; CAL = [r for r, m in zip(CAL, keep_mask(CAL)) if m]
POOLED = arr(CAL)
PERFOLD = {k: arr([r for r in CAL if r['fold'] == k]) for k in range(NF)}
_t0 = [r for r in D if r['split'] == 'test_fold0']; _keep_files = {r['file'] for r, m in zip(_t0, keep_mask(_t0)) if m}
TEST = {k: arr([r for r in D if r['split'] == f'test_fold{k}' and r['file'] in _keep_files]) for k in range(NF)}
MODES = ['random_ship', 'priority_ship', 'random_reject', 'priority_reject']
GRID = dict(r=[5, 10, 20, 50], k=[0.1, 0.25, 0.5], B=[0.02, 0.05, 0.10, 0.20], phi=[0.0, 0.5, 1.0])

# ---------- planning on calibration scores (vectorised over a threshold grid)
class Planner:
    def __init__(self, p, y, ngrid=401):
        self.p, self.y = p, y
        self.G = np.unique(np.concatenate([[0.0, 1.0001], np.quantile(p, np.linspace(0, 1, ngrid)) + 1e-12]))
        lt = lambda m: np.searchsorted(np.sort(p[m]), self.G, side='left').astype(float)
        P1, P0 = lt(y == 1), lt(y == 0); self.n = len(p); n0 = (y == 0).sum()
        self.FNa = np.repeat(P1[:, None], len(self.G), 1); self.FPa = np.repeat((n0 - P0)[None, :], len(self.G), 0)
        self.Dp = P1[None, :] - P1[:, None]; self.Dn = P0[None, :] - P0[:, None]
        self.valid = np.triu(np.ones((len(self.G),) * 2, bool))
    def cost(self, B, phi, r, k):          # random-ship overflow, used for planning naive/cap/full
        d = (self.Dp + self.Dn) / self.n
        s = np.where(d > 0, np.minimum(1, B / np.maximum(d, 1e-12)), 1.0)
        q = np.maximum(0.5, Q0 - phi * np.minimum(d, B))
        FN = self.FNa + (1 - s) * self.Dp + s * (1 - q) * self.Dp; FP = self.FPa + s * (1 - q) * self.Dn
        return (FP + r * FN + k * s * (self.Dp + self.Dn)) / self.n, d
    def plan(self, r, k, B, phi, mode):
        if mode == 'naive': C, d = self.cost(1.0, 0.0, r, k)
        elif mode == 'cap': C, d = self.cost(B, 0.0, r, k)
        else: C, d = self.cost(B, phi, r, k)
        C = np.where(self.valid, C, np.inf)
        if mode == 'two': C = np.where(np.eye(len(self.G), dtype=bool), C, np.inf)
        if mode in ('cap', 'full'): C = np.where(d <= B + 1e-12, C, np.inf)
        i, j = np.unravel_index(np.argmin(C), C.shape); return self.G[i], self.G[j]
    def topB(self, t, B):                   # single threshold t plus the B share of products closest to it in rank
        s = np.sort(self.p); n = len(s); c = np.searchsorted(s, t); h = int(round(B * n / 2))
        lo, hi = max(0, c - h), min(n, c + h)
        return (s[lo] if lo > 0 else 0.0), (s[hi] if hi < n else 1.0001)
    def conf(self, B):
        for eps in np.linspace(0.002, 0.5, 250):
            b, a = conformal(self.p, self.y, eps, eps)
            if ((self.p >= b) & (self.p < a)).mean() <= B: return b, a, eps
        b, a = conformal(self.p, self.y, 0.5, 0.5); return b, a, 0.5

# ---------- evaluation with an explicit overflow rule
def outcome(p, y, b, a, B, phi, mode):
    n = len(p); acc = p < b; rej = p >= a; dfr = ~acc & ~rej
    d = dfr.mean(); load = min(d, B); q = max(0.5, Q0 - phi * load)
    rev = np.zeros(n); over = np.zeros(n)              # expected reviewed / overflow share per item
    if d <= B: rev[dfr] = 1.0
    else:
        m = int(round(B * n)); idx = np.where(dfr)[0]
        if mode.startswith('random'): rev[idx] = B / d; over[idx] = 1 - B / d
        else:
            order = idx[np.argsort(-p[idx])] if mode == 'priority_ship' else idx[np.argsort(p[idx])]
            rev[order[:m]] = 1.0; over[order[m:]] = 1.0
    ship_over = mode.endswith('ship')
    y1, y0 = y == 1, y == 0
    FN = (acc & y1).sum() + (rev * (1 - q))[y1].sum() + (over[y1].sum() if ship_over else 0)
    FP = (rej & y0).sum() + (rev * (1 - q))[y0].sum() + (0 if ship_over else over[y0].sum())
    return dict(FN=FN, FP=FP, R=rev.sum(), n=n, pos=y1.sum(), neg=y0.sum(), d=d, q=q)

def run(calib='pooled'):
    res = []
    planners = {k: Planner(*(POOLED if calib == 'pooled' else PERFOLD[k])) for k in range(NF)} if calib != 'pooled' else None
    P0 = Planner(*POOLED) if calib == 'pooled' else None
    for r, k, B, phi in itertools.product(*GRID.values()):
        for f in range(NF):
            P = P0 if calib == 'pooled' else planners[f]
            if calib == 'pooled' and f > 0: pol = pol0
            else:
                pol = {m: P.plan(r, k, B, phi, m) for m in ['two', 'naive', 'cap', 'full']}
                pol['topB'] = P.topB(pol['two'][0], B)
                b, a, eps = P.conf(B); pol['conformal'] = (b, a)
                pol0 = pol
            pt, yt = TEST[f]
            for m, (b, a) in pol.items():
                for mode in MODES:
                    o = outcome(pt, yt, b, a, B, phi, mode)
                    res.append(dict(calib=calib, fold=f, r=r, k=k, B=B, phi=phi, policy=m, mode=mode,
                                    beta=float(b), alpha=float(a), cost=float((o['FP'] + r * o['FN'] + k * o['R']) / o['n']),
                                    defer=float(o['d']), escape=float(o['FN'] / o['pos']), false_reject=float(o['FP'] / o['neg'])))
    return res

if __name__ == '__main__':
    res = run('pooled') + run('perfold')
    json.dump(res, open('phase1.json', 'w')); print('rows', len(res))
