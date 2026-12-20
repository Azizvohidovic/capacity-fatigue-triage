# Phase 3: paired bootstrap for all 144 scenarios. Test products are resampled (same resample for all
# policies and all 5 fold models); cost per resample is the mean over the 5 fold models.
import json, itertools, numpy as np, sys
sys.path.insert(0, 'code')
from phase1 import Planner, POOLED, TEST, GRID, Q0, NF
R_BOOT = 2000; rng = np.random.default_rng(2026)
n = len(TEST[0][0]); y = TEST[0][1]
assert all((TEST[f][1] == y).all() for f in range(NF))
W = rng.multinomial(n, np.full(n, 1 / n), size=R_BOOT).astype(np.float64)   # R x n resample counts
W = np.vstack([np.ones(n), W])                                              # row 0 = original sample
y1, y0 = (y == 1).astype(float), (y == 0).astype(float)

def boot_cost(p, b, a, B, phi, r, k, mode):
    acc = p < b; rej = p >= a; dfr = (~acc & ~rej)
    A1 = W @ (acc * y1); A0 = W @ (rej * y0); D1 = W @ (dfr * y1); D0 = W @ (dfr * y0)
    d = (D1 + D0) / n; load = np.minimum(d, B); q = np.maximum(0.5, Q0 - phi * load)
    if mode == 'random_ship':
        s = np.where(d > 0, np.minimum(1, B / np.maximum(d, 1e-12)), 1.0)
        R1, R0 = s * D1, s * D0
    else:                                   # priority_ship: highest scores reviewed first, until B*n products
        idx = np.where(dfr)[0]; order = idx[np.argsort(-p[idx])]
        Wo = W[:, order]; cum = np.cumsum(Wo, 1); prev = cum - Wo
        frac = np.clip((B * n - prev) / np.maximum(Wo, 1e-12), 0, 1) * (Wo > 0)
        R1 = (Wo * frac) @ y1[order]; R0 = (Wo * frac) @ y0[order]
    FN = A1 + (D1 - R1) + (1 - q) * R1      # unreviewed deferred defectives are shipped
    FP = A0 + (1 - q) * R0
    return (FP + r * FN + k * (R1 + R0)) / n

if __name__ == '__main__':
    P = Planner(*POOLED); out = []
    pols = ['two', 'naive', 'topB', 'cap', 'full', 'conformal']
    for r, k, B, phi in itertools.product(*GRID.values()):
        th = {m: P.plan(r, k, B, phi, m) for m in ['two', 'naive', 'cap', 'full']}
        th['topB'] = P.topB(th['two'][0], B); b, a, _ = P.conf(B); th['conformal'] = (b, a)
        for mode in ['random_ship', 'priority_ship']:
            C = {m: np.mean([boot_cost(TEST[f][0], *th[m], B, phi, r, k, mode) for f in range(NF)], 0) for m in pols}
            row = dict(r=r, k=k, B=B, phi=phi, mode=mode)
            for m in pols:
                row[m] = float(C[m][0])
                for ref in ['two', 'topB']:
                    if m == ref: continue
                    sv = 1 - C[m][1:] / C[ref][1:]
                    row[f'{m}_vs_{ref}'] = float(1 - C[m][0] / C[ref][0])
                    row[f'{m}_vs_{ref}_lo'], row[f'{m}_vs_{ref}_hi'] = map(float, np.percentile(sv, [2.5, 97.5]))
                    row[f'{m}_vs_{ref}_p'] = float(min(1, 2 * min((sv <= 0).mean(), (sv >= 0).mean())))
            out.append(row)
        print(r, k, B, phi, flush=True) if (B == 0.2 and phi == 1.0) else None
    import os; json.dump(out, open(os.environ.get('OUT3', 'phase3.json'), 'w')); print('rows', len(out))
