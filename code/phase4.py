# Phase 4: (a) shadow price of inspector capacity on TEST data with bootstrap intervals, incl. phi = 0;
# (b) valid split-conformal per fold model vs pooled (cross-conformal-like) calibration.
import json, numpy as np, sys
sys.path.insert(0, 'code')
from phase1 import Planner, POOLED, PERFOLD, TEST
from phase3 import boot_cost, W
from analyze import conformal

out = {}
# ---------- (a) shadow price
P = Planner(*POOLED)
Bs = np.round(np.arange(0.01, 0.301, 0.01), 3)
SC = [(10, 0.1, 0.0), (10, 0.1, 1.0), (20, 0.1, 0.0), (20, 0.1, 0.5), (20, 0.1, 1.0), (50, 0.1, 0.0), (50, 0.1, 1.0), (20, 0.25, 0.5)]
shadow = []
for r, k, phi in SC:
    Ct = np.zeros((W.shape[0], len(Bs))); Cc = np.zeros(len(Bs)); dfr = np.zeros(len(Bs))
    for j, B in enumerate(Bs):
        b, a = P.plan(r, k, B, phi, 'full')
        Ct[:, j] = np.mean([boot_cost(TEST[f][0], b, a, B, phi, r, k, 'random_ship') for f in range(5)], 0)
        C, d = P.cost(B, phi, r, k)   # calibration cost of the chosen pair
        i, jj = np.searchsorted(P.G, b), np.searchsorted(P.G, a); Cc[j] = C[i, jj]; dfr[j] = ((POOLED[0] >= b) & (POOLED[0] < a)).mean()
    lam = np.zeros_like(Ct); lam[:, 1:-1] = -(Ct[:, 2:] - Ct[:, :-2]) / 2; lam[:, 0] = -(Ct[:, 1] - Ct[:, 0]); lam[:, -1] = -(Ct[:, -1] - Ct[:, -2])
    # saturation: smallest B whose test cost is within 1% of the curve's minimum
    sat = np.array([Bs[np.argmax(c <= c.min() * 1.01)] for c in Ct])
    shadow.append(dict(r=r, k=k, phi=phi, B=Bs.tolist(), test_cost=Ct[0].tolist(),
                       test_lo=np.percentile(Ct[1:], 2.5, 0).tolist(), test_hi=np.percentile(Ct[1:], 97.5, 0).tolist(),
                       cal_cost=Cc.tolist(), cal_defer=dfr.tolist(),
                       lam=lam[0].tolist(), lam_lo=np.percentile(lam[1:], 2.5, 0).tolist(), lam_hi=np.percentile(lam[1:], 97.5, 0).tolist(),
                       sat=float(sat[0]), sat_lo=float(np.percentile(sat[1:], 2.5)), sat_hi=float(np.percentile(sat[1:], 97.5))))
    print(f'r={r} k={k} phi={phi}: saturation B*={sat[0]:.2f} [{np.percentile(sat[1:],2.5):.2f}, {np.percentile(sat[1:],97.5):.2f}]',
          ' lambda@1-5%:', np.round(lam[0][:5], 4), ' cal defer max', round(dfr.max(), 3))
out['shadow'] = shadow

# ---------- (b) conformal: pooled (calibration scores from other models) vs valid per-fold split
conf = []
for eps in [0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.06, 0.08, 0.10]:
    for calib in ['pooled', 'perfold']:
        for f in range(5):
            pc, yc = POOLED if calib == 'pooled' else PERFOLD[f]
            b, a = conformal(pc, yc, eps, eps); p, y = TEST[f]
            conf.append(dict(eps=eps, calib=calib, fold=f, n_def_cal=int((yc == 1).sum()),
                             miss=float(((p < b) & (y == 1)).sum() / (y == 1).sum()), fr=float(((p >= a) & (y == 0)).sum() / (y == 0).sum()),
                             defer=float(((p >= b) & (p < a)).mean()), cal_defer=float(((pc >= b) & (pc < a)).mean())))
out['conformal'] = conf
import pandas as pd
c = pd.DataFrame(conf)
print(c.groupby(['calib', 'eps'])[['miss', 'fr', 'defer']].agg(['mean', 'max']).round(3).to_string())
# share of (eps, fold) where realised miss exceeds eps by more than one defective (1/110)
for calib, s in c.groupby('calib'):
    print(calib, 'miss > eps + 1/110 in', round(((s.miss > s.eps + 1 / 110)).mean() * 100, 1), '% of cases;',
          'fr > eps + 1/894 in', round(((s.fr > s.eps + 1 / 894)).mean() * 100, 1), '%')
json.dump(out, open('phase4.json', 'w'))
