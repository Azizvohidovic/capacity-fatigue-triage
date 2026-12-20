# Phase 2: robustness of the inspector model.
# (a) baseline accuracy q0; (b) fatigue curve shape; (c) asymmetric errors; (d) difficulty-dependent errors;
# (e) misspecified fatigue rate and capacity at planning time.
# Planner always assumes the simple linear, symmetric model (with the q0 it is told); evaluation uses the variant.
import json, itertools, numpy as np, sys
sys.path.insert(0, 'code'); sys.path.insert(0, '.')
from phase1 import Planner, POOLED, TEST, GRID
import phase1

def qcurve(load, q0, phi, form):
    if form == 'linear': loss = phi * load
    elif form == 'concave':          # fast early decline, then levels off (same loss as linear at 10% load)
        loss = 0.1 * phi * (1 - np.exp(-load / 0.05)) / (1 - np.exp(-2))
    elif form == 'threshold':        # no decline up to 5% load, then twice the linear slope
        loss = 2 * phi * max(0.0, load - 0.05)
    return max(0.5, q0 - loss)

def outcome(p, y, b, a, B, phi, mode, q0=0.98, form='linear', asym=False, diff=False):
    n = len(p); acc = p < b; rej = p >= a; dfr = ~acc & ~rej
    d = dfr.mean(); load = min(d, B); q = qcurve(load, q0, phi, form)
    rev = np.zeros(n); over = np.zeros(n); idx = np.where(dfr)[0]
    if d <= B: rev[idx] = 1.0
    elif mode.startswith('random'): rev[idx] = B / d; over[idx] = 1 - B / d
    else:
        order = idx[np.argsort(-p[idx])] if mode == 'priority_ship' else idx[np.argsort(p[idx])]
        m = int(round(B * n)); rev[order[:m]] = 1.0; over[order[m:]] = 1.0
    e = np.full(n, 1 - q)                                   # inspector error probability per reviewed item
    if diff and len(idx) > 1:                               # hardest items in the middle of the band err most
        u = np.argsort(np.argsort(p[idx])) / (len(idx) - 1)
        w = 2 * (1 - np.abs(2 * u - 1)); w = w / w.mean(); e[idx] = (1 - q) * w
    if asym:                                                # misses three times as likely as false alarms
        e = np.where(y == 1, 1.5 * e, 0.5 * e)
    e = np.minimum(e, 0.5)
    y1, y0 = y == 1, y == 0; ship = mode.endswith('ship')
    FN = (acc & y1).sum() + (rev * e)[y1].sum() + (over[y1].sum() if ship else 0)
    FP = (rej & y0).sum() + (rev * e)[y0].sum() + (0 if ship else over[y0].sum())
    return FN, FP, rev.sum(), n

def plan_q0(P, r, k, B, phi, mode, q0):
    old = phase1.Q0; phase1.Q0 = q0
    try: return P.plan(r, k, B, phi, mode)
    finally: phase1.Q0 = old

VARIANTS = [dict(name='base')] + [dict(name=f'q0={v}', q0=v) for v in (0.85, 0.90, 0.95)] + \
    [dict(name='concave', form='concave'), dict(name='threshold', form='threshold'),
     dict(name='asymmetric', asym=True), dict(name='difficulty', diff=True), dict(name='asym+diff', asym=True, diff=True)]

if __name__ == '__main__':
    P = Planner(*POOLED); res = []
    for v in VARIANTS:
        q0 = v.get('q0', 0.98)
        for r, k, B, phi in itertools.product(*GRID.values()):
            pol = {m: plan_q0(P, r, k, B, phi, m, q0) for m in ['two', 'naive', 'cap', 'full']}
            pol['topB'] = P.topB(pol['two'][0], B); b, a, _ = P.conf(B); pol['conformal'] = (b, a)
            for mode in ['random_ship', 'priority_ship']:
                for m, (b, a) in pol.items():
                    c = np.mean([(lambda o: (o[1] + r * o[0] + k * o[2]) / o[3])(
                        outcome(*TEST[f], b, a, B, phi, mode, q0, v.get('form', 'linear'), v.get('asym', False), v.get('diff', False)))
                        for f in range(5)])
                    res.append(dict(variant=v['name'], mode=mode, r=r, k=k, B=B, phi=phi, policy=m, cost=float(c)))
    # misspecification: full policy planned with wrong phi and/or B, evaluated with the true ones
    for r, k, B, phi in itertools.product(*GRID.values()):
        for phih in (0.0, 0.5, 1.0):
            for bf in (0.5, 1.0, 1.5):
                b, a = P.plan(r, k, min(1.0, B * bf), phih, 'full')
                for mode in ['random_ship', 'priority_ship']:
                    c = np.mean([(lambda o: (o[1] + r * o[0] + k * o[2]) / o[3])(outcome(*TEST[f], b, a, B, phi, mode)) for f in range(5)])
                    res.append(dict(variant=f'mis_phi{phih}_B{bf}', mode=mode, r=r, k=k, B=B, phi=phi, policy='full', cost=float(c)))
    json.dump(res, open('phase2.json', 'w')); print('rows', len(res))
