import json, pandas as pd, numpy as np
df = pd.DataFrame(json.load(open('phase1.json')))
key = ['calib', 'mode', 'r', 'k', 'B', 'phi', 'fold']
pv = df.pivot_table(index=key, columns='policy', values='cost').reset_index()
g = pv.groupby(['calib', 'mode', 'r', 'k', 'B', 'phi']).mean(numeric_only=True)   # mean over 5 fold models
pols = ['naive', 'topB', 'cap', 'full', 'conformal']
print('Mean cost per policy (mean over folds, 144 scenarios)')
print(g.groupby(['calib', 'mode'])[['two'] + pols].mean().round(4))
print('\nShare of scenarios where policy beats two-way (by >1% of two-way cost)')
rows = []
for (c, m), s in g.groupby(['calib', 'mode']):
    rows.append({'calib': c, 'mode': m, **{p: ((s[p] < s.two * 0.99).mean() * 100).round(1) for p in pols}})
print(pd.DataFrame(rows).set_index(['calib', 'mode']))
print('\nfull vs topB: share where full better by >1%')
for (c, m), s in g.groupby(['calib', 'mode']):
    print(c, m, ((s.full < s.topB * 0.99).mean() * 100).round(1), ' topB better:', ((s.topB < s.full * 0.99).mean() * 100).round(1))
print('\nNaive worse than two-way, by r (pooled)')
s = g.xs('pooled')
print(((s.naive > s.two * 1.01).groupby(['mode', 'r']).mean() * 100).round(1).unstack('r'))
print('\nMedian saving vs two-way (%), pooled')
print(((1 - s[pols].div(s.two, axis=0)) * 100).groupby('mode').median().round(1))
