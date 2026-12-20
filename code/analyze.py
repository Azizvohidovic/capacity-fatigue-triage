import numpy as np
def arrays(recs):
    return np.array([r['p'] for r in recs], float), np.array([r['label'] for r in recs], int)
def conformal(p, y, eps1, eps0):
    """Mondrian split-conformal thresholds: accept if p<beta, reject if p>=alpha.
    beta: P(defective p<beta) <= eps1 ; alpha: P(good p>=alpha) <= eps0 (finite-sample corrected)."""
    p1 = np.sort(p[y == 1]); p0 = np.sort(p[y == 0]); n1, n0 = len(p1), len(p0)
    k1 = int(np.floor(eps1 * (n1 + 1)))
    beta = p1[k1 - 1] if k1 >= 1 else 0.0          # k1-th smallest defective score
    k0 = int(np.ceil((1 - eps0) * (n0 + 1)))
    alpha = p0[k0 - 1] + 1e-12 if k0 <= n0 else 1.0001
    return min(beta, alpha), max(beta, alpha)
