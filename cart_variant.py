"""Experimental CART variant: noise-adjusted, sample-size-dependent smoothing.

This is a research prototype, NOT a proven original algorithm or a calibrated
posterior estimator. It assumes K-class homogeneous symmetric label noise and
uses a known (oracle) noise rate in initial experiments.

Compare eta=0 (same smoothing without noise information) and standard CART.
"""
import numpy as np
from cart_noise import CARTClassifier


class NoiseAwareCART(CARTClassifier):
    """Re-rank all candidate splits using smoothed, approximately de-noised Gini.

    Parameters
    ----------
    eta: float
        Assumed symmetric label corruption probability, e.g. 0.2 (oracle).
    prior_strength: float or None
        Prior equivalent sample size, default K (one per class). It is fixed
        rather than tuned on test results in the pilot.

    Mechanism
    ---------
    q = observed class proportions, a=1-K*eta/(K-1), b=eta/(K-1)
    p_raw=(q-b)/a, projected to the probability simplex (clip+normalize).
    n_eff=n*a*a, reflecting heuristic information loss due to label noise.
    p_smooth=(n_eff*p_raw + tau*uniform)/(n_eff+tau).

    WARNING: n_eff = n*a*a is a heuristic motivated by attenuation of class
    differences, not a formal posterior or guaranteed confidence bound.
    """

    def __init__(self, eta=0.0, prior_strength=None, max_depth=None,
                 min_samples_split=2, min_samples_leaf=1):
        super().__init__(max_depth=max_depth, min_samples_split=min_samples_split,
                         min_samples_leaf=min_samples_leaf)
        self.eta = eta
        self.prior_strength = prior_strength

    def fit(self, X, y):
        if not (0 <= self.eta < 1):
            raise ValueError('eta must be in [0,1).')
        K = len(np.unique(y))
        if K < 2 or 1 - K*self.eta/(K-1) <= 0:
            raise ValueError('Need K >= 2 and a=1-K*eta/(K-1)>0.')
        if self.prior_strength is not None and self.prior_strength < 0:
            raise ValueError('prior_strength must be nonnegative.')
        return super().fit(X, y)

    def _smoothed_prob(self, counts):
        counts = np.asarray(counts, dtype=float)
        n = counts.sum(axis=-1, keepdims=True)
        K = self.n_classes_
        a = 1 - self.eta * K / (K - 1)
        b = self.eta / (K - 1)
        q = counts / n
        p = np.maximum((q - b) / a, 0.0)
        p = p / p.sum(axis=-1, keepdims=True)
        tau = float(K if self.prior_strength is None else self.prior_strength)
        n_eff = n * a*a
        return (n_eff * p + tau / K) / (n_eff + tau)

    def _best_split(self, X, y, parent_counts):
        n, d = X.shape
        K = self.n_classes_
        pos = np.arange(1, n)
        onehot = np.eye(K, dtype=float)[y]
        parent_p = self._smoothed_prob(parent_counts)
        parent_gini = 1 - np.sum(parent_p**2)
        best_score, best = -np.inf, None
        for j in range(d):
            order = np.argsort(X[:, j], kind='mergesort')
            xs = X[order, j]
            valid = (xs[1:] > xs[:-1])
            valid &= (pos >= self.min_samples_leaf) & (n-pos >= self.min_samples_leaf)
            if not np.any(valid):
                continue
            cl = np.cumsum(onehot[order], axis=0)[:-1]
            cr = parent_counts - cl
            pl, pr = self._smoothed_prob(cl), self._smoothed_prob(cr)
            gl = 1 - np.sum(pl*pl, axis=1)
            gr = 1 - np.sum(pr*pr, axis=1)
            score = parent_gini - (pos/n)*gl - ((n-pos)/n)*gr
            score[~valid] = -np.inf
            i = int(np.argmax(score))
            if score[i] > best_score:
                best_score = score[i]
                best = (j, xs[i] + (xs[i+1]-xs[i])*0.5,
                        float(score[i]), cl[i].copy())
        # Do not accept zero/negative improvement on the modified criterion.
        return best if best is not None and best_score > 1e-12 else None

    def get_params(self, deep=True):
        return dict(eta=self.eta, prior_strength=self.prior_strength,
                    max_depth=self.max_depth, min_samples_split=self.min_samples_split,
                    min_samples_leaf=self.min_samples_leaf)
