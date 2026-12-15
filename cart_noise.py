"""
cart_noise.py
-------------
CART (Gini, binary splits, numeric features) written from scratch, with:
  * a hook (`split_rule`) where a custom split-acceptance rule can be plugged in later
  * helpers to inject symmetric / class-conditional label noise

Only numeric features are supported (encode categoricals beforehand).
"""
import numpy as np


# ----------------------------------------------------------------------------
# Label noise helpers
# ----------------------------------------------------------------------------
def symmetric_T(K, eta):
    """Transition matrix for symmetric noise: with prob. eta the label is replaced
    by one of the other K-1 classes (uniformly)."""
    T = np.full((K, K), eta / (K - 1))
    np.fill_diagonal(T, 1.0 - eta)
    return T


def a_factor(eta, K):
    """Signal attenuation under symmetric noise: q_c = a * p_c + b, a = 1 - K*eta/(K-1)."""
    return 1.0 - K * eta / (K - 1)


def inject_label_noise(y, T, rng):
    """Corrupt labels with transition matrix T (T[i, j] = P(noisy=j | true=i)).
    `y` must hold integer labels 0..K-1. Returns a new array; y is not modified."""
    y = np.asarray(y)
    K = T.shape[0]
    cum = np.cumsum(T, axis=1)
    u = rng.random(len(y))
    # first column j such that u < cum[y, j]
    y_noisy = (u[:, None] >= cum[y]).sum(axis=1)
    return np.minimum(y_noisy, K - 1)


def inject_symmetric_noise(y, eta, rng, K=None):
    K = K if K is not None else int(np.max(y)) + 1
    return inject_label_noise(y, symmetric_T(K, eta), rng)


# ----------------------------------------------------------------------------
# Gini helpers
# ----------------------------------------------------------------------------
def gini_from_counts(counts):
    n = counts.sum()
    if n == 0:
        return 0.0
    p = counts / n
    return 1.0 - np.sum(p * p)


def gini_gain(parent_counts, left_counts, right_counts):
    n = parent_counts.sum()
    nl, nr = left_counts.sum(), right_counts.sum()
    return (gini_from_counts(parent_counts)
            - nl / n * gini_from_counts(left_counts)
            - nr / n * gini_from_counts(right_counts))


# ----------------------------------------------------------------------------
# CART
# ----------------------------------------------------------------------------
class CARTClassifier:
    """CART with Gini impurity.

    Parameters
    ----------
    max_depth, min_samples_split, min_samples_leaf : usual stopping parameters
    split_rule : optional callable(info: dict) -> bool.
        Called for the best candidate split of every node; the node is split only
        if it returns True. `info` has: n, n_left, n_right, gain, depth,
        parent_counts, left_counts, right_counts, feature, threshold.
        Default (None) = always accept (standard CART).
    """

    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 split_rule=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.split_rule = split_rule

    # -- fitting ---------------------------------------------------------
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, y_idx = np.unique(np.asarray(y), return_inverse=True)
        self.n_classes_ = len(self.classes_)
        self.n_features_ = X.shape[1]
        self._feature, self._threshold = [], []
        self._left, self._right, self._counts = [], [], []
        self._build(X, y_idx, depth=0)
        self._feature = np.array(self._feature)
        self._threshold = np.array(self._threshold)
        self._left = np.array(self._left)
        self._right = np.array(self._right)
        self._counts = np.array(self._counts)
        return self

    def _new_node(self, counts):
        self._feature.append(-1)
        self._threshold.append(np.nan)
        self._left.append(-1)
        self._right.append(-1)
        self._counts.append(counts)
        return len(self._feature) - 1

    def _build(self, X, y, depth):
        counts = np.bincount(y, minlength=self.n_classes_).astype(float)
        node = self._new_node(counts)
        n = len(y)

        is_leaf = (
            n < self.min_samples_split
            or n < 2 * self.min_samples_leaf
            or (self.max_depth is not None and depth >= self.max_depth)
            or np.count_nonzero(counts) <= 1  # pure node
        )
        if is_leaf:
            return node

        best = self._best_split(X, y, counts)
        if best is None:
            return node
        feat, thr, gain, left_counts = best
        right_counts = counts - left_counts

        if self.split_rule is not None:
            info = dict(n=n, n_left=left_counts.sum(), n_right=right_counts.sum(),
                        gain=gain, depth=depth, parent_counts=counts,
                        left_counts=left_counts, right_counts=right_counts,
                        feature=feat, threshold=thr)
            if not self.split_rule(info):
                return node

        mask = X[:, feat] <= thr
        self._feature[node] = feat
        self._threshold[node] = thr
        self._left[node] = self._build(X[mask], y[mask], depth + 1)
        self._right[node] = self._build(X[~mask], y[~mask], depth + 1)
        return node

    def _best_split(self, X, y, parent_counts):
        n, d = X.shape
        K = self.n_classes_
        onehot = np.zeros((n, K))
        onehot[np.arange(n), y] = 1.0
        parent_gini = gini_from_counts(parent_counts)
        msl = self.min_samples_leaf

        best_gain, best = -np.inf, None
        pos = np.arange(1, n)  # candidate: left = first `pos` sorted samples
        for j in range(d):
            order = np.argsort(X[:, j], kind="mergesort")
            xs = X[order, j]
            valid = xs[1:] > xs[:-1]
            valid &= (pos >= msl) & (n - pos >= msl)
            if not valid.any():
                continue
            cl = np.cumsum(onehot[order], axis=0)[:-1]       # left counts, (n-1, K)
            cr = parent_counts - cl
            nl = pos.astype(float)
            nr = n - nl
            gl = 1.0 - np.sum(cl * cl, axis=1) / nl ** 2
            gr = 1.0 - np.sum(cr * cr, axis=1) / nr ** 2
            gain = parent_gini - nl / n * gl - nr / n * gr
            gain = np.where(valid, gain, -np.inf)
            i = int(np.argmax(gain))
            if gain[i] > best_gain:
                best_gain = gain[i]
                thr = 0.5 * (xs[i] + xs[i + 1])
                best = (j, thr, float(gain[i]), cl[i].copy())
        return best

    # -- prediction ------------------------------------------------------
    def _leaf_index(self, X):
        X = np.asarray(X, dtype=float)
        idx = np.zeros(len(X), dtype=int)
        active = self._feature[idx] >= 0
        while active.any():
            cur = idx[active]
            go_left = X[active, self._feature[cur]] <= self._threshold[cur]
            idx[active] = np.where(go_left, self._left[cur], self._right[cur])
            active = self._feature[idx] >= 0
        return idx

    def predict_proba(self, X):
        c = self._counts[self._leaf_index(X)]
        return c / c.sum(axis=1, keepdims=True)

    def predict(self, X):
        c = self._counts[self._leaf_index(X)]
        return self.classes_[np.argmax(c, axis=1)]

    # -- inspection ------------------------------------------------------
    @property
    def n_leaves_(self):
        return int(np.sum(self._feature < 0))

    @property
    def depth_(self):
        def rec(i):
            if self._feature[i] < 0:
                return 0
            return 1 + max(rec(self._left[i]), rec(self._right[i]))
        return rec(0)

    def get_params(self, deep=True):
        return dict(max_depth=self.max_depth, min_samples_split=self.min_samples_split,
                    min_samples_leaf=self.min_samples_leaf, split_rule=self.split_rule)

    def set_params(self, **p):
        for k, v in p.items():
            setattr(self, k, v)
        return self
