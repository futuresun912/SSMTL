"""CPU inference for fitted single-output scikit-learn classification forests."""
import numpy as np


class ForestTable:
    """Visit all trees at once, using one contiguous collection of node arrays.

    The class order equals forest.classes_. Expects dense, finite numeric inputs.
    Internal nodes use float64 thresholds against float32 inputs as in sklearn.
    Leaves point to themselves so paths of different length can share a loop.
    """
    def __init__(self, forest):
        if not hasattr(forest, 'estimators_') or getattr(forest, 'n_outputs_', None) != 1:
            raise ValueError('Fit a single-output classification forest first')
        if not hasattr(forest, 'classes_') or not len(forest.estimators_):
            raise ValueError('Expected a nonempty classification forest')
        trees = [e.tree_ for e in forest.estimators_]
        self.classes_ = np.array(forest.classes_, copy=True)
        self.width = forest.n_features_in_
        self.steps = max(t.max_depth for t in trees)
        counts = np.array([t.node_count for t in trees])
        self.roots = np.cumsum(counts)-counts
        offset = np.repeat(self.roots, counts)

        def stack(attr):
            return np.concatenate([getattr(t, attr) for t in trees])

        left, right = stack('children_left'), stack('children_right')
        leaf = left == -1
        here = np.arange(len(left))
        self.left = np.where(leaf, here, left+offset)
        self.right = np.where(leaf, here, right+offset)
        self.feature = np.where(leaf, 0, stack('feature'))
        self.threshold = stack('threshold')
        value = stack('value')[:,0,:]
        if value.shape[1] != len(self.classes_):
            raise ValueError('Incompatible class axes')
        # Old sklearn versions store counts. Newer versions store probabilities.
        self.prob = value/value.sum(1, keepdims=True).clip(min=np.finfo(float).tiny)

    def predict_proba(self, features):
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.width or not np.isfinite(x).all():
            raise ValueError('Expected finite dense features of the fitted width')
        rows = np.arange(len(x))[:,None]
        cur = np.broadcast_to(self.roots, (len(x),len(self.roots)))
        for _ in range(self.steps):
            go_left = x[rows,self.feature[cur]] <= self.threshold[cur]
            cur = np.where(go_left,self.left[cur],self.right[cur])
        return self.prob[cur].mean(1)
