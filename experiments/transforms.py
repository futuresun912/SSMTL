"""Optional training-only feature maps. These change the input representation."""
import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.linalg import eigh
from scipy.special import ndtri

from .shallow import standardize


def rbf_isolet(parts, width=.6):
    """Train-only RBF kernel PCA shared across tasks, retaining positive modes."""
    train = np.concatenate(parts[0][0])
    scale = width * np.median(pdist(train, "sqeuclidean"))
    def gram(x):
        return np.exp(-cdist(x, train, "sqeuclidean") / scale)
    k = gram(train)
    mean = k.mean(0)
    k -= mean
    k -= k.mean(1, keepdims=True)
    values, u = eigh(k)
    keep = values > 1e-9
    basis = u[:, keep] * np.sqrt(len(train) / values[keep])
    def transform(x):
        z = gram(x) - mean
        return (z - z.mean(1, keepdims=True)) @ basis
    return [([transform(x) for x in xs], yy)
            for (xs, _), (_, yy) in zip(parts, standardize(parts))]


def voice_map(parts, kind):
    """Extract a pitch proxy from relative/absolute jitter. No time or subject IDs."""
    def extract(x):
        ratio = x[:, 0] / np.maximum(x[:, 1], 1e-10)
        if kind == 'pitch':
            return np.column_stack((x, ratio))
        mat = x.copy()
        mat[:, 1] = ratio
        if kind == 'log':
            return np.log(np.maximum(mat, 1e-10))
        if kind == 'rank':
            return mat
        raise ValueError("Unknown voice transform")
    features = [([extract(x) for x in xx], yy) for xx, yy in parts]
    if kind == 'rank':
        def ranks(x, ref):
            cols = []
            for col, s in zip(x.T, ref.T):
                left = np.searchsorted(s, col, side='left')
                right = np.searchsorted(s, col, side='right')
                cols.append(ndtri((left + right + 1.) / (2 * (len(s)+1))))
            return np.column_stack(cols)
        refs = [np.sort(x, 0) for x in features[0][0]]
        features = [([ranks(x, s) for x, s in zip(xx, refs)], yy) for xx, yy in features]
    return standardize(features)
