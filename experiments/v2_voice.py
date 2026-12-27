"""Patient-specific regression with a common, training-only acoustic feature map."""
import numpy as np
from scipy.spatial.distance import cdist
from .shallow import standardize


def contrasts(x):
    """Log contrasts of the voice measurements, in the UCI column order."""
    if x.ndim != 2 or x.shape[1] != 16:
        raise ValueError("Expected 16 acoustic measurements only")
    a = np.log(np.maximum(x, 1.e-10))
    # jitter(%) / absolute jitter is a proxy for pitch.
    return np.column_stack([a[:, 0] - a[:, 1], a[:, 8], a[:, 12], a[:, 13],
                            a[:, 14], a[:, 8] - a[:, 9], a[:, 3] - a[:, 8],
                            a[:, 5] - a[:, 0], a[:, 5] - a[:, 15]])


def kernel(x, y):
    d = cdist(x, y, 'sqeuclidean')
    return .2*(x @ y.T) + .5*np.exp(-d/.6) + .3*np.exp(-d/2)


def voice(parts, rank=96, *, kernel_fn=kernel):
    """A single coordinate system for all patients. No time or clinical covariates."""
    scaled = standardize([([contrasts(x) for x in xs], ys) for xs, ys in parts])
    gains = np.array([1.4, 1., .8, .5, 1.6, .85, .6, .6, .6])
    def shape(x):
        return x.clip(-2.6, 2.6)*gains
    norm = [max(np.sqrt(np.mean(np.sum(shape(x)**2, axis=1))), 1.e-9)
            for x in scaled[0][0]]
    sets = [([shape(x)/n for x, n in zip(xs, norm)], ys) for xs, ys in scaled]
    train = sets[0][0]
    # Deterministic, balanced sampling within the randomly shuffled training fold.
    anchors = np.vstack([x[:8] for x in train])
    values, vectors = np.linalg.eigh(kernel_fn(anchors, anchors))
    keep = np.flatnonzero(values > 1.e-9)[-rank:]
    basis = vectors[:, keep] / np.sqrt(values[keep])
    return [([kernel_fn(x, anchors) @ basis for x in xs], ys) for xs, ys in sets]
