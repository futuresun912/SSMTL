"""Read the RF1 and COVER .mat layouts expected by the original demos."""
import numpy as np
from scipy.io import loadmat


def read_rf1(path):
    data = loadmat(path)
    def pair(prefix):
        x, y = data[f"{prefix}_X"], data[f"{prefix}_Y"]
        xx = list(x.ravel() if x.dtype == object else x)
        yy = list(y.ravel() if y.dtype == object else y)
        if len(xx) != 8 or len(yy) != 8:
            raise ValueError("Expected eight RF1 tasks")
        return [np.asarray(t, float) for t in xx], [np.asarray(t, float).ravel() for t in yy]
    return pair("tr"), pair("te")


def read_cover(path):
    """Per-task input arrays and OVR targets. Labels must be multiclass 0..6."""
    data = loadmat(path)
    def pair(offset):
        xs, ys = [], []
        for i in range(7):
            item = data[str(i)].ravel()
            x, y = np.asarray(item[offset], np.float32), np.asarray(item[offset+2]).ravel()
            if x.shape != (len(y), 54) or not np.isfinite(x).all():
                raise ValueError("Expected finite COVER inputs of shape (N,54)")
            if not np.isin(y, np.arange(7)).all() or not np.any(y == i) or np.all(y == i):
                raise ValueError("Need zero-based class IDs and both binary labels per task")
            xs.append(x)
            ys.append(y == i)
        return np.stack(xs), np.column_stack(ys)
    return pair(0), pair(1)
