"""Build all seven unsplit real-world pools for the SSMTL experiments.

Run from the project root with `python -m experiments.fetch_large --data-dir data`.
Supply one or more names to fetch a subset.  Each NAME.npz contains 2-D raw X
and y. Classification labels are zero-based. For regression, SARCOS has seven
columns, RF1 has eight, and Isolet/Parkinsons carry task IDs alongside the
response (letter number/total UPDRS). Parkinsons also includes motor UPDRS
as a separate array. RF1 preserves missing lag inputs on 120 records.
No scaling, PCA or split-dependent work is done here.

COVER and SSD are the UCI Covertype and Sensorless Drive Diagnosis archives.
The Keras MNIST copy and the GPML SARCOS files are concatenated train first,
as the experiments resample pooled data. All 4,449 GPML test inputs recur in
the original 44,484 train rows. Use the latter as the distinct-input pool or
group identical inputs when splitting. These files are for research use under
the original providers' terms and are not bundled with this repository.
"""
import argparse
import gzip
import hashlib
import io
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from urllib.error import URLError
from urllib.request import urlopen
import zipfile

import numpy as np
from scipy.io import loadmat

SOURCES = {
    "cover": [
        ("https://archive.ics.uci.edu/static/public/31/covertype.zip",
         "89a975c2457cd48e824238ae43c5a3cb762e42c4b4078d9b44a4514055105f6d"),
    ],
    "ssd": [
        ("https://archive.ics.uci.edu/static/public/325/dataset+for+sensorless+drive+diagnosis.zip",
         "fbce04b326362156f007838cec6b12ab462113a467e7cc529f43471065460c77"),
    ],
    "mnist": [
        ("https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
         "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"),
    ],
    "sarcos": [
        ("https://gaussianprocess.org/gpml/data/sarcos_inv.mat",
         "b8a249733253ba6097372fedee7696833fcf30de42037d5b4a7227f21a6d1d97"),
        ("https://gaussianprocess.org/gpml/data/sarcos_inv_test.mat",
         "161a59b5c3b4f4b404584323f181607b2acbe620eb134dc720760dc3f38f5cec"),
    ],
    "isolet": [
        ("https://archive.ics.uci.edu/static/public/54/isolet.zip",
         "fe2e0d45f1057d112e051d309070992fc178e7f6922cc7b4e8b2bd310303a053"),
    ],
    "parkinsons": [
        ("https://archive.ics.uci.edu/static/public/189/parkinsons+telemonitoring.zip",
         "2f82bb0ef96fa7d8d7edf4d97b89173e07c2cca7723440a64bc38918a83345df"),
    ],
    # OpenML 41483 v2. https://www.openml.org/api/v1/json/data/41483
    "rf1": [
        ("https://www.openml.org/data/v1/download/21230440/rf1.arff",
         "994f9e334811e040d2002e46d3ce06504e5d441249bf65448f53d6ea24b33cf0"),
    ],
}

# UCI SSD has 11 x 5,319 records, four more than shown in Table 3.
SHAPES = {"cover": (581012, 54), "ssd": (58509, 48), "mnist": (70000, 784),
          "sarcos": (48933, 21), "isolet": (7797, 617), "parkinsons": (5875, 16),
          "rf1": (9125, 64)}
CLASS_COUNTS = {
    "cover": [211840, 283301, 35754, 2747, 9493, 17367, 20510],
    "ssd": [5319] * 11,
    "mnist": [6903, 7877, 6990, 7141, 6824, 6313, 6876, 7293, 6825, 6958],
}


def _verified(path, digest):
    if not path.is_file():
        return False
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest() == digest


def _download(url, digest, cache):
    path = cache / url.rsplit("/", 1)[1]
    if _verified(path, digest):
        return path
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        part = Path(tmp) / path.name
        for attempt in range(3):
            try:
                with urlopen(url, timeout=90) as src, part.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                break
            except (URLError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        if not _verified(part, digest):
            raise ValueError(f"SHA-256 mismatch for {url}. Check the upstream version.")
        part.replace(path)
    return path


def _rf1(path):
    # The SHA-pinned ARFF is a dense numeric matrix with '?' for missing lags.
    with path.open(encoding="utf-8") as stream:
        columns = []
        for line in stream:
            if line.lower().startswith("@attribute"):
                columns.append(line.split()[1].strip("'"))
            if line.strip().lower() == "@data":
                break
        if len(columns) != 72 or not all(col.endswith("_48H__0") for col in columns[-8:]):
            raise ValueError("Expected eight RF1 targets 48 hours into the future")
        rows = np.loadtxt((line.replace("?", "nan") for line in stream), delimiter=",")
    X, y = rows[:, :64], rows[:, 64:]
    # Verify the public mirror against the documented lags and prediction horizon.
    for series in (slice(0, 4108), slice(4108, None)):
        x = X[series]
        if not np.array_equal(y[series][:-48], x[48:, :8]):
            raise ValueError("Unexpected RF1 prediction horizon")
        for j, lag in enumerate((6, 12, 18, 24, 36, 48, 60), 1):
            block = x[:, j * 8:(j + 1) * 8]
            if not np.isnan(block[:lag]).all() or not np.array_equal(block[lag:], x[:-lag, :8]):
                raise ValueError(f"Unexpected RF1 lag {lag}")
    return X, y, {}


def _isolet(archive):
    # .Z uses Unix compress, not the gzip container handled by Python's gzip.
    parts = []
    for name in ("isolet1+2+3+4.data.Z", "isolet5.data.Z"):
        raw = archive.read(name)
        if shutil.which("gzip"):
            content = subprocess.run(["gzip", "-dc"], input=raw, check=True,
                                     stdout=subprocess.PIPE).stdout
        else:
            try:
                from unlzw3 import unlzw
            except ImportError as exc:
                raise RuntimeError("ISOLET requires system gzip or pip install unlzw3") from exc
            content = unlzw(raw)
        parts.append(np.loadtxt(io.BytesIO(content), delimiter=","))
    rows = np.concatenate(parts)
    y = rows[:, -1].astype(np.int64)
    # The UCI files are in group order. Groups 1, 2, 5 repeat each letter in
    # pairs, groups 3 and 4 repeat the whole alphabet. Groups 4 and 5
    # have two and one missing recordings, respectively.
    runs = np.cumsum(np.r_[False, np.diff(y) < 0])
    sizes = np.add.reduceat(np.bincount(runs), [0, 30, 60, 120, 180])
    if sizes.tolist() != [1560, 1560, 1560, 1558, 1559]:
        raise ValueError("Unexpected ISOLET speaker group boundaries")
    return rows[:, :-1], y, {"task": np.repeat(np.arange(5), sizes)}


def _convert(name, files):
    if name == "rf1":
        return _rf1(files[0])
    if name == "sarcos":
        rows = np.concatenate([loadmat(f)[f.stem] for f in files])
        return rows[:, :21], rows[:, 21:], {}
    if name == "mnist":
        with np.load(files[0], allow_pickle=False) as source:
            images = np.concatenate([source["x_train"], source["x_test"]])
            labels = np.concatenate([source["y_train"], source["y_test"]])
        return images.reshape(len(images), -1), labels.astype(np.int64), {}
    with zipfile.ZipFile(files[0]) as archive:
        if name == "isolet":
            return _isolet(archive)
        if name == "parkinsons":
            with archive.open("parkinsons_updrs.data") as f:
                rows = np.loadtxt(f, delimiter=",", skiprows=1)
            task = rows[:, 0].astype(np.int64) - 1
            if not np.array_equal(np.unique(task), np.arange(42)):
                raise ValueError("Unexpected Parkinsons subject IDs")
            return rows[:, 6:], rows[:, 5], {"task": task, "motor": rows[:, 4]}
        if name == "cover":
            with archive.open("covtype.data.gz") as raw, gzip.GzipFile(fileobj=raw) as f:
                rows = np.loadtxt(f, delimiter=",", dtype=np.int16)
        else:
            with archive.open("Sensorless_drive_diagnosis.txt") as f:
                rows = np.loadtxt(f)
    return rows[:, :-1], rows[:, -1].astype(np.int64) - 1, {}


def fetch(name, data_dir="data", cache_dir=None):
    """Verify, convert and atomically write a dataset. Return its NPZ path."""
    dest = Path(data_dir)
    cache = Path(cache_dir) if cache_dir is not None else dest / "raw"
    if cache.resolve() == dest.resolve():
        raise ValueError("Use a separate cache directory for original archives.")
    dest.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    files = [_download(url, digest, cache) for url, digest in SOURCES[name]]
    X, y, extra = _convert(name, files)
    y_shape = {"sarcos": (48933, 7), "rf1": (9125, 8)}.get(name, (len(X),))
    if X.shape != SHAPES[name] or y.shape != y_shape or not np.isfinite(y).all():
        raise ValueError(f"Unexpected shape or nonfinite values in {name}")
    if np.isinf(X).any() or np.isnan(X).sum() != (3264 if name == "rf1" else 0):
        raise ValueError(f"Unexpected missing values in {name}")
    if name in CLASS_COUNTS and np.bincount(y).tolist() != CLASS_COUNTS[name]:
        raise ValueError(f"Unexpected label counts in {name}")
    output = dest / f"{name}.npz"
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        path = Path(tmp) / output.name
        np.savez(path, X=X, y=y, **extra)
        path.replace(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, help="Raw archives (default DATA_DIR/raw)")
    parser.add_argument("datasets", nargs="*", metavar="NAME",
                        help=f"One or more of {' '.join(SOURCES)} (default all)")
    args = parser.parse_args()
    for name in args.datasets or SOURCES:
        if name not in SOURCES:
            parser.error(f"Unknown dataset {name!r}. Choose from {', '.join(SOURCES)}.")
        output = fetch(name, args.data_dir, args.cache_dir)
        print(f"{name} X={SHAPES[name]} -> {output}")


if __name__ == "__main__":
    main()
