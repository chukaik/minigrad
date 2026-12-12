"""MNIST download and loading.

The four original MNIST files (gzipped idx format) are downloaded once into data/,
checked against known MD5 hashes, parsed with NumPy, scaled to [0, 1] and cached
in data/mnist.npz. Later calls only read the cache.
"""

import gzip
import hashlib
import os
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CACHE_NAME = "mnist.npz"

# yann.lecun.com often refuses downloads, so use the mirrors torchvision relies on.
MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]

# file name -> MD5 of the gzipped file
FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}

IDX_DTYPES = {0x08: np.uint8, 0x09: np.int8, 0x0B: ">i2", 0x0C: ">i4", 0x0D: ">f4", 0x0E: ">f8"}


class MNISTDownloadError(RuntimeError):
    """No mirror could supply an MNIST file with the expected MD5 hash."""

    pass


def _md5(path):
    """MD5 hex digest of a file, read in 1 MiB chunks."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(name, md5, data_dir, timeout=60):
    """Fetch one file, trying each mirror in turn. Raise MNISTDownloadError if all fail."""
    target = data_dir / name
    if target.exists() and _md5(target) == md5:
        return target
    tmp = target.with_suffix(target.suffix + ".part")
    errors = []
    for mirror in MIRRORS:
        url = mirror + name
        try:
            print(f"Downloading {url}")
            with urllib.request.urlopen(url, timeout=timeout) as response, open(tmp, "wb") as f:
                while chunk := response.read(1 << 20):
                    f.write(chunk)
            got = _md5(tmp)
            if got != md5:
                raise ValueError(f"MD5 mismatch: expected {md5}, got {got}")
            os.replace(tmp, target)
            return target
        except (urllib.error.URLError, OSError, ValueError) as e:
            errors.append(f"  {url}: {e}")
        finally:
            tmp.unlink(missing_ok=True)
    raise MNISTDownloadError(
        f"Could not download {name} from any mirror:\n" + "\n".join(errors) + "\n"
        f"Check your internet connection, or download the four MNIST .gz files by hand "
        f"into {data_dir} and run again."
    )


def parse_idx(raw):
    """Parse the bytes of an idx file into a NumPy array.

    Layout: two zero bytes, one byte for the element type, one byte for the number of
    dimensions d, then d big-endian 32-bit sizes, then the data in row-major order.
    """
    if len(raw) < 4 or raw[0] != 0 or raw[1] != 0:
        raise ValueError("not an idx file (bad magic number)")
    type_code, ndim = raw[2], raw[3]
    if type_code not in IDX_DTYPES:
        raise ValueError(f"unknown idx element type 0x{type_code:02x}")
    shape = tuple(int(s) for s in np.frombuffer(raw, dtype=">u4", count=ndim, offset=4))
    data = np.frombuffer(raw, dtype=IDX_DTYPES[type_code], offset=4 + 4 * ndim)
    if data.size != int(np.prod(shape)):
        raise ValueError(f"idx header says shape {shape} but file holds {data.size} values")
    return data.reshape(shape)


def _read_idx_gz(path):
    """Parse a gzipped idx file into a NumPy array."""
    with gzip.open(path, "rb") as f:
        return parse_idx(f.read())


def mnist_available(data_dir=DATA_DIR):
    """True if the cached arrays exist, so load_mnist() will not touch the network."""
    return (Path(data_dir) / CACHE_NAME).exists()


def load_mnist(data_dir=DATA_DIR, download=True):
    """Return (x_train, y_train, x_test, y_test).

    x_*  float32, shape (n, 784), pixels scaled to [0, 1]
    y_*  int64, shape (n,), digits 0-9
    with n = 60000 for training and 10000 for test.
    """
    data_dir = Path(data_dir)
    cache = data_dir / CACHE_NAME
    if cache.exists():
        with np.load(cache, allow_pickle=False) as d:
            return d["x_train"], d["y_train"], d["x_test"], d["y_test"]

    data_dir.mkdir(parents=True, exist_ok=True)
    missing = [n for n in FILES if not (data_dir / n).exists()]
    if missing and not download:
        raise FileNotFoundError(f"MNIST not found in {data_dir} and download=False")
    paths = {name: _download(name, md5, data_dir) for name, md5 in FILES.items()}

    def images(name):
        """Images as float32 rows of 784 pixels in [0, 1]."""
        x = _read_idx_gz(paths[name])
        return (x.reshape(len(x), -1) / np.float32(255)).astype(np.float32)

    def labels(name):
        """Labels as int64 digits."""
        return _read_idx_gz(paths[name]).astype(np.int64)

    arrays = {
        "x_train": images("train-images-idx3-ubyte.gz"),
        "y_train": labels("train-labels-idx1-ubyte.gz"),
        "x_test": images("t10k-images-idx3-ubyte.gz"),
        "y_test": labels("t10k-labels-idx1-ubyte.gz"),
    }
    if len(arrays["x_train"]) != len(arrays["y_train"]) or len(arrays["x_test"]) != len(arrays["y_test"]):
        raise ValueError("MNIST images and labels have different lengths")

    tmp = cache.with_name("mnist.tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, cache)
    return arrays["x_train"], arrays["y_train"], arrays["x_test"], arrays["y_test"]
