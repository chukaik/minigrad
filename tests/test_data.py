"""Tests for the idx parser (always run) and the MNIST loader (skipped without the data)."""

import gzip

import numpy as np
import pytest

from minigrad import data


def make_idx(array, type_code):
    header = bytes([0, 0, type_code, array.ndim]) + np.array(array.shape, dtype=">u4").tobytes()
    return header + array.tobytes()


def test_parse_idx_images_and_labels():
    images = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    labels = np.array([7, 3], dtype=np.uint8)
    np.testing.assert_array_equal(data.parse_idx(make_idx(images, 0x08)), images)
    np.testing.assert_array_equal(data.parse_idx(make_idx(labels, 0x08)), labels)


def test_parse_idx_big_endian_ints():
    values = np.array([[1, -2], [300000, 4]], dtype=">i4")
    np.testing.assert_array_equal(data.parse_idx(make_idx(values, 0x0C)), values)


def test_parse_idx_rejects_bad_files():
    with pytest.raises(ValueError):
        data.parse_idx(b"\x01\x00\x08\x01\x00\x00\x00\x01\x00")  # bad magic
    truncated = make_idx(np.zeros((2, 2), dtype=np.uint8), 0x08)[:-1]
    with pytest.raises(ValueError):
        data.parse_idx(truncated)


def test_load_mnist_from_local_files(tmp_path):
    # Build tiny stand-ins for the four files, so parsing, scaling and caching run
    # without the network. The MD5s will not match, so downloading must not happen.
    rng = np.random.default_rng(0)
    for name in data.FILES:
        n = 5 if "train" in name else 3
        if "images" in name:
            arr = rng.integers(0, 256, (n, 28, 28), dtype=np.uint8)
        else:
            arr = rng.integers(0, 10, n, dtype=np.uint8)
        with gzip.open(tmp_path / name, "wb") as f:
            f.write(make_idx(arr, 0x08))

    # Pretend the MD5s match so _download keeps the local files.
    hashes = {name: data._md5(tmp_path / name) for name in data.FILES}
    original = data.FILES.copy()
    data.FILES.update(hashes)
    try:
        x_train, y_train, x_test, y_test = data.load_mnist(tmp_path)
    finally:
        data.FILES.update(original)

    assert x_train.shape == (5, 784) and x_test.shape == (3, 784)
    assert y_train.shape == (5,) and y_test.shape == (3,)
    assert x_train.dtype == np.float32 and y_train.dtype == np.int64
    assert 0.0 <= x_train.min() and x_train.max() <= 1.0
    assert data.mnist_available(tmp_path)
    cached = data.load_mnist(tmp_path, download=False)
    np.testing.assert_array_equal(cached[0], x_train)


def test_download_failure_gives_clear_message(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "MIRRORS", ["http://127.0.0.1:9/"])  # nothing listens on port 9
    with pytest.raises(data.MNISTDownloadError, match="Could not download"):
        data._download("train-labels-idx1-ubyte.gz", "0" * 32, tmp_path, timeout=2)
    assert not list(tmp_path.iterdir())  # no partial file left behind


@pytest.mark.skipif(not data.mnist_available(), reason="MNIST not downloaded (run scripts/train_mnist.py)")
def test_real_mnist_shapes_and_range():
    x_train, y_train, x_test, y_test = data.load_mnist(download=False)
    assert x_train.shape == (60000, 784) and y_train.shape == (60000,)
    assert x_test.shape == (10000, 784) and y_test.shape == (10000,)
    assert x_train.dtype == np.float32 and x_test.dtype == np.float32
    assert x_train.min() == 0.0 and x_train.max() == 1.0
    assert x_test.min() == 0.0 and x_test.max() == 1.0
    assert set(np.unique(y_train)) == set(range(10)) == set(np.unique(y_test))
