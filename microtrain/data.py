"""Real MNIST data access with a deterministic, resumable sample cursor.

The dataset is a fixed permutation of the MNIST training split per epoch.  A
sample is addressed by a *global position* (an integer that keeps counting
across epochs), so a slice of work can be reconstructed from its position
alone.  That is what makes checkpoint/resume independent of process count.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def download_mnist(dest: Path, *, timeout: float = 120.0) -> Path:
    """Download MNIST once; verify its SHA-256 before using it."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and _sha256(dest) == MNIST_SHA256:
        return dest
    import urllib.request

    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(MNIST_URL, tmp)
    if _sha256(tmp) != MNIST_SHA256:
        raise RuntimeError(f"MNIST checksum mismatch for {tmp}")
    os.replace(tmp, dest)
    return dest


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class DataConfig:
    path: str
    seed: int = 1234
    limit_train: int = 0  # 0 = use the full training split

    def resolve(self) -> "MnistData":
        return MnistData(self.path, seed=self.seed, limit_train=self.limit_train)


class MnistData:
    """Deterministic stream of MNIST samples addressed by global position."""

    mean = 0.1307
    std = 0.3081

    def __init__(self, path: str | os.PathLike[str], *, seed: int, limit_train: int = 0):
        arr = np.load(Path(path))
        x_train = arr["x_train"].astype(np.float32) / 255.0
        y_train = arr["y_train"].astype(np.int64)
        x_test = arr["x_test"].astype(np.float32) / 255.0
        y_test = arr["y_test"].astype(np.int64)
        if limit_train:
            x_train, y_train = x_train[:limit_train], y_train[:limit_train]
        self.x_train = (x_train - self.mean) / self.std
        self.y_train = y_train
        self.x_test = (x_test[:, None, :, :] - self.mean) / self.std
        self.y_test = y_test
        self.seed = int(seed)
        self.n_train = int(len(self.y_train))
        self.n_test = int(len(self.y_test))
        # Each epoch uses its own fixed permutation.  Built lazily and cached,
        # so a resumed run can recreate it from (seed, epoch) alone.
        self._perm_cache: dict[int, np.ndarray] = {}

    def permutation(self, epoch: int) -> np.ndarray:
        epoch = int(epoch)
        if epoch not in self._perm_cache:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, 0xE0C, epoch]))
            self._perm_cache[epoch] = rng.permutation(self.n_train).astype(np.int64)
        return self._perm_cache[epoch]

    def sample(self, global_pos: int) -> tuple[np.ndarray, int, int, int]:
        """Return (x, label, epoch, index-in-epoch) for a global position."""
        global_pos = int(global_pos)
        epoch, idx = divmod(global_pos, self.n_train)
        row = int(self.permutation(epoch)[idx])
        return self.x_train[row], int(self.y_train[row]), epoch, row

    def slice_of(self, start_global: int, count: int) -> np.ndarray:
        """Stack `count` consecutive global positions into a float32 array."""
        xs = np.empty((count, 1, 28, 28), dtype=np.float32)
        for i in range(count):
            xs[i, 0] = self.sample(start_global + i)[0]
        return xs

    def slice_labels(self, start_global: int, count: int) -> np.ndarray:
        return np.array([self.sample(start_global + i)[1] for i in range(count)], dtype=np.int64)

    def stats_for(self, start_global: int, count: int) -> str:
        """Content hash of a slice, used to prove resume feeds identical data."""
        h = hashlib.blake2b(digest_size=16)
        for i in range(count):
            x, y, epoch, row = self.sample(start_global + i)
            h.update(np.ascontiguousarray(x).tobytes())
            h.update(np.asarray([y, epoch, row], dtype=np.int64).tobytes())
        return h.hexdigest()
