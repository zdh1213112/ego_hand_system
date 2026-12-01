"""Lossless storage for binary masks on the original camera pixel grid."""
from functools import lru_cache
import os
from pathlib import Path

import cv2
import numpy as np


def pack_mask(mask):
    height, width = mask.shape
    x, y, w, h = cv2.boundingRect(mask)
    bits = np.packbits(mask[y:y+h, x:x+w], axis=None)
    header = np.array([height, width, x, y, w, h], dtype='<i4').view(np.uint8)
    return np.concatenate((header, bits))


def unpack_mask(data):
    height, width, x, y, w, h = map(int, data[:24].view('<i4'))
    if not (0 <= x <= x+w <= width and 0 <= y <= y+h <= height and len(data) == 24+(w*h+7)//8):
        raise ValueError('Invalid packed contour mask dimensions')
    mask = np.zeros((height, width), np.uint8)
    mask[y:y+h, x:x+w] = np.unpackbits(data[24:], count=h*w).reshape(h, w)
    return mask


def archive_member(path):
    archive, sep, name = str(path).rpartition('.npz#')
    return (Path(archive+'.npz'), name) if sep else (None, None)


@lru_cache(maxsize=1)
def _open_archive(path, identity, process):
    # NumPy's NpzFile releases its descriptor on eviction. Reopen after replacement or fork.
    return np.load(path, allow_pickle=False)


def read_mask(path):
    archive, name = archive_member(path)
    if archive is not None:
        st = archive.stat()
        handle = _open_archive(archive, (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size), os.getpid())
        return unpack_mask(handle[name])
    rgba = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if rgba is None:
        raise FileNotFoundError(path)
    return (rgba[:, :, 3] > 0).astype(np.uint8)
