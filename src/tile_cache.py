"""Packed copy of the converted tiles.

Opening ~2.75 MB h5 files one by one made training data-bound, and on Windows
every DataLoader worker added to compensate costs ~1.9 GB of commit charge.
File reads release the GIL, so plain threads are enough and no worker
process is ever spawned.

Tiles are stored in the exact 42-channel z-scored layout the network and
predict.py use, as float16 (~19 GB for the full dataset). The cache lives in
data/TrainData/ (git-ignored) and can be deleted at any time; it is rebuilt on
the next training run.
"""
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np

from dataset import (LandslideDataset, normalize_standardized_image,
                     stack_temporal_stacks)
from paths import PATHS

IMG_CACHE = os.path.join(PATHS.TRAIN_DATA_DIR, "tiles_img_f16.npy")
MASK_CACHE = os.path.join(PATHS.TRAIN_DATA_DIR, "tiles_mask_u8.npy")
CACHE_META = os.path.join(PATHS.TRAIN_DATA_DIR, "tiles_cache.json")
CHANNELS = 42


class TileReader:
    """Read single tiles from the packed .npy with ordinary file reads.

    Training through a memmap maps every page it touches into the process, so
    on a 16 GB machine the working set grew past 10 GB and left ~100 MB free.
    Plain reads leave the caching to the OS, which gives it back on demand.
    """

    def __init__(self, path):
        header = np.load(path, mmap_mode="r")
        self.path, self.shape, self.dtype = path, header.shape, header.dtype
        self.offset = header.offset
        self.tile_bytes = int(np.prod(self.shape[1:])) * self.dtype.itemsize
        self.local = threading.local()

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, i):
        if not hasattr(self.local, "file"):
            self.local.file = open(self.path, "rb", buffering=0)
        out = np.empty(self.shape[1:], dtype=self.dtype)
        self.local.file.seek(self.offset + int(i) * self.tile_bytes)
        if self.local.file.readinto(memoryview(out).cast("B")) != self.tile_bytes:
            raise IOError(f"Truncated tile cache {self.path}; delete it to rebuild.")
        return out


def _signature(dataset):
    """Changes whenever the tiles or the normalization stats change."""
    return {
        "n_files": len(dataset),
        "first": dataset.file_list[0],
        "last": dataset.file_list[-1],
        "converted": int(os.path.getmtime(
            os.path.join(dataset.img_dir, dataset.file_list[0]))),
        "norm": [round(float(v), 4) for v in
                 np.concatenate([dataset.norm_mean, dataset.norm_std])],
    }


def open_or_build_cache(threads=8):
    """Return (dataset, TileReader, masks_array), building the cache once."""
    ds = LandslideDataset(PATHS.TRAIN_IMG_DIR, PATHS.TRAIN_MASK_DIR)
    sig = _signature(ds)
    if os.path.exists(CACHE_META):
        with open(CACHE_META) as f:
            if json.load(f) == sig:
                return ds, TileReader(IMG_CACHE), np.load(MASK_CACHE)
        os.remove(CACHE_META)

    n = len(ds)
    print(f"Packing {n} tiles into one cache file (one-off)...", flush=True)
    img = np.lib.format.open_memmap(IMG_CACHE, mode="w+", dtype=np.float16,
                                    shape=(n, CHANNELS, 128, 128))
    msk = np.zeros((n, 128, 128), dtype=np.uint8)

    def pack(i):
        name = ds.file_list[i]
        with h5py.File(os.path.join(ds.img_dir, name), "r") as f:
            raw = np.nan_to_num(f["img"][:].astype(np.float32),
                                nan=0.0, posinf=0.0, neginf=0.0)
        with h5py.File(os.path.join(ds.mask_dir, name), "r") as f:
            msk[i] = f["mask"][:] > 0
        img[i] = stack_temporal_stacks(
            normalize_standardized_image(raw, ds.norm_mean, ds.norm_std))

    with ThreadPoolExecutor(threads) as pool:
        for done, _ in enumerate(pool.map(pack, range(n)), 1):
            if done % 2000 == 0:
                print(f"  packed {done}/{n}", flush=True)
    img.flush()
    np.save(MASK_CACHE, msk)
    with open(CACHE_META, "w") as f:   # written last: marks the cache complete
        json.dump(sig, f)
    return ds, TileReader(IMG_CACHE), msk


if __name__ == "__main__":
    _, images, masks = open_or_build_cache()
    print("cache ready:", images.shape, masks.shape)
