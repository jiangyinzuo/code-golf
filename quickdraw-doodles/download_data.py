#!/usr/bin/env python3
"""Download a lightweight 10-class subset of Google Quick, Draw! bitmaps using HTTP Range requests."""

import concurrent.futures
import io
import os
import struct
import urllib.request
import numpy as np

CLASSES = [
    "apple",
    "bicycle",
    "cat",
    "clock",
    "cloud",
    "fish",
    "house",
    "lightning",
    "star",
    "sun",
]

N_SAMPLES = 3000  # 2500 train + 500 test per class
BASE_URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{}.npy"
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def parse_npy_header_offset(buf: bytes) -> tuple[int, str]:
    assert buf[:6] == b"\x93NUMPY", "Not a valid .npy file"
    major, minor = buf[6], buf[7]
    if major == 1:
        hlen = struct.unpack("<H", buf[8:10])[0]
        offset = 10 + hlen
        hdr = buf[10:offset].decode("latin1")
    else:
        hlen = struct.unpack("<I", buf[8:12])[0]
        offset = 12 + hlen
        hdr = buf[12:offset].decode("latin1")
    return offset, hdr


def fetch_class(cls: str) -> tuple[str, np.ndarray]:
    url = BASE_URL.format(cls)
    # 512 bytes slack for .npy header
    end_byte = 512 + N_SAMPLES * 784 - 1
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{end_byte}"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read()
    offset, hdr = parse_npy_header_offset(raw)
    arr = np.frombuffer(raw, dtype=np.uint8, count=N_SAMPLES * 784, offset=offset)
    arr = arr.reshape(N_SAMPLES, 28, 28).copy()
    return cls, arr


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    out_path = os.path.join(DATA_DIR, "quickdraw10.npz")
    print(f"Downloading {N_SAMPLES} samples x {len(CLASSES)} classes via HTTP Range...")

    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(fetch_class, c): c for c in CLASSES}
        for fut in concurrent.futures.as_completed(futs):
            cls, arr = fut.result()
            results[cls] = arr
            print(f"  [ok] {cls:10s}: shape={arr.shape}, mean={arr.mean():.1f}")

    # Split reproducibly: first 2500 train, next 500 test per class
    X_train_list, y_train_list = [], []
    X_test_list, y_test_list = [], []
    for idx, cls in enumerate(CLASSES):
        arr = results[cls]
        X_train_list.append(arr[:2500])
        y_train_list.append(np.full(2500, idx, dtype=np.int64))
        X_test_list.append(arr[2500:3000])
        y_test_list.append(np.full(500, idx, dtype=np.int64))

    X_train = np.concatenate(X_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)
    X_test = np.concatenate(X_test_list, axis=0)
    y_test = np.concatenate(y_test_list, axis=0)

    np.savez_compressed(
        out_path,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        classes=np.array(CLASSES),
    )
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"\nSaved {out_path} ({size_mb:.2f} MB)")
    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")


if __name__ == "__main__":
    main()
