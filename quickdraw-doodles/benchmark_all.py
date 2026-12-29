#!/usr/bin/env python3
"""
Unified Benchmark Runner for quickdraw-doodles
Evaluates all non-neural Quick, Draw! classifiers side-by-side on the exact same 5,000 test doodles:
  - Ultra-compact Code Golf int64-overflow snippets (golf_*.py)
  - Direct ASCII-quantized compact snippets (compact_*.py)
  - Full Interpretable 115-feature Linear Classifier (interpretable_model.npz)
"""

import glob
import os
import time
import numpy as np

from interpretable_classifier import extract_interpretable_features, predict_linear

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "quickdraw10.npz")
INTERP_MODEL_PATH = os.path.join(BASE_DIR, "interpretable_model.npz")


def eval_standalone_snippet(fpath: str, X_test: np.ndarray, y_test: np.ndarray):
    with open(fpath, "r", encoding="ascii") as f:
        src = f.read()
    code_obj = compile(src, os.path.basename(fpath), "exec")
    preds = np.empty(len(X_test), dtype=np.int64)
    t0 = time.time()
    for i in range(len(X_test)):
        env = {"X": X_test[i].astype(np.float64)}
        exec(code_obj, env)
        preds[i] = int(env["p"])
    elapsed = time.time() - t0
    acc = 100.0 * (preds == y_test).mean()
    return len(src), acc, elapsed


def main():
    data = np.load(DATA_PATH, allow_pickle=True)
    X_test, y_test = data["X_test"], data["y_test"]
    classes = list(data["classes"])

    print(f"Benchmarking on Quick, Draw! 10-class test set ({len(X_test)} doodles: {', '.join(classes)})\n")
    print(f"{'Model / File':<32s} {'Code+Weights Size':>18s} {'Test Acc':>10s} {'Time (5k)':>10s}")
    print("-" * 74)

    # 1. Standalone golf_*.py (excluding golf_search.py) and compact_*.py snippets
    snippet_files = [
        p for p in sorted(glob.glob(os.path.join(BASE_DIR, "golf_*.py")))
        if os.path.basename(p) != "golf_search.py"
    ] + sorted(glob.glob(os.path.join(BASE_DIR, "compact_*.py")))
    for fpath in snippet_files:
        nbytes, acc, elapsed = eval_standalone_snippet(fpath, X_test, y_test)
        print(f"{os.path.basename(fpath):<32s} {f'{nbytes} bytes':>18s} {acc:9.2f}% {elapsed:9.2f}s")

    # 2. Full Interpretable Model
    if os.path.exists(INTERP_MODEL_PATH):
        t0 = time.time()
        F_test, _ = extract_interpretable_features(X_test)
        m = np.load(INTERP_MODEL_PATH, allow_pickle=True)
        _, pred_lin = predict_linear(F_test, m["W_log"], m["mean"], m["std"])
        elapsed = time.time() - t0
        acc_lin = 100.0 * (pred_lin == y_test).mean()
        src_size = os.path.getsize(os.path.join(BASE_DIR, "interpretable_classifier.py"))
        w_size = os.path.getsize(INTERP_MODEL_PATH)
        size_str = f"{(src_size + w_size)/1024:.1f} KB"
        print(f"{'interpretable (115-feat linear)':<32s} {size_str:>18s} {acc_lin:9.2f}% {elapsed:9.2f}s")
        if "acc_poly" in m:
            print(f"{'interpretable (+Poly-3 kernel)':<32s} {'(closed-form)':>18s} {float(m['acc_poly']):9.2f}% {'-':>10s}")


if __name__ == "__main__":
    main()
