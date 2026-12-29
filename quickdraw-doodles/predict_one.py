#!/usr/bin/env python3
"""
Predict a single test doodle by index (0..4999) with both:
  1. The full Interpretable Classifier (printing ASCII art + top human-readable reasons), and
  2. Any standalone Code Golf / Compact snippet.

Usage:
  python3 predict_one.py 4005
"""

import os
import sys
import numpy as np

from interpretable_classifier import CN_NAMES, extract_interpretable_features, predict_linear

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "quickdraw10.npz")
MODEL_PATH = os.path.join(BASE_DIR, "interpretable_model.npz")


def render_ascii(img_uint8: np.ndarray) -> str:
    chars = " .:-=+*#%@"
    lines = []
    # Downsample vertically 2x for terminal aspect ratio (14x28)
    small = img_uint8.reshape(14, 2, 28).mean(axis=1)
    for row in small:
        line = "".join(chars[min(len(chars) - 1, int(v / 255.0 * len(chars)))] for v in row)
        lines.append("  |" + line + "|")
    return "\n".join(lines)


def main():
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 4005
    data = np.load(DATA_PATH, allow_pickle=True)
    X_test, y_test = data["X_test"], data["y_test"]
    classes = list(data["classes"])

    img = X_test[idx]
    true_c = classes[y_test[idx]]
    print(f"=== Test Sample #{idx} | True Label: {true_c} ({CN_NAMES[true_c]}) ===")
    print(render_ascii(img))

    # 1. Interpretable model
    m = np.load(MODEL_PATH, allow_pickle=True)
    W_log, mean, std = m["W_log"], m["mean"], m["std"]
    feat_names = list(m["feat_names"])
    F, _ = extract_interpretable_features(img[None, :, :])
    scores, pred = predict_linear(F, W_log, mean, std)
    p_idx = int(pred[0])
    p_c = classes[p_idx]
    Fn = (F - mean) / std
    contrib = Fn[0] * W_log[:-1, p_idx]
    top_k = np.argsort(contrib)[::-1][:5]

    print(f"\n[Interpretable 115-feat Linear] Pred: {p_c} ({CN_NAMES[p_c]}) {'[OK]' if p_idx == y_test[idx] else '[WRONG]'}")
    print("  Top-5 human-readable evidence:")
    for j in top_k:
        z = float(Fn[0, j])
        w = float(W_log[j, p_idx])
        level = "偏高" if z > 0.3 else ("偏低" if z < -0.3 else "适中")
        print(f"    - {feat_names[j]:36s}: 特征值{level} (z={z:+.2f}), 权重={w:+.2f} -> 贡献 {contrib[j]:+.2f}")

    # 2. Compact / Golf snippets
    print("\n[Standalone Code Golf / Compact Snippets]")
    for fname in ["golf_cranmer57.py", "golf_cranmer96.py", "golf_cranmer150.py", "golf_pool7_grad.py", "compact_cranmer57.py"]:
        fpath = os.path.join(BASE_DIR, fname)
        if not os.path.exists(fpath):
            continue
        with open(fpath, "r", encoding="ascii") as f:
            src = f.read()
        env = {"X": img.astype(np.float64)}
        exec(src, env)
        gp = int(env["p"])
        gc = classes[gp]
        print(f"  - {fname:22s} ({len(src):4d}B): Pred = {gc:10s} ({CN_NAMES[gc]}) {'[OK]' if gp == y_test[idx] else '[WRONG]'}")


if __name__ == "__main__":
    main()
