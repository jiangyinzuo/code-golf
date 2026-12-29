#!/usr/bin/env python3
"""
Unit tests verifying that our human-interpretable geometric, symmetry, topology,
and orientation features measure exactly what their names claim on synthetic doodles.
"""

import numpy as np
from interpretable_classifier import extract_interpretable_features


def make_synthetic_tests():
    # 1. Hollow square (perfect LR/UD/90 symmetry + enclosed interior + H/V edges only)
    sq = np.zeros((28, 28), dtype=np.uint8)
    sq[6:22, 6] = 255
    sq[6:22, 21] = 255
    sq[6, 6:22] = 255
    sq[21, 6:22] = 255

    # 2. Pure diagonal slash (no enclosed area + high diagonal edge ratio + strong tilt)
    diag = np.zeros((28, 28), dtype=np.uint8)
    for i in range(4, 24):
        diag[i, i] = 255
        if i + 1 < 28:
            diag[i, i + 1] = 200

    # 3. Wide horizontal rectangle (aspect ratio > 0, no diagonal tilt)
    wide = np.zeros((28, 28), dtype=np.uint8)
    wide[11:17, 2:26] = 255

    return np.stack([sq, diag, wide], axis=0)


def main():
    X = make_synthetic_tests()
    F, names = extract_interpretable_features(X)
    idx = {n.split("(")[-1].rstrip(")"): i for i, n in enumerate(names)}

    # Check hollow square (sample 0)
    assert F[0, idx["sym_left_right"]] > 0.99, "Hollow square must be LR symmetric"
    assert F[0, idx["sym_up_down"]] > 0.99, "Hollow square must be UD symmetric"
    assert F[0, idx["sym_90"]] > 0.99, "Hollow square must be 90-deg symmetric"
    assert F[0, idx["enclosed_area_raw"]] > 0.20, "Hollow square must have large enclosed hole"
    assert F[0, idx["center_enclosed"]] > 0.99, "Hollow square center must be enclosed"
    assert F[0, idx["hv_edge_ratio"]] > 0.80, "Hollow square must be dominated by H/V edges"

    # Check diagonal line (sample 1)
    assert F[1, idx["enclosed_area_raw"]] == 0.0, "Open diagonal line must have 0 enclosed area"
    assert F[1, idx["abs_tilt"]] > 0.95, "Diagonal line must have strong diagonal tilt"
    assert F[1, idx["diag_edge_ratio"]] > 0.75, "Diagonal line must be dominated by diagonal edges"

    # Check wide bar (sample 2)
    assert F[2, idx["log_aspect_ratio"]] > 1.0, "Wide bar must have positive log aspect ratio"

    print("All interpretable feature sanity checks PASSED!")
    print(f"  Hollow square -> sym_lr={F[0, idx['sym_left_right']]:.3f}, "
          f"enclosed={F[0, idx['enclosed_area_raw']]:.3f}, hv_ratio={F[0, idx['hv_edge_ratio']]:.3f}")
    print(f"  Diagonal line -> enclosed={F[1, idx['enclosed_area_raw']]:.3f}, "
          f"abs_tilt={F[1, idx['abs_tilt']]:.3f}, diag_ratio={F[1, idx['diag_edge_ratio']]:.3f}")
    print(f"  Wide bar      -> log_aspect_ratio={F[2, idx['log_aspect_ratio']]:.3f}")


if __name__ == "__main__":
    main()
