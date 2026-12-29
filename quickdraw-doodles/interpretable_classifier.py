#!/usr/bin/env python3
"""
Interpretable Non-Neural Doodle Classifier (10-class Quick, Draw!)
Pure NumPy implementation: zero neural networks, zero backpropagation, zero sklearn/scipy.

Extracts human-understandable geometric, topological, symmetry, radial/angular harmonic,
stroke orientation (HOG), spatial projection, and low-frequency spectral features,
then fits a regularized linear classifier (closed-form Ridge + multinomial softmax)
and prints human-readable explanations for predictions.
"""

import os
import time
import numpy as np

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "quickdraw10.npz")

CN_NAMES = {
    "apple": "苹果",
    "bicycle": "自行车",
    "cat": "猫",
    "clock": "时钟",
    "cloud": "云朵",
    "fish": "鱼",
    "house": "房子",
    "lightning": "闪电",
    "star": "五角星",
    "sun": "太阳",
}


def compute_enclosed_mask(binary: np.ndarray, max_iters: int = 40) -> np.ndarray:
    """
    Find enclosed interior pixels (holes) using pure-NumPy vectorized 4-neighbor flood fill
    starting from the image border.
    binary: (N, 28, 28) bool where True = stroke pixel.
    Returns: (N, 28, 28) bool where True = background pixel NOT reachable from border (enclosed).
    """
    empty = ~binary
    outside = np.zeros_like(empty)
    outside[:, 0, :] = empty[:, 0, :]
    outside[:, -1, :] = empty[:, -1, :]
    outside[:, :, 0] = empty[:, :, 0]
    outside[:, :, -1] = empty[:, :, -1]

    for _ in range(max_iters):
        expanded = outside.copy()
        expanded[:, 1:, :] |= outside[:, :-1, :]
        expanded[:, :-1, :] |= outside[:, 1:, :]
        expanded[:, :, 1:] |= outside[:, :, :-1]
        expanded[:, :, :-1] |= outside[:, :, 1:]
        new_outside = expanded & empty
        if np.array_equal(new_outside, outside):
            break
        outside = new_outside

    return empty & (~outside)


def extract_interpretable_features(X_uint8: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """
    Extract ~110 human-interpretable features for a batch of 28x28 grayscale doodles.
    Returns (features [N, D], feature_names [D]).
    """
    N = X_uint8.shape[0]
    X = X_uint8.astype(np.float32) / 255.0
    eps = 1e-6

    feats = []
    names = []

    def add(arr: np.ndarray, name: str):
        feats.append(arr.reshape(N, 1).astype(np.float32))
        names.append(name)

    # Coordinate grids centered at (13.5, 13.5)
    yy, xx = np.mgrid[0:28, 0:28].astype(np.float32)
    cy_grid = (yy - 13.5) / 13.5  # [-1, 1]
    cx_grid = (xx - 13.5) / 13.5  # [-1, 1]
    rr = np.sqrt(cx_grid**2 + cy_grid**2)  # [0, ~1.414]
    theta = np.arctan2(cy_grid, cx_grid)   # [-pi, pi]

    # ------------------------------------------------------------------
    # 1. Global Geometry & Ink Statistics (全局几何与墨水统计)
    # ------------------------------------------------------------------
    ink_sum = X.sum(axis=(1, 2)) + eps
    ink_density = X.mean(axis=(1, 2))
    binary = X > 0.2
    ink_area = binary.mean(axis=(1, 2))

    # Bounding box from binary mask
    row_has = binary.any(axis=2)  # (N, 28)
    col_has = binary.any(axis=1)  # (N, 28)
    idx28 = np.arange(28, dtype=np.float32)[None, :]
    row_min = np.where(row_has, idx28, 28.0).min(axis=1)
    row_max = np.where(row_has, idx28, -1.0).max(axis=1)
    col_min = np.where(col_has, idx28, 28.0).min(axis=1)
    col_max = np.where(col_has, idx28, -1.0).max(axis=1)
    bbox_h = np.clip((row_max - row_min + 1.0) / 28.0, 1.0 / 28.0, 1.0)
    bbox_w = np.clip((col_max - col_min + 1.0) / 28.0, 1.0 / 28.0, 1.0)
    aspect_ratio = np.log((bbox_w + 0.05) / (bbox_h + 0.05))  # >0 wide, <0 tall
    fill_ratio = ink_area / (bbox_w * bbox_h + eps)

    # Moments (centroid, spread, diagonal tilt)
    mean_x = (X * cx_grid).sum(axis=(1, 2)) / ink_sum
    mean_y = (X * cy_grid).sum(axis=(1, 2)) / ink_sum
    dx = cx_grid[None, :, :] - mean_x[:, None, None]
    dy = cy_grid[None, :, :] - mean_y[:, None, None]
    var_x = (X * dx**2).sum(axis=(1, 2)) / ink_sum
    var_y = (X * dy**2).sum(axis=(1, 2)) / ink_sum
    cov_xy = (X * dx * dy).sum(axis=(1, 2)) / ink_sum
    std_x = np.sqrt(var_x + eps)
    std_y = np.sqrt(var_y + eps)
    corr_xy = cov_xy / (std_x * std_y + eps)  # diagonal tilt
    spread_ratio = np.log((std_x + 0.05) / (std_y + 0.05))

    add(ink_density, "墨水平均密度 (ink_density)")
    add(ink_area, "笔画覆盖面积 (ink_area)")
    add(bbox_w, "包围盒宽度 (bbox_width)")
    add(bbox_h, "包围盒高度 (bbox_height)")
    add(aspect_ratio, "宽高比对数 (log_aspect_ratio)")
    add(fill_ratio, "包围盒填充率 (fill_ratio)")
    add(mean_x, "水平质心 (centroid_x)")
    add(mean_y, "垂直质心 (centroid_y)")
    add(std_x, "水平离散度 (std_x)")
    add(std_y, "垂直离散度 (std_y)")
    add(spread_ratio, "横纵延展比 (log_std_ratio)")
    add(np.abs(corr_xy), "斜向倾斜强度 (abs_tilt)")
    add(corr_xy, "斜向倾斜方向 (signed_tilt)")

    # ------------------------------------------------------------------
    # 2. Symmetry Features (对称性特征)
    # ------------------------------------------------------------------
    norm_sq = (X * X).sum(axis=(1, 2)) + eps
    sym_lr = (X * X[:, :, ::-1]).sum(axis=(1, 2)) / norm_sq
    sym_ud = (X * X[:, ::-1, :]).sum(axis=(1, 2)) / norm_sq
    sym_180 = (X * X[:, ::-1, ::-1]).sum(axis=(1, 2)) / norm_sq
    sym_90 = (X * np.rot90(X, 1, axes=(1, 2))).sum(axis=(1, 2)) / norm_sq
    sym_diag = (X * np.transpose(X, (0, 2, 1))).sum(axis=(1, 2)) / norm_sq

    add(sym_lr, "左右镜像对称度 (sym_left_right)")
    add(sym_ud, "上下镜像对称度 (sym_up_down)")
    add(sym_180, "180度中心对称度 (sym_180)")
    add(sym_90, "90度旋转对称度 (sym_90)")
    add(sym_diag, "主对角线对称度 (sym_diag)")

    # ------------------------------------------------------------------
    # 3. Topology / Enclosed Holes (拓扑封闭空洞特征)
    # ------------------------------------------------------------------
    # Also test a slightly dilated stroke mask to close 1px drawing gaps
    dilated = binary.copy()
    dilated[:, 1:, :] |= binary[:, :-1, :]
    dilated[:, :-1, :] |= binary[:, 1:, :]
    dilated[:, :, 1:] |= binary[:, :, :-1]
    dilated[:, :, :-1] |= binary[:, :, 1:]

    enc_raw = compute_enclosed_mask(binary).astype(np.float32)
    enc_closed = compute_enclosed_mask(dilated).astype(np.float32)

    add(enc_raw.mean(axis=(1, 2)), "封闭空洞面积(原始) (enclosed_area_raw)")
    add(enc_closed.mean(axis=(1, 2)), "封闭空洞面积(闭缝) (enclosed_area_closed)")
    # Center enclosed vs quadrant enclosed (e.g., bicycle has 2 wheels in bottom-left & bottom-right)
    add(enc_raw[:, 10:18, 10:18].mean(axis=(1, 2)), "中心区域封闭度 (center_enclosed)")
    add(enc_raw[:, :14, :].mean(axis=(1, 2)), "上半部封闭面积 (enclosed_top)")
    add(enc_raw[:, 14:, :].mean(axis=(1, 2)), "下半部封闭面积 (enclosed_bottom)")
    add(enc_raw[:, 14:, :14].mean(axis=(1, 2)), "左下封闭面积 (enclosed_bottom_left)")
    add(enc_raw[:, 14:, 14:].mean(axis=(1, 2)), "右下封闭面积 (enclosed_bottom_right)")
    add(enc_raw[:, :14, :14].mean(axis=(1, 2)), "左上封闭面积 (enclosed_top_left)")
    add(enc_raw[:, :14, 14:].mean(axis=(1, 2)), "右上封闭面积 (enclosed_top_right)")
    # Bottom left & right wheel indicator: min(BL, BR) - center_bottom
    wheel_pair = np.minimum(enc_closed[:, 13:, :14].mean(axis=(1, 2)), enc_closed[:, 13:, 14:].mean(axis=(1, 2)))
    add(wheel_pair, "底部双轮封闭对称指标 (bottom_pair_holes)")

    # ------------------------------------------------------------------
    # 4. Stroke Orientation Histogram / HOG (笔画方向直方图)
    # ------------------------------------------------------------------
    # Sobel-like central differences
    gy = np.zeros_like(X)
    gx = np.zeros_like(X)
    gy[:, 1:-1, :] = X[:, 2:, :] - X[:, :-2, :]
    gx[:, :, 1:-1] = X[:, :, 2:] - X[:, :, :-2]
    mag = np.sqrt(gx**2 + gy**2 + eps)
    mag_sum = mag.sum(axis=(1, 2)) + eps
    # Stroke tangent direction is perpendicular to gradient, mod pi in [0, pi)
    # Shift by half a bin (pi/16 for 8 bins) so bins are centered at 0°, 22.5°, 45°, ..., 157.5°
    raw_ang = np.arctan2(gy, gx) + np.pi / 2.0
    ang8 = np.mod(raw_ang + np.pi / 16.0, np.pi)
    ang4 = np.mod(raw_ang + np.pi / 8.0, np.pi)

    # 8 global orientation bins (each 22.5 deg, centered at 0°, 22.5°, ..., 157.5°)
    orient_labels = ["水平0°", "斜22.5°", "斜45°", "斜67.5°", "垂直90°", "斜112.5°", "斜135°", "斜157.5°"]
    orient_hist = []
    for b in range(8):
        lo = b * np.pi / 8.0
        hi = (b + 1) * np.pi / 8.0
        mask = (ang8 >= lo) & (ang8 < hi)
        val = (mag * mask).sum(axis=(1, 2)) / mag_sum
        orient_hist.append(val)
        add(val, f"笔画方向-{orient_labels[b]} (orient_{b})")

    orient_arr = np.stack(orient_hist, axis=1)  # (N, 8)
    orient_ent = -(orient_arr * np.log(orient_arr + eps)).sum(axis=1)
    hv_ratio = orient_arr[:, 0] + orient_arr[:, 4]
    diag_ratio = orient_arr[:, 2] + orient_arr[:, 6]
    add(orient_ent, "笔画方向多样性/熵 (orient_entropy)")
    add(hv_ratio, "横竖直线边缘占比 (hv_edge_ratio)")
    add(diag_ratio, "45/135度斜线占比 (diag_edge_ratio)")
    add(mag.mean(axis=(1, 2)), "边缘总强度/复杂度 (edge_complexity)")

    # 2x2 Spatial HOG (4 quadrants x 4 coarse orientations centered at 0°, 45°, 90°, 135° = 16 features)
    quad_names = ["左上", "右上", "左下", "右下"]
    quad_slices = [(slice(0, 14), slice(0, 14)), (slice(0, 14), slice(14, 28)),
                   (slice(14, 28), slice(0, 14)), (slice(14, 28), slice(14, 28))]
    coarse_labels = ["横", "斜/", "竖", "斜\\"]
    for qn, (ys, xs) in zip(quad_names, quad_slices):
        q_mag = mag[:, ys, xs]
        q_ang = ang4[:, ys, xs]
        q_sum = q_mag.sum(axis=(1, 2)) + 0.5
        for b, cl in enumerate(coarse_labels):
            lo = b * np.pi / 4.0
            hi = (b + 1) * np.pi / 4.0
            val = (q_mag * ((q_ang >= lo) & (q_ang < hi))).sum(axis=(1, 2)) / q_sum
            add(val, f"{qn}象限-{cl}笔画 (hog_{qn}_{b})")

    # ------------------------------------------------------------------
    # 5. Radial Rings & Angular Harmonics (同心圆环与角向谐波)
    # ------------------------------------------------------------------
    # 6 concentric rings from center to corner
    ring_edges = [0.0, 0.22, 0.44, 0.66, 0.88, 1.10, 1.50]
    for i in range(6):
        rmask = (rr >= ring_edges[i]) & (rr < ring_edges[i + 1])
        ring_val = (X * rmask).sum(axis=(1, 2)) / (rmask.sum() + eps)
        add(ring_val, f"同心圆环第{i+1}圈密度 (ring_{i})")

    # Radial-edge vs Tangential-edge alignment (crucial for sun/clock vs cloud/apple!)
    # Unit radial vector (ur_x, ur_y)
    ur_x = cx_grid / (rr + 0.05)
    ur_y = cy_grid / (rr + 0.05)
    # Gradient along radial direction => TANGENTIAL stroke (like circle rim!)
    # Gradient perpendicular to radial => RADIAL stroke (like sun rays / clock hands!)
    grad_radial = np.abs(gx * ur_x + gy * ur_y)
    grad_tangent = np.abs(-gx * ur_y + gy * ur_x)
    outer_ring = (rr >= 0.45) & (rr <= 1.25)
    inner_zone = rr < 0.55
    add((grad_radial * outer_ring).sum(axis=(1, 2)) / mag_sum, "外圈圆弧/切向笔画比例 (outer_circle_strokes)")
    add((grad_tangent * outer_ring).sum(axis=(1, 2)) / mag_sum, "外圈放射状笔画比例 (outer_radial_rays)")
    add((grad_tangent * inner_zone).sum(axis=(1, 2)) / mag_sum, "中心放射状指针比例 (inner_radial_strokes)")
    add((grad_radial * inner_zone).sum(axis=(1, 2)) / mag_sum, "中心圆环/切向笔画比例 (inner_circle_strokes)")

    # Angular harmonics k=1..10 (e.g. k=5 for 5-point star, k=8..10 for sun rays!)
    # Measure outer-half radial ink distribution as a function of angle
    annulus = ((rr >= 0.25) & (rr <= 1.35)).astype(np.float32)
    ann_ink = (X * annulus).sum(axis=(1, 2)) + eps
    for k in range(1, 11):
        cos_k = np.cos(k * theta) * annulus
        sin_k = np.sin(k * theta) * annulus
        re_k = (X * cos_k).sum(axis=(1, 2)) / ann_ink
        im_k = (X * sin_k).sum(axis=(1, 2)) / ann_ink
        amp_k = np.sqrt(re_k**2 + im_k**2)
        add(amp_k, f"角向{k}阶周期谐波 (angular_harmonic_{k})")

    # 8 angular sectors (top, top-right, right, ..., top-left)
    sector_names = ["右", "右下", "下", "左下", "左", "左上", "上", "右上"]
    ang_shifted = np.mod(theta + np.pi / 8.0, 2 * np.pi)
    for s, sn in enumerate(sector_names):
        smask = ((ang_shifted >= s * np.pi / 4.0) & (ang_shifted < (s + 1) * np.pi / 4.0) & (rr >= 0.25))
        sval = (X * smask).sum(axis=(1, 2)) / ann_ink
        add(sval, f"扇区墨水占比-{sn} (sector_{sn})")

    # ------------------------------------------------------------------
    # 6. Coarse Spatial Grid (4x4 = 16 features) + Projections (空间位置分布)
    # ------------------------------------------------------------------
    grid4 = X.reshape(N, 4, 7, 4, 7).mean(axis=(2, 4))  # (N, 4, 4)
    for r in range(4):
        for c in range(4):
            add(grid4[:, r, c], f"4x4网格({r},{c})密度 (grid_{r}_{c})")

    # ------------------------------------------------------------------
    # 7. Low-Frequency 2D FFT Magnitudes (全局低频频谱特征)
    # ------------------------------------------------------------------
    F2 = np.abs(np.fft.rfft2(X)) / (ink_sum[:, None, None] + 1.0)
    # Take low frequencies (fy in [0,1,2,3], fx in [0,1,2,3], excluding DC (0,0))
    for fy in range(4):
        for fx in range(4):
            if fy == 0 and fx == 0:
                continue
            add(F2[:, fy, fx], f"2D傅里叶低频({fy},{fx}) (fft_{fy}_{fx})")

    F = np.concatenate(feats, axis=1)
    return F, names


def fit_ridge_classifier(F_train: np.ndarray, y_train: np.ndarray, lam: float = 10.0):
    """Closed-form Ridge Regression multi-class classifier in pure NumPy."""
    mean = F_train.mean(axis=0, keepdims=True)
    std = F_train.std(axis=0, keepdims=True) + 1e-6
    Fn = (F_train - mean) / std
    # Add bias column
    Fb = np.hstack([Fn, np.ones((Fn.shape[0], 1), dtype=np.float32)])
    n_classes = int(y_train.max()) + 1
    Y = np.eye(n_classes, dtype=np.float32)[y_train]
    D = Fb.shape[1]
    reg = lam * np.eye(D, dtype=np.float32)
    reg[-1, -1] = 0.0  # don't regularize bias
    W = np.linalg.solve(Fb.T @ Fb + reg, Fb.T @ Y)  # (D, C)
    return W, mean, std


def predict_linear(F: np.ndarray, W: np.ndarray, mean: np.ndarray, std: np.ndarray):
    Fn = (F - mean) / std
    Fb = np.hstack([Fn, np.ones((Fn.shape[0], 1), dtype=np.float32)])
    scores = Fb @ W
    return scores, scores.argmax(axis=1)


def fit_softmax_lbfgs_like(F_train: np.ndarray, y_train: np.ndarray, lam: float = 1e-3, steps: int = 350, lr: float = 0.5):
    """Pure-NumPy multinomial logistic regression via full-batch momentum gradient descent (still a simple linear model!)."""
    mean = F_train.mean(axis=0, keepdims=True)
    std = F_train.std(axis=0, keepdims=True) + 1e-6
    Fn = (F_train - mean) / std
    Fb = np.hstack([Fn, np.ones((Fn.shape[0], 1), dtype=np.float32)])
    N, D = Fb.shape
    C = int(y_train.max()) + 1
    Y = np.eye(C, dtype=np.float32)[y_train]

    # Warm start from Ridge
    reg = 50.0 * np.eye(D, dtype=np.float32)
    reg[-1, -1] = 0.0
    W = np.linalg.solve(Fb.T @ Fb + reg, Fb.T @ Y)
    vel = np.zeros_like(W)

    for t in range(steps):
        logits = Fb @ W
        logits -= logits.max(axis=1, keepdims=True)
        exp_l = np.exp(logits)
        probs = exp_l / exp_l.sum(axis=1, keepdims=True)
        grad = (Fb.T @ (probs - Y)) / N
        grad[:-1] += lam * W[:-1]
        vel = 0.9 * vel - lr * grad
        W += vel
    return W, mean, std


def fit_quadratic_ridge(F_train: np.ndarray, y_train: np.ndarray, F_test: np.ndarray, n_rff: int = 0):
    """
    Compare pure interpretable linear model vs pairwise-interaction (quadratic) non-neural model
    on the exact same interpretable features!
    """
    mean = F_train.mean(axis=0, keepdims=True)
    std = F_train.std(axis=0, keepdims=True) + 1e-6
    Z_tr = (F_train - mean) / std
    Z_te = (F_test - mean) / std

    # Build degree-2 features (squares + selected top pairwise products via PCA-like SVD whitening? No, full pairwise if D<=120 is ~7000 dims; let's use exact degree-2 kernel / Nystrom or top-60 SVD interactions!)
    # Even cleaner: exact Kernel Ridge with polynomial kernel (1 + z1.z2 / D)^3 using 2500 random landmarks (Nystrom) — zero neural net, closed-form linear algebra!
    rng = np.random.default_rng(42)
    idx = rng.choice(Z_tr.shape[0], size=2000, replace=False)
    L = Z_tr[idx]  # (2000, D)
    D = Z_tr.shape[1]

    def poly_kernel(A, B):
        return (1.0 + (A @ B.T) / D) ** 3

    K_nm = poly_kernel(Z_tr, L)
    K_mm = poly_kernel(L, L)
    K_te = poly_kernel(Z_te, L)
    C = int(y_train.max()) + 1
    Y = np.eye(C, dtype=np.float32)[y_train]
    # Solve (K_nm^T K_nm + lam K_mm) alpha = K_nm^T Y
    A = K_nm.T @ K_nm + 15.0 * K_mm + 1e-3 * np.eye(len(L), dtype=np.float32)
    alpha = np.linalg.solve(A, K_nm.T @ Y)
    scores_te = K_te @ alpha
    return scores_te.argmax(axis=1)


def main():
    t0 = time.time()
    data = np.load(DATA_PATH, allow_pickle=True)
    X_train, y_train = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]
    classes = list(data["classes"])

    print("Extracting interpretable features...")
    t1 = time.time()
    F_train, feat_names = extract_interpretable_features(X_train)
    F_test, _ = extract_interpretable_features(X_test)
    t2 = time.time()
    print(f"Extracted {len(feat_names)} interpretable features in {t2 - t1:.2f}s "
          f"(train {F_train.shape}, test {F_test.shape})\n")

    # 1. Closed-form Ridge Linear Model
    W_ridge, mean, std = fit_ridge_classifier(F_train, y_train, lam=50.0)
    _, pred_ridge_tr = predict_linear(F_train, W_ridge, mean, std)
    _, pred_ridge_te = predict_linear(F_test, W_ridge, mean, std)
    print(f"[1] 闭式岭回归线性分类器 (Closed-form Ridge, 0 iterations): "
          f"Train={100*(pred_ridge_tr==y_train).mean():.2f}% | Test={100*(pred_ridge_te==y_test).mean():.2f}%")

    # 2. Multinomial Logistic Regression (still 100% linear & per-feature interpretable!)
    W_log, mean, std = fit_softmax_lbfgs_like(F_train, y_train, lam=5e-4, steps=350, lr=0.6)
    _, pred_log_tr = predict_linear(F_train, W_log, mean, std)
    scores_log_te, pred_log_te = predict_linear(F_test, W_log, mean, std)
    acc_log = 100.0 * (pred_log_te == y_test).mean()
    print(f"[2] 线性逻辑回归分类器 (Pure Linear Softmax, 100% 可解释): "
          f"Train={100*(pred_log_tr==y_train).mean():.2f}% | Test={acc_log:.2f}%")

    # 3. Non-neural Degree-3 Polynomial Kernel Ridge on the SAME interpretable features
    pred_poly_te = fit_quadratic_ridge(F_train, y_train, F_test)
    acc_poly = 100.0 * (pred_poly_te == y_test).mean()
    print(f"[3] 多项式核岭回归 (Poly-3 Kernel on same features, 闭式解无NN): "
          f"Test={acc_poly:.2f}%\n")

    # Per-class accuracy for Pure Linear Interpretable Model vs Poly Kernel
    print("=== 各类别测试集准确率 (500 样本/类) ===")
    print(f"{'类别':<16s} {'线性可解释模型':>14s} {'多项式核模型':>14s}")
    print("-" * 48)
    for i, c in enumerate(classes):
        m = (y_test == i)
        a1 = 100.0 * (pred_log_te[m] == i).mean()
        a2 = 100.0 * (pred_poly_te[m] == i).mean()
        label = f"{c} ({CN_NAMES[c]})"
        print(f"{label:<16s} {a1:13.2f}% {a2:13.2f}%")

    # Inspect Top-3 most influential positive features for each class in the linear model!
    print("\n=== 可解释性展示：线性模型为每个类别学到的 Top-3 核心判别特征 ===")
    W_feat = W_log[:-1, :]  # (D, 10)
    for i, c in enumerate(classes):
        w = W_feat[:, i]
        top_pos = np.argsort(w)[::-1][:3]
        top_neg = np.argsort(w)[:1]
        pos_str = ", ".join(f"{feat_names[j].split(' ')[0]}({w[j]:+.2f})" for j in top_pos)
        neg_str = f"{feat_names[top_neg[0]].split(' ')[0]}({w[top_neg[0]]:+.2f})"
        print(f"  {c:9s} ({CN_NAMES[c]:3s}) | 正向依据: {pos_str} | 排斥依据: {neg_str}")

    # Concrete per-sample explanation demo (3 test samples)
    print("\n=== 单样本可解释推理示例 ===")
    Fn_te = (F_test - mean) / std
    for sample_idx in [1005, 3505, 4005]:  # cat, lightning, star
        true_c = classes[y_test[sample_idx]]
        pred_c = classes[pred_log_te[sample_idx]]
        contrib = Fn_te[sample_idx] * W_feat[:, pred_log_te[sample_idx]]
        top_idx = np.argsort(contrib)[::-1][:4]
        reasons = ", ".join(f"{feat_names[j].split(' ')[0]}({contrib[j]:+.2f})" for j in top_idx)
        print(f"  样本 #{sample_idx} 真实={true_c}({CN_NAMES[true_c]}) -> 预测={pred_c}({CN_NAMES[pred_c]})")
        print(f"    主要判断依据: {reasons}")

    # Save weights & stats for comparison/visualization
    out_npz = os.path.join(os.path.dirname(os.path.abspath(__file__)), "interpretable_model.npz")
    np.savez_compressed(
        out_npz,
        W_log=W_log,
        mean=mean,
        std=std,
        classes=np.array(classes),
        feat_names=np.array(feat_names),
        acc_linear=acc_log,
        acc_poly=acc_poly,
    )
    print(f"\nDone in {time.time() - t0:.2f}s. Saved model to {out_npz}")


if __name__ == "__main__":
    main()
