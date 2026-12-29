#!/usr/bin/env python3
"""
Code Golf Doodle Classifier Search (10-class Quick, Draw!)
Tests:
  1. Miles Cranmer's exact int64-overflow ASCII weight-packing trick:
     `[*b"..."] ** c_[13:23] @ <short_feature_expr>`
     (1 ASCII byte encodes all 10 class weights for one feature!)
  2. Direct 1-byte-per-weight ASCII quantized compact classifier on the SAME feature expression
     (zero integer-overflow magic, ~725 bytes total).
  3. Independent end-to-end verification by exec()'ing the exact saved Python code on all 5,000 test images.
"""

import os
import time
import numpy as np

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "quickdraw10.npz")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Safe printable ASCII bytes for Python b"..." literal (excluding " (34) and \ (92))
SAFE_BYTES = np.array(
    [c for c in range(32, 127) if c not in (34, 92)],
    dtype=np.int64,
)


def build_overflow_dictionary(powers: np.ndarray) -> np.ndarray:
    """Compute signed int64 wrapping powers `c ** powers` matching NumPy runtime behavior."""
    with np.errstate(over="ignore"):
        M = SAFE_BYTES[:, None] ** powers[None, :]  # (93, 10) int64
    return M


def extract_features_batch(X_tr: np.ndarray, X_te: np.ndarray):
    """Extract ultra-short candidate pure-NumPy feature expressions."""
    X_tr_f = X_tr.astype(np.float64)
    X_te_f = X_te.astype(np.float64)

    def run_fn(fn, X):
        return np.stack([fn(img) for img in X], axis=0).astype(np.float64)

    # 1. Cranmer's exact feature expression on 28x28 image X:
    #    fft.irfftn(X*d(d(X))).T[:,:3].flat[:K]
    #    Compute up to K=160 once so we can slice K=57, 80, 120, 160 instantly!
    def f_cranmer_160(X):
        d = np.gradient
        return np.fft.irfftn(X * d(d(X))).T[:, :3].flat[:160]

    # 2. 7x7 spatial pooling (49 dims, 34B expr)
    def f_pool7(X):
        return X.reshape(7, 4, 7, 4).sum((1, 3)).ravel()

    # 3. 7x7 spatial + 7x7 |gy| + 7x7 |gx| (147 dims, 83B expr)
    def f_pool7_grad(X):
        d = np.gradient
        a = X.reshape(7, 4, 7, 4).sum((1, 3))
        g = np.abs(d(X)).reshape(2, 7, 4, 7, 4).sum((2, 4))
        return np.r_[a.ravel(), g[0].ravel(), g[1].ravel()]

    t0 = time.time()
    Fc_tr = run_fn(f_cranmer_160, X_tr_f)
    Fc_te = run_fn(f_cranmer_160, X_te_f)
    print(f"  Extracted cranmer160 in {time.time()-t0:.2f}s")

    t0 = time.time()
    Fp_tr = run_fn(f_pool7, X_tr_f)
    Fp_te = run_fn(f_pool7, X_te_f)
    print(f"  Extracted pool7      in {time.time()-t0:.2f}s")

    t0 = time.time()
    Fg_tr = run_fn(f_pool7_grad, X_tr_f)
    Fg_te = run_fn(f_pool7_grad, X_te_f)
    print(f"  Extracted pool7_grad in {time.time()-t0:.2f}s")

    return {
        "pool7": ("X.reshape(7,4,7,4).sum((1,3)).flat", Fp_tr, Fp_te),
        "cranmer57": ("fft.irfftn(X*d(d(X))).T[:,:3].flat[:57]", Fc_tr[:, :57], Fc_te[:, :57]),
        "cranmer96": ("fft.irfftn(X*d(d(X))).T[:,:3].flat[:96]", Fc_tr[:, :96], Fc_te[:, :96]),
        "cranmer150": ("fft.irfftn(X*d(d(X))).T[:,:3].flat[:150]", Fc_tr[:, :150], Fc_te[:, :150]),
        "pool7_grad": ("r_[X.reshape(7,4,7,4).sum((1,3)).flat,abs(d(X)).reshape(2,7,4,7,4).sum((2,4)).flat]", Fg_tr, Fg_te),
    }


def fit_float_linear(F_tr, y_tr, F_te, y_te, lam=1e-3, steps=200):
    """Fit full-precision float64 softmax linear classifier (no bias) as theoretical upper bound."""
    N, D = F_tr.shape
    scale = F_tr.std(axis=0) + 1e-8
    Fn_tr = (F_tr / scale).astype(np.float64)
    Fn_te = (F_te / scale).astype(np.float64)
    Y = np.eye(10)[y_tr]
    W = np.linalg.solve(Fn_tr.T @ Fn_tr + 0.05 * N * np.eye(D), Fn_tr.T @ Y)
    vel = np.zeros_like(W)
    for _ in range(steps):
        logits = Fn_tr @ W
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        grad = (Fn_tr.T @ (p - Y)) / N + lam * W
        vel = 0.9 * vel - 0.8 * grad
        W += vel
    acc_te = 100.0 * ((Fn_te @ W).argmax(axis=1) == y_te).mean()
    W_raw = (W / scale[:, None]).T  # (10, D) in raw F space
    return acc_te, W_raw


def search_overflow_string(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    F_te: np.ndarray,
    y_te: np.ndarray,
    W_init_raw: np.ndarray,
    power_start: int = 13,
    n_passes: int = 8,
    use_argmin: bool = True,
    n_per_class: int = 600,
):
    """
    Fast, properly scaled coordinate descent to find ASCII string b"..." such that:
        p = argmin([*b"..."] ** c_[p0:p0+10] @ f)
    maximizes classification accuracy on Quick, Draw! using exact int64 overflow arithmetic.
    """
    powers = np.arange(power_start, power_start + 10, dtype=np.int64)
    # Normalize int64 weights to [-1, 1] in float32 ONLY for search conditioning;
    # positive global scaling does NOT affect argmin/argmax!
    dict_W_i64 = build_overflow_dictionary(powers)  # (93, 10) int64
    dict_W = (dict_W_i64.astype(np.float64) / (2.0**63)).astype(np.float32)  # (93, 10)

    sign = -1.0 if use_argmin else 1.0  # argmin wants true class score SMALLEST -> maximize (-score)

    # Stratified subsample for blazing fast search (6,000 samples = 600/class)
    rng = np.random.default_rng(42)
    sub_idx = []
    for c in range(10):
        c_idx = np.where(y_tr == c)[0]
        sub_idx.append(rng.choice(c_idx, size=min(n_per_class, len(c_idx)), replace=False))
    sub_idx = np.concatenate(sub_idx)
    rng.shuffle(sub_idx)

    # Global positive feature scalar so scores live near O(1)
    f_global_scale = float(np.sqrt(np.mean(F_tr[sub_idx] ** 2)) + 1e-12)
    Fs = (F_tr[sub_idx] / f_global_scale).astype(np.float32)  # (Ns, D)
    ys = y_tr[sub_idx]
    Ns, D = Fs.shape

    # Smart initialization: match each column of W_init_raw (scaled & sign-flipped for argmin) to dict_W
    # Column-wise best cosine match (including zero vector for weak columns!)
    W_target = (sign * W_init_raw).astype(np.float32)  # (10, D): want dict_W[c] aligned with W_target[:, j]
    # Scale W_target to roughly match unit-ish norm of dict_W
    w_scale = np.percentile(np.linalg.norm(W_target, axis=0), 75) + 1e-12
    W_t_norm = W_target / w_scale * 1.5  # (10, D)

    # Pick closest byte in L2 distance for each column
    # dists: (93, D)
    dists = ((dict_W[:, :, None] - W_t_norm[None, :, :]) ** 2).sum(axis=1)
    chosen = np.argmin(dists, axis=0).astype(np.int64)  # (D,)

    scores = Fs @ dict_W[chosen]  # (Ns, 10) float32
    row_idx = np.arange(Ns)

    # Check initial accuracy
    init_preds = scores.argmin(axis=1) if use_argmin else scores.argmax(axis=1)
    print(f"    init (Ridge-matched) : SubTrain={100.0*(init_preds==ys).mean():.2f}%")

    best_tr_acc = 0.0
    best_chosen = chosen.copy()

    # Coordinate descent: 5 passes adaptive-temperature cross-entropy + 3 passes direct accuracy/margin
    temp_targets = [1.5, 2.2, 3.0, 4.0, 5.0]
    for p in range(n_passes):
        order = rng.permutation(D)
        use_acc = p >= len(temp_targets)
        if not use_acc:
            cur_std = float(scores.std()) + 1e-6
            tau = np.float32(temp_targets[p] / cur_std)

        for j in order:
            old_w = dict_W[chosen[j]]  # (10,)
            f_j = Fs[:, j : j + 1]     # (Ns, 1)
            base_scores = scores - f_j * old_w[None, :]  # (Ns, 10)

            best_c = chosen[j]
            best_val = -1e30

            # Evaluate 93 candidates in 3 cache-friendly chunks of 31
            for s0 in range(0, len(SAFE_BYTES), 31):
                s1 = min(s0 + 31, len(SAFE_BYTES))
                w_chunk = dict_W[s0:s1]  # (K, 10)
                cs = base_scores[None, :, :] + f_j[None, :, :] * w_chunk[:, None, :]  # (K, Ns, 10)
                if use_acc:
                    preds = cs.argmin(axis=2) if use_argmin else cs.argmax(axis=2)
                    vals = (preds == ys[None, :]).mean(axis=1)
                else:
                    logits = (np.float32(sign) * tau) * cs
                    logits -= logits.max(axis=2, keepdims=True)
                    lse = np.log(np.exp(logits).sum(axis=2))
                    true_l = logits[:, row_idx, ys]
                    vals = -(lse - true_l).mean(axis=1)
                k_best = int(np.argmax(vals))
                if vals[k_best] > best_val:
                    best_val = float(vals[k_best])
                    best_c = s0 + k_best

            chosen[j] = best_c
            scores = base_scores + f_j * dict_W[best_c][None, :]

        # Evaluate on FULL train (25,000) and FULL test (5,000) using EXACT int64 powers!
        b_arr = SAFE_BYTES[chosen]
        with np.errstate(over="ignore"):
            W_exact = b_arr[None, :] ** powers[:, None]  # (10, D) int64
        s_tr = W_exact @ F_tr.T
        s_te = W_exact @ F_te.T
        pred_tr = s_tr.argmin(axis=0) if use_argmin else s_tr.argmax(axis=0)
        pred_te = s_te.argmin(axis=0) if use_argmin else s_te.argmax(axis=0)
        acc_tr = 100.0 * (pred_tr == y_tr).mean()
        acc_te = 100.0 * (pred_te == y_te).mean()
        if acc_tr > best_tr_acc:
            best_tr_acc = acc_tr
            best_chosen = chosen.copy()
        mode_str = "0-1 acc" if use_acc else f"xent t={temp_targets[p]:.1f}"
        print(f"    pass {p+1}/{n_passes} ({mode_str:9s}): FullTrain={acc_tr:.2f}% | Test={acc_te:.2f}%")

    b_arr = SAFE_BYTES[best_chosen]
    b_str = bytes(b_arr.tolist()).decode("ascii")
    with np.errstate(over="ignore"):
        W_exact = b_arr[None, :] ** powers[:, None]
    s_te = W_exact @ F_te.T
    pred_te = s_te.argmin(axis=0) if use_argmin else s_te.argmax(axis=0)
    acc_te = 100.0 * (pred_te == y_te).mean()
    return b_str, acc_te


def build_quantized_compact(W_raw: np.ndarray, F_te: np.ndarray, y_te: np.ndarray):
    """Quantize a (10, D) float weight matrix directly into safe printable ASCII [35..125] centered at 80."""
    # Per-column max-norm? No, matrix-global scaling preserves relative column magnitudes!
    vmax = np.percentile(np.abs(W_raw), 99.6) + 1e-12
    q = np.clip(np.round(W_raw / vmax * 45.0), -45, 45).astype(np.int64)
    ascii_codes = q + 80  # [35, 125], avoids '"' (34)
    ascii_codes = np.where(ascii_codes == 92, 91, ascii_codes)  # avoid '\\' (92)
    b_str = bytes(ascii_codes.ravel().tolist()).decode("ascii")
    W_rec = np.array(list(b_str.encode("ascii"))).reshape(W_raw.shape) - 80
    acc_te = 100.0 * ((W_rec @ F_te.T).argmax(axis=0) == y_te).mean()
    return b_str, acc_te


def main():
    t_all = time.time()
    data = np.load(DATA_PATH, allow_pickle=True)
    X_train, y_train = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]

    print("1. Extracting ultra-short NumPy feature candidates...")
    cands = extract_features_batch(X_train, X_test)

    print("\n=== Float64 线性上限（无 bias，测试集 5,000 张）===")
    float_models = {}
    for name, (expr, F_tr, F_te) in cands.items():
        acc_f, W_raw = fit_float_linear(F_tr, y_train, F_te, y_test)
        float_models[name] = (acc_f, W_raw)
        print(f"  {name:11s} (D={F_tr.shape[1]:3d}, expr={len(expr):2d}B): Float64 Linear Test = {acc_f:.2f}%")

    print("\n2. Searching Miles-Cranmer-style int64-overflow Code Golf classifiers (c_[13:23])...")
    saved_files = []
    for name in ["cranmer57", "cranmer96", "cranmer150", "pool7", "pool7_grad"]:
        expr, F_tr, F_te = cands[name]
        _, W_raw = float_models[name]
        print(f"\n--- [{name}] (D={F_tr.shape[1]}) ---")
        b_str, acc_te = search_overflow_string(
            F_tr, y_train, F_te, y_test, W_raw, power_start=13, n_passes=8, use_argmin=True, n_per_class=600
        )
        if "d(" in expr:
            code = f'from numpy import*;d=gradient;p=argmin([*b"{b_str}"]**c_[13:23]@{expr})'
        else:
            code = f'from numpy import*;p=argmin([*b"{b_str}"]**c_[13:23]@{expr})'
        fname = f"golf_{name}.py"
        fpath = os.path.join(BASE_DIR, fname)
        with open(fpath, "w", encoding="ascii") as f:
            f.write(code)
        saved_files.append((fname, len(code), acc_te))
        print(f"  -> Saved {fname} | Size = {len(code)} bytes | Test Acc = {acc_te:.2f}%")

    print("\n3. Building direct-ASCII-quantized compact classifiers (NO integer overflow magic)...")
    for name in ["cranmer57", "cranmer96"]:
        expr, F_tr, F_te = cands[name]
        _, W_raw = float_models[name]
        q_str, q_acc = build_quantized_compact(W_raw, F_te, y_test)
        if "d(" in expr:
            q_code = f'from numpy import*;d=gradient;p=argmax((array([*b"{q_str}"]).reshape(10,-1)-80)@{expr})'
        else:
            q_code = f'from numpy import*;p=argmax((array([*b"{q_str}"]).reshape(10,-1)-80)@{expr})'
        fname = f"compact_{name}.py"
        fpath = os.path.join(BASE_DIR, fname)
        with open(fpath, "w", encoding="ascii") as f:
            f.write(q_code)
        saved_files.append((fname, len(q_code), q_acc))
        print(f"  -> Saved {fname:22s} | Size = {len(q_code):4d} bytes | Test Acc = {q_acc:.2f}%")

    print("\n4. End-to-end exact exec() verification on ALL 5,000 test doodles...")
    # Pre-import numpy symbols once? No, let's verify exact exec() of each standalone snippet!
    for fname, nbytes, _ in saved_files:
        fpath = os.path.join(BASE_DIR, fname)
        with open(fpath, "r", encoding="ascii") as f:
            src = f.read()
        code_obj = compile(src, fname, "exec")
        preds = np.empty(len(X_test), dtype=np.int64)
        t0 = time.time()
        for i in range(len(X_test)):
            env = {"X": X_test[i].astype(np.float64)}
            exec(code_obj, env)
            preds[i] = int(env["p"])
        acc = 100.0 * (preds == y_test).mean()
        print(f"  [VERIFIED] {fname:22s} | {len(src):4d} bytes | Exact exec() Test Acc = {acc:.2f}% ({time.time()-t0:.2f}s)")

    print(f"\nAll done in {time.time()-t_all:.2f}s!")


if __name__ == "__main__":
    main()
