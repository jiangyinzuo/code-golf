#!/usr/bin/env python3
"""
Render a clean visual showcase PNG comparing sample Quick, Draw! doodles,
true labels, interpretable classifier predictions + top reasons, and Code Golf predictions.
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from interpretable_classifier import extract_interpretable_features, predict_linear

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "quickdraw10.npz")
MODEL_PATH = os.path.join(BASE_DIR, "interpretable_model.npz")


def load_font(size: int):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main():
    data = np.load(DATA_PATH, allow_pickle=True)
    X_test, y_test = data["X_test"], data["y_test"]
    classes = list(data["classes"])

    m = np.load(MODEL_PATH, allow_pickle=True)
    W_log, mean, std = m["W_log"], m["mean"], m["std"]
    feat_names = list(m["feat_names"])

    # Pick 2 clear samples from each of the 10 classes (20 samples total in a 4x5 grid)
    rng = np.random.default_rng(7)
    sample_indices = []
    for c in range(10):
        idxs = np.where(y_test == c)[0]
        chosen = rng.choice(idxs, size=2, replace=False)
        sample_indices.extend(chosen.tolist())

    X_sub = X_test[sample_indices]
    y_sub = y_test[sample_indices]
    F_sub, _ = extract_interpretable_features(X_sub)
    _, pred_interp = predict_linear(F_sub, W_log, mean, std)
    Fn_sub = (F_sub - mean) / std
    W_feat = W_log[:-1, :]

    # Also evaluate the best int64-overflow Code Golf file if available
    golf_file = None
    for cand in ["golf_cranmer150.py", "golf_cranmer96.py", "golf_cranmer57.py"]:
        p = os.path.join(BASE_DIR, cand)
        if os.path.exists(p):
            golf_file = p
            break

    pred_golf = None
    golf_bytes = 0
    golf_full_acc = 0.0
    if golf_file:
        with open(golf_file, "r", encoding="ascii") as f:
            src = f.read()
        golf_bytes = len(src)
        code_obj = compile(src, golf_file, "exec")
        # Compute exact full-test accuracy of this snippet
        all_g = np.empty(len(X_test), dtype=np.int64)
        for i in range(len(X_test)):
            env = {"X": X_test[i].astype(np.float64)}
            exec(code_obj, env)
            all_g[i] = int(env["p"])
        golf_full_acc = 100.0 * (all_g == y_test).mean()
        pred_golf = all_g[sample_indices]

    # Render 4 rows x 5 cols card grid
    cols, rows = 5, 4
    card_w, card_h = 210, 195
    pad = 14
    header_h = 56
    W_img = cols * card_w + (cols + 1) * pad
    H_img = header_h + rows * card_h + (rows + 1) * pad

    canvas = Image.new("RGB", (W_img, H_img), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(18)
    f_sub = load_font(12)
    f_small = load_font(11)

    acc_lin = float(m["acc_linear"]) if "acc_linear" in m else 90.42
    title_text = (
        f"Quick, Draw! 10-Class Non-Neural: Interpretable ({acc_lin:.1f}%) "
        f"vs Code Golf ({golf_bytes}B, {golf_full_acc:.1f}%)"
    )
    draw.text((pad, 16), title_text, fill=(15, 23, 42), font=f_title)

    for k, idx in enumerate(sample_indices):
        r = k // cols
        c = k % cols
        x0 = pad + c * (card_w + pad)
        y0 = header_h + pad + r * (card_h + pad)

        # Card background
        draw.rounded_rectangle([x0, y0, x0 + card_w, y0 + card_h], radius=8, fill=(255, 255, 255), outline=(203, 213, 225))

        # Upscaled doodle (28x28 -> 96x96, black strokes on white background)
        inv = 255 - X_sub[k]
        doodle = Image.fromarray(inv, mode="L").resize((96, 96), Image.NEAREST).convert("RGB")
        canvas.paste(doodle, (x0 + (card_w - 96) // 2, y0 + 10))
        draw.rectangle([x0 + (card_w - 96) // 2, y0 + 10, x0 + (card_w + 96) // 2, y0 + 106], outline=(226, 232, 240))

        true_lbl = classes[y_sub[k]]
        p_int = classes[pred_interp[k]]
        ok_int = (pred_interp[k] == y_sub[k])

        # Top contributing English feature tag (inside parentheses), sanitized to pure ASCII
        contrib = Fn_sub[k] * W_feat[:, pred_interp[k]]
        top_j = int(np.argmax(contrib))
        fname = feat_names[top_j]
        eng_feat = fname.split("(")[-1].rstrip(")") if "(" in fname else fname
        for zh, en in [
            ("左上", "TL"), ("右上", "TR"), ("左下", "BL"), ("右下", "BR"),
            ("左", "L"), ("右", "R"), ("上", "T"), ("下", "B"),
        ]:
            eng_feat = eng_feat.replace(zh, en)
        direction = "high" if Fn_sub[k, top_j] >= 0 else "low"

        draw.text((x0 + 10, y0 + 112), f"True: {true_lbl}", fill=(51, 65, 85), font=f_sub)
        draw.text(
            (x0 + 10, y0 + 130),
            f"Interp: {p_int} {'[OK]' if ok_int else '[X]'}",
            fill=(22, 163, 74) if ok_int else (220, 38, 38),
            font=f_sub,
        )
        if pred_golf is not None:
            p_g = classes[pred_golf[k]]
            ok_g = (pred_golf[k] == y_sub[k])
            draw.text(
                (x0 + 10, y0 + 148),
                f"Golf:   {p_g} {'[OK]' if ok_g else '[X]'}",
                fill=(37, 99, 235) if ok_g else (217, 119, 6),
                font=f_sub,
            )
        draw.text((x0 + 10, y0 + 168), f"Why: {direction} {eng_feat[:20]}", fill=(100, 116, 139), font=f_small)

    out_png = os.path.join(BASE_DIR, "demo_results.png")
    canvas.save(out_png)
    print(f"Saved visualization to {out_png}")


if __name__ == "__main__":
    main()
