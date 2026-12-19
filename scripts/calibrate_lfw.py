"""Measures the face pipeline on the 6,000 official LFW test pairs and writes models/calibration.json.

No training happens here: the pretrained network only computes encodings. Compared variants:
  lab            whole picture resized to 160x160, pixels / 255 (exactly the course lab's pipeline)
  lab_prewhiten  whole picture, per-image standardization (the checkpoint's own preprocessing)
  crop           detected face, square crop, standardization, no rotation
  aligned_mX     detected face rotated upright, crop margin X, standardization  (the app's pipeline)
The aligned variant with the best 10-fold accuracy becomes the app's pipeline and threshold.

  python scripts/calibrate_lfw.py                       # downloads LFW with scikit-learn (about 180 MB)
  python scripts/calibrate_lfw.py --lfw-dir D --pairs P # use files you already have
  python scripts/calibrate_lfw.py --limit 300           # quick check on 300 pairs
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rollcall import calibration, lfw  # noqa: E402
from rollcall.faces import align_crop, detect, load_rgb, whole_image  # noqa: E402
from rollcall.facenet import embed, load_facenet  # noqa: E402
from rollcall.models import ensure_models  # noqa: E402
from rollcall.paths import CALIBRATION_PATH, FACENET_PATH  # noqa: E402

MARGINS = (0.1, 0.2, 0.3, 0.4)


def pick_center_face(rows, shape):
    """LFW pictures are centred on the labelled person; other faces may appear in the background."""
    if len(rows) == 0:
        return None
    h, w = shape[:2]
    centers = rows[:, :2] + rows[:, 2:4] / 2
    return rows[int(np.argmin(np.linalg.norm(centers - [w / 2, h / 2], axis=1)))]


def lab_resize(rgb):
    # keras load_img(target_size=(160, 160)) uses nearest-neighbour resizing
    return np.asarray(Image.fromarray(rgb).resize((160, 160), Image.NEAREST))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lfw-dir", type=Path, help="folder with one sub-folder per person (raw LFW)")
    ap.add_argument("--pairs", type=Path, help="LFW pairs.txt")
    ap.add_argument("--limit", type=int, default=0, help="use only this many pairs (quick check)")
    ap.add_argument("--out", type=Path, default=CALIBRATION_PATH)
    args = ap.parse_args()

    if args.lfw_dir is None or args.pairs is None:
        print("Downloading LFW with scikit-learn...")
        args.lfw_dir, args.pairs = lfw.download()
    pairs = lfw.read_pairs(args.pairs, args.lfw_dir)
    if args.limit:
        rng = np.random.default_rng(0)
        pairs = [pairs[i] for i in sorted(rng.choice(len(pairs), min(args.limit, len(pairs)), replace=False))]
    same = np.array([p[2] for p in pairs])
    folds = np.array([p[3] for p in pairs])
    if len(np.unique(folds)) < 2:
        folds = np.arange(len(pairs)) % 10
    paths = sorted({str(p) for a, b, *_ in pairs for p in (a, b)})
    index = {p: i for i, p in enumerate(paths)}
    print(f"{len(pairs)} pairs ({same.sum()} same person), {len(paths)} distinct pictures")

    ensure_models()
    model = load_facenet(FACENET_PATH)

    t0 = time.time()
    images, detections, missed = [], [], 0
    for p in paths:
        rgb = load_rgb(p)
        row = pick_center_face(detect(rgb), rgb.shape)
        if row is None:
            row = pick_center_face(detect(rgb, score_threshold=0.5), rgb.shape)
        if row is None:  # fall back to the central region, where LFW puts the face
            missed += 1
            h, w = rgb.shape[:2]
            row = np.array([w * 0.3, h * 0.3, w * 0.4, h * 0.4, w * 0.4, h * 0.42, w * 0.6, h * 0.42] + [0] * 7, float)
        images.append(rgb)
        detections.append(row)
    print(f"Detection: {len(paths) - missed}/{len(paths)} pictures had a face found ({time.time() - t0:.0f} s)")

    def crops(variant):
        for rgb, row in zip(images, detections):
            box, lm = tuple(row[:4]), row[4:14].reshape(5, 2)
            if variant.startswith("lab"):
                yield lab_resize(rgb) if variant == "lab" else whole_image(rgb)
            elif variant == "crop":
                yield align_crop(rgb, box, lm, margin=0.2, rotate=False)
            else:
                yield align_crop(rgb, box, lm, margin=float(variant.split("_m")[1]), rotate=True)

    variants = ["lab", "lab_prewhiten", "crop"] + [f"aligned_m{m}" for m in MARGINS]
    results, dists = {}, {}
    for v in variants:
        t0 = time.time()
        mode = "divide255" if v == "lab" else "prewhiten"
        enc = embed(model, np.stack(list(crops(v))), mode=mode, batch_size=128)
        a = enc[[index[str(p[0])] for p in pairs]]
        b = enc[[index[str(p[1])] for p in pairs]]
        dists[v] = np.linalg.norm(a - b, axis=1)
        results[v] = calibration.summarize(dists[v], same, folds)
        print(f"{v:15s} accuracy {results[v]['accuracy']:.2%} ± {results[v]['accuracy_std']:.2%}   "
              f"threshold {results[v]['threshold']:.3f}   ({time.time() - t0:.0f} s)")

    best = max((v for v in variants if v.startswith("aligned")), key=lambda v: results[v]["accuracy"])
    d = dists[best]
    bins = np.arange(0, 2.0001, 0.025)
    grid = np.round(np.arange(0.30, 1.601, 0.01), 2)
    curve = [calibration.rates(d, same, t) for t in grid]
    far_roc, tar_roc = calibration.roc(d, same)[1:]
    out = {
        "dataset": "LFW, official 10-fold test pairs" + (f" (subset of {len(pairs)})" if args.limit else ""),
        "n_pairs": int(len(pairs)),
        "n_pictures": len(paths),
        "detector_missed": missed,
        "pipeline": {"variant": best, "margin": float(best.split("_m")[1]), "rotate": True, "preprocess": "prewhiten"},
        "threshold": results[best]["threshold"],
        "variants": results,
        "histogram": {"bins": bins.round(3).tolist(),
                      "same": np.histogram(d[same], bins)[0].tolist(),
                      "different": np.histogram(d[~same], bins)[0].tolist()},
        "curve": {"threshold": grid.tolist(), "far": [c[0] for c in curve], "frr": [c[1] for c in curve]},
        "roc": {"far": far_roc.round(5).tolist(), "tar": tar_roc.round(5).tolist()},
        "lab_reference": {"threshold": 0.7, **dict(zip(("far", "frr"), calibration.rates(dists["lab"], same, 0.7)))},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(f"\nApp pipeline: {best}, threshold {out['threshold']}. Saved {args.out}")


if __name__ == "__main__":
    main()
