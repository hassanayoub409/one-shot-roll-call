"""Optional: fine-tunes the last block of FaceNet with the triplet loss on your own faces.

Why: the pretrained network learned from celebrities in 2017. Fine-tuning on faces that look like your users
(age group, camera, lighting) can tighten same-person distances. Not needed to run the app.

Data: one folder per person, each with 2+ face photos (whole photos are fine; faces are detected and aligned):
    data/
      Ayesha_Khan/1.jpg, 2.jpg, ...
      Bilal_Ahmed/...
Only use photos of people who agreed. A share of the people (not photos) is held out to measure whether
verification on *new* people improved; the result is printed before and after.

  python scripts/finetune_triplet.py --data data/ --epochs 10
  python scripts/finetune_triplet.py --fake-data --epochs 1 --out /tmp/ft.h5   # quick check, meaningless numbers

Training follows the FaceNet paper: batches of P people x K photos, online semi-hard triplet mining, unit-length
encodings, margin 0.2. Everything before the last Inception-ResNet block is frozen. To use the result in the app:
    ROLLCALL_WEIGHTS=models/facenet_finetuned.h5 streamlit run app.py
(the LFW calibration should then be re-run with the same variable set).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rollcall import calibration  # noqa: E402
from rollcall.faces import largest_face, load_rgb  # noqa: E402
from rollcall.facenet import embed, load_facenet, save_h5_weights, standardize  # noqa: E402
from rollcall.losses import batch_semihard_triplet_loss  # noqa: E402
from rollcall.models import ensure_models  # noqa: E402
from rollcall.paths import FACENET_PATH, MODELS_DIR  # noqa: E402

TRAINABLE_PREFIXES = ("Block8_6", "Bottleneck")


def load_folder(root):
    crops, labels, names = [], [], []
    for person in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        faces = []
        for img in sorted(person.glob("*")):
            if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            face = largest_face(load_rgb(img, max_side=2000))
            if face is not None:
                faces.append(face.crop)
        if len(faces) >= 2:
            names.append(person.name)
            crops += faces
            labels += [len(names) - 1] * len(faces)
    return np.array(crops), np.array(labels), names


def fake_data(n_people=12, per_person=4, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (n_people, 160, 160, 3))
    crops = np.clip(base.repeat(per_person, 0) + rng.normal(0, 25, (n_people * per_person, 160, 160, 3)), 0, 255)
    return crops.astype(np.uint8), np.arange(n_people).repeat(per_person), [f"p{i}" for i in range(n_people)]


def pair_accuracy(model, crops, labels):
    """Verification accuracy on all same-person pairs and as many different-person pairs."""
    enc = embed(model, crops)
    d = np.linalg.norm(enc[:, None] - enc[None], axis=-1)
    iu = np.triu_indices(len(labels), 1)
    same = (labels[:, None] == labels[None])[iu]
    dist = d[iu]
    rng = np.random.default_rng(0)
    neg = rng.choice(np.flatnonzero(~same), min(same.sum(), (~same).sum()), replace=False)
    keep = np.concatenate([np.flatnonzero(same), neg])
    return calibration.kfold_accuracy(dist[keep], same[keep], np.arange(len(keep)) % 5)[0]


def batches(labels, people_per_batch, per_person, rng):
    by_person = {p: np.flatnonzero(labels == p) for p in np.unique(labels)}
    people = list(by_person)
    while True:
        chosen = rng.choice(people, min(people_per_batch, len(people)), replace=False)
        yield np.concatenate([rng.choice(by_person[p], per_person, replace=len(by_person[p]) < per_person)
                              for p in chosen])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--fake-data", action="store_true")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps", type=int, default=100, help="batches per epoch")
    ap.add_argument("--people", type=int, default=16, help="people per batch")
    ap.add_argument("--per-person", type=int, default=4, help="photos per person per batch")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--holdout", type=float, default=0.2, help="share of people kept for evaluation")
    ap.add_argument("--out", type=Path, default=MODELS_DIR / "facenet_finetuned.h5")
    args = ap.parse_args()
    if not args.fake_data and args.data is None:
        ap.error("give --data or --fake-data")

    crops, labels, names = fake_data() if args.fake_data else load_folder(args.data)
    print(f"{len(crops)} faces of {len(names)} people")
    rng = np.random.default_rng(0)
    people = rng.permutation(len(names))
    n_test = max(2, int(len(names) * args.holdout))
    test_people = set(people[:n_test].tolist())
    is_test = np.array([lbl in test_people for lbl in labels])

    ensure_models()
    model = load_facenet(FACENET_PATH)
    for layer in model.layers:
        layer.trainable = layer.name.startswith(TRAINABLE_PREFIXES)
    print(f"Held-out people accuracy before: {pair_accuracy(model, crops[is_test], labels[is_test]):.2%}")

    opt = tf.keras.optimizers.Adam(args.lr)

    @tf.function
    def step(x, y):
        with tf.GradientTape() as tape:
            enc = tf.math.l2_normalize(model(x, training=False), axis=-1)  # BN statistics stay frozen
            loss = batch_semihard_triplet_loss(y, enc, alpha=0.2)
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    train_x, train_y = crops[~is_test], labels[~is_test]
    gen = batches(train_y, args.people, args.per_person, rng)
    for epoch in range(args.epochs):
        losses = []
        for _ in range(args.steps):
            idx = next(gen)
            x = standardize(train_x[idx][:, :, ::-1] if rng.random() < 0.5 else train_x[idx])  # random flip
            losses.append(float(step(tf.constant(x), tf.constant(train_y[idx]))))
        print(f"epoch {epoch + 1}/{args.epochs}  triplet loss {np.mean(losses):.4f}")

    print(f"Held-out people accuracy after:  {pair_accuracy(model, crops[is_test], labels[is_test]):.2%}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_h5_weights(model, args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
