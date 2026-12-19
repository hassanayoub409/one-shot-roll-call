"""Labeled Faces in the Wild (Huang et al., 2007): locating the files and reading the official pairs."""
from pathlib import Path


def download(data_home=None):
    """Downloads the raw (not funneled) LFW images and pairs.txt via scikit-learn and returns (image_dir, pairs)."""
    from sklearn.datasets import fetch_lfw_pairs, get_data_home

    # A tiny resize keeps memory low; only the download side effect is needed, the images are re-read below.
    fetch_lfw_pairs(subset="10_folds", funneled=False, resize=0.1, data_home=data_home)
    home = Path(get_data_home(data_home)) / "lfw_home"
    return home / "lfw", home / "pairs.txt"


def read_pairs(pairs_path, image_dir):
    """The 6,000 official test pairs in 10 folds. Returns a list of (path_a, path_b, same, fold)."""
    image_dir = Path(image_dir)
    lines = Path(pairs_path).read_text().strip().splitlines()
    n_folds, per_fold = (int(v) for v in lines[0].split())
    img = lambda name, idx: image_dir / name / f"{name}_{int(idx):04d}.jpg"
    out = []
    for i, line in enumerate(lines[1:]):
        parts = line.split()
        fold = i // (2 * per_fold)
        if len(parts) == 3:
            out.append((img(parts[0], parts[1]), img(parts[0], parts[2]), True, fold))
        else:
            out.append((img(parts[0], parts[1]), img(parts[2], parts[3]), False, fold))
    assert len(out) == n_folds * 2 * per_fold, "pairs.txt looks incomplete"
    return out


def people(image_dir):
    """name -> sorted list of image paths."""
    return {d.name: sorted(d.glob("*.jpg")) for d in sorted(Path(image_dir).iterdir()) if d.is_dir()}
