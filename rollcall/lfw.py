"""Labeled Faces in the Wild (Huang et al., 2007): downloading, and reading the official pairs."""
import tarfile
from pathlib import Path

from .models import download as download_file, sha256

# The official files with their official SHA-256 checksums (the ones scikit-learn uses). The figshare copy is tried
# first; it often refuses scripted downloads (HTTP 403), so a byte-identical Hugging Face mirror is the fallback.
# The checksum is verified whichever source answers.
FILES = {
    "lfw.tgz": ("055f7d9c632d7370e6fb4afc7468d40f970c34a80d4c6f50ffec63f5a8d536c0",
                ["https://ndownloader.figshare.com/files/5976018",
                 "https://huggingface.co/datasets/DerrickUnleashed/LFW/resolve/main/lfw.tgz"]),
    "pairs.txt": ("ea42330c62c92989f9d7c03237ed5d591365e89b3e649747777b70e692dc1592",
                  ["https://ndownloader.figshare.com/files/5976006",
                   "https://huggingface.co/datasets/DerrickUnleashed/LFW/resolve/main/pairs.txt"]),
}
DEFAULT_HOME = Path.home() / ".cache" / "lfw"


def fetch(name, home):
    """Downloads one official file into home (if not already there) and verifies its checksum."""
    expected, urls = FILES[name]
    path = home / name
    if path.exists() and sha256(path) == expected:
        return path
    errors = []
    for url in urls:
        tmp = path.with_suffix(path.suffix + ".part")
        try:
            print(f"Downloading {name} from {url.split('/')[2]}...")
            download_file(url, tmp)
        except OSError as e:
            errors.append(f"{url}: {e}")
            continue
        if sha256(tmp) == expected:
            tmp.rename(path)
            return path
        tmp.unlink(missing_ok=True)
        errors.append(f"{url}: checksum mismatch")
    raise RuntimeError(f"Could not download {name}:\n  " + "\n  ".join(errors))


def download(home=DEFAULT_HOME):
    """Downloads the raw (not funneled) LFW images (about 180 MB) and pairs.txt; returns (image_dir, pairs_path)."""
    home = Path(home)
    home.mkdir(parents=True, exist_ok=True)
    pairs = fetch("pairs.txt", home)
    image_dir = home / "lfw"
    if not image_dir.is_dir():
        archive = fetch("lfw.tgz", home)
        print("Extracting...")
        with tarfile.open(archive) as tar:
            if hasattr(tarfile, "data_filter"):  # safe extraction (Python 3.10.12+, 3.11.4+, 3.12+)
                tar.extractall(home, filter="data")
            else:
                tar.extractall(home)
    return image_dir, pairs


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
