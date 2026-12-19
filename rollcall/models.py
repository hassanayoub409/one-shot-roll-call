"""Downloading and checking the pretrained model files."""
import hashlib
import urllib.request

from .paths import PRETRAINED_PATH, FACENET_SHA256, FACENET_URL, YUNET_PATH, YUNET_SHA256, YUNET_URL

FILES = [(PRETRAINED_PATH, FACENET_URL, FACENET_SHA256), (YUNET_PATH, YUNET_URL, YUNET_SHA256)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def missing():
    return [(p, u, s) for p, u, s in FILES if not p.exists()]


def ensure_models(progress=None):
    """Downloads any missing model file and verifies its checksum. progress(fraction, filename) is optional."""
    for path, url, expected in missing():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")

        def hook(blocks, block_size, total, name=path.name):
            if progress and total > 0:
                progress(min(1.0, blocks * block_size / total), name)

        urllib.request.urlretrieve(url, tmp, reporthook=hook)
        got = sha256(tmp)
        if got != expected:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Checksum mismatch for {path.name}: expected {expected}, got {got}")
        tmp.rename(path)
