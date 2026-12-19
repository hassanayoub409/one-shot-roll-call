"""Downloading and checking the pretrained model files."""
import hashlib
import ssl
import urllib.request

from .paths import PRETRAINED_PATH, FACENET_SHA256, FACENET_URL, YUNET_PATH, YUNET_SHA256, YUNET_URL

FILES = [(PRETRAINED_PATH, FACENET_URL, FACENET_SHA256), (YUNET_PATH, YUNET_URL, YUNET_SHA256)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ssl_context():
    # certifi's CA bundle (installed with Streamlit) also works where Python has no system certificates,
    # e.g. python.org builds on macOS before "Install Certificates.command" was run.
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def download(url, dest, progress=None):
    """Streams url to dest. progress(fraction) is called while downloading when the size is known."""
    with urllib.request.urlopen(url, context=_ssl_context(), timeout=60) as r, open(dest, "wb") as f:
        total, done = int(r.headers.get("Content-Length") or 0), 0
        for chunk in iter(lambda: r.read(1 << 20), b""):
            f.write(chunk)
            done += len(chunk)
            if progress and total:
                progress(min(1.0, done / total))


def missing():
    return [(p, u, s) for p, u, s in FILES if not p.exists()]


def ensure_models(progress=None):
    """Downloads any missing model file and verifies its checksum. progress(fraction, filename) is optional."""
    for path, url, expected in missing():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        download(url, tmp, (lambda f, name=path.name: progress(f, name)) if progress else None)
        got = sha256(tmp)
        if got != expected:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Checksum mismatch for {path.name}: expected {expected}, got {got}")
        tmp.rename(path)
