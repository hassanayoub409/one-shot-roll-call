"""Finding faces in a photo and cutting out the 160x160 crops the network expects.

Detection uses YuNet (OpenCV Zoo, MIT license), which also returns five landmarks (eyes, nose, mouth corners).
The eyes are used to rotate each face upright before cropping, so a tilted head looks the same as a straight one.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageOps

from .facenet import IMAGE_SIZE
from .paths import YUNET_PATH

MAX_DETECT_SIDE = 1600  # photos are scaled down to this for detection; crops are taken from the full image
DEFAULT_MARGIN = 0.2    # extra border around the detected box, as a fraction of the box size


@dataclass
class Face:
    box: tuple            # (x, y, w, h) in the original photo's pixels
    landmarks: np.ndarray  # (5, 2): two eyes, nose tip, two mouth corners
    score: float          # detector confidence
    crop: np.ndarray = field(repr=False)  # (160, 160, 3) uint8 RGB, aligned

    @property
    def size(self):
        """Face width in pixels in the original photo: small faces carry less detail."""
        return int(min(self.box[2], self.box[3]))

    @property
    def sharpness(self):
        gray = cv2.cvtColor(self.crop, cv2.COLOR_RGB2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def load_rgb(source, max_side=None):
    """Opens a path / file-like / PIL image, applies the EXIF rotation and returns an RGB uint8 array."""
    img = source if isinstance(source, Image.Image) else Image.open(source)
    img = ImageOps.exif_transpose(img).convert("RGB")
    if max_side and max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.LANCZOS)
    return np.asarray(img)


_detectors = {}


def _detector(score_threshold):
    key = round(score_threshold, 3)
    if key not in _detectors:
        _detectors[key] = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (320, 320), score_threshold, 0.3, 5000)
    return _detectors[key]


def detect(rgb, score_threshold=0.75):
    """Returns an (n, 15) array: x, y, w, h, 5 landmark (x, y) pairs, score; in the input's pixel coordinates."""
    h, w = rgb.shape[:2]
    scale = min(1.0, MAX_DETECT_SIDE / max(h, w))
    small = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    det = _detector(score_threshold)
    det.setInputSize((small.shape[1], small.shape[0]))
    _, found = det.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    if found is None:
        return np.zeros((0, 15), np.float32)
    found = found.copy()
    found[:, :14] /= scale
    return found[np.argsort(found[:, 0])]  # left to right


def align_crop(rgb, box, landmarks, margin=DEFAULT_MARGIN, size=IMAGE_SIZE, rotate=True):
    """Rotates the face so the eyes are level and cuts a square crop around it, resized to size x size."""
    x, y, w, h = box
    eyes = landmarks[:2][np.argsort(landmarks[:2, 0])]
    angle = np.degrees(np.arctan2(eyes[1, 1] - eyes[0, 1], eyes[1, 0] - eyes[0, 0])) if rotate else 0.0
    cx, cy = x + w / 2, y + h / 2
    side = max(w, h) * (1 + margin)
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    M[:, 2] += [side / 2 - cx, side / 2 - cy]  # move the face centre to the middle of the crop
    out = max(1, int(round(side)))
    crop = cv2.warpAffine(rgb, M, (out, out), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    interp = cv2.INTER_AREA if out > size else cv2.INTER_CUBIC
    return cv2.resize(crop, (size, size), interpolation=interp)


def find_faces(rgb, margin=DEFAULT_MARGIN, score_threshold=0.75, rotate=True):
    """All faces in a photo, left to right, each with its aligned crop."""
    faces = []
    for row in detect(rgb, score_threshold):
        box = tuple(float(v) for v in row[:4])
        lm = row[4:14].reshape(5, 2)
        faces.append(Face(box, lm, float(row[14]), align_crop(rgb, box, lm, margin, rotate=rotate)))
    return faces


def largest_face(rgb, **kwargs):
    """The biggest face in the photo (the person who is posing), or None."""
    faces = find_faces(rgb, **kwargs)
    return max(faces, key=lambda f: f.box[2] * f.box[3]) if faces else None


def whole_image(rgb, size=IMAGE_SIZE):
    """The course lab's approach: no detection, just resize the whole picture."""
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
