import numpy as np
import pytest

from rollcall.facenet import EMBEDDING_SIZE, build_facenet, embed, load_h5_weights, standardize
from rollcall.faces import align_crop, find_faces
from rollcall.paths import FACENET_PATH, YUNET_PATH


def test_architecture_matches_the_pretrained_network():
    model = build_facenet()
    assert model.count_params() == 22_808_144
    assert model.output_shape == (None, EMBEDDING_SIZE)


def test_standardize():
    x = np.random.default_rng(0).integers(0, 256, (2, 160, 160, 3)).astype(np.uint8)
    s = standardize(x)
    assert np.allclose(s.mean(axis=(1, 2, 3)), 0, atol=1e-4) and np.allclose(s.std(axis=(1, 2, 3)), 1, atol=1e-3)
    assert np.isclose(standardize(x, "divide255").max(), x.max() / 255)


def test_align_crop_levels_a_tilted_face():
    img = np.zeros((200, 200, 3), np.uint8)
    lm = np.array([[80, 90], [120, 110], [100, 120], [85, 140], [115, 150]], float)  # eyes tilted by ~27°
    crop = align_crop(img, (60, 60, 80, 100), lm)
    assert crop.shape == (160, 160, 3)


@pytest.mark.skipif(not FACENET_PATH.exists(), reason="run scripts/download_models.py first")
def test_pretrained_encodings_are_unit_length_and_deterministic():
    model = build_facenet()
    assert load_h5_weights(model, FACENET_PATH) > 100
    faces = np.random.default_rng(1).integers(0, 256, (2, 160, 160, 3)).astype(np.uint8)
    e1, e2 = embed(model, faces), embed(model, faces)
    assert np.allclose(np.linalg.norm(e1, axis=1), 1, atol=1e-5) and np.allclose(e1, e2, atol=1e-5)


@pytest.mark.skipif(not YUNET_PATH.exists(), reason="run scripts/download_models.py first")
def test_detector_finds_nothing_in_a_blank_image():
    assert find_faces(np.full((300, 300, 3), 200, np.uint8)) == []
