"""The unit tests from the course lab's triplet_loss exercise."""
import numpy as np
import tensorflow as tf

from rollcall.losses import batch_semihard_triplet_loss, triplet_loss


def test_lab_unit_tests():
    y_true = (None, None, None)
    assert triplet_loss(y_true, ([[1., 1.]], [[1., 1.]], [[1., 1.]]), 5) == 5
    assert triplet_loss(y_true, ([[1., 1.]], [[1., 1.]], [[0., 0.]]), 3) == 1.
    assert triplet_loss(y_true, ([[1., 1.]], [[0., 0.]], [[1., 1.]]), 0) == 2.
    assert triplet_loss(y_true, ([[0., 0.]], [[0., 0.]], [[0., 0.]]), -2) == 0
    assert triplet_loss(y_true, ([[1., 0.], [1., 0.]], [[1., 0.], [1., 0.]], [[0., 1.], [0., 1.]]), 3) == 2.
    assert triplet_loss(y_true, ([[1., 1.], [2., 0.]], [[0., 3.], [1., 1.]], [[1., 0.], [0., 1.]]), 1) == 5


def test_semihard_loss_is_zero_for_well_separated_classes():
    emb = tf.constant([[1., 0.], [0.99, 0.01], [0., 1.], [0.01, 0.99]])
    labels = tf.constant([0, 0, 1, 1])
    assert float(batch_semihard_triplet_loss(labels, emb, alpha=0.2)) == 0.0
    mixed = tf.constant([[1., 0.], [0., 1.], [0.99, 0.01], [0.01, 0.99]])
    assert float(batch_semihard_triplet_loss(labels, mixed, alpha=0.2)) > 0.0
    assert np.isfinite(float(batch_semihard_triplet_loss(tf.constant([0, 1]), mixed[:2])))
