"""The triplet loss (FaceNet, Schroff et al. 2015), as implemented in the course lab (Exercise 1)."""
import tensorflow as tf


def triplet_loss(y_true, y_pred, alpha=0.2):
    """Sum over triplets of max(||f(A) - f(P)||^2 - ||f(A) - f(N)||^2 + alpha, 0).

    y_true is unused (Keras losses require it); y_pred is (anchor, positive, negative), each (m, 128).
    """
    anchor, positive, negative = y_pred[0], y_pred[1], y_pred[2]
    pos_dist = tf.reduce_sum(tf.square(tf.subtract(anchor, positive)), axis=-1)
    neg_dist = tf.reduce_sum(tf.square(tf.subtract(anchor, negative)), axis=-1)
    basic_loss = tf.add(tf.subtract(pos_dist, neg_dist), alpha)
    loss = tf.reduce_sum(tf.maximum(basic_loss, 0.0))
    return loss


def batch_semihard_triplet_loss(labels, embeddings, alpha=0.2):
    """Triplet loss with online semi-hard mining inside a batch, as in the FaceNet paper.

    For each anchor-positive pair, the negative is the closest one that is still further away than the positive
    (semi-hard). If none exists, the furthest negative is used. Returns the mean over valid anchor-positive pairs.
    """
    labels = tf.reshape(labels, [-1])
    d = tf.reduce_sum(tf.square(embeddings[:, None, :] - embeddings[None, :, :]), axis=-1)  # squared distances
    same = tf.equal(labels[:, None], labels[None, :])
    eye = tf.eye(tf.shape(labels)[0], dtype=tf.bool)
    pos_mask = tf.logical_and(same, tf.logical_not(eye))
    neg_mask = tf.logical_not(same)

    d_ap = d[:, :, None]                       # (a, p, 1)
    d_an = d[:, None, :]                       # (a, 1, n)
    semihard = tf.logical_and(neg_mask[:, None, :], d_an > d_ap)
    big = tf.reduce_max(d) + 1.0
    hardest_semihard = tf.reduce_min(tf.where(semihard, d_an, big), axis=-1)      # (a, p)
    furthest_neg = tf.reduce_max(tf.where(neg_mask, d, 0.0), axis=-1, keepdims=True)
    chosen = tf.where(hardest_semihard < big, hardest_semihard, furthest_neg)
    losses = tf.maximum(d - chosen + alpha, 0.0)
    pos_mask = tf.cast(pos_mask, d.dtype)
    return tf.reduce_sum(losses * pos_mask) / tf.maximum(tf.reduce_sum(pos_mask), 1.0)
