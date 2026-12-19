"""FaceNet (Inception-ResNet-v1) that maps a 160x160 face crop to a 128-number encoding.

The architecture follows Szegedy et al. (2016) as used by FaceNet (Schroff et al., 2015). Layer names match the
public Keras conversion of David Sandberg's `20170512-110547` checkpoint, so its weights load by name.
The model is written out here (instead of loading a saved Keras model) because saved models with Lambda layers
store Python bytecode and do not load across Python/Keras versions.
"""
import h5py
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

IMAGE_SIZE = 160
EMBEDDING_SIZE = 128


class ScaleSum(layers.Layer):
    """Residual connection of an Inception-ResNet block: shortcut + scale * residual."""

    def __init__(self, scale, **kwargs):
        super().__init__(**kwargs)
        self.scale = scale

    def call(self, inputs):
        shortcut, residual = inputs
        return shortcut + self.scale * residual

    def get_config(self):
        return {**super().get_config(), "scale": self.scale}


def conv_bn(x, filters, kernel, strides=1, padding="same", activation=True, *, name):
    x = layers.Conv2D(filters, kernel, strides=strides, padding=padding, use_bias=False, name=name)(x)
    x = layers.BatchNormalization(axis=3, momentum=0.995, epsilon=0.001, scale=False, name=name + "_BatchNorm")(x)
    if activation:
        x = layers.Activation("relu", name=name + "_Activation")(x)
    return x


def inception_resnet_block(x, scale, block_type, block_idx, activation=True):
    """Block35 (35x35 grid), Block17 (17x17) or Block8 (8x8) in the paper's naming; smaller here (160px input)."""
    prefix = f"{block_type}_{block_idx}"
    p = lambda name: f"{prefix}_{name}"
    if block_type == "Block35":
        b0 = conv_bn(x, 32, 1, name=p("Branch_0_Conv2d_1x1"))
        b1 = conv_bn(x, 32, 1, name=p("Branch_1_Conv2d_0a_1x1"))
        b1 = conv_bn(b1, 32, 3, name=p("Branch_1_Conv2d_0b_3x3"))
        b2 = conv_bn(x, 32, 1, name=p("Branch_2_Conv2d_0a_1x1"))
        b2 = conv_bn(b2, 32, 3, name=p("Branch_2_Conv2d_0b_3x3"))
        b2 = conv_bn(b2, 32, 3, name=p("Branch_2_Conv2d_0c_3x3"))
        branches = [b0, b1, b2]
    elif block_type == "Block17":
        b0 = conv_bn(x, 128, 1, name=p("Branch_0_Conv2d_1x1"))
        b1 = conv_bn(x, 128, 1, name=p("Branch_1_Conv2d_0a_1x1"))
        b1 = conv_bn(b1, 128, (1, 7), name=p("Branch_1_Conv2d_0b_1x7"))
        b1 = conv_bn(b1, 128, (7, 1), name=p("Branch_1_Conv2d_0c_7x1"))
        branches = [b0, b1]
    else:  # Block8
        b0 = conv_bn(x, 192, 1, name=p("Branch_0_Conv2d_1x1"))
        b1 = conv_bn(x, 192, 1, name=p("Branch_1_Conv2d_0a_1x1"))
        b1 = conv_bn(b1, 192, (1, 3), name=p("Branch_1_Conv2d_0b_1x3"))
        b1 = conv_bn(b1, 192, (3, 1), name=p("Branch_1_Conv2d_0c_3x1"))
        branches = [b0, b1]
    mixed = layers.Concatenate(axis=3, name=p("Concatenate"))(branches)
    up = layers.Conv2D(x.shape[-1], 1, padding="same", use_bias=True, name=p("Conv2d_1x1"))(mixed)
    x = ScaleSum(scale, name=p("ScaleSum"))([x, up])
    if activation:
        x = layers.Activation("relu", name=p("Activation"))(x)
    return x


def build_facenet():
    """Returns the Keras model: (m, 160, 160, 3) standardized face crops -> (m, 128) encodings (not normalized)."""
    inputs = layers.Input((IMAGE_SIZE, IMAGE_SIZE, 3), name="input_1")
    x = conv_bn(inputs, 32, 3, strides=2, padding="valid", name="Conv2d_1a_3x3")
    x = conv_bn(x, 32, 3, padding="valid", name="Conv2d_2a_3x3")
    x = conv_bn(x, 64, 3, name="Conv2d_2b_3x3")
    x = layers.MaxPooling2D(3, strides=2, name="MaxPool_3a_3x3")(x)
    x = conv_bn(x, 80, 1, padding="valid", name="Conv2d_3b_1x1")
    x = conv_bn(x, 192, 3, padding="valid", name="Conv2d_4a_3x3")
    x = conv_bn(x, 256, 3, strides=2, padding="valid", name="Conv2d_4b_3x3")

    for i in range(1, 6):
        x = inception_resnet_block(x, 0.17, "Block35", i)

    # Reduction-A
    b0 = conv_bn(x, 384, 3, strides=2, padding="valid", name="Mixed_6a_Branch_0_Conv2d_1a_3x3")
    b1 = conv_bn(x, 192, 1, name="Mixed_6a_Branch_1_Conv2d_0a_1x1")
    b1 = conv_bn(b1, 192, 3, name="Mixed_6a_Branch_1_Conv2d_0b_3x3")
    b1 = conv_bn(b1, 256, 3, strides=2, padding="valid", name="Mixed_6a_Branch_1_Conv2d_1a_3x3")
    b2 = layers.MaxPooling2D(3, strides=2, name="Mixed_6a_Branch_2_MaxPool_1a_3x3")(x)
    x = layers.Concatenate(axis=3, name="Mixed_6a")([b0, b1, b2])

    for i in range(1, 11):
        x = inception_resnet_block(x, 0.1, "Block17", i)

    # Reduction-B
    b0 = conv_bn(x, 256, 1, name="Mixed_7a_Branch_0_Conv2d_0a_1x1")
    b0 = conv_bn(b0, 384, 3, strides=2, padding="valid", name="Mixed_7a_Branch_0_Conv2d_1a_3x3")
    b1 = conv_bn(x, 256, 1, name="Mixed_7a_Branch_1_Conv2d_0a_1x1")
    b1 = conv_bn(b1, 256, 3, strides=2, padding="valid", name="Mixed_7a_Branch_1_Conv2d_1a_3x3")
    b2 = conv_bn(x, 256, 1, name="Mixed_7a_Branch_2_Conv2d_0a_1x1")
    b2 = conv_bn(b2, 256, 3, name="Mixed_7a_Branch_2_Conv2d_0b_3x3")
    b2 = conv_bn(b2, 256, 3, strides=2, padding="valid", name="Mixed_7a_Branch_2_Conv2d_1a_3x3")
    b3 = layers.MaxPooling2D(3, strides=2, name="Mixed_7a_Branch_3_MaxPool_1a_3x3")(x)
    x = layers.Concatenate(axis=3, name="Mixed_7a")([b0, b1, b2, b3])

    for i in range(1, 6):
        x = inception_resnet_block(x, 0.2, "Block8", i)
    x = inception_resnet_block(x, 1.0, "Block8", 6, activation=False)

    x = layers.GlobalAveragePooling2D(name="AvgPool")(x)
    x = layers.Dropout(0.2, name="Dropout")(x)
    x = layers.Dense(EMBEDDING_SIZE, use_bias=False, name="Bottleneck")(x)
    x = layers.BatchNormalization(momentum=0.995, epsilon=0.001, scale=False, name="Bottleneck_BatchNorm")(x)
    return tf.keras.Model(inputs, x, name="inception_resnet_v1")


def load_h5_weights(model, path):
    """Loads Keras-2 style HDF5 weights by layer name (works on Keras 2 and Keras 3)."""
    with h5py.File(path, "r") as f:
        group = f["model_weights"] if "model_weights" in f else f
        loaded = 0
        for layer in model.layers:
            if not layer.weights:
                continue
            g = group[layer.name]
            names = [n.decode() if isinstance(n, bytes) else n for n in g.attrs["weight_names"]]
            layer.set_weights([np.asarray(g[n]) for n in names])
            loaded += 1
    return loaded


def save_h5_weights(model, path):
    """Writes weights in the same by-name HDF5 layout that load_h5_weights reads."""
    with h5py.File(path, "w") as f:
        for layer in model.layers:
            if not layer.weights:
                continue
            g = f.create_group(layer.name)
            names = [f"{layer.name}/{w.name.split('/')[-1]}_{i}" for i, w in enumerate(layer.weights)]
            g.attrs["weight_names"] = np.array([n.encode() for n in names])
            for n, w in zip(names, layer.get_weights()):
                g.create_dataset(n, data=w)


def load_facenet(path):
    model = build_facenet()
    load_h5_weights(model, path)
    return model


def standardize(faces, mode="prewhiten"):
    """Scales uint8 face crops (m, 160, 160, 3) to the network's input range.

    prewhiten: per-image zero mean and unit variance, the preprocessing this checkpoint was trained with.
    divide255: pixels / 255, the preprocessing used in the course lab.
    """
    x = np.asarray(faces, dtype=np.float32)
    if mode == "divide255":
        return x / 255.0
    mean = x.mean(axis=(1, 2, 3), keepdims=True)
    std = np.maximum(x.std(axis=(1, 2, 3), keepdims=True), 1.0 / np.sqrt(x[0].size))
    return (x - mean) / std


def l2_normalize(v, axis=-1):
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), 1e-10)


def embed(model, faces, mode="prewhiten", batch_size=32):
    """uint8 face crops (m, 160, 160, 3) -> unit-length encodings (m, 128)."""
    faces = np.asarray(faces)
    if len(faces) == 0:
        return np.zeros((0, EMBEDDING_SIZE), np.float32)
    out = [model(standardize(faces[i:i + batch_size], mode), training=False).numpy()
           for i in range(0, len(faces), batch_size)]
    return l2_normalize(np.concatenate(out))
