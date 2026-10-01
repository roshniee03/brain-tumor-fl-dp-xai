"""
augmentation.py

Preprocessing (Sec 3.4) + augmentation (Table 3.4) pipeline using tf.data.
Augmentation is applied to the TRAINING split only.
"""

import tensorflow as tf

IMG_SIZE = 224
IMAGENET_MEAN = tf.constant([0.485, 0.456, 0.406])
IMAGENET_STD = tf.constant([0.229, 0.224, 0.225])
AUTOTUNE = tf.data.AUTOTUNE


def load_and_preprocess(path, label):
    """Sec 3.4: load, convert RGB, resize 224x224 bilinear, ImageNet normalize."""
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE], method="bilinear")
    img = img / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    return img, label


def augment(img, label):
    """Table 3.4 augmentation techniques, training split only."""
    # Random horizontal flip, p=0.5
    img = tf.image.random_flip_left_right(img)

    # Random vertical flip, p=0.3
    if tf.random.uniform([]) < 0.3:
        img = tf.image.flip_up_down(img)

    # Random rotation, +/-30 degrees
    angle = tf.random.uniform([], minval=-30, maxval=30) * (3.14159265 / 180.0)
    img = tf_rotate(img, angle)

    # Random zoom, 0-20%
    zoom_factor = tf.random.uniform([], minval=0.8, maxval=1.0)
    img = tf_zoom(img, zoom_factor)

    # Brightness jitter, +/-20%
    img = tf.image.random_brightness(img, max_delta=0.2)

    # Contrast jitter, +/-20%
    img = tf.image.random_contrast(img, lower=0.8, upper=1.2)

    # Cutout / random erasing, 10% of image area
    img = random_cutout(img, area_fraction=0.10)

    img = tf.clip_by_value(img, -3.0, 3.0)  # keep normalized range sane after jitter
    return img, label


def tf_rotate(img, angle_rad):
    # Lightweight rotation without extra deps: use image.rot90 as coarse fallback
    # is not angle-accurate; for true arbitrary-angle rotation use tensorflow-addons
    # or scipy in the actual training notebook. Placeholder uses a simple affine
    # via tf.raw_ops for environments without tfa.
    cos_a = tf.cos(angle_rad)
    sin_a = tf.sin(angle_rad)
    h, w = IMG_SIZE, IMG_SIZE
    transform = [cos_a, -sin_a, (1 - cos_a) * (w / 2) + sin_a * (h / 2),
                 sin_a, cos_a, (1 - cos_a) * (h / 2) - sin_a * (w / 2),
                 0.0, 0.0]
    img = tf.expand_dims(img, 0)
    img = tf.raw_ops.ImageProjectiveTransformV3(
        images=img, transforms=[transform], output_shape=[h, w],
        interpolation="BILINEAR", fill_mode="REFLECT", fill_value=0.0
    )
    return tf.squeeze(img, 0)


def tf_zoom(img, zoom_factor):
    h, w = IMG_SIZE, IMG_SIZE
    new_h, new_w = tf.cast(h * zoom_factor, tf.int32), tf.cast(w * zoom_factor, tf.int32)
    img = tf.image.resize(img, [new_h, new_w])
    img = tf.image.resize_with_crop_or_pad(img, h, w)
    return img


def random_cutout(img, area_fraction=0.10):
    h, w = IMG_SIZE, IMG_SIZE
    cut_h = tf.cast(tf.sqrt(area_fraction) * h, tf.int32)
    cut_w = tf.cast(tf.sqrt(area_fraction) * w, tf.int32)
    y = tf.random.uniform([], 0, h - cut_h, dtype=tf.int32)
    x = tf.random.uniform([], 0, w - cut_w, dtype=tf.int32)
    mask = tf.pad(
        tf.zeros((cut_h, cut_w, 3)),
        [[y, h - cut_h - y], [x, w - cut_w - x], [0, 0]],
        constant_values=1.0,
    )
    return img * mask


def build_dataset(file_paths, labels, batch_size=32, training=True, shuffle_buffer=1000):
    ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))
    if training:
        ds = ds.shuffle(shuffle_buffer, reshuffle_each_iteration=True)
    ds = ds.map(load_and_preprocess, num_parallel_calls=AUTOTUNE)
    if training:
        ds = ds.map(augment, num_parallel_calls=AUTOTUNE)
    # drop_remainder=True: without this, the LAST batch of every epoch can be
    # a different (smaller) size than the rest, and since DPSGDTrainer's
    # per-chunk gradient computation is wrapped in @tf.function, every new
    # batch/chunk shape forces an expensive graph recompile. Dropping the
    # remainder keeps every batch (and therefore every microbatch chunk)
    # the same shape, so the graph traces once and reuses it for the rest
    # of training - this was causing severe retracing slowdown in practice.
    ds = ds.batch(batch_size, drop_remainder=True).prefetch(AUTOTUNE)
    return ds


if __name__ == "__main__":
    # Sanity check on synthetic in-memory data (no real files needed)
    import numpy as np
    import tempfile, os
    from PIL import Image

    tmpdir = tempfile.mkdtemp()
    paths, labels = [], []
    for i in range(4):
        arr = (np.random.rand(256, 256, 3) * 255).astype("uint8")
        p = os.path.join(tmpdir, f"img_{i}.jpg")
        Image.fromarray(arr).save(p)
        paths.append(p)
        labels.append(i % 4)

    ds = build_dataset(paths, labels, batch_size=2, training=True)
    for imgs, lbls in ds.take(1):
        print("Batch image shape:", imgs.shape)
        print("Batch label shape:", lbls.shape)
        print("Pixel value range after normalize+augment:",
              float(tf.reduce_min(imgs)), "to", float(tf.reduce_max(imgs)))
    print("OK - augmentation pipeline runs end to end")
