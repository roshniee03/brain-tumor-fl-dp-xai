"""Ablation baselines: same backbone/trainable layers as HybridNeuro, minus components."""
import tensorflow as tf
from tensorflow.keras import layers, models
from model import cbam_block, IMG_SIZE, NUM_CLASSES


def _backbone(img_size, freeze_backbone):
    inputs = layers.Input(shape=(img_size, img_size, 3), name="mri_input")
    backbone = tf.keras.applications.ResNet50(
        include_top=False, weights="imagenet", input_tensor=inputs)
    if freeze_backbone:
        for layer in backbone.layers:
            layer.trainable = False
        for layer in backbone.layers:
            if layer.name.startswith(("conv5_block1", "conv5_block2", "conv5_block3")):
                layer.trainable = True
                if isinstance(layer, tf.keras.layers.BatchNormalization):
                    layer.trainable = False
    return inputs, backbone


def build_resnet50_baseline(img_size=IMG_SIZE, num_classes=NUM_CLASSES,
                            dropout_rate=0.5, freeze_backbone=True):
    inputs, backbone = _backbone(img_size, freeze_backbone)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(backbone.output)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    out = layers.Dense(num_classes, activation="softmax", name="classification_head")(x)
    return models.Model(inputs, out, name="ResNet50Baseline")


def build_resnet50_cbam_baseline(img_size=IMG_SIZE, num_classes=NUM_CLASSES,
                                 dropout_rate=0.5, freeze_backbone=True):
    inputs, backbone = _backbone(img_size, freeze_backbone)
    refined = cbam_block(backbone.output, ratio=8, kernel_size=7, name="cbam")
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(refined)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    out = layers.Dense(num_classes, activation="softmax", name="classification_head")(x)
    return models.Model(inputs, out, name="ResNet50CBAMBaseline")
