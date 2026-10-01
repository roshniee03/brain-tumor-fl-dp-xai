"""
model.py

HybridNeuro architecture (Thesis Section 3.6):
    Input MRI -> ResNet50 backbone -> CBAM attention -> Transformer encoder
    -> Global Average Pooling -> Dropout -> Softmax (4 classes)
"""

import tensorflow as tf
from tensorflow.keras import layers, models

IMG_SIZE = 224
NUM_CLASSES = 4
CLASS_NAMES = ["glioma", "meningioma", "pituitary", "notumor"]


# ---------------------------------------------------------------------------
# CBAM: Convolutional Block Attention Module (Sec 3.6.2, Eq 3.3 / 3.4)
# ---------------------------------------------------------------------------

def channel_attention(input_feature, ratio=8):
    channel = input_feature.shape[-1]
    shared_dense_one = layers.Dense(channel // ratio, activation="relu",
                                     kernel_initializer="he_normal", use_bias=True)
    shared_dense_two = layers.Dense(channel, kernel_initializer="he_normal", use_bias=True)

    avg_pool = layers.GlobalAveragePooling2D()(input_feature)
    avg_pool = layers.Reshape((1, 1, channel))(avg_pool)
    avg_pool = shared_dense_one(avg_pool)
    avg_pool = shared_dense_two(avg_pool)

    max_pool = layers.GlobalMaxPooling2D()(input_feature)
    max_pool = layers.Reshape((1, 1, channel))(max_pool)
    max_pool = shared_dense_one(max_pool)
    max_pool = shared_dense_two(max_pool)

    feature = layers.Add()([avg_pool, max_pool])
    feature = layers.Activation("sigmoid")(feature)
    return layers.Multiply()([input_feature, feature])


def spatial_attention(input_feature, kernel_size=7):
    avg_pool = layers.Lambda(lambda x: tf.reduce_mean(x, axis=-1, keepdims=True))(input_feature)
    max_pool = layers.Lambda(lambda x: tf.reduce_max(x, axis=-1, keepdims=True))(input_feature)
    concat = layers.Concatenate(axis=-1)([avg_pool, max_pool])
    feature = layers.Conv2D(1, kernel_size=kernel_size, strides=1, padding="same",
                             activation="sigmoid", kernel_initializer="he_normal",
                             use_bias=False)(concat)
    return layers.Multiply()([input_feature, feature])


def cbam_block(input_feature, ratio=8, kernel_size=7, name="cbam"):
    x = channel_attention(input_feature, ratio=ratio)
    x = spatial_attention(x, kernel_size=kernel_size)
    return layers.Activation("linear", name=name)(x)


# ---------------------------------------------------------------------------
# Transformer encoder block (Sec 3.6.1, Eq 3.1 / 3.2)
# ---------------------------------------------------------------------------

def transformer_encoder_block(x, num_heads=8, key_dim=64, ff_dim=512, dropout=0.1, name="te"):
    attn_output = layers.MultiHeadAttention(
        num_heads=num_heads, key_dim=key_dim, dropout=dropout, name=f"{name}_mhsa"
    )(x, x)
    x1 = layers.Add(name=f"{name}_add1")([x, attn_output])
    x1 = layers.LayerNormalization(epsilon=1e-6, name=f"{name}_ln1")(x1)

    ffn = layers.Dense(ff_dim, activation="relu", name=f"{name}_ffn1")(x1)
    ffn = layers.Dropout(dropout, name=f"{name}_ffn_drop")(ffn)
    ffn = layers.Dense(x.shape[-1], name=f"{name}_ffn2")(ffn)

    x2 = layers.Add(name=f"{name}_add2")([x1, ffn])
    x2 = layers.LayerNormalization(epsilon=1e-6, name=f"{name}_ln2")(x2)
    return x2


# ---------------------------------------------------------------------------
# Full HybridNeuro model
# ---------------------------------------------------------------------------

def build_hybridneuro(
    img_size=IMG_SIZE,
    num_classes=NUM_CLASSES,
    num_transformer_blocks=2,
    num_heads=4,
    ff_dim=512,
    dropout_rate=0.5,
    freeze_backbone=True,
    embed_dim=128,
):
    inputs = layers.Input(shape=(img_size, img_size, 3), name="mri_input")

    # --- ResNet50 backbone (ImageNet pretrained, FC removed) ---
    backbone = tf.keras.applications.ResNet50(
        include_top=False, weights="imagenet", input_tensor=inputs
    )
    if freeze_backbone:
        for layer in backbone.layers:
            layer.trainable = False
        # unfreeze final three residual blocks for fine-tuning (extended
        # from Sec 3.6.1's original "final two", per experimental finding
        # that conv5_block2/3 alone plateaued around 44% with persistent
        # meningioma/pituitary confusion -- additional capacity in
        # conv5_block1 targets that specific representational limit)
        for layer in backbone.layers:
            if (layer.name.startswith("conv5_block1")
                    or layer.name.startswith("conv5_block2")
                    or layer.name.startswith("conv5_block3")):
                layer.trainable = True
                if isinstance(layer, tf.keras.layers.BatchNormalization):
                    layer.trainable = False

    feature_map = backbone.output  # (7, 7, 2048) for 224x224 input

    # --- CBAM attention ---
    refined = cbam_block(feature_map, ratio=8, kernel_size=7, name="cbam")

    # --- Project to embed_dim, then reshape to sequence for Transformer ---
    projected = layers.Conv2D(embed_dim, kernel_size=1, padding="same",
                               activation="relu", name="patch_projection")(refined)
    h, w = projected.shape[1], projected.shape[2]
    seq = layers.Reshape((h * w, embed_dim), name="patch_embedding")(projected)

    # learned positional embedding
    positions = tf.range(start=0, limit=h * w, delta=1)
    pos_embedding = layers.Embedding(input_dim=h * w, output_dim=embed_dim)(positions)
    seq = seq + pos_embedding

    # --- Transformer encoder stack ---
    x = seq
    for i in range(num_transformer_blocks):
        x = transformer_encoder_block(
            x, num_heads=num_heads, key_dim=embed_dim // num_heads,
            ff_dim=ff_dim, dropout=0.1, name=f"transformer_block{i+1}"
        )

    # --- Classification head ---
    x = layers.GlobalAveragePooling1D(name="global_avg_pool")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="classification_head")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="HybridNeuro")
    return model


if __name__ == "__main__":
    # Sanity check: build model, verify shapes, run a dummy forward pass
    model = build_hybridneuro()
    model.summary()

    dummy_batch = tf.random.uniform((2, IMG_SIZE, IMG_SIZE, 3))
    preds = model(dummy_batch, training=False)
    print("\nOutput shape:", preds.shape)  # expect (2, 4)
    print("Output sums to 1 per row (softmax check):", tf.reduce_sum(preds, axis=1).numpy())

    trainable = sum(tf.size(v).numpy() for v in model.trainable_variables)
    total = sum(tf.size(v).numpy() for v in model.variables)
    print(f"Trainable params: {trainable:,} / Total params: {total:,}")
