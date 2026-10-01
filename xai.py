"""
xai.py

Five-method XAI module (Sec 3.6.4, Table 3.5). Applied post-hoc to every
prediction of the trained HybridNeuro model.

    - Grad-CAM        : gradient-based
    - Grad-CAM++      : gradient-based (refined, multi-instance)
    - Score-CAM       : gradient-free (forward-pass scoring)
    - LIME            : perturbation-based
    - SHAP            : attribution-based (Shapley values)
"""

import numpy as np
import tensorflow as tf
import cv2
from lime import lime_image
from skimage.segmentation import mark_boundaries
import shap

from model import CLASS_NAMES, IMG_SIZE


# ---------------------------------------------------------------------------
# Grad-CAM (Sec 3.6.4)
# ---------------------------------------------------------------------------

def grad_cam(model, img_array, class_idx, last_conv_layer_name="conv5_block3_out"):
    """img_array: (1, H, W, 3) preprocessed. Returns heatmap in [0,1], (H,W)."""
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_output, predictions = grad_model(img_array)
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_output = conv_output[0]
    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


# ---------------------------------------------------------------------------
# Grad-CAM++ (Sec 3.6.4, Eq 3.6)
# ---------------------------------------------------------------------------

def grad_cam_plusplus(model, img_array, class_idx, last_conv_layer_name="conv5_block3_out"):
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape1:
        with tf.GradientTape() as tape2:
            with tf.GradientTape() as tape3:
                conv_output, predictions = grad_model(img_array)
                score = predictions[:, class_idx]
            grads = tape3.gradient(score, conv_output)
        grads2 = tape2.gradient(grads, conv_output)
    grads3 = tape1.gradient(grads2, conv_output)

    conv_output = conv_output[0]
    grads = grads[0]
    grads2 = grads2[0] if grads2 is not None else tf.zeros_like(grads)
    grads3 = grads3[0] if grads3 is not None else tf.zeros_like(grads)

    alpha_num = grads2
    alpha_denom = 2.0 * grads2 + tf.reduce_sum(conv_output * grads3, axis=(0, 1), keepdims=True)
    alpha_denom = tf.where(alpha_denom != 0.0, alpha_denom, tf.ones_like(alpha_denom))
    alphas = alpha_num / alpha_denom

    weights = tf.reduce_sum(alphas * tf.nn.relu(grads), axis=(0, 1))
    heatmap = tf.reduce_sum(weights * conv_output, axis=-1)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


# ---------------------------------------------------------------------------
# Score-CAM (Sec 3.6.4, Eq 3.7) - gradient-free
# ---------------------------------------------------------------------------

def score_cam(model, img_array, class_idx, last_conv_layer_name="conv5_block3_out",
              max_channels=64):
    """Gradient-free: masks the input with each (upsampled) activation channel,
    scores the masked input, and weights channels by their softmax score."""
    conv_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output]
    )
    activations = conv_model(img_array)[0].numpy()  # (h, w, C)
    h, w, num_channels = activations.shape
    num_channels = min(num_channels, max_channels)  # cap for tractable runtime

    masked_inputs = []
    for c in range(num_channels):
        act_map = activations[:, :, c]
        act_map = cv2.resize(act_map, (IMG_SIZE, IMG_SIZE))
        if act_map.max() - act_map.min() > 1e-8:
            act_map = (act_map - act_map.min()) / (act_map.max() - act_map.min())
        else:
            act_map = np.zeros_like(act_map)
        masked_inputs.append(img_array[0].numpy() * act_map[..., np.newaxis])

    masked_batch = np.stack(masked_inputs, axis=0)
    scores = model.predict(masked_batch, verbose=0)[:, class_idx]  # softmax scores
    weights = tf.nn.softmax(scores).numpy()

    heatmap = np.zeros((h, w), dtype=np.float32)
    for c in range(num_channels):
        heatmap += weights[c] * activations[:, :, c]
    heatmap = np.maximum(heatmap, 0)
    heatmap = heatmap / (heatmap.max() + 1e-8)
    return heatmap


# ---------------------------------------------------------------------------
# LIME (Sec 3.6.4) - perturbation-based
# ---------------------------------------------------------------------------

def lime_explain(model, img_denormalized_uint8, class_idx, num_samples=500):
    """img_denormalized_uint8: (H, W, 3) uint8 RGB in [0,255] (raw display image,
    not the ImageNet-normalized tensor fed to the model)."""
    explainer = lime_image.LimeImageExplainer()

    def predict_fn(images):
        # images arrive as raw [0,255] float arrays from LIME's perturbation;
        # apply the same preprocessing the model expects.
        batch = images.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        batch = (batch - mean) / std
        return model.predict(batch, verbose=0)

    explanation = explainer.explain_instance(
        img_denormalized_uint8, predict_fn, top_labels=len(CLASS_NAMES),
        hide_color=0, num_samples=num_samples,
    )
    temp, mask = explanation.get_image_and_mask(
        class_idx, positive_only=True, num_features=10, hide_rest=False
    )
    return mark_boundaries(temp / 255.0, mask)


# ---------------------------------------------------------------------------
# SHAP (Sec 3.6.4) - attribution-based
# ---------------------------------------------------------------------------

def shap_explain(model, img_array, background_batch, class_idx):
    """background_batch: small set (e.g. 10-20) of representative preprocessed
    training images used as the SHAP baseline distribution."""
    masker = shap.maskers.Image("blur(32,32)", img_array[0].shape)
    explainer = shap.Explainer(model, masker, output_names=CLASS_NAMES)
    shap_values = explainer(img_array, max_evals=500, batch_size=32,
                             outputs=shap.Explanation.argsort.flip[:1])
    return shap_values


# ---------------------------------------------------------------------------
# Overlay utility (shared by Grad-CAM family + Score-CAM)
# ---------------------------------------------------------------------------

def overlay_heatmap(heatmap, original_img_uint8, alpha=0.4, colormap=cv2.COLORMAP_JET):
    heatmap_resized = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    colored = cv2.applyColorMap(heatmap_uint8, colormap)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    overlaid = colored * alpha + original_img_uint8 * (1 - alpha)
    return np.uint8(overlaid)


if __name__ == "__main__":
    # Sanity check with a small dummy CNN (avoids downloading ResNet50 weights
    # / needing a trained model just to verify the XAI logic runs end to end).
    from tensorflow.keras import layers, models

    def tiny_test_model():
        inp = layers.Input((IMG_SIZE, IMG_SIZE, 3))
        x = layers.Conv2D(16, 3, padding="same", activation="relu")(inp)
        x = layers.Conv2D(32, 3, padding="same", activation="relu", name="conv5_block3_out")(x)
        x = layers.GlobalAveragePooling2D()(x)
        out = layers.Dense(4, activation="softmax")(x)
        return models.Model(inp, out)

    model = tiny_test_model()
    dummy_img = tf.random.uniform((1, IMG_SIZE, IMG_SIZE, 3))
    dummy_uint8 = np.uint8(np.random.rand(IMG_SIZE, IMG_SIZE, 3) * 255)

    print("Testing Grad-CAM...")
    hm1 = grad_cam(model, dummy_img, class_idx=0)
    print("  heatmap shape:", hm1.shape, "range:", hm1.min(), hm1.max())

    print("Testing Grad-CAM++...")
    hm2 = grad_cam_plusplus(model, dummy_img, class_idx=0)
    print("  heatmap shape:", hm2.shape, "range:", hm2.min(), hm2.max())

    print("Testing Score-CAM (capped channels for speed)...")
    hm3 = score_cam(model, dummy_img, class_idx=0, max_channels=8)
    print("  heatmap shape:", hm3.shape, "range:", hm3.min(), hm3.max())

    print("Testing overlay utility...")
    overlay = overlay_heatmap(hm1, dummy_uint8)
    print("  overlay shape:", overlay.shape, overlay.dtype)

    print("Testing LIME (small num_samples for speed)...")
    lime_out = lime_explain(model, dummy_uint8, class_idx=0, num_samples=20)
    print("  LIME output shape:", lime_out.shape)

    print("\nOK - Grad-CAM, Grad-CAM++, Score-CAM, LIME all run end to end.")
    print("(SHAP tested separately below - slower, needs background samples)")

    print("Testing SHAP...")
    background = tf.random.uniform((5, IMG_SIZE, IMG_SIZE, 3)).numpy()
    sv = shap_explain(model, dummy_img.numpy(), background, class_idx=0)
    print("  SHAP values type:", type(sv))
    print("OK - all five XAI methods run end to end on a dummy model/image.")
