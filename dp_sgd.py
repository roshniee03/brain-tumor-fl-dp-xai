"""
dp_sgd.py

Manual DP-SGD implementation (Sec 3.6.3, Eq 3.5) that does NOT depend on
the `tensorflow-privacy` package. That package's last release was Feb 2024
and does not support TensorFlow 2.16+ / Python 3.12+ (its bundled
tensorflow-estimator dependency fails to import on modern TF). Since Colab
now ships Python 3.12 by default, `tensorflow-privacy` cannot currently be
installed there.

Instead this file implements the three things DP-SGD actually needs directly:
    1. Per-example gradient clipping + Gaussian noise injection (Eq 3.5)
    2. Microbatching, so a large batch size (needed for stable DP-SGD per
       De et al. 2022 [18]) doesn't blow up GPU memory. Batches are split
       into `num_microbatches = batch_size / microbatch_size` groups; each
       microbatch's *averaged* gradient is clipped, then noise is added to
       the sum of clipped microbatch gradients (standard microbatched
       DP-SGD, as used by tensorflow_privacy's own optimizer).
    3. Class-weighted loss (Objective 5 / FR8 -- addressing class imbalance),
       applied *before* clipping so the weighting actually changes which
       examples dominate the gradient, not just the reported loss value.
    4. Privacy accounting via `dp_accounting` (Google's actively maintained,
       standalone RDP accountant - the same accountant tensorflow-privacy
       itself wraps internally, just without the broken packaging).

Install:
    pip install dp-accounting
"""

import tensorflow as tf
import dp_accounting
from dp_accounting import rdp
from dp_accounting import dp_event


# ---------------------------------------------------------------------------
# 1. Per-example gradient clipping + noise, with microbatching + class weights
# ---------------------------------------------------------------------------

class DPSGDTrainer:
    """
    Wraps a Keras model to perform DP-SGD training steps:
        g~_t = (1/B) * [ sum_m clip(g_m, C) + N(0, sigma^2 C^2 I) ]

    where g_m is the *averaged* gradient over microbatch m (size
    `microbatch_size`), and B is the number of microbatches per step.

    class_weights, if given, is a dict {class_index: weight} (or a
    length-NUM_CLASSES list/array). Each example's loss is multiplied by
    its true class's weight before the gradient is computed, so minority
    classes contribute proportionally more to the (pre-clip) gradient.
    """

    def __init__(self, model, l2_norm_clip=1.0, noise_multiplier=1.1,
                 learning_rate=0.01, microbatch_size=1, class_weights=None):
        self.model = model
        self.l2_norm_clip = l2_norm_clip
        self.noise_multiplier = noise_multiplier
        self.microbatch_size = microbatch_size
        self.optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate)
        self._base_loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()

        if class_weights is not None:
            if isinstance(class_weights, dict):
                num_classes = max(class_weights.keys()) + 1
                weights_list = [class_weights.get(i, 1.0) for i in range(num_classes)]
            else:
                weights_list = list(class_weights)
            self.class_weights = tf.constant(weights_list, dtype=tf.float32)
        else:
            self.class_weights = None

    @property
    def learning_rate(self):
        return self.optimizer.learning_rate

    def set_learning_rate(self, lr):
        """Used for per-round LR decay (see run_fl_simulation.py)."""
        self.optimizer.learning_rate.assign(lr)

    def _weighted_loss(self, y_true, y_pred):
        """Per-example (unreduced) loss, optionally scaled by class weight."""
        per_example = self._base_loss_fn(
            tf.expand_dims(y_true, 0), y_pred
        ) if y_true.shape.rank == 0 else self._base_loss_fn(y_true, y_pred)
        if self.class_weights is not None:
            w = tf.gather(self.class_weights, tf.cast(y_true, tf.int32))
            per_example = per_example * w
        return per_example

    def _clip_gradients(self, per_unit_grads):
        """per_unit_grads: list of tensors, each shaped (num_units, *param_shape),
        where a "unit" is a microbatch (or a single example if microbatch_size=1).
        Clips each unit's full gradient (concatenated across all params)
        to L2 norm <= l2_norm_clip."""
        num_units = per_unit_grads[0].shape[0]
        flat_grads = [tf.reshape(g, [num_units, -1]) for g in per_unit_grads]
        concatenated = tf.concat(flat_grads, axis=1)

        norms = tf.norm(concatenated, axis=1)
        clip_factor = tf.minimum(1.0, self.l2_norm_clip / (norms + 1e-6))

        clipped_grads = []
        for g in per_unit_grads:
            shape = g.shape
            reshaped_factor = tf.reshape(clip_factor, [num_units] + [1] * (len(shape) - 1))
            clipped_grads.append(g * reshaped_factor)
        return clipped_grads

    def _add_noise_and_average(self, clipped_grads, num_microbatches):
        """Sums clipped microbatch gradients, adds calibrated Gaussian noise,
        divides by num_microbatches -> final noisy gradient (Eq 3.5)."""
        noisy_grads = []
        for g in clipped_grads:
            summed = tf.reduce_sum(g, axis=0)
            noise_stddev = self.noise_multiplier * self.l2_norm_clip
            noise = tf.random.normal(tf.shape(summed), stddev=noise_stddev)
            noisy_grads.append((summed + noise) / num_microbatches)
        return noisy_grads

    @tf.function
    def train_step(self, x_batch, y_batch):
        batch_size = tf.shape(x_batch)[0]
        mb_size = self.microbatch_size
        num_microbatches = batch_size // mb_size

        x_shape = tf.shape(x_batch)[1:]
        y_shape = tf.shape(y_batch)[1:]
        x_mb = tf.reshape(x_batch, tf.concat([[num_microbatches, mb_size], x_shape], axis=0))
        y_mb = tf.reshape(y_batch, tf.concat([[num_microbatches, mb_size], y_shape], axis=0))

        def per_microbatch_loss(inputs):
            x_m, y_m = inputs
            with tf.GradientTape() as tape:
                preds = self.model(x_m, training=True)
                per_example = self._weighted_loss(y_m, preds)
                loss = tf.reduce_mean(per_example)
            grads = tape.gradient(loss, self.model.trainable_variables)
            return grads, loss

        per_mb_grads, per_mb_losses = tf.vectorized_map(
            per_microbatch_loss, (x_mb, y_mb)
        )

        clipped = self._clip_gradients(list(per_mb_grads))
        final_grads = self._add_noise_and_average(clipped, tf.cast(num_microbatches, tf.float32))

        self.optimizer.apply_gradients(zip(final_grads, self.model.trainable_variables))
        return tf.reduce_mean(per_mb_losses)

    def fit(self, dataset, epochs=5, verbose=True):
        history = []
        for epoch in range(epochs):
            epoch_losses = []
            for x_batch, y_batch in dataset:
                loss = self.train_step(x_batch, y_batch)
                epoch_losses.append(float(loss))
            avg_loss = sum(epoch_losses) / len(epoch_losses)
            history.append(avg_loss)
            if verbose:
                print(f"Epoch {epoch+1}/{epochs} - loss: {avg_loss:.4f}")
        return history


# ---------------------------------------------------------------------------
# 2. Privacy accounting (replaces tensorflow_privacy.compute_dp_sgd_privacy_statement)
# ---------------------------------------------------------------------------

def compute_epsilon(num_examples, batch_size, noise_multiplier, epochs, delta=1e-5):
    """
    Computes the (epsilon, delta)-DP guarantee for training with the
    Sampled Gaussian Mechanism, using dp_accounting's RDP accountant
    (the same accountant tensorflow-privacy wraps internally).
    """
    orders = ([1 + x / 10.0 for x in range(1, 100)] + list(range(11, 64)))
    accountant = rdp.rdp_privacy_accountant.RdpAccountant(orders)

    sampling_probability = batch_size / num_examples
    steps = int(epochs * num_examples / batch_size)

    event = dp_event.PoissonSampledDpEvent(
        sampling_probability, dp_event.GaussianDpEvent(noise_multiplier)
    )
    accountant.compose(event, steps)
    epsilon = accountant.get_epsilon(delta)
    return epsilon, steps


def find_noise_multiplier_for_target_epsilon(
    num_examples, batch_size, epochs, target_epsilon, delta=1e-5,
    search_range=(0.1, 20.0), tolerance=0.01,
):
    """Binary search for the noise multiplier that achieves a target epsilon
    (useful for the EPSILON_SWEEP tradeoff experiment in Chapter 5)."""
    lo, hi = search_range
    for _ in range(50):
        mid = (lo + hi) / 2
        eps, _ = compute_epsilon(num_examples, batch_size, mid, epochs, delta)
        if abs(eps - target_epsilon) < tolerance:
            return mid, eps
        if eps > target_epsilon:
            lo = mid
        else:
            hi = mid
    return mid, eps


def compute_class_weights_from_labels(labels, num_classes):
    """
    Inverse-frequency class weights: weight_c = total_examples / (num_classes * count_c).
    Classes with fewer examples get a larger weight, so DP-SGD's clipped,
    weighted gradient doesn't get dominated by the majority class (Objective 5 / FR8).

    `labels` should be the integer class labels for ONE client's local
    training set (each client computes its own weights from its own data,
    since class distributions can differ slightly across FL clients).
    """
    import numpy as np
    labels = np.asarray(labels)
    counts = np.array([max(np.sum(labels == c), 1) for c in range(num_classes)])
    total = len(labels)
    weights = total / (num_classes * counts)
    # Meningioma (class index 1) is the most consistently under-recognised
    # class across evaluation runs (recall 4.8% at round 20, 7.0% at round
    # 30, despite inverse-frequency weighting alone), so it receives an
    # additional manual multiplier on top of inverse-frequency weighting
    # as part of the "v3_tuned" experimental configuration.
    MENINGIOMA_CLASS_INDEX = 1
    MENINGIOMA_BOOST = 2.0
    if num_classes > MENINGIOMA_CLASS_INDEX:
        weights[MENINGIOMA_CLASS_INDEX] *= MENINGIOMA_BOOST
    return {c: float(w) for c, w in enumerate(weights)}


if __name__ == "__main__":
    eps, steps = compute_epsilon(
        num_examples=5000, batch_size=32, noise_multiplier=0.8, epochs=5, delta=1e-5
    )
    print(f"Test 1 - compute_epsilon: epsilon={eps:.4f}, steps={steps}")
    assert eps > 0 and steps > 0

    sigma, achieved_eps = find_noise_multiplier_for_target_epsilon(
        num_examples=5000, batch_size=32, epochs=5, target_epsilon=5.0
    )
    print(f"Test 2 - noise_multiplier={sigma:.4f} achieves epsilon={achieved_eps:.4f} (target 5.0)")

    from tensorflow.keras import layers, models

    tiny_model = models.Sequential([
        layers.Input((16,)),
        layers.Dense(8, activation="relu"),
        layers.Dense(4, activation="softmax"),
    ])

    class_weights = {0: 1.0, 1: 2.0, 2: 1.5, 3: 3.0}
    trainer = DPSGDTrainer(
        tiny_model, l2_norm_clip=1.0, noise_multiplier=0.8, learning_rate=0.01,
        microbatch_size=4, class_weights=class_weights,
    )

    import numpy as np
    x = tf.random.uniform((32, 16))
    y = tf.random.uniform((32,), maxval=4, dtype=tf.int32)
    dataset = tf.data.Dataset.from_tensor_slices((x, y)).batch(32)

    print("\nTest 3 - running DP-SGD train_step (microbatch=4, class-weighted) on dummy data:")
    history = trainer.fit(dataset, epochs=2, verbose=True)
    assert len(history) == 2

    print("\nTest 4 - compute_class_weights_from_labels:")
    dummy_labels = np.array([0]*100 + [1]*20 + [2]*30 + [3]*10)
    w = compute_class_weights_from_labels(dummy_labels, num_classes=4)
    print(f"  weights: {w}")
    assert w[3] > w[0]

    print("\nOK - manual DP-SGD implementation (microbatching + clipping + noise + "
          "class weighting + accounting) works end to end.")
