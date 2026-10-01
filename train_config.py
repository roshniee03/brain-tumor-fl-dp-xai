"""
train_config.py

Centralized hyperparameters matching Chapter 3 design decisions.
Import these constants in fl_server.py, fl_client.py, and evaluate.py
rather than hardcoding values in multiple places, and cite this file
directly in Chapter 4's "Training Procedure" section.
"""

# --- Data ---
IMG_SIZE = 224
NUM_CLASSES = 4
CLASS_NAMES = ["glioma", "meningioma", "pituitary", "notumor"]

# --- FL (Sec 3.2.2, FR5) ---
NUM_FL_CLIENTS = 5          # K
NUM_FL_ROUNDS = 20          # T
LOCAL_EPOCHS = 8            # E

# --- DP-SGD (Sec 3.6.3, FR6) ---
DP_L2_NORM_CLIP = 1.0       # C
DP_NOISE_MULTIPLIER = 1.0   # sigma - "Run 3" (v3_tuned) config: after conv5_block1
                             # across all runs (Run 0, Run 1, Run 2), so noise was
                             # never the cause of Run 0's ~49.5% plateau. The actual
                             # cause was an LR/batch-size mismatch — see
                             # run_fl_simulation.py's CHANGELOG for the full history.
DP_TARGET_EPSILON = 5.0
DP_TARGET_DELTA = 1e-5

# --- Model (Sec 3.6.1) ---
TRANSFORMER_BLOCKS = 2
TRANSFORMER_HEADS = 8
TRANSFORMER_FF_DIM = 512
TRANSFORMER_EMBED_DIM = 256
DROPOUT_RATE = 0.5

# --- Training ---
BATCH_SIZE = 64                # Run 3 (v3_tuned): increased from 32 to improve
                                # diverged (loss 2.1 -> 7.7) - see
                                # run_fl_simulation.py's CHANGELOG
LEARNING_RATE = 0.01           # Run 2 corrected value, paired with batch=32
                                # per De et al. 2022 guidance
MICROBATCH_SIZE = 8            # gradient-accumulation chunk size, so batch=64
                                # fits in GPU memory without shrinking the
                                # effective batch size (see dp_sgd.py)
LR_DECAY_PER_ROUND = 0.95      # multiplicative decay applied to LR each FL
                                # round (round 1 = full LR, round 20 = LR *
                                # 0.95^19 ~= 0.377 * LEARNING_RATE)

# --- Reproducibility ---
RANDOM_SEED = 42

# --- Hardware / platform notes (Sec 3.8) ---
TRAINING_PLATFORM = "WSL2, RTX 4090 GPU"
MIN_RAM_GB = 8

# --- Privacy-accuracy tradeoff sweep (for Chapter 5 figure) ---
EPSILON_SWEEP = [1.0, 2.0, 3.0, 5.0, 8.0, 10.0]
