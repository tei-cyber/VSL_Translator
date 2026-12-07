#!/usr/bin/env python3
"""
train_vsl_lstm.py -- Bi-LSTM + attention word classifier on landmark sequences (32 x FEAT).

    python train_vsl_lstm.py --data vsl_seq --work vsl_lstm

Steps:
  1. load vsl_seq/dataset.npz
  2. split TRAIN videos into train / validation BY VIDEO (no video in both)
  3. train with scale/noise augmentation (mirror optional), balanced class weights, early stopping
  4. evaluate on the held-out TEST videos: top-1, top-5, per-class precision/recall/F1
  5. diagnose errors: top confused word pairs, training videos per word, per-video predictions
  6. export vsl_model.keras and TFLite (float32 and float16), and check TFLite == Keras

Outputs in --work:
  vsl_model.keras, vsl_model_fp32.tflite, vsl_model_fp16.tflite, labels.json, inference_config.json
  report/per_class_test.csv    precision/recall/F1/support plus train_videos per word
  report/confusions.csv        every off-diagonal pair (true -> predicted), with counts
  report/predictions.csv       one row per test video: true, predicted, confidence, correct
  report/summary.json
"""
import argparse
import gc
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")   # set BEFORE TensorFlow starts (memory growth)
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vsl_features as vf


# ----------------------------------------------------------------------------- model
FRONT = dict(norm=None, deltas=False, conv=False)   # set from the command line in main()


def front(inp, dropout):
    """Shared input block (part of the exported TFLite graph, so the live demo needs no extra code):
      norm    standardise every feature with the TRAIN mean / std (fixed constants, not trained)
      deltas  append the frame-to-frame change of every feature (motion), first frame = 0
      conv    two temporal convolutions (kernel 5) that pick up short hand movements before the sequence model"""
    x = inp
    if FRONT["norm"] is not None:
        mean, var = FRONT["norm"]
        x = layers.Normalization(mean=mean, variance=var, name="standardise")(x)
    if FRONT["deltas"]:
        x = layers.Lambda(lambda t: tf.concat([t, tf.pad(t[:, 1:] - t[:, :-1], [[0, 0], [1, 0], [0, 0]])], -1),
                          name="add_deltas")(x)
    if FRONT["conv"]:
        x = layers.Conv1D(192, 5, padding="same", activation="relu", name="tconv1")(x)
        x = layers.Dropout(dropout)(x)
        x = layers.Conv1D(192, 5, padding="same", activation="relu", name="tconv2")(x)
    return x


def build_model(n_classes, units=96, dropout=0.3, batch=None, unroll=False, layers_n=1):
    """unroll=True + a fixed batch size is used only for the TFLite export (the converter needs static shapes)."""
    inp = keras.Input((vf.SEQ_LEN, vf.FEAT), batch_size=batch, name="landmark_sequence")
    x = front(inp, dropout)
    for k in range(layers_n):
        name = "bilstm" if k == 0 else f"bilstm{k + 1}"
        x = layers.Bidirectional(layers.LSTM(units, return_sequences=True, unroll=unroll), name=name)(x)
        x = layers.Dropout(dropout)(x)
    # additive attention over time: which frames matter for the word
    a = layers.Dense(1, name="attn_score")(x)
    a = layers.Softmax(axis=1, name="attn_weights")(a)
    ctx = layers.Lambda(lambda t: tf.reduce_sum(t[0] * t[1], axis=1), name="attn_context")([x, a])
    x = layers.Dense(128, activation="relu")(ctx)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(n_classes, activation="softmax", name="word")(x)
    return keras.Model(inp, out, name="vsl_bilstm_attention")


class PosEmb(layers.Layer):
    """Learned position embedding added to every frame, so the model knows the order of the frames."""
    def __init__(self, seq_len, d, **kw):
        super().__init__(**kw)
        self.seq_len, self.d = seq_len, d

    def build(self, input_shape):
        self.pe = self.add_weight(name="pos", shape=(1, self.seq_len, self.d), initializer="random_normal")
        super().build(input_shape)

    def call(self, x):
        return x + self.pe


def build_transformer(n_classes, dropout=0.1, batch=None, d=128, heads=4, blocks=2, ff=256):
    """Transformer encoder over the frames: projection, position embedding, self-attention blocks, pooling."""
    seq, feat = vf.SEQ_LEN, vf.FEAT
    inp = keras.Input((seq, feat), batch_size=batch, name="landmark_sequence")
    x = layers.Dense(d, name="proj")(front(inp, dropout))
    x = PosEmb(seq, d, name="pos")(x)
    for b in range(blocks):
        a = layers.MultiHeadAttention(num_heads=heads, key_dim=d // heads, dropout=dropout, name=f"mha{b}")(x, x)
        x = layers.LayerNormalization(name=f"ln_a{b}")(x + layers.Dropout(dropout)(a))
        f = layers.Dense(ff, activation="relu", name=f"ff1_{b}")(x)
        f = layers.Dense(d, name=f"ff2_{b}")(f)
        x = layers.LayerNormalization(name=f"ln_f{b}")(x + layers.Dropout(dropout)(f))
    x = layers.GlobalAveragePooling1D(name="pool")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation="softmax", name="word")(x)
    return keras.Model(inp, out, name="vsl_transformer")


def build_conformer(n_classes, dropout=0.3, batch=None, d=192, heads=4, blocks=3, kernel=7):
    """1D-Conformer over landmark sequences (Kaggle GISLR winning architecture family).
    Each block: FFN -> Depthwise-Separable Conv1D (local hand motion) -> Multi-Head Self-Attention
    (global temporal context) -> FFN, with residual connections and LayerNorm.
    Uses standard TFLite-compatible ops (no custom layers except PosEmb)."""
    seq, feat = vf.SEQ_LEN, vf.FEAT
    inp = keras.Input((seq, feat), batch_size=batch, name="landmark_sequence")
    x = layers.Dense(d, name="proj")(front(inp, dropout))
    x = layers.LayerNormalization(name="proj_ln")(x)
    x = PosEmb(seq, d, name="pos")(x)
    for b in range(blocks):
        # 1) half-step FFN
        r = layers.LayerNormalization(name=f"c{b}_ln1")(x)
        r = layers.Dense(d * 2, activation="swish", name=f"c{b}_ff1a")(r)
        r = layers.Dropout(dropout)(r)
        r = layers.Dense(d, name=f"c{b}_ff1b")(r)
        x = x + 0.5 * layers.Dropout(dropout)(r)
        # 2) depthwise-separable temporal conv module
        r = layers.LayerNormalization(name=f"c{b}_ln2")(x)
        r = layers.Dense(d * 2, activation="swish", name=f"c{b}_pw1")(r)
        r = layers.DepthwiseConv1D(kernel, padding="same", name=f"c{b}_dw")(r)
        r = layers.LayerNormalization(name=f"c{b}_dwln")(r)
        r = layers.Activation("swish", name=f"c{b}_act")(r)
        r = layers.Dense(d, name=f"c{b}_pw2")(r)
        x = x + layers.Dropout(dropout)(r)
        # 3) multi-head self-attention
        r = layers.LayerNormalization(name=f"c{b}_ln3")(x)
        r = layers.MultiHeadAttention(num_heads=heads, key_dim=d // heads, dropout=dropout, name=f"c{b}_mha")(r, r)
        x = x + layers.Dropout(dropout)(r)
        # 4) second half-step FFN
        r = layers.LayerNormalization(name=f"c{b}_ln4")(x)
        r = layers.Dense(d * 2, activation="swish", name=f"c{b}_ff2a")(r)
        r = layers.Dropout(dropout)(r)
        r = layers.Dense(d, name=f"c{b}_ff2b")(r)
        x = x + 0.5 * layers.Dropout(dropout)(r)
    x = layers.LayerNormalization(name="out_ln")(x)
    # additive attention pooling over time (better than plain average when clip has leading/trailing rest)
    a = layers.Dense(1, name="attn_score")(x)
    a = layers.Softmax(axis=1, name="attn_weights")(a)
    ctx = layers.Lambda(lambda t: tf.reduce_sum(t[0] * t[1], axis=1), name="attn_context")([x, a])
    x = layers.Dropout(dropout)(ctx)
    x = layers.Dense(256, activation="swish")(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(n_classes, activation="softmax", name="word")(x)
    return keras.Model(inp, out, name="vsl_conformer")


def make_model(kind, n_classes, units=96, batch=None, unroll=False, dropout=0.3, layers_n=1):
    """kind = 'bilstm' (default), 'conformer', or 'transformer'."""
    if kind == "transformer":
        return build_transformer(n_classes, dropout=dropout, batch=batch)
    if kind == "conformer":
        return build_conformer(n_classes, dropout=dropout, batch=batch)
    return build_model(n_classes, units=units, dropout=dropout, batch=batch, unroll=unroll, layers_n=layers_n)


# ----------------------------------------------------------------------------- augmentation
MIRROR_SIGN_TF = tf.constant(vf.MIRROR_SIGN) if vf.MIRROR_SIGN is not None else None
# 1 for continuous features, 0 for the 0/1 flags (hand present, body found, face found):
# flags must not be scaled or get noise, or "hand present = 0.93" appears, which never happens live
_mask = np.ones(vf.FEAT, np.float32)
_mask[vf.FLAG_IDX] = 0.0
CONT_MASK = tf.constant(_mask)


def mirror_tf(x):
    """Mirror one (32, FEAT) sequence: swap the hands and negate x (a left-handed signer looks like this)."""
    x = tf.reshape(x, (vf.SEQ_LEN, vf.NUM_HANDS, vf.PER_HAND))
    x = tf.reverse(x, axis=[1]) * MIRROR_SIGN_TF
    return tf.reshape(x, (vf.SEQ_LEN, vf.FEAT))


FRAME_DROP = 0.0   # set from --frame-drop: probability of hiding each frame during training
TIME_WARP = 0.0    # set from --time-warp: keep a random 1-TIME_WARP..100 % stretch of the clip, resampled
DOMAIN_AUG = False # set from --domain-aug: mobile & cross-camera geometric + temporal augmentations

# Precomputed index masks for exact 183-D v2 geometric augmentations (all vectorized TF ops)
_x_mask = np.zeros(vf.FEAT, np.float32)
_y_mask = np.zeros(vf.FEAT, np.float32)
_shift_x_mask = np.zeros(vf.FEAT, np.float32)
_shift_y_mask = np.zeros(vf.FEAT, np.float32)
_rot_mask = np.zeros(vf.FEAT, np.float32)
_rot_partner = np.arange(vf.FEAT, dtype=np.int32)
_rot_sign = np.zeros(vf.FEAT, np.float32)
_head_mask = np.zeros(vf.FEAT, np.float32)
_h0_mask = np.zeros(vf.FEAT, np.float32)
_h1_mask = np.zeros(vf.FEAT, np.float32)

if vf.IS_V2:
    _xy_pairs = []
    # Hand 0 (0..62 shape, 63..64 wrist) & Hand 1 (66..128 shape, 129..130 wrist)
    for _s in range(vf.NUM_HANDS):
        _b = _s * vf.PER_HAND
        for _lm in range(vf.LM):
            _xy_pairs.append((_b + _lm * 3, _b + _lm * 3 + 1, False))
        _xy_pairs.append((_b + 63, _b + 64, True))
    # Upper body (142..151) & Face touch points (152..177)
    _o_up = vf.HAND_FEAT + vf.CONTACT
    for _k in range(vf.UPPER // 2):
        _xy_pairs.append((_o_up + 2 * _k, _o_up + 2 * _k + 1, True))
    _o_fc = _o_up + vf.UPPER
    for _k in range(vf.FACE // 2):
        _xy_pairs.append((_o_fc + 2 * _k, _o_fc + 2 * _k + 1, True))
    # Torso lean vector (179, 180)
    _o_head = _o_fc + vf.FACE
    _head_mask[_o_head] = 1.0
    _xy_pairs.append((_o_head + 1, _o_head + 2, False))

    for _xi, _yi, _shiftable in _xy_pairs:
        _x_mask[_xi] = 1.0
        _y_mask[_yi] = 1.0
        _rot_mask[_xi] = 1.0
        _rot_mask[_yi] = 1.0
        _rot_partner[_xi] = _yi
        _rot_partner[_yi] = _xi
        _rot_sign[_xi] = -1.0
        _rot_sign[_yi] = 1.0
        if _shiftable:
            _shift_x_mask[_xi] = 1.0
            _shift_y_mask[_yi] = 1.0

    _h0_mask[0:vf.PER_HAND] = 1.0
    _h0_mask[vf.HAND_FEAT:vf.HAND_FEAT + vf.CONTACT_PER_HAND] = 1.0
    _h1_mask[vf.PER_HAND:vf.HAND_FEAT] = 1.0
    _h1_mask[vf.HAND_FEAT + vf.CONTACT_PER_HAND:vf.HAND_FEAT + vf.CONTACT] = 1.0

X_MASK_TF = tf.constant(_x_mask)
Y_MASK_TF = tf.constant(_y_mask)
SHIFT_X_TF = tf.constant(_shift_x_mask)
SHIFT_Y_TF = tf.constant(_shift_y_mask)
ROT_MASK_TF = tf.constant(_rot_mask)
ROT_PARTNER_TF = tf.constant(_rot_partner)
ROT_SIGN_TF = tf.constant(_rot_sign)
HEAD_MASK_TF = tf.constant(_head_mask)
H0_MASK_TF = tf.constant(_h0_mask)
H1_MASK_TF = tf.constant(_h1_mask)


def time_warp(x):
    """Random speed and offset: take a random sub-span of the sequence and stretch it back to SEQ_LEN.
    Signers differ in speed and in how much rest is left at the start and end of a clip."""
    n = vf.SEQ_LEN
    f = tf.random.uniform([], 1.0 - TIME_WARP, 1.0)
    span = tf.maximum(tf.cast(f * n, tf.int32), 2)
    start = tf.random.uniform([], 0, n - span + 1, dtype=tf.int32)
    idx = start + tf.cast(tf.round(tf.linspace(0.0, tf.cast(span - 1, tf.float32), n)), tf.int32)
    return tf.gather(x, idx)


def domain_temporal_aug(x):
    """Simulate real-world mobile FPS (6-15 FPS) and leading/trailing resting-hand padding."""
    n = vf.SEQ_LEN
    # 1) Edge padding (50% prob): compress clip into 72-100% of window and repeat edge frames
    def _edge_pad(seq):
        pad_l = tf.random.uniform([], 0, 10, dtype=tf.int32)
        pad_r = tf.random.uniform([], 0, 10, dtype=tf.int32)
        inner = tf.maximum(n - pad_l - pad_r, 8)
        t = tf.linspace(0.0, tf.cast(n - 1, tf.float32), n)
        # Map [pad_l .. pad_l + inner - 1] linearly across [0 .. n-1], clamp outside
        mapped = (t - tf.cast(pad_l, tf.float32)) * tf.cast(n - 1, tf.float32) / tf.cast(inner - 1, tf.float32)
        idx = tf.clip_by_value(tf.cast(tf.round(mapped), tf.int32), 0, n - 1)
        return tf.gather(seq, idx)

    x = tf.cond(tf.random.uniform([]) < 0.5, lambda: _edge_pad(x), lambda: x)

    # 2) Low-FPS quantization (50% prob): downsample to 10-28 discrete frames like a mobile phone
    def _low_fps(seq):
        k = tf.random.uniform([], 10, 29, dtype=tf.int32)
        kf = tf.cast(k - 1, tf.float32)
        nf = tf.cast(n - 1, tf.float32)
        steps = tf.round(tf.linspace(0.0, kf, n))
        idx = tf.clip_by_value(tf.cast(tf.round(steps * nf / kf), tf.int32), 0, n - 1)
        return tf.gather(seq, idx)

    x = tf.cond(tf.random.uniform([]) < 0.5, lambda: _low_fps(x), lambda: x)
    return x


def domain_geom_aug(x):
    """Simulate cross-camera aspect ratio (16:9 vs 1:1), phone tilt (+-10 deg), framing shift, and hand drops."""
    nonzero = tf.cast(tf.not_equal(x, 0.0), tf.float32)
    # 1) Anisotropic aspect-ratio X/Y scaling (breaks studio 1:1 aspect overfitting)
    sx = tf.random.uniform([], 0.85, 1.15)
    sy = tf.random.uniform([], 0.88, 1.12)
    x = x * (1.0 + (sx - 1.0) * X_MASK_TF + (sy - 1.0) * Y_MASK_TF)

    # 2) 2D Camera roll rotation (+-10 deg = +-0.175 rad)
    theta = tf.random.uniform([], -0.175, 0.175)
    c, s = tf.cos(theta), tf.sin(theta)
    partner = tf.gather(x, ROT_PARTNER_TF, axis=-1)
    x = x * (1.0 - ROT_MASK_TF + ROT_MASK_TF * c) + partner * (ROT_SIGN_TF * s)
    pose_present = tf.cast(x[:, vf.FEAT - 2:vf.FEAT - 1] > 0.5, tf.float32)
    x = x + HEAD_MASK_TF * theta * pose_present

    # 3) Small framing/shoulder-anchor shift (+-0.05 shoulder widths) on non-zero body/wrist coords
    dx = tf.random.uniform([], -0.05, 0.05)
    dy = tf.random.uniform([], -0.05, 0.05)
    x = x + (dx * SHIFT_X_TF + dy * SHIFT_Y_TF) * nonzero

    # 4) Independent single-hand frame drop (8% per hand per frame, mimics blurry mobile frames)
    keep_h0 = tf.cast(tf.random.uniform([vf.SEQ_LEN, 1]) >= 0.08, tf.float32)
    keep_h1 = tf.cast(tf.random.uniform([vf.SEQ_LEN, 1]) >= 0.08, tf.float32)
    x = x * (1.0 - H0_MASK_TF * (1.0 - keep_h0)) * (1.0 - H1_MASK_TF * (1.0 - keep_h1))
    return x


def augment(x, y, n_classes, mirror=False, scale_jitter=0.1, noise_std=0.01, smoothing=0.0):
    # Mirror is OFF by default: it turns "move left" into "move right", so it changes the meaning
    # of direction words. Turn it on only if your words are not left/right-specific.
    if mirror:
        x = tf.cond(tf.random.uniform([]) < 0.5, lambda: mirror_tf(x), lambda: x)
    if TIME_WARP > 0:
        x = time_warp(x)
    if DOMAIN_AUG and vf.IS_V2:
        x = domain_temporal_aug(x)
        x = domain_geom_aug(x)
    if FRAME_DROP > 0:
        # hide random frames (zeros = "no hand"), like the GISLR notebook's 25% frame masking
        keep = tf.cast(tf.random.uniform([vf.SEQ_LEN, 1]) >= FRAME_DROP, tf.float32)
        x = x * keep
    s = tf.random.uniform([], 1 - scale_jitter, 1 + scale_jitter)
    x = x * (1.0 + (s - 1.0) * CONT_MASK)
    x = x + tf.random.normal(tf.shape(x), 0.0, noise_std) * CONT_MASK * tf.cast(tf.not_equal(x, 0.0), tf.float32)
    if smoothing > 0:
        y = tf.one_hot(y, n_classes) * (1 - smoothing) + smoothing / n_classes
    return x, y


def make_ds(X, y, training, batch, seed, n_classes, use_aug=True, mirror=False, smoothing=0.0):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int32)
    n_samples = len(X)
    if training:
        rng = np.random.default_rng(seed)

        def _gen():
            order = rng.permutation(n_samples)
            for idx in order:
                yield X[idx], y[idx]

        ds = tf.data.Dataset.from_generator(
            _gen,
            output_signature=(
                tf.TensorSpec(shape=(vf.SEQ_LEN, vf.FEAT), dtype=tf.float32),
                tf.TensorSpec(shape=(), dtype=tf.int32),
            ),
        )
        if use_aug:
            ds = ds.map(lambda x, yy: augment(x, yy, n_classes, mirror, smoothing=smoothing),
                        num_parallel_calls=tf.data.AUTOTUNE)
        elif smoothing > 0:
            ds = ds.map(lambda x, yy: (x, tf.one_hot(yy, n_classes) * (1 - smoothing) + smoothing / n_classes),
                        num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = tf.data.Dataset.from_tensor_slices((X, y))
        if smoothing > 0:
            ds = ds.map(lambda x, yy: (x, tf.one_hot(yy, n_classes) * (1 - smoothing) + smoothing / n_classes),
                        num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def compile_model(model, lr, smoothing, weight_decay=0.0, clipnorm=1.0):
    """Adam, or AdamW when weight decay is set. Gradient clipping keeps long runs stable."""
    if smoothing > 0:
        # labels are already smoothed one-hot vectors, so use the categorical loss and accuracy
        loss = keras.losses.CategoricalCrossentropy()
        metrics = [keras.metrics.CategoricalAccuracy(name="acc"),
                   keras.metrics.TopKCategoricalAccuracy(k=5, name="top5")]
    else:
        loss = "sparse_categorical_crossentropy"
        metrics = [keras.metrics.SparseCategoricalAccuracy(name="acc"),
                   keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5")]
    if weight_decay > 0:
        opt = keras.optimizers.AdamW(learning_rate=lr, weight_decay=weight_decay, clipnorm=clipnorm)
    else:
        opt = keras.optimizers.Adam(learning_rate=lr, clipnorm=clipnorm)
    model.compile(optimizer=opt, loss=loss, metrics=metrics)


def top_k(probs, y, k):
    return float((np.argsort(-probs, axis=1)[:, :k] == y[:, None]).any(axis=1).mean())


# ----------------------------------------------------------------------------- diagnostics
def diagnose(classes, yte, probs, ytr, vid_te, work):
    n = len(classes)
    pred = probs.argmax(axis=1)
    rep_dir = work / "report"

    # per-class table with the training count next to it
    train_counts = np.bincount(ytr, minlength=n)
    test_counts = np.bincount(yte, minlength=n)
    rep = classification_report(yte, pred, labels=list(range(n)), target_names=classes,
                                zero_division=0, output_dict=True)
    per = pd.DataFrame(rep).T.iloc[:n].copy()
    per.insert(0, "train_videos", [int(train_counts[i]) for i in range(n)])
    per["test_videos"] = [int(test_counts[i]) for i in range(n)]
    per.to_csv(rep_dir / "per_class_test.csv")

    # every confused pair (true -> predicted), most frequent first
    cm = confusion_matrix(yte, pred, labels=list(range(n)))
    rows = []
    for t in range(n):
        for p in range(n):
            if t != p and cm[t, p] > 0:
                rows.append(dict(true_word=classes[t], predicted_word=classes[p], videos=int(cm[t, p]),
                                 share_of_true=round(cm[t, p] / max(cm[t].sum(), 1), 3),
                                 true_train_videos=int(train_counts[t]), pred_train_videos=int(train_counts[p])))
    conf = pd.DataFrame(rows, columns=["true_word", "predicted_word", "videos", "share_of_true",
                                       "true_train_videos", "pred_train_videos"])
    conf = conf.sort_values(["videos", "share_of_true"], ascending=False)
    conf.to_csv(rep_dir / "confusions.csv", index=False)

    # one row per test video
    pdf = pd.DataFrame(dict(video_id=vid_te, true_word=[classes[i] for i in yte],
                            predicted_word=[classes[i] for i in pred],
                            confidence=probs.max(axis=1).round(4),
                            p_true_word=probs[np.arange(len(yte)), yte].round(4),
                            correct=(pred == yte)))
    pdf.to_csv(rep_dir / "predictions.csv", index=False)

    print("\nTop confused pairs (true -> predicted):")
    for r in conf.head(12).itertuples():
        print(f"  {r.true_word:12s} -> {r.predicted_word:12s} {r.videos:3d} videos "
              f"({r.share_of_true * 100:4.0f}% of '{r.true_word}')  train: {r.true_train_videos} vs {r.pred_train_videos}")

    weak = per.sort_values("f1-score").head(10)
    print("\nWeakest 10 words (F1, test videos, training videos):")
    for w, r in weak.iterrows():
        print(f"  {w:14s} F1 {r['f1-score']:.2f}   test {int(r['test_videos']):3d}   train {int(r['train_videos']):3d}")
    if per["train_videos"].std() > 0 and per["f1-score"].std() > 0:
        corr = float(np.corrcoef(per["train_videos"], per["f1-score"])[0, 1])
        print(f"\ncorrelation between training videos and F1: {corr:.2f}")
    else:
        corr = None
        print("\ncorrelation between training videos and F1: not computable (no variation)")
    return dict(weak_words=weak.index.tolist(), train_vs_f1_corr=corr,
                top_confusions=conf.head(10).to_dict("records"))


class ValMetrics(keras.callbacks.Callback):
    """Adds val_macro_f1, val_word_acc and val_nosign_recall to the epoch logs, so early stopping can watch
    the words. val_loss is dominated by the no_sign clips (892 of 1,271 validation clips)."""

    def __init__(self, Xv, yv, ns_idx, batch):
        super().__init__()
        self.Xv, self.yv, self.ns_idx, self.batch = Xv, yv, ns_idx, batch
        self.labels = np.unique(yv)

    def on_epoch_end(self, epoch, logs=None):
        logs = logs if logs is not None else {}
        p = self.model.predict(self.Xv, batch_size=self.batch, verbose=0).argmax(1)
        logs["val_macro_f1"] = float(f1_score(self.yv, p, labels=self.labels, average="macro", zero_division=0))
        word = self.yv != self.ns_idx if self.ns_idx is not None else np.ones(len(self.yv), bool)
        logs["val_word_acc"] = float((p[word] == self.yv[word]).mean())
        if self.ns_idx is not None and (~word).any():
            logs["val_nosign_recall"] = float((p[~word] == self.ns_idx).mean())
        print(f"  val_macro_f1 {logs['val_macro_f1']:.3f}  val_word_acc {logs['val_word_acc']:.3f}"
              + (f"  val_nosign_recall {logs['val_nosign_recall']:.3f}" if "val_nosign_recall" in logs else ""))


def decide(probs, ns_idx, thr):
    """Live-style decision: the top word is emitted only if it is not no_sign and its probability >= thr;
    everything else counts as no_sign."""
    pred = probs.argmax(1)
    if ns_idx is None:
        return pred
    out = pred.copy()
    out[(pred != ns_idx) & (probs.max(1) < thr)] = ns_idx
    return out


def gate_report(probs, y, ns_idx, thr):
    """word_acc: share of word clips that get the right word. false_word: share of no_sign clips that get a word."""
    p = decide(probs, ns_idx, thr)
    word = y != ns_idx
    return dict(threshold=round(float(thr), 3), word_acc=float((p[word] == y[word]).mean()),
                word_rejected=float((p[word] == ns_idx).mean()),
                false_word=float((p[~word] != ns_idx).mean()) if (~word).any() else None)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="vsl_seq")
    ap.add_argument("--work", default="vsl_lstm")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--units", type=int, default=96, help="LSTM units per direction")
    ap.add_argument("--model", choices=["bilstm", "conformer", "transformer"], default="bilstm",
                    help="bilstm (default), conformer (Conv1D + self-attention, best for large vocab), or transformer")
    ap.add_argument("--val-pct", type=float, default=15.0, help="percent of TRAIN videos held out for validation")
    ap.add_argument("--no-augment", action="store_true", help="turn off scale/noise augmentation")
    ap.add_argument("--mirror-aug", action="store_true",
                    help="also mirror (swap hands, flip x). Only for words that are not left/right-specific")
    ap.add_argument("--label-smoothing", type=float, default=0.0,
                    help="0 = off (default). Try 0.1 to reduce over-confidence on look-alike words")
    ap.add_argument("--patience", type=int, default=30, help="epochs without improvement before stopping")
    ap.add_argument("--monitor", choices=["val_loss", "val_acc", "val_macro_f1", "val_word_acc"], default="val_loss",
                    help="what early stopping and the best-model checkpoint watch (val_loss is steadier)")
    ap.add_argument("--min-delta", type=float, default=0.0005, help="smallest change that counts as improvement")
    ap.add_argument("--dropout", type=float, default=0.3, help="dropout in the model (0.3 default)")
    ap.add_argument("--weight-decay", type=float, default=0.0,
                    help="AdamW weight decay, e.g. 1e-4. 0 = plain Adam")
    ap.add_argument("--clipnorm", type=float, default=1.0, help="gradient clipping norm (0 = off)")
    ap.add_argument("--nosign", default=None,
                    help="nosign.npz from build_no_sign.py: adds the 'no_sign' class (resting / not signing)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--require-gpu", action="store_true", help="stop if TensorFlow cannot see the GPU")
    ap.add_argument("--frame-drop", type=float, default=0.0,
                    help="hide this share of frames at random during training (try 0.25). 0 = off")
    ap.add_argument("--nosign-max", type=int, default=0,
                    help="cap the no_sign TRAIN sequences at this many (random). 0 = use all. "
                         "Set near the word training total so resting does not dominate. Val/test are not capped.")
    # ---- accuracy options (all off by default, so old runs are reproducible)
    ap.add_argument("--fill-gaps", type=int, default=0,
                    help="fill runs of up to this many missing-hand frames by interpolation, in every split "
                         "(try 8). Saved in inference_config.json; the live demo applies the same fill")
    ap.add_argument("--min-hand-visible", type=float, default=0.0,
                    help="drop TRAIN word clips where a hand is found in fewer than this share of frames (try 0.3). "
                         "Such clips teach the model to output words with no hands visible")
    ap.add_argument("--standardize", action="store_true", help="standardise features with train mean/std (in the graph)")
    ap.add_argument("--deltas", action="store_true", help="add frame-to-frame motion features (in the graph)")
    ap.add_argument("--conv", action="store_true", help="temporal convolutions before the BiLSTM")
    ap.add_argument("--lstm-layers", type=int, default=1, help="stacked BiLSTM layers (1 = as before)")
    ap.add_argument("--time-warp", type=float, default=0.0,
                    help="random speed/offset augmentation: keep 1-x .. 100%% of the clip (try 0.2)")
    ap.add_argument("--domain-aug", action="store_true",
                    help="enable mobile & cross-camera augmentations (aspect jitter, +-10 deg roll, low-FPS, edge pad, hand drop)")
    ap.add_argument("--extra-train", nargs="*", default=[],
                    help="extra .npz files (with X, y arrays) appended ONLY to training split (val/test untouched)")
    ap.add_argument("--max-false-word", type=float, default=0.05,
                    help="choose the confidence threshold on VALIDATION so at most this share of no_sign clips "
                         "produce a word. Saved to inference_config.json as conf_threshold for the live demo")
    a = ap.parse_args()
    global FRAME_DROP, TIME_WARP, DOMAIN_AUG
    FRAME_DROP = a.frame_drop
    TIME_WARP = a.time_warp
    DOMAIN_AUG = a.domain_aug
    FRONT.update(deltas=a.deltas, conv=a.conv)
    if FRAME_DROP:
        print(f"frame masking during training: {FRAME_DROP:.0%} of frames hidden at random")
    if DOMAIN_AUG:
        print("domain augmentation ON: aspect-ratio jitter, +-10 deg roll, shift, low-FPS, edge pad, hand drop")

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        print(f"TensorFlow GPU: {gpus[0].name} (memory growth on)")
    else:
        msg = ("TensorFlow sees NO GPU, so training runs on CPU. Usually the CUDA/cuDNN versions do not match "
               "TensorFlow 2.15 (needs CUDA 12.2 and cuDNN 8.9). See the GPU notes.")
        if a.require_gpu:
            sys.exit(msg)
        print("WARNING:", msg)

    tf.keras.utils.set_random_seed(a.seed)
    data_path = Path(a.data) / "dataset.npz"
    if not data_path.exists():
        sys.exit(f"Not found: {data_path}. Run prepare_vsl_sequences.py first.")
    d = dict(np.load(data_path))
    if a.fill_gaps:
        for k in ("X_train", "X_val", "X_test"):
            if k in d:
                d[k] = vf.fill_hand_gaps_batch(d[k], a.fill_gaps)
        print(f"hand gaps of up to {a.fill_gaps} frames filled by interpolation")
    if a.min_hand_visible > 0:
        share = vf.hand_present_share(d["X_train"])
        keep = share >= a.min_hand_visible
        print(f"dropped {int((~keep).sum())} train word clips with hands in < {a.min_hand_visible:.0%} of frames")
        for k in ("X_train", "y_train", "vid_train"):
            d[k] = d[k][keep]
    Xtr, ytr, vtr = d["X_train"], d["y_train"], d["vid_train"]
    for extra_p in a.extra_train:
        ep = Path(extra_p)
        if not ep.exists():
            sys.exit(f"Extra train file not found: {ep}")
        ed = np.load(ep)
        ex = ed["X_train"] if "X_train" in ed else ed["X"]
        ey = ed["y_train"] if "y_train" in ed else ed["y"]
        ev = ed["vid_train"] if "vid_train" in ed else (ed["vid"] if "vid" in ed else np.array([f"{ep.stem}_{i}" for i in range(len(ey))]))
        if a.fill_gaps:
            ex = vf.fill_hand_gaps_batch(ex, a.fill_gaps)
        if a.min_hand_visible > 0:
            ek = vf.hand_present_share(ex) >= a.min_hand_visible
            ex, ey, ev = ex[ek], ey[ek], ev[ek]
        Xtr = np.concatenate([Xtr, ex], axis=0)
        ytr = np.concatenate([ytr, ey], axis=0)
        vtr = np.concatenate([vtr, ev], axis=0)
        del ed, ex, ey, ev
        gc.collect()
        print(f"+ extra train {ep.name}: train total now {len(ytr)}")
    Xte, yte, vte = d["X_test"], d["y_test"], d["vid_test"]
    classes = json.loads((Path(a.data) / "labels.json").read_text(encoding="utf-8"))
    ns = None
    if a.nosign:
        ns = dict(np.load(a.nosign))
        if a.fill_gaps:
            for k in ("X_train", "X_val", "X_test"):
                ns[k] = vf.fill_hand_gaps_batch(ns[k], a.fill_gaps)
        if a.nosign_max and len(ns["X_train"]) > a.nosign_max:
            keep = np.random.default_rng(a.seed).choice(len(ns["X_train"]), a.nosign_max, replace=False)
            ns["X_train"] = ns["X_train"][keep]
            print(f"no_sign train capped to {a.nosign_max} sequences (random)")
        classes = classes + ["no_sign"]
    n = len(classes)
    ns_idx = n - 1 if ns is not None else None
    if len(Xtr) == 0 or len(Xte) == 0:
        sys.exit("Train or test set is empty. Check the prepare step output.")
    if ns is not None and ns["X_train"].shape[1:] != Xtr.shape[1:]:
        sys.exit(f"Feature mismatch: word data {Xtr.shape[1:]} vs no_sign {ns['X_train'].shape[1:]}. "
                 "Rebuild nosign.npz with the same VSL_FEATURES setting as the word data (v2 = 64 x 183).")
    print(f"train videos {len(Xtr)} | test videos {len(Xte)} | words {n}")

    if "X_val" in d and len(d["X_val"]) > 0:
        # explicit validation split (e.g. signer-disjoint from cluster_signers.py)
        Xa, ya = Xtr, ytr
        Xv, yv = d["X_val"], d["y_val"]
        print(f"fit {len(Xa)} | validation {len(Xv)} (explicit split)")
    else:
        # validation split by video: every video's frames stay on one side
        gss = GroupShuffleSplit(1, test_size=a.val_pct / 100, random_state=a.seed)
        i_tr, i_va = next(gss.split(Xtr, ytr, groups=vtr))
        Xa, ya = Xtr[i_tr], ytr[i_tr]
        Xv, yv = Xtr[i_va], ytr[i_va]
        print(f"fit {len(Xa)} | validation {len(Xv)} (grouped by video)")
    del d
    gc.collect()

    if ns is not None:
        # no_sign is added AFTER the word split, so the word validation stays signer-disjoint
        Xa = np.concatenate([Xa, ns["X_train"]])
        ya = np.concatenate([ya, np.full(len(ns["X_train"]), ns_idx)])
        Xv = np.concatenate([Xv, ns["X_val"]])
        yv = np.concatenate([yv, np.full(len(ns["X_val"]), ns_idx)])
        Xte = np.concatenate([Xte, ns["X_test"]])
        yte = np.concatenate([yte, np.full(len(ns["X_test"]), ns_idx)])
        vte = np.concatenate([vte, ns["vid_test"]])
        print(f"+ no_sign: fit {len(ns['X_train'])} | val {len(ns['X_val'])} | test {len(ns['X_test'])}")
        print(f"fit total {len(Xa)} | validation total {len(Xv)} | test total {len(Xte)}")

    present = np.unique(ya)
    cw_vals = compute_class_weight("balanced", classes=present, y=ya)
    class_weight = {int(c): float(w) for c, w in zip(present, cw_vals)}

    if a.standardize:
        # statistics over real values only (chunked so 20k+ VSL400 clips stay under ~50 MB RAM)
        cnt = np.zeros(vf.FEAT, np.float64)
        s1 = np.zeros(vf.FEAT, np.float64)
        s2 = np.zeros(vf.FEAT, np.float64)
        for i in range(0, len(Xa), 1024):
            blk = Xa[i:i + 1024].reshape(-1, vf.FEAT).astype(np.float64)
            real = blk != 0
            cnt += real.sum(0)
            s1 += (blk * real).sum(0)
            s2 += ((blk * blk) * real).sum(0)
        cnt = np.maximum(cnt, 1.0)
        mean = s1 / cnt
        var = np.maximum(s2 / cnt - mean * mean, 1e-4)
        mean[vf.FLAG_IDX], var[vf.FLAG_IDX] = 0.0, 1.0          # flags stay 0/1
        FRONT["norm"] = (mean.astype(np.float32).tolist(), var.astype(np.float32).tolist())

    model = make_model(a.model, n, units=a.units, dropout=a.dropout, layers_n=a.lstm_layers)
    monitor = a.monitor
    mode = "min" if monitor == "val_loss" else "max"
    compile_model(model, a.lr, a.label_smoothing, weight_decay=a.weight_decay,
                  clipnorm=a.clipnorm if a.clipnorm > 0 else None)
    model.summary()

    work = Path(a.work)
    (work / "report").mkdir(parents=True, exist_ok=True)
    cbs = [
        ValMetrics(Xv, yv, ns_idx, a.batch),        # first, so the metrics are in the logs the others read
        keras.callbacks.CSVLogger(str(work / "report" / "history.csv")),
        keras.callbacks.EarlyStopping(monitor=monitor, mode=mode, patience=a.patience,
                                      min_delta=a.min_delta, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5),
        keras.callbacks.ModelCheckpoint(str(work / "best.keras"), monitor=monitor, mode=mode,
                                        save_best_only=True),
    ]
    model.fit(make_ds(Xa, ya, True, a.batch, a.seed, n, use_aug=not a.no_augment,
                      mirror=a.mirror_aug, smoothing=a.label_smoothing),
              validation_data=make_ds(Xv, yv, False, a.batch, a.seed, n, smoothing=a.label_smoothing),
              epochs=a.epochs, class_weight=class_weight, callbacks=cbs, verbose=2)

    # ---- test on held-out videos
    probs = model.predict(Xte, batch_size=a.batch, verbose=0)
    pred = probs.argmax(axis=1)
    t1 = float((pred == yte).mean())
    t5 = top_k(probs, yte, 5)
    rep = classification_report(yte, pred, labels=list(range(n)), target_names=classes,
                                zero_division=0, output_dict=True)
    print(f"\n=== TEST (held-out videos, {len(yte)}) ===")
    print(f"top-1 accuracy: {t1:.3f}   top-5 accuracy: {t5:.3f}   macro F1: {rep['macro avg']['f1-score']:.3f}")
    word_labels = [i for i in range(n) if i != ns_idx]
    word_f1 = float(f1_score(yte, pred, labels=[i for i in word_labels if (yte == i).any()],
                             average="macro", zero_division=0))
    ytr_all = np.concatenate([ytr, np.full(len(ns["X_train"]), ns_idx)]) if ns is not None else ytr
    diag = diagnose(classes, yte, probs, ytr_all, vte, work)
    summary = dict(top1=t1, top5=t5, macro_f1=rep["macro avg"]["f1-score"], word_macro_f1=word_f1,
                   n_test=int(len(yte)), n_classes=n, n_train=int(len(Xa)), n_val=int(len(Xv)),
                   label_smoothing=a.label_smoothing, mirror_aug=a.mirror_aug, **diag)

    # ---- confidence threshold chosen on VALIDATION (flaw F1), then reported once on test
    conf_thr = 0.0
    if ns_idx is not None:
        pv = model.predict(Xv, batch_size=a.batch, verbose=0)
        grid = np.round(np.arange(0.0, 0.96, 0.05), 2)
        val_rows = [gate_report(pv, yv, ns_idx, t) for t in grid]
        ok = [r for r in val_rows if r["false_word"] is not None and r["false_word"] <= a.max_false_word]
        best = ok[0] if ok else max(val_rows, key=lambda r: r["word_acc"] - r["false_word"])
        conf_thr = best["threshold"]
        at_argmax, at_thr = gate_report(probs, yte, ns_idx, 0.0), gate_report(probs, yte, ns_idx, conf_thr)
        pd.DataFrame(val_rows).to_csv(work / "report" / "threshold_val.csv", index=False)
        print(f"\nThreshold chosen on validation (no_sign clips giving a word <= {a.max_false_word:.0%}): {conf_thr}")
        print(f"  TEST at argmax:     word acc {at_argmax['word_acc']:.3f}  words rejected "
              f"{at_argmax['word_rejected']:.3f}  rest clips giving a word {at_argmax['false_word']:.3f}")
        print(f"  TEST at threshold:  word acc {at_thr['word_acc']:.3f}  words rejected "
              f"{at_thr['word_rejected']:.3f}  rest clips giving a word {at_thr['false_word']:.3f}")
        summary.update(word_only_acc=at_argmax["word_acc"], test_at_argmax=at_argmax, test_at_threshold=at_thr,
                       val_at_threshold=best, conf_threshold=conf_thr)
    else:
        summary.update(word_only_acc=t1)
    print(f"word-only accuracy {summary['word_only_acc']:.3f}   word macro F1 {word_f1:.3f}")

    # ---- export
    model.save(work / "vsl_model.keras")
    # same weights, but batch 1 and unrolled LSTM so the TFLite converter gets static shapes
    export_model = make_model(a.model, n, units=a.units, batch=1, unroll=True, dropout=a.dropout,
                              layers_n=a.lstm_layers)
    export_model.set_weights(model.get_weights())
    fp32 = tf.lite.TFLiteConverter.from_keras_model(export_model).convert()
    (work / "vsl_model_fp32.tflite").write_bytes(fp32)
    conv16 = tf.lite.TFLiteConverter.from_keras_model(export_model)
    conv16.optimizations = [tf.lite.Optimize.DEFAULT]
    conv16.target_spec.supported_types = [tf.float16]
    fp16 = conv16.convert()
    (work / "vsl_model_fp16.tflite").write_bytes(fp16)
    conv8 = tf.lite.TFLiteConverter.from_keras_model(export_model)
    conv8.optimizations = [tf.lite.Optimize.DEFAULT]
    int8_m = conv8.convert()
    (work / "vsl_model_int8.tflite").write_bytes(int8_m)
    print(f"\nExported: fp32 {len(fp32) / 1e6:.2f} MB, fp16 {len(fp16) / 1e6:.2f} MB, int8 {len(int8_m) / 1e6:.2f} MB")

    # ---- check TFLite == Keras on up to 200 evenly-spaced test videos (fp32)
    interp = tf.lite.Interpreter(model_content=fp32)
    interp.allocate_tensors()
    inp, outp = interp.get_input_details()[0], interp.get_output_details()[0]
    chk = np.linspace(0, len(Xte) - 1, min(len(Xte), 200)).round().astype(int)
    tf_probs = []
    for i in chk:
        interp.set_tensor(inp["index"], Xte[i][None].astype(np.float32))
        interp.invoke()
        tf_probs.append(interp.get_tensor(outp["index"])[0])
    tf_probs = np.array(tf_probs)
    max_diff = float(np.abs(tf_probs - probs[chk]).max())
    agree = float((tf_probs.argmax(1) == pred[chk]).mean())
    print(f"TFLite vs Keras ({len(chk)} clips): max probability difference {max_diff:.2e}, same top-1 on {agree * 100:.1f}%")
    summary.update(tflite_max_prob_diff=max_diff, tflite_top1_agreement=agree)

    (work / "labels.json").write_text(json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8")
    (work / "inference_config.json").write_text(json.dumps(dict(
        files="vsl_model_fp16.tflite (or fp32)",
        input_shape=[1, vf.SEQ_LEN, vf.FEAT],
        feature=("v2 body-aware: hands + contact + upper body + face touch points + head/torso, positions relative "
                 "to the neck in shoulder widths (vsl_features_v2.py)" if vf.IS_V2 else
                 "v1 hands only: 2 hand slots x 66 values (vsl_features_v1.py)"),
        model=a.model, dropout=a.dropout, weight_decay=a.weight_decay, monitor=monitor,
        patience=a.patience, min_delta=a.min_delta,
        sampling=f"{vf.SEQ_LEN} evenly spaced frames per video (vsl_features.sample_indices)",
        fill_gaps=a.fill_gaps, conf_threshold=conf_thr, max_false_word=a.max_false_word,
        standardize=a.standardize, deltas=a.deltas, conv=a.conv, lstm_layers=a.lstm_layers,
        min_hand_visible=a.min_hand_visible, time_warp=a.time_warp, data=str(a.data), nosign=a.nosign,
        labels="labels.json", output="softmax over labels"), indent=2, ensure_ascii=False), encoding="utf-8")
    (work / "report" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\nReport in {work / 'report'}; model in {work}")


if __name__ == "__main__":
    main()
