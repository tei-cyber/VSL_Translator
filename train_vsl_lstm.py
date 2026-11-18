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
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight

import vsl_features as vf


# ----------------------------------------------------------------------------- model
def build_model(n_classes, units=96, dropout=0.3, batch=None, unroll=False):
    """unroll=True + a fixed batch size is used only for the TFLite export (the converter needs static shapes)."""
    inp = keras.Input((vf.SEQ_LEN, vf.FEAT), batch_size=batch, name="landmark_sequence")
    x = layers.Bidirectional(layers.LSTM(units, return_sequences=True, unroll=unroll), name="bilstm")(inp)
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
    x = layers.Dense(d, name="proj")(inp)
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


def make_model(kind, n_classes, units=96, batch=None, unroll=False):
    """kind = 'bilstm' (default) or 'transformer'. Both take the same features and produce the same outputs."""
    if kind == "transformer":
        return build_transformer(n_classes, batch=batch)
    return build_model(n_classes, units=units, batch=batch, unroll=unroll)


# ----------------------------------------------------------------------------- augmentation
MIRROR_SIGN_TF = tf.constant(vf.MIRROR_SIGN) if vf.MIRROR_SIGN is not None else None


def mirror_tf(x):
    """Mirror one (32, FEAT) sequence: swap the hands and negate x (a left-handed signer looks like this)."""
    x = tf.reshape(x, (vf.SEQ_LEN, vf.NUM_HANDS, vf.PER_HAND))
    x = tf.reverse(x, axis=[1]) * MIRROR_SIGN_TF
    return tf.reshape(x, (vf.SEQ_LEN, vf.FEAT))


FRAME_DROP = 0.0   # set from --frame-drop: probability of hiding each frame during training


def augment(x, y, n_classes, mirror=False, scale_jitter=0.1, noise_std=0.01, smoothing=0.0):
    # Mirror is OFF by default: it turns "move left" into "move right", so it changes the meaning
    # of direction words. Turn it on only if your words are not left/right-specific.
    if mirror:
        x = tf.cond(tf.random.uniform([]) < 0.5, lambda: mirror_tf(x), lambda: x)
    if FRAME_DROP > 0:
        # hide random frames (zeros = "no hand"), like the GISLR notebook's 25% frame masking
        keep = tf.cast(tf.random.uniform([vf.SEQ_LEN, 1]) >= FRAME_DROP, tf.float32)
        x = x * keep
    x = x * tf.random.uniform([], 1 - scale_jitter, 1 + scale_jitter)
    x = x + tf.random.normal(tf.shape(x), 0.0, noise_std)
    if smoothing > 0:
        y = tf.one_hot(y, n_classes) * (1 - smoothing) + smoothing / n_classes
    return x, y


def make_ds(X, y, training, batch, seed, n_classes, use_aug=True, mirror=False, smoothing=0.0):
    ds = tf.data.Dataset.from_tensor_slices((X.astype(np.float32), y.astype(np.int32)))
    if training:
        ds = ds.shuffle(len(X), seed=seed, reshuffle_each_iteration=True)
        if use_aug:
            ds = ds.map(lambda x, yy: augment(x, yy, n_classes, mirror, smoothing=smoothing),
                        num_parallel_calls=tf.data.AUTOTUNE)
        elif smoothing > 0:
            ds = ds.map(lambda x, yy: (x, tf.one_hot(yy, n_classes) * (1 - smoothing) + smoothing / n_classes),
                        num_parallel_calls=tf.data.AUTOTUNE)
    elif smoothing > 0:
        ds = ds.map(lambda x, yy: (x, tf.one_hot(yy, n_classes) * (1 - smoothing) + smoothing / n_classes),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def compile_model(model, lr, smoothing):
    """Returns the metric name to monitor for early stopping."""
    if smoothing > 0:
        # labels are already smoothed one-hot vectors, so use the categorical loss and accuracy
        loss = keras.losses.CategoricalCrossentropy()
        metrics = [keras.metrics.CategoricalAccuracy(name="acc"),
                   keras.metrics.TopKCategoricalAccuracy(k=5, name="top5")]
    else:
        loss = "sparse_categorical_crossentropy"
        metrics = [keras.metrics.SparseCategoricalAccuracy(name="acc"),
                   keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5")]
    model.compile(optimizer=keras.optimizers.Adam(lr), loss=loss, metrics=metrics)
    return "val_acc"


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


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="vsl_seq")
    ap.add_argument("--work", default="vsl_lstm")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--units", type=int, default=96, help="LSTM units per direction")
    ap.add_argument("--model", choices=["bilstm", "transformer"], default="bilstm",
                    help="bilstm (the baseline) or transformer (same features, same split)")
    ap.add_argument("--val-pct", type=float, default=15.0, help="percent of TRAIN videos held out for validation")
    ap.add_argument("--no-augment", action="store_true", help="turn off scale/noise augmentation")
    ap.add_argument("--mirror-aug", action="store_true",
                    help="also mirror (swap hands, flip x). Only for words that are not left/right-specific")
    ap.add_argument("--label-smoothing", type=float, default=0.0,
                    help="0 = off (default). Try 0.1 to reduce over-confidence on look-alike words")
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--nosign", default=None,
                    help="nosign.npz from build_no_sign.py: adds the 'no_sign' class (resting / not signing)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--require-gpu", action="store_true", help="stop if TensorFlow cannot see the GPU")
    ap.add_argument("--frame-drop", type=float, default=0.0,
                    help="hide this share of frames at random during training (try 0.25). 0 = off")
    ap.add_argument("--nosign-max", type=int, default=0,
                    help="cap the no_sign TRAIN sequences at this many (random). 0 = use all. "
                         "Set near the word training total so resting does not dominate. Val/test are not capped.")
    a = ap.parse_args()
    global FRAME_DROP
    FRAME_DROP = a.frame_drop
    if FRAME_DROP:
        print(f"frame masking during training: {FRAME_DROP:.0%} of frames hidden at random")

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
    d = np.load(data_path)
    Xtr, ytr, vtr = d["X_train"], d["y_train"], d["vid_train"]
    Xte, yte, vte = d["X_test"], d["y_test"], d["vid_test"]
    classes = json.loads((Path(a.data) / "labels.json").read_text(encoding="utf-8"))
    ns = None
    if a.nosign:
        ns = dict(np.load(a.nosign))
        if a.nosign_max and len(ns["X_train"]) > a.nosign_max:
            keep = np.random.default_rng(a.seed).choice(len(ns["X_train"]), a.nosign_max, replace=False)
            ns["X_train"] = ns["X_train"][keep]
            print(f"no_sign train capped to {a.nosign_max} sequences (random)")
        classes = classes + ["no_sign"]
    n = len(classes)
    ns_idx = n - 1 if ns is not None else None
    if len(Xtr) == 0 or len(Xte) == 0:
        sys.exit("Train or test set is empty. Check the prepare step output.")
    print(f"train videos {len(Xtr)} | test videos {len(Xte)} | words {n}")

    if "X_val" in d.files and len(d["X_val"]) > 0:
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

    model = make_model(a.model, n, units=a.units)
    monitor = compile_model(model, a.lr, a.label_smoothing)
    model.summary()

    work = Path(a.work)
    (work / "report").mkdir(parents=True, exist_ok=True)
    cbs = [
        keras.callbacks.EarlyStopping(monitor=monitor, mode="max", patience=a.patience, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5),
        keras.callbacks.ModelCheckpoint(str(work / "best.keras"), monitor=monitor, mode="max",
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
    ytr_all = np.concatenate([ytr, np.full(len(ns["X_train"]), ns_idx)]) if ns is not None else ytr
    diag = diagnose(classes, yte, probs, ytr_all, vte, work)
    summary = dict(top1=t1, top5=t5, macro_f1=rep["macro avg"]["f1-score"], n_test=int(len(yte)),
                   n_classes=n, n_train=int(len(Xa)), n_val=int(len(Xv)),
                   label_smoothing=a.label_smoothing, mirror_aug=a.mirror_aug, **diag)

    # ---- export
    model.save(work / "vsl_model.keras")
    # same weights, but batch 1 and unrolled LSTM so the TFLite converter gets static shapes
    export_model = make_model(a.model, n, units=a.units, batch=1, unroll=True)
    export_model.set_weights(model.get_weights())
    fp32 = tf.lite.TFLiteConverter.from_keras_model(export_model).convert()
    (work / "vsl_model_fp32.tflite").write_bytes(fp32)
    conv16 = tf.lite.TFLiteConverter.from_keras_model(export_model)
    conv16.optimizations = [tf.lite.Optimize.DEFAULT]
    conv16.target_spec.supported_types = [tf.float16]
    fp16 = conv16.convert()
    (work / "vsl_model_fp16.tflite").write_bytes(fp16)
    print(f"\nExported: fp32 {len(fp32) / 1e6:.2f} MB, fp16 {len(fp16) / 1e6:.2f} MB")

    # ---- check TFLite == Keras on the test set (fp32)
    interp = tf.lite.Interpreter(model_content=fp32)
    interp.allocate_tensors()
    inp, outp = interp.get_input_details()[0], interp.get_output_details()[0]
    tf_probs = []
    for x in Xte:
        interp.set_tensor(inp["index"], x[None].astype(np.float32))
        interp.invoke()
        tf_probs.append(interp.get_tensor(outp["index"])[0])
    tf_probs = np.array(tf_probs)
    max_diff = float(np.abs(tf_probs - probs).max())
    agree = float((tf_probs.argmax(1) == pred).mean())
    print(f"TFLite vs Keras: max probability difference {max_diff:.2e}, same top-1 on {agree * 100:.1f}% of videos")
    summary.update(tflite_max_prob_diff=max_diff, tflite_top1_agreement=agree)

    (work / "labels.json").write_text(json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8")
    (work / "inference_config.json").write_text(json.dumps(dict(
        files="vsl_model_fp16.tflite (or fp32)",
        input_shape=[1, vf.SEQ_LEN, vf.FEAT],
        feature=("v2 body-aware: hands + contact + upper body + face touch points + head/torso, positions relative "
                 "to the neck in shoulder widths (vsl_features_v2.py)" if vf.IS_V2 else
                 "v1 hands only: 2 hand slots x 66 values (vsl_features_v1.py)"),
        model=a.model,
        sampling=f"{vf.SEQ_LEN} evenly spaced frames per video (vsl_features.sample_indices)",
        labels="labels.json", output="softmax over labels"), indent=2, ensure_ascii=False), encoding="utf-8")
    (work / "report" / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\nReport in {work / 'report'}; model in {work}")


if __name__ == "__main__":
    main()
