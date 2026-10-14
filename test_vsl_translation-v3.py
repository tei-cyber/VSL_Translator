import os
import sys
import json
import time
import argparse
from pathlib import Path
import numpy as np

# Suppress noisy TensorFlow/MediaPipe warnings on low-spec hardware
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.linear_model import SGDClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, accuracy_score
    import joblib
except ImportError:
    print("❌ scikit-learn is not installed. Run: pip install scikit-learn joblib")
    sys.exit(1)

# ==============================================================================
# Configuration & Constants
# ==============================================================================
FIXED_SEQ_LEN = 30  # Standardize all gesture clips to 30 temporal frames (~1 sec)
FEATURES_PER_HAND = 63  # 21 landmarks * 3 coords (x, y, z)
TOTAL_FEATURES_PER_FRAME = 126  # Two hands (Left + Right) = 42 landmarks * 3
MODEL_PATH = "vsl_mediapipe_model.pkl"
LABEL_MAP_PATH = "vsl_label_map.json"
REPORT_PATH = "classification_report.txt"


def get_mediapipe_modules():
    """Lazy loader for MediaPipe to allow running keypoint mode without mediapipe installed."""
    try:
        import mediapipe as mp
        return mp.solutions.hands, mp.solutions.drawing_utils
    except ImportError:
        print("❌ MediaPipe is not installed. Run: pip install mediapipe")
        sys.exit(1)


def resolve_default_vsl_dir(user_path=None):
    """
    Resolves the VSL v2 dataset root directory with smart fallback checks.
    """
    candidates = []
    if user_path:
        candidates.append(Path(user_path))
    candidates.extend([
        Path("./datasets/positive/vsl_v2"),
        Path("./datasets/positives/vsl_v2"),
        Path("./datasets/vsl_v2"),
        Path("./datasets/negatives/vsl_v2"),
        Path("./vsl_v2"),
    ])

    for c in candidates:
        if c.exists():
            return c
    return Path(user_path) if user_path else Path("./datasets/positive/vsl_v2")


def clean_gloss_name(folder_name):
    """
    Cleans gloss folder names (e.g., 'An ủi (3 videos)' -> 'An ủi').
    """
    return folder_name.split(" (")[0].strip()


def extract_frame_landmarks(results):
    """
    Extracts and normalizes 3D coordinates for both hands from MediaPipe results.
    Returns a 126-dimensional flat vector (63 for Left, 63 for Right).
    Missing hands are padded with zeros.
    """
    left_hand = np.zeros(FEATURES_PER_HAND, dtype=np.float32)
    right_hand = np.zeros(FEATURES_PER_HAND, dtype=np.float32)

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            label = handedness.classification[0].label  # "Left" or "Right"
            coords = []
            
            # Wrist joint (Landmark 0) serves as origin for translation invariance
            base_x = hand_landmarks.landmark[0].x
            base_y = hand_landmarks.landmark[0].y
            base_z = hand_landmarks.landmark[0].z

            # Palm scale normalization (distance from wrist to middle finger MCP)
            scale = np.sqrt(
                (hand_landmarks.landmark[9].x - base_x)**2 +
                (hand_landmarks.landmark[9].y - base_y)**2 +
                (hand_landmarks.landmark[9].z - base_z)**2
            )
            if scale < 1e-4:
                scale = 1.0

            for lm in hand_landmarks.landmark:
                coords.extend([
                    (lm.x - base_x) / scale,
                    (lm.y - base_y) / scale,
                    (lm.z - base_z) / scale
                ])

            if label == "Left":
                left_hand = np.array(coords, dtype=np.float32)
            else:
                right_hand = np.array(coords, dtype=np.float32)

    return np.concatenate([left_hand, right_hand])


def process_video_clip(video_path, hands_detector, target_frames=FIXED_SEQ_LEN):
    """
    Reads a video clip, samples/interpolates to target_frames, and returns
    a matrix of shape (target_frames, 126).
    """
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    raw_frames = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        # Downscale frame for speed on low-power Intel Atom CPU
        h, w = frame.shape[:2]
        if w > 480:
            frame = cv2.resize(frame, (480, int(h * (480 / w))))
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = hands_detector.process(rgb_frame)
        vec = extract_frame_landmarks(results)
        raw_frames.append(vec)

    cap.release()

    if not raw_frames:
        return None

    raw_frames = np.array(raw_frames)
    total_raw = len(raw_frames)

    # Uniform temporal resample to FIXED_SEQ_LEN
    indices = np.linspace(0, total_raw - 1, target_frames).astype(int)
    sampled_seq = raw_frames[indices]
    return sampled_seq


def process_keypoint_array(npy_path, target_frames=FIXED_SEQ_LEN):
    """
    Loads pre-extracted VSL v2 MediaPipe keypoints from a .npy file.
    VSL v2 stores keypoints typically as (T, 76, 3) or (T, 42, 3) or (T, 126).
    Extracts the 42 hand joints (126 coordinates) and resamples to target_frames.
    """
    try:
        arr = np.load(str(npy_path), allow_pickle=True)
    except Exception:
        return None

    if arr is None or arr.size == 0:
        return None

    # Handle shape variants
    if arr.ndim == 3:
        num_landmarks = arr.shape[1]
        if num_landmarks >= 75:
            # MediaPipe Holistic: last 42 landmarks correspond to Left + Right hands
            hand_pts = arr[:, -42:, :]  # (T, 42, 3)
            flat = hand_pts.reshape(arr.shape[0], -1)  # (T, 126)
        elif num_landmarks in (42, 21):
            flat = arr.reshape(arr.shape[0], -1)
        else:
            flat = arr.reshape(arr.shape[0], -1)
    elif arr.ndim == 2:
        if arr.shape[1] > 126:
            flat = arr[:, -126:]
        else:
            flat = arr
    else:
        return None

    total_raw = len(flat)
    if total_raw <= 0:
        return None

    indices = np.linspace(0, total_raw - 1, target_frames).astype(int)
    sampled_seq = flat[indices]

    # Pad with zeros if less than 126 features
    if sampled_seq.shape[1] < TOTAL_FEATURES_PER_FRAME:
        pad_width = TOTAL_FEATURES_PER_FRAME - sampled_seq.shape[1]
        sampled_seq = np.pad(sampled_seq, ((0, 0), (0, pad_width)), mode='constant')
    elif sampled_seq.shape[1] > TOTAL_FEATURES_PER_FRAME:
        sampled_seq = sampled_seq[:, :TOTAL_FEATURES_PER_FRAME]

    return sampled_seq


def prepare_dataset(vsl_dir, max_classes=None, max_samples_per_class=None, force_video=False):
    """
    Extracts features from the VSL v2 dataset using the structure defined in `vslv2_dataset_structure.txt`.
    Supports FULL dataset training when max_classes or max_samples_per_class is None or <= 0.
    """
    vsl_path = resolve_default_vsl_dir(vsl_dir)
    print(f"\n📂 Reading VSL v2 dataset root: {vsl_path.resolve()}")

    if not vsl_path.exists():
        print(f"❌ VSL v2 directory not found at: {vsl_path}")
        print("Please check where your dataset is extracted (e.g., ./datasets/positive/vsl_v2).")
        return False

    # Check for precomputed keypoint folders
    keypoint_roots = [
        vsl_path / "processed" / "processed" / "keypoints_splited" / "train",
        vsl_path / "processed" / "processed" / "keypoints_splited" / "test",
        vsl_path / "processed_augmented" / "processed_augmented" / "keypoints_splited" / "train",
        vsl_path / "keypoints_splited" / "train",
        vsl_path / "keypoints_splited" / "test",
    ]
    existing_kp_roots = [d for d in keypoint_roots if d.exists() and any(d.iterdir())]

    use_keypoints = (len(existing_kp_roots) > 0) and not force_video

    if use_keypoints:
        print("✨ Detected pre-extracted VSL v2 MediaPipe keypoint files (.npy)!")
        print("⚡ Loading precomputed keypoints directly (fast & memory-efficient).")
        return load_from_precomputed_keypoints(existing_kp_roots, max_classes, max_samples_per_class)
    else:
        print("🎥 Scanning for VSL v2 video clips to extract MediaPipe landmarks from frames...")
        return extract_from_video_folders(vsl_path, max_classes, max_samples_per_class)


def load_from_precomputed_keypoints(kp_roots, max_classes, max_samples_per_class):
    """
    Builds feature matrix from existing .npy keypoint directories.
    Handles full training (all 472+ classes and all samples) smoothly with periodic progress logs.
    """
    class_dict = {}
    print("🔍 Scanning keypoint directory tree...")
    for root in kp_roots:
        for class_dir in root.iterdir():
            if class_dir.is_dir():
                c_name = clean_gloss_name(class_dir.name)
                files = list(class_dir.glob("*.npy"))
                if files:
                    if c_name not in class_dict:
                        class_dict[c_name] = []
                    class_dict[c_name].extend(files)

    total_available_classes = len(class_dict)
    if total_available_classes == 0:
        print("❌ No .npy files found inside keypoint directories!")
        return False

    # Determine class selection
    all_classes_sorted = sorted(list(class_dict.keys()))
    if max_classes is None or max_classes <= 0 or max_classes >= total_available_classes:
        selected_classes = all_classes_sorted
        print(f"🔥 FULL DATASET MODE: Selected ALL {len(selected_classes)} classes!")
    else:
        selected_classes = all_classes_sorted[:max_classes]
        print(f"🎯 Selected {len(selected_classes)} of {total_available_classes} classes (preview: {selected_classes[:5]}...)")

    label_map = {name: idx for idx, name in enumerate(selected_classes)}
    with open(LABEL_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(label_map, f, ensure_ascii=False, indent=2)

    X_data = []
    y_data = []
    total_classes = len(selected_classes)
    total_files_processed = 0

    print(f"\n🚀 Loading keypoints across {total_classes} classes...")
    start_time = time.time()

    for idx, class_name in enumerate(selected_classes, start=1):
        all_class_files = class_dict[class_name]
        if max_samples_per_class is None or max_samples_per_class <= 0:
            files = all_class_files
        else:
            files = all_class_files[:max_samples_per_class]

        # Log progress periodically or on full train
        if idx % 25 == 0 or idx == 1 or idx == total_classes:
            elapsed = time.time() - start_time
            print(f"  [{idx:3d}/{total_classes:3d}] Class '{class_name}' ({len(files)} files) | Total samples: {len(X_data)} | Elapsed: {elapsed:.1f}s")

        for f_path in files:
            seq = process_keypoint_array(f_path)
            if seq is not None and np.count_nonzero(seq) > 0:
                mean_feat = np.mean(seq, axis=0)
                std_feat = np.std(seq, axis=0)
                motion_feat = seq[-1] - seq[0]
                summary_vec = np.concatenate([mean_feat, std_feat, motion_feat]).astype(np.float32)
                X_data.append(summary_vec)
                y_data.append(label_map[class_name])
                total_files_processed += 1

    X_arr = np.array(X_data, dtype=np.float32)
    y_arr = np.array(y_data, dtype=np.int32)

    total_time = time.time() - start_time
    mem_mb = X_arr.nbytes / (1024 * 1024)
    print(f"\n✅ Processing complete in {total_time:.2f}s!")
    print(f"📊 Features shape: {X_arr.shape} ({mem_mb:.2f} MB in RAM) | Labels shape: {y_arr.shape}")
    print(f"📁 Extracted {len(X_arr)} samples across {total_classes} classes.")

    np.save("X_features.npy", X_arr)
    np.save("y_labels.npy", y_arr)
    print("💾 Saved feature matrices to X_features.npy and y_labels.npy")
    return True


def extract_from_video_folders(vsl_path, max_classes, max_samples_per_class):
    """
    Searches for video directories in VSL v2 and extracts MediaPipe coordinates.
    """
    mp_hands_cls, _ = get_mediapipe_modules()

    video_roots = [
        vsl_path / "processed" / "processed" / "frame_splited" / "train",
        vsl_path / "processed" / "processed" / "frame_splited" / "test",
        vsl_path / "raw" / "raw" / "online_sourced" / "train",
        vsl_path / "raw" / "raw" / "online_sourced" / "test",
        vsl_path / "frame_splited" / "train",
        vsl_path / "frame_splited" / "test",
    ]
    existing_video_roots = [d for d in video_roots if d.exists()]

    class_dict = {}
    if existing_video_roots:
        for r in existing_video_roots:
            for d in r.iterdir():
                if d.is_dir():
                    c_name = clean_gloss_name(d.name)
                    vids = list(d.glob("*.mp4")) + list(d.glob("*.avi"))
                    if vids:
                        if c_name not in class_dict:
                            class_dict[c_name] = []
                        class_dict[c_name].extend(vids)
    else:
        for d in vsl_path.rglob("*"):
            if d.is_dir() and (list(d.glob("*.mp4")) or list(d.glob("*.avi"))):
                c_name = clean_gloss_name(d.name)
                vids = list(d.glob("*.mp4")) + list(d.glob("*.avi"))
                if vids and c_name not in class_dict:
                    class_dict[c_name] = vids

    total_available_classes = len(class_dict)
    if total_available_classes == 0:
        print("❌ No video files found in VSL v2 directories!")
        return False

    all_classes_sorted = sorted(list(class_dict.keys()))
    if max_classes is None or max_classes <= 0 or max_classes >= total_available_classes:
        selected_classes = all_classes_sorted
        print(f"🔥 FULL VIDEO MODE: Selected ALL {len(selected_classes)} classes!")
    else:
        selected_classes = all_classes_sorted[:max_classes]
        print(f"🎯 Selected {len(selected_classes)} of {total_available_classes} classes for video extraction.")

    label_map = {name: idx for idx, name in enumerate(selected_classes)}
    with open(LABEL_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(label_map, f, ensure_ascii=False, indent=2)

    X_data = []
    y_data = []
    total_classes = len(selected_classes)

    with mp_hands_cls.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.3
    ) as detector:
        for idx, class_name in enumerate(selected_classes, start=1):
            all_vids = class_dict[class_name]
            files = all_vids if (max_samples_per_class is None or max_samples_per_class <= 0) else all_vids[:max_samples_per_class]

            if idx % 10 == 0 or idx == 1 or idx == total_classes:
                print(f"  [{idx:3d}/{total_classes:3d}] MediaPipe processing '{class_name}' ({len(files)} clips)...")

            for v_path in files:
                seq = process_video_clip(v_path, detector)
                if seq is not None and np.count_nonzero(seq) > 0:
                    mean_feat = np.mean(seq, axis=0)
                    std_feat = np.std(seq, axis=0)
                    motion_feat = seq[-1] - seq[0]
                    summary_vec = np.concatenate([mean_feat, std_feat, motion_feat]).astype(np.float32)
                    X_data.append(summary_vec)
                    y_data.append(label_map[class_name])

    X_arr = np.array(X_data, dtype=np.float32)
    y_arr = np.array(y_data, dtype=np.int32)

    print(f"\n✅ Video extraction complete! Features shape: {X_arr.shape}, Labels shape: {y_arr.shape}")
    np.save("X_features.npy", X_arr)
    np.save("y_labels.npy", y_arr)
    return True


def train_classifier(model_type="rf", n_trees=100, max_depth=16):
    """
    Trains a classifier on the extracted features.
    Optimized for both small subsets and FULL multi-class (472 glosses) datasets.
    Safely handles classes with rare samples without throwing StratifiedKFold exceptions.
    """
    print("\n🚀 Preparing dataset for training...")
    if not os.path.exists("X_features.npy") or not os.path.exists("y_labels.npy"):
        print("❌ Feature files missing. Run with --extract first.")
        return

    X = np.load("X_features.npy")
    y = np.load("y_labels.npy")

    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        label_map = json.load(f)
    num_classes = len(label_map)
    target_names = [k for k, v in sorted(label_map.items(), key=lambda item: item[1])]

    print(f"📊 Dataset size: {len(X)} samples across {num_classes} classes.")

    # Check minimum class counts to prevent stratify crashes on rare classes
    unique_classes, counts = np.unique(y, return_counts=True)
    min_count = np.min(counts)
    can_stratify = (min_count >= 2) and (len(unique_classes) == num_classes)

    if can_stratify:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
    else:
        print(f"⚠️ Notice: Some classes have only {min_count} sample(s). Using randomized split without stratification.")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)

    print(f"🏋️ Train samples: {len(X_train)} | Test samples: {len(X_test)}")

    # Model selection
    cpu_cores = min(os.cpu_count() or 1, 4)
    print(f"⚙️ Training model [{model_type.upper()}] with {cpu_cores} CPU threads...")
    start_train = time.time()

    if model_type == "rf":
        clf = RandomForestClassifier(
            n_estimators=n_trees,
            max_depth=max_depth,
            max_features="sqrt",
            random_state=42,
            n_jobs=cpu_cores
        )
    elif model_type == "mlp":
        clf = MLPClassifier(
            hidden_layer_sizes=(256, 128),
            max_iter=250,
            early_stopping=True,
            n_iter_no_change=10,
            random_state=42
        )
    elif model_type == "linear":
        clf = SGDClassifier(
            loss="modified_huber",
            penalty="l2",
            alpha=1e-4,
            max_iter=1000,
            tol=1e-3,
            random_state=42
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    clf.fit(X_train, y_train)
    train_duration = time.time() - start_train
    print(f"⏱️ Training completed in {train_duration:.2f} seconds!")

    # Evaluation
    train_acc = clf.score(X_train, y_train)
    test_acc = clf.score(X_test, y_test)
    print(f"\n📈 Results Summary:")
    print(f"   • Training Accuracy: {train_acc * 100:.2f}%")
    print(f"   • Test Accuracy:     {test_acc * 100:.2f}%")

    y_pred = clf.predict(X_test)
    labels_all = list(range(num_classes))
    full_report = classification_report(y_test, y_pred, labels=labels_all, target_names=target_names, zero_division=0)

    # Save detailed classification report to disk
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(f"VSL Recognition Evaluation Report ({num_classes} Classes)\n")
        f.write(f"Model: {model_type} | Train Acc: {train_acc*100:.2f}% | Test Acc: {test_acc*100:.2f}%\n")
        f.write("=" * 60 + "\n\n")
        f.write(full_report)

    print(f"📄 Full classification report saved to {REPORT_PATH}")

    # For console, print a compact preview if classes are large
    if num_classes > 20:
        lines = full_report.strip().split("\n")
        print("\nClassification Report Summary (bottom averages):")
        print("\n".join(lines[-4:]))
    else:
        print("\nDetailed Classification Report:")
        print(full_report)

    # Save trained model with compression
    joblib.dump(clf, MODEL_PATH, compress=3)
    model_size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
    print(f"💾 Model saved to {MODEL_PATH} ({model_size_mb:.2f} MB)")


def live_translation_webcam():
    """
    Real-time continuous translation using live webcam feed.
    Implements debounce, pause-based word formation, and Vietnamese sentence assembly.
    """
    import cv2
    mp_hands_cls, mp_drawing_cls = get_mediapipe_modules()

    if not os.path.exists(MODEL_PATH) or not os.path.exists(LABEL_MAP_PATH):
        print("❌ Model or label map not found! Train the model first.")
        return

    print("📥 Loading model and vocabulary mapping...")
    clf = joblib.load(MODEL_PATH)
    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        label_map = json.load(f)
    inv_label_map = {v: k for k, v in label_map.items()}

    num_classes = len(label_map)
    print(f"✅ Loaded vocabulary with {num_classes} classes.")

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

    buffer = []
    sentence = []
    last_detected_time = time.time()
    last_word = ""

    print("\n🟢 Real-time VSL Translation Active! (Press 'q' to exit, 'c' to clear sentence)")

    with mp_hands_cls.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.3
    ) as detector:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame.flags.writeable = False
            results = detector.process(rgb_frame)

            # Draw hand skeleton overlay
            if results.multi_hand_landmarks:
                for hand_lms in results.multi_hand_landmarks:
                    mp_drawing_cls.draw_landmarks(frame, hand_lms, mp_hands_cls.HAND_CONNECTIONS)

            vec = extract_frame_landmarks(results)
            has_hand = np.count_nonzero(vec) > 0

            current_time = time.time()

            top_prediction_str = ""
            if has_hand:
                last_detected_time = current_time
                buffer.append(vec)
                if len(buffer) > FIXED_SEQ_LEN:
                    buffer.pop(0)

                # Predict once buffer has accumulated enough frames
                if len(buffer) == FIXED_SEQ_LEN:
                    seq = np.array(buffer)
                    mean_f = np.mean(seq, axis=0)
                    std_f = np.std(seq, axis=0)
                    motion_f = seq[-1] - seq[0]
                    feat = np.concatenate([mean_f, std_f, motion_f]).reshape(1, -1)

                    if hasattr(clf, "predict_proba"):
                        probs = clf.predict_proba(feat)[0]
                        max_prob = np.max(probs)
                        pred_idx = np.argmax(probs)
                    else:
                        pred_idx = clf.predict(feat)[0]
                        max_prob = 1.0

                    threshold = 0.50 if num_classes > 50 else 0.65
                    if max_prob >= threshold:
                        predicted_word = inv_label_map[pred_idx]
                        top_prediction_str = f"{predicted_word} ({max_prob*100:.0f}%)"
                        if predicted_word != last_word:
                            sentence.append(predicted_word)
                            last_word = predicted_word
                            print(f"👉 Recognized Sign: {predicted_word} ({max_prob*100:.1f}%)")
            else:
                # If no hand detected for > 1.2s, reset last_word to allow repeating identical signs
                if current_time - last_detected_time > 1.2:
                    last_word = ""

            # Display on screen
            sentence_text = " ".join(sentence[-6:])  # Show last 6 words
            cv2.rectangle(frame, (0, 0), (480, 65), (25, 25, 25), -1)
            cv2.putText(frame, f"VSL: {sentence_text}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            status_line = f"Live: {top_prediction_str}" if top_prediction_str else f"Vocab: {num_classes} signs | [C] Clear | [Q] Quit"
            cv2.putText(frame, status_line, (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)

            cv2.imshow("Real-Time VSL Translation", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                sentence.clear()
                print("🧹 Cleared sentence.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VSL Translation Pipeline using MediaPipe and VSL v2.")
    parser.add_argument("--vsl-dir", type=str, default="./datasets/positive/vsl_v2", help="Path to VSL v2 dataset directory")
    parser.add_argument("--extract", action="store_true", help="Extract/load features from VSL v2 dataset")
    parser.add_argument("--train", action="store_true", help="Train the classifier on extracted landmarks")
    parser.add_argument("--live", action="store_true", help="Launch live webcam translation")
    
    # Flags for dataset sizing
    parser.add_argument("--full", action="store_true", help="Full train: load ALL classes and ALL samples in VSL v2")
    parser.add_argument("--classes", type=int, default=15, help="Number of classes to extract/train (0 or -1 for ALL)")
    parser.add_argument("--samples", type=int, default=20, help="Max samples per class (0 or -1 for ALL)")
    
    # Model configuration
    parser.add_argument("--model-type", type=str, default="rf", choices=["rf", "mlp", "linear"],
                        help="Model algorithm: 'rf' (Random Forest), 'mlp' (Neural Net), or 'linear' (SGD)")
    parser.add_argument("--trees", type=int, default=100, help="Number of trees if using Random Forest (default: 100)")
    parser.add_argument("--max-depth", type=int, default=16, help="Max tree depth for Random Forest (default: 16)")
    
    parser.add_argument("--force-video", action="store_true", help="Force extracting from video clips even if .npy keypoints exist")
    args = parser.parse_args()

    # Determine class and sample limits
    if args.full:
        target_classes = None
        target_samples = None
    else:
        target_classes = None if (args.classes <= 0) else args.classes
        target_samples = None if (args.samples <= 0) else args.samples

    if args.extract:
        prepare_dataset(args.vsl_dir, max_classes=target_classes, max_samples_per_class=target_samples, force_video=args.force_video)
    elif args.train:
        train_classifier(model_type=args.model_type, n_trees=args.trees, max_depth=args.max_depth)
    elif args.live:
        live_translation_webcam()
    else:
        parser.print_help()
