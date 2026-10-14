import time
import cv2
import numpy as np
import mediapipe as mp

class VSLMediaPipeInference:
    """
    Real-time MediaPipe Hand Landmark Extractor for VSL Gesture Recognition.
    Extracts 21 3D joint landmarks per hand and computes normalized 63-element feature vectors.
    """
    def __init__(self, static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        self.mp_draw = mp.solutions.drawing_utils

    def extract_landmarks(self, frame):
        """
        Processes an RGB frame and extracts normalized 3D landmark features.

        Returns:
            annotated_frame: Frame with rendered hand skeleton
            hand_features: List of dictionaries containing:
                - 'label': Left or Right
                - 'score': Detection confidence
                - 'vector': 63-element float array (normalized relative to wrist & palm scale)
                - 'raw_landmarks': (21, 3) raw coordinate array
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        annotated_frame = frame.copy()
        hand_features = []

        if results.multi_hand_landmarks:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                # Render 21 landmark joints and skeleton connections
                self.mp_draw.draw_landmarks(
                    annotated_frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS
                )

                # Convert landmark list to (21, 3) numpy array [x, y, z]
                raw_landmarks = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])

                # 1. Translate Wrist (Landmark 0) to origin (0, 0, 0)
                wrist = raw_landmarks[0]
                normalized_landmarks = raw_landmarks - wrist

                # 2. Scale invariant normalization: divide by distance from Wrist (0) to Middle MCP (9)
                palm_scale = np.linalg.norm(normalized_landmarks[9])
                if palm_scale > 0:
                    normalized_landmarks = normalized_landmarks / palm_scale

                # Flatten into 63-element feature vector (21 joints * 3 coordinates)
                feature_vector = normalized_landmarks.flatten()

                hand_features.append({
                    'label': handedness.classification[0].label,
                    'score': handedness.classification[0].score,
                    'vector': feature_vector,
                    'raw_landmarks': raw_landmarks
                })

        return annotated_frame, hand_features

def main():
    print("=" * 60)
    print("🖐️  MediaPipe VSL Real-Time Feature Extraction Pipeline")
    print("=" * 60)

    pipeline = VSLMediaPipeInference(max_num_hands=2)

    # 0 = default webcam, or pass 'video.mp4' path
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Could not open webcam device (0).")
        print("💡 Tip: Replace `cap = cv2.VideoCapture(0)` with a path to a VSL video file.")
        return

    print("🎥 Live webcam pipeline active. Press 'q' in the OpenCV window to exit.")
    prev_time = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Mirror video feed
        frame = cv2.flip(frame, 1)

        # Extract MediaPipe 3D joint landmarks & feature vectors
        annotated_frame, features = pipeline.extract_landmarks(frame)

        # Calculate FPS
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time

        # Overlay statistics
        cv2.putText(annotated_frame, f"FPS: {int(fps)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Hands Detected: {len(features)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        if features:
            for hand in features:
                sample_vals = np.round(hand['vector'][:6], 3)
                print(f"\r[{hand['label']} Hand] Wrist-relative coords: {sample_vals}...", end="")

        cv2.imshow("VSL MediaPipe Landmark Detector", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n🛑 Pipeline closed.")

if __name__ == "__main__":
    main()
