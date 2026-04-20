import cv2
import numpy as np
import time
import tensorflow as tf
import mediapipe as mp

# ---------------------------
# TFLite Model
# ---------------------------
interpreter = tf.lite.Interpreter(model_path="//home//madhu//Desktop//I.mx FRDM code//dms.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

class_names = ["call", "drinking", "eyecls", "phone", "sleep", "smoke", "yawning"]

# ---------------------------
# Mediapipe FaceMesh
# ---------------------------
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Eye landmarks (Mediapipe indices)
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

EYE_AR_THRESH = 0.2
EYE_AR_CONSEC_FRAMES = 15
COUNTER = 0
SLEEP_ALERT = False

# ---------------------------
# Utility functions
# ---------------------------
def eye_aspect_ratio(landmarks, eye_idx, w, h):
    p1 = np.array([landmarks[eye_idx[0]].x * w, landmarks[eye_idx[0]].y * h])
    p2 = np.array([landmarks[eye_idx[1]].x * w, landmarks[eye_idx[1]].y * h])
    p3 = np.array([landmarks[eye_idx[2]].x * w, landmarks[eye_idx[2]].y * h])
    p4 = np.array([landmarks[eye_idx[3]].x * w, landmarks[eye_idx[3]].y * h])
    p5 = np.array([landmarks[eye_idx[4]].x * w, landmarks[eye_idx[4]].y * h])
    p6 = np.array([landmarks[eye_idx[5]].x * w, landmarks[eye_idx[5]].y * h])
    ear = (np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2.0 * np.linalg.norm(p1 - p4))
    return ear

def preprocess(frame):
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(img_rgb, (640, 640))
    input_tensor = np.expand_dims(resized, axis=0).astype(np.float32) / 255.0
    return input_tensor

# ---------------------------
# Detection function
# ---------------------------
def detect(frame):
    global COUNTER, SLEEP_ALERT
    h, w, _ = frame.shape
    input_tensor = preprocess(frame)

    # YOLO inference
    interpreter.set_tensor(input_details[0]['index'], input_tensor)
    interpreter.invoke()
    preds = interpreter.get_tensor(output_details[0]['index'])
    preds = np.squeeze(preds)

    boxes = preds[:, :4]
    conf = preds[:, 4]
    class_probs = preds[:, 5:]
    class_ids = np.argmax(class_probs, axis=-1)
    class_scores = np.max(class_probs, axis=-1)
    scores = conf * class_scores

    mask = scores > 0.4
    class_ids = class_ids[mask]
    scores = scores[mask]

    # Only keep alert labels
    alert_labels = [class_names[i] for i in class_ids]

    # FaceMesh + EAR for sleep
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    if results.multi_face_landmarks:
        for landmarks in results.multi_face_landmarks:
            # Optional: draw face mesh
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing.DrawingSpec(color=(0,255,255), thickness=1, circle_radius=1)
            )

            # EAR calculation
            leftEAR = eye_aspect_ratio(landmarks.landmark, LEFT_EYE, w, h)
            rightEAR = eye_aspect_ratio(landmarks.landmark, RIGHT_EYE, w, h)
            ear = (leftEAR + rightEAR) / 2.0

            if ear < EYE_AR_THRESH:
                COUNTER += 1
                if COUNTER >= EYE_AR_CONSEC_FRAMES:
                    SLEEP_ALERT = True
                    alert_labels.append("SLEEP")
            else:
                COUNTER = 0
                SLEEP_ALERT = False

    # Draw only alerts
    if alert_labels:
        alert_text = ", ".join(set(alert_labels))
        cv2.putText(frame, f"ALERT: {alert_text}", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    return frame

# ---------------------------
# Webcam loop
# ---------------------------
cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break

    start = time.time()
    out_frame = detect(frame)
    fps = 1 / (time.time() - start)
    cv2.putText(out_frame, f"FPS: {fps:.2f}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow("DMS Alerts Only", out_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()