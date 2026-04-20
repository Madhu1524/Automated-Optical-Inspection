import cv2
import numpy as np
import time
import threading
import onnxruntime as ort
import mediapipe as mp

# ---------------------------
# YOLO ONNX Model (CPU)
# ---------------------------
onnx_model_path = r"best.onnx"
session = ort.InferenceSession(onnx_model_path, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

class_names = ["call", "drinking", "eyecls", "phone", "sleep", "smoke", "yawning"]
SCORE_THRESHOLD = 0.5

# ---------------------------
# Mediapipe FaceMesh & Hands
# ---------------------------
mp_face = mp.solutions.face_mesh
mp_hands = mp.solutions.hands

face_mesh = mp_face.FaceMesh(static_image_mode=False, max_num_faces=1,
                             refine_landmarks=True, min_detection_confidence=0.5)
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                       min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Eye landmarks for EAR
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [263, 387, 385, 362, 380, 373]

# Mouth landmarks for MAR
MOUTH_LANDMARKS = [13, 14, 78, 308]

# Ear landmarks
LEFT_EAR = 234
RIGHT_EAR = 454

EAR_THRESHOLD = 0.23
MAR_THRESHOLD = 0.5
EAR_CONSEC_FRAMES = 3
sleep_counter = 0

# ---------------------------
# Threaded Camera Capture
# ---------------------------
frame_lock = threading.Lock()
current_frame = None
running = True

def camera_reader():
    global current_frame, running
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    while running:
        ret, frame = cap.read()
        if not ret:
            continue
        with frame_lock:
            current_frame = frame.copy()
    cap.release()

cam_thread = threading.Thread(target=camera_reader)
cam_thread.start()

# ---------------------------
# YOLO Detection Function
# ---------------------------
def detect(frame):
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(img_rgb, (320, 320))
    input_tensor = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))
    input_tensor = np.expand_dims(input_tensor, axis=0)

    preds = session.run([output_name], {input_name: input_tensor})[0][0]
    boxes, conf, class_probs = preds[:, :4], preds[:, 4], preds[:, 5:]

    class_ids = np.argmax(class_probs, axis=1)
    scores = conf * class_probs[np.arange(len(class_probs)), class_ids]

    alert_labels = [class_names[i] for i, s in zip(class_ids, scores) if s > SCORE_THRESHOLD]
    return alert_labels

# ---------------------------
# EAR, MAR, On-Call + Drinking Detection (Fixed)
# ---------------------------
def check_face_alerts(frame):
    global sleep_counter
    sleep_alert = False
    yawning_alert = False
    oncall_alert = False
    drinking_alert = False

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_results = face_mesh.process(rgb)
    hand_results = hands.process(rgb)

    h, w = frame.shape[:2]

    if face_results.multi_face_landmarks:
        landmarks = face_results.multi_face_landmarks[0].landmark

        # EAR Calculation
        left_pts = np.array([[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in LEFT_EYE])
        right_pts = np.array([[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in RIGHT_EYE])
        left_ear_val = (np.linalg.norm(left_pts[1] - left_pts[5]) + np.linalg.norm(left_pts[2] - left_pts[4])) / (2.0 * np.linalg.norm(left_pts[0] - left_pts[3]))
        right_ear_val = (np.linalg.norm(right_pts[1] - right_pts[5]) + np.linalg.norm(right_pts[2] - right_pts[4])) / (2.0 * np.linalg.norm(right_pts[0] - right_pts[3]))
        ear = (left_ear_val + right_ear_val) / 2.0

        if ear < EAR_THRESHOLD:
            sleep_counter += 1
            sleep_alert = sleep_counter >= EAR_CONSEC_FRAMES
        else:
            sleep_counter = 0

        # MAR Calculation
        top = np.array([int(landmarks[MOUTH_LANDMARKS[0]].x * w), int(landmarks[MOUTH_LANDMARKS[0]].y * h)])
        bottom = np.array([int(landmarks[MOUTH_LANDMARKS[1]].x * w), int(landmarks[MOUTH_LANDMARKS[1]].y * h)])
        left = np.array([int(landmarks[MOUTH_LANDMARKS[2]].x * w), int(landmarks[MOUTH_LANDMARKS[2]].y * h)])
        right = np.array([int(landmarks[MOUTH_LANDMARKS[3]].x * w), int(landmarks[MOUTH_LANDMARKS[3]].y * h)])
        mar = np.linalg.norm(top - bottom) / np.linalg.norm(left - right)
        if mar > MAR_THRESHOLD:
            yawning_alert = True

        # ---------------------------
        # On-Call vs Drinking Detection (Improved Logic)
        # ---------------------------
        if hand_results.multi_hand_landmarks:
            left_ear_pos = np.array([int(landmarks[LEFT_EAR].x * w), int(landmarks[LEFT_EAR].y * h)])
            right_ear_pos = np.array([int(landmarks[RIGHT_EAR].x * w), int(landmarks[RIGHT_EAR].y * h)])
            chin = landmarks[152]
            neck_y = int(chin.y * h) + 30  # neck area below chin

            near_ear_detected = False
            near_body_detected = False

            for hand_landmarks in hand_results.multi_hand_landmarks:
                for point in hand_landmarks.landmark:
                    hand_pos = np.array([int(point.x * w), int(point.y * h)])
                    dist_left_ear = np.linalg.norm(hand_pos - left_ear_pos)
                    dist_right_ear = np.linalg.norm(hand_pos - right_ear_pos)

                    # ✅ Detect "On Call" if hand is close to ear (within 100px)
                    if dist_left_ear < 100 or dist_right_ear < 100:
                        near_ear_detected = True
                        break

                    # ✅ Detect "Drinking" if hand is below neck (towards body)
                    if hand_pos[1] > neck_y + 20:
                        near_body_detected = True

                # Stop checking if near ear detected (priority)
                if near_ear_detected:
                    break

            # Priority logic: On Call > Drinking
            if near_ear_detected:
                oncall_alert = True
                drinking_alert = False
            elif near_body_detected and not near_ear_detected:
                drinking_alert = True
                oncall_alert = False
            else:
                oncall_alert = False
                drinking_alert = False

    return sleep_alert, yawning_alert, oncall_alert, drinking_alert

# ---------------------------
# Draw Alerts Panel
# ---------------------------
def draw_alerts(frame, labels, sleep_alert, yawning_alert, oncall_alert, drinking_alert):
    panel_width = 300
    states = ["YAWNING", "DRINKING", "SLEEPING", "SMOKING", "ON CALL"]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_width, frame.shape[0]), (50, 50, 50), -1)

    total_boxes = len(states)
    margin_top = 40
    margin_bottom = 40
    available_height = frame.shape[0] - margin_top - margin_bottom
    box_height = int(available_height / total_boxes) - 10
    spacing = 10

    for i, state in enumerate(states):
        y = margin_top + i * (box_height + spacing)
        active = False
        if state == "SLEEPING" and sleep_alert:
            active = True
        elif state == "YAWNING" and yawning_alert:
            active = True
        elif state == "ON CALL" and oncall_alert:
            active = True
        elif state == "DRINKING" and drinking_alert:
            active = True
        elif any(state.lower() in l.lower() for l in labels):
            active = True

        color = (0, 0, 255) if active else (80, 80, 80)
        cv2.rectangle(overlay, (20, y), (panel_width - 20, y + box_height), color, -1)
        cv2.putText(overlay, state, (30, y + int(box_height * 0.65)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    return frame

# ---------------------------
# Detection Threads
# ---------------------------
detected_labels = []
sleep_alert_flag = False
yawning_alert_flag = False
oncall_alert_flag = False
drinking_alert_flag = False

def yolo_loop():
    global detected_labels
    while running:
        with frame_lock:
            if current_frame is None:
                continue
            frame_copy = current_frame.copy()
        detected_labels = detect(frame_copy)
        time.sleep(0.01)

def face_loop():
    global sleep_alert_flag, yawning_alert_flag, oncall_alert_flag, drinking_alert_flag
    while running:
        with frame_lock:
            if current_frame is None:
                continue
            frame_copy = current_frame.copy()
        sleep_alert_flag, yawning_alert_flag, oncall_alert_flag, drinking_alert_flag = check_face_alerts(frame_copy)
        time.sleep(0.005)

threading.Thread(target=yolo_loop, daemon=True).start()
threading.Thread(target=face_loop, daemon=True).start()

# ---------------------------
# Main Loop
# ---------------------------
cv2.namedWindow("Driver Monitoring", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Driver Monitoring", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

try:
    while True:
        start = time.time()
        with frame_lock:
            if current_frame is None:
                continue
            frame = current_frame.copy()

        out_frame = draw_alerts(frame, detected_labels, sleep_alert_flag,
                                yawning_alert_flag, oncall_alert_flag, drinking_alert_flag)

        fps = 1 / max(1e-3, (time.time() - start))
        cv2.putText(out_frame, f"FPS: {fps:.2f}", (320, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        display_frame = cv2.resize(out_frame, (1280, 720))
        cv2.imshow("Driver Monitoring", display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    running = False
    cam_thread.join()
    cv2.destroyAllWindows()
