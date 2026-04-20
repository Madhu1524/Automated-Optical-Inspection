import cv2
import numpy as np
import time
import threading
import onnxruntime as ort
import mediapipe as mp

# ---------------------------
# YOLO ONNX Model (CPU)
# ---------------------------
onnx_model_path = r"/home/madhu/Desktop/I.mx FRDM code/best.onnx"
session = ort.InferenceSession(onnx_model_path, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

class_names = ["call", "drinking", "eyecls", "phone", "sleep", "smoke", "yawning"]

# ---------------------------
# Mediapipe FaceMesh + Hands
# ---------------------------
mp_face = mp.solutions.face_mesh
mp_hands = mp.solutions.hands

face_mesh = mp_face.FaceMesh(static_image_mode=False,
                             max_num_faces=1,
                             refine_landmarks=True,
                             min_detection_confidence=0.5,
                             min_tracking_confidence=0.5)

hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=2,
                       min_detection_confidence=0.5,
                       min_tracking_confidence=0.5)

# ---------------------------
# Landmark Definitions
# ---------------------------
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [263, 387, 385, 362, 380, 373]
MOUTH_LANDMARKS = [13, 14, 78, 308]
LEFT_EAR_LM = 234
RIGHT_EAR_LM = 454

# ---------------------------
# EAR & MAR thresholds/counters
# ---------------------------
EAR_THRESHOLD = 0.23
EAR_CONSEC_FRAMES = 3
sleep_counter = 0

MAR_THRESHOLD = 0.55
MAR_CONSEC_FRAMES = 3
yawn_counter = 0

ONCALL_DISTANCE_RATIO = 0.25
ONCALL_CONSEC_FRAMES = 2
oncall_counter = 0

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
# YOLO Detection
# ---------------------------
def detect(frame):
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(img_rgb, (640, 640))
    input_tensor = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))
    input_tensor = np.expand_dims(input_tensor, axis=0)

    preds = session.run([output_name], {input_name: input_tensor})[0][0]
    boxes, conf, class_probs = preds[:, :4], preds[:, 4], preds[:, 5:]

    class_ids = np.argmax(class_probs, axis=1)
    scores = conf * class_probs[np.arange(len(class_probs)), class_ids]

    alert_labels = [class_names[i] for i, s in zip(class_ids, scores) if s > 0.4]
    return frame, alert_labels

# ---------------------------
# Utils
# ---------------------------
def euclidian(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def calculate_ear(landmarks_px, eye_indices):
    p = [landmarks_px[i] for i in eye_indices]
    vert1 = euclidian(p[1], p[5])
    vert2 = euclidian(p[2], p[4])
    hor = euclidian(p[0], p[3]) + 1e-6
    return (vert1 + vert2) / (2.0 * hor)

def calculate_mar(landmarks_px):
    top = landmarks_px[MOUTH_LANDMARKS[0]]
    bottom = landmarks_px[MOUTH_LANDMARKS[1]]
    left = landmarks_px[MOUTH_LANDMARKS[2]]
    right = landmarks_px[MOUTH_LANDMARKS[3]]
    vert = euclidian(top, bottom)
    hor = euclidian(left, right) + 1e-6
    return vert / hor

# ---------------------------
# EAR / MAR / On-Call
# ---------------------------
def check_face_hand_metrics(frame):
    global sleep_counter, yawn_counter, oncall_counter
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_results = face_mesh.process(rgb)
    hand_results = hands.process(rgb)

    sleep_alert = False
    yawn_alert = False
    oncall_alert = False

    if face_results.multi_face_landmarks:
        landmarks = face_results.multi_face_landmarks[0].landmark
        h, w = frame.shape[:2]
        landmarks_px = {i: (int(lm.x * w), int(lm.y * h)) for i, lm in enumerate(landmarks)}

        try:
            left_ear = calculate_ear(landmarks_px, LEFT_EYE)
            right_ear = calculate_ear(landmarks_px, RIGHT_EYE)
            ear = (left_ear + right_ear) / 2.0
        except Exception:
            ear = 1.0

        if ear < EAR_THRESHOLD:
            sleep_counter += 1
            sleep_alert = sleep_counter >= EAR_CONSEC_FRAMES
        else:
            sleep_counter = 0

        try:
            mar = calculate_mar(landmarks_px)
        except Exception:
            mar = 0.0

        if mar > MAR_THRESHOLD:
            yawn_counter += 1
            yawn_alert = yawn_counter >= MAR_CONSEC_FRAMES
        else:
            yawn_counter = 0

        if LEFT_EAR_LM in landmarks_px and RIGHT_EAR_LM in landmarks_px:
            face_width = euclidian(landmarks_px[LEFT_EAR_LM], landmarks_px[RIGHT_EAR_LM])
        else:
            face_width = max(1.0, w * 0.35)
    else:
        sleep_counter = 0
        yawn_counter = 0
        face_width = frame.shape[1] * 0.35
        landmarks_px = {}

    hand_near_ear = False
    if hand_results.multi_hand_landmarks and landmarks_px:
        hands_px = []
        for hand_landmarks in hand_results.multi_hand_landmarks:
            hand_pts = [(int(lm.x * frame.shape[1]), int(lm.y * frame.shape[0])) for lm in hand_landmarks.landmark]
            hands_px.append(hand_pts)

        check_indices = [0, 4, 8, 12, 16, 20]
        ear_points = []
        if LEFT_EAR_LM in landmarks_px:
            ear_points.append(np.array(landmarks_px[LEFT_EAR_LM]))
        if RIGHT_EAR_LM in landmarks_px:
            ear_points.append(np.array(landmarks_px[RIGHT_EAR_LM]))

        for hand_pts in hands_px:
            for ci in check_indices:
                hpt = np.array(hand_pts[ci])
                for ear_pt in ear_points:
                    d = euclidian(hpt, ear_pt)
                    if d < face_width * ONCALL_DISTANCE_RATIO:
                        hand_near_ear = True
                        break
                if hand_near_ear:
                    break
            if hand_near_ear:
                break

    if hand_near_ear:
        oncall_counter += 1
        oncall_alert = oncall_counter >= ONCALL_CONSEC_FRAMES
    else:
        oncall_counter = 0

    return sleep_alert, yawn_alert, oncall_alert

# ---------------------------
# Draw Alert Panel
# ---------------------------
def draw_alert_panel(frame, labels, sleep_alert, yawn_alert, oncall_alert, panel_width=300):
    h = frame.shape[0]
    panel = np.zeros((h, panel_width, 3), dtype=np.uint8)
    panel[:] = (50, 50, 50)

    states = ["YAWNING", "DRINKING", "SLEEPING", "SMOKING", "ON CALL"]
    margin_top = 40
    margin_bottom = 40
    available_height = h - margin_top - margin_bottom
    box_height = int(available_height / len(states)) - 10
    spacing = 10

    for i, state in enumerate(states):
        y = margin_top + i * (box_height + spacing)
        if state == "YAWNING":
            active = yawn_alert or any("yawn" in l.lower() for l in labels)
        elif state == "SLEEPING":
            active = sleep_alert or any("sleep" in l.lower() for l in labels)
        elif state == "ON CALL":
            active = oncall_alert or any("call" in l.lower() or "phone" in l.lower() for l in labels)
        else:
            active = any(state.lower() in l.lower() for l in labels)

        color = (0, 0, 255) if active else (80, 80, 80)
        cv2.rectangle(panel, (20, y), (panel_width - 20, y + box_height), color, -1)
        cv2.putText(panel, state, (30, y + int(box_height * 0.65)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    return panel

# ---------------------------
# Threads
# ---------------------------
detected_labels = []
sleep_alert_flag = False
yawn_alert_flag = False
oncall_alert_flag = False

def yolo_detection_loop():
    global detected_labels
    while running:
        with frame_lock:
            if current_frame is None:
                continue
            frame_copy = current_frame.copy()
        _, detected_labels_temp = detect(frame_copy)
        detected_labels = detected_labels_temp
        time.sleep(0.01)

def face_hand_detection_loop():
    global sleep_alert_flag, yawn_alert_flag, oncall_alert_flag
    while running:
        with frame_lock:
            if current_frame is None:
                continue
            frame_copy = current_frame.copy()
        sleep_alert_flag, yawn_alert_flag, oncall_alert_flag = check_face_hand_metrics(frame_copy)
        time.sleep(0.05)

threading.Thread(target=yolo_detection_loop, daemon=True).start()
threading.Thread(target=face_hand_detection_loop, daemon=True).start()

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

        # Draw alert panel
        panel = draw_alert_panel(frame, detected_labels, sleep_alert_flag, yawn_alert_flag, oncall_alert_flag)
        frame_resized = cv2.resize(frame, (1280 - panel.shape[1], panel.shape[0]))

        # Combine panel + camera feed
        panel_resized = cv2.resize(panel, (panel.shape[1], frame_resized.shape[0]))
        combined = np.hstack((panel_resized, frame_resized))

        fps = 1 / max(1e-3, (time.time() - start))
        cv2.putText(combined, f"FPS: {fps:.2f}", (panel.shape[1] + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        cv2.imshow("Driver Monitoring System", combined)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    running = False
    cam_thread.join()
    try: face_mesh.close()
    except: pass
    try: hands.close()
    except: pass
    cv2.destroyAllWindows()
