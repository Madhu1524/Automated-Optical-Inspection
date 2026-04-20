import cv2
import numpy as np
import time
import threading
import onnxruntime as ort
import mediapipe as mp

# ---------------------------
# YOLO ONNX Model Setup
# ---------------------------
onnx_model_path = r"best.onnx"
session = ort.InferenceSession(onnx_model_path, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

class_names = ["call", "drinking", "eyecls", "phone", "sleep", "smoke", "yawning"]

YOLO_CONF_THRESHOLD = 0.4
NMS_THRESHOLD = 0.4
YOLO_INPUT_SIZE = 640  # Must match model input

# ---------------------------
# MediaPipe FaceMesh for EAR
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(static_image_mode=False, max_num_faces=1)

LEFT_EYE = [33, 160, 158, 133, 153, 144]

def eye_aspect_ratio(landmarks, eye_indices, frame_w, frame_h):
    def point(idx):
        lm = landmarks[idx]
        return np.array([int(lm.x * frame_w), int(lm.y * frame_h)])
    p = [point(i) for i in eye_indices]
    A = np.linalg.norm(p[1]-p[5])
    B = np.linalg.norm(p[2]-p[4])
    C = np.linalg.norm(p[0]-p[3])
    ear = (A + B) / (2.0 * C)
    return ear

# ---------------------------
# Threaded Camera Capture
# ---------------------------
frame_lock = threading.Lock()
current_frame = None
running = True

def camera_reader():
    global current_frame
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    while running:
        ret, frame = cap.read()
        if not ret:
            continue
        with frame_lock:
            current_frame = frame
    cap.release()

threading.Thread(target=camera_reader, daemon=True).start()

# ---------------------------
# YOLO Preprocess
# ---------------------------
def preprocess(frame, size=YOLO_INPUT_SIZE):
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(img_rgb, (size, size))
    input_tensor = np.expand_dims(resized, axis=0).astype(np.float32) / 255.0
    input_tensor = np.transpose(input_tensor, (0, 3, 1, 2))  # NCHW
    return input_tensor

# ---------------------------
# YOLO Detection Function
# ---------------------------
def detect_with_boxes(frame):
    input_tensor = preprocess(frame)
    preds = session.run([output_name], {input_name: input_tensor})[0]
    preds = np.squeeze(preds)
    if preds.ndim == 1:
        preds = np.expand_dims(preds, axis=0)

    boxes = preds[:, :4].copy()
    conf = preds[:, 4]
    class_probs = preds[:, 5:]
    class_ids = np.argmax(class_probs, axis=1)
    class_scores = np.max(class_probs, axis=1)
    scores = conf * class_scores

    mask = scores > YOLO_CONF_THRESHOLD
    boxes = boxes[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]

    labels = []
    final_boxes = []

    if len(boxes) > 0:
        h, w, _ = frame.shape
        boxes[:, [0, 2]] *= (w / YOLO_INPUT_SIZE)
        boxes[:, [1, 3]] *= (h / YOLO_INPUT_SIZE)

        boxes_int = boxes.astype(int).tolist()
        scores_list = scores.tolist()

        try:
            indices = cv2.dnn.NMSBoxes(boxes_int, scores_list, YOLO_CONF_THRESHOLD, NMS_THRESHOLD)
        except:
            indices = []

        if len(indices) > 0:
            indices = indices.flatten() if hasattr(indices, 'flatten') else indices
            for i in indices:
                if i >= len(class_ids):
                    continue
                cls_idx = class_ids[i]
                if cls_idx < len(class_names):
                    labels.append(class_names[cls_idx])
                    final_boxes.append(boxes_int[i])

    return labels, final_boxes

# ---------------------------
# YOLO Detection Thread (with frame skipping)
# ---------------------------
alert_lock = threading.Lock()
alert_labels = []
alert_boxes = []

FRAME_SKIP = 2  # YOLO every 2 frames
frame_count = 0

def yolo_detection_thread():
    global alert_labels, alert_boxes, frame_count
    while running:
        frame_count += 1
        with frame_lock:
            frame = current_frame.copy() if current_frame is not None else None
        if frame is None:
            time.sleep(0.01)
            continue
        if frame_count % FRAME_SKIP == 0:
            labels, boxes = detect_with_boxes(frame)
            with alert_lock:
                alert_labels = list(set(labels))
                alert_boxes = boxes

threading.Thread(target=yolo_detection_thread, daemon=True).start()

# ---------------------------
# EAR Sleep Detection Thread
# ---------------------------
EAR_THRESHOLD = 0.22
EAR_CONSEC_FRAMES = 3
ear_counter = 0
SLEEP_ALERT = False

def sleep_detection_thread():
    global SLEEP_ALERT, ear_counter
    while running:
        with frame_lock:
            frame = current_frame.copy() if current_frame is not None else None
        if frame is None:
            time.sleep(0.01)
            continue
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(frame_rgb)
        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            ear = eye_aspect_ratio(landmarks, LEFT_EYE, frame.shape[1], frame.shape[0])
            if ear < EAR_THRESHOLD:
                ear_counter += 1
            else:
                ear_counter = 0
            SLEEP_ALERT = ear_counter >= EAR_CONSEC_FRAMES
        else:
            SLEEP_ALERT = False

threading.Thread(target=sleep_detection_thread, daemon=True).start()

# ---------------------------
# Draw Alerts + Bounding Boxes
# ---------------------------
def draw_alerts(frame, labels, boxes, sleep_alert):
    # Draw YOLO boxes
    for label, box in zip(labels, boxes):
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    # Draw alert panel
    panel_w = 250
    panel_h = frame.shape[0]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0,0), (panel_w, panel_h), (30,30,30), -1)
    alpha = 0.7
    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    states = ["YAWNING", "DRINKING", "SLEEPING", "SMOKING", "ON CALL"]
    y = 50
    for state in states:
        if state == "SLEEPING":
            active = sleep_alert
        else:
            active = any(state.lower() in label.lower() for label in labels)
        color = (0,0,255) if active else (80,80,80)
        cv2.rectangle(frame, (10,y), (240,y+50), color, -1)
        cv2.putText(frame, state, (20,y+35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        y += 70

    return frame

# ---------------------------
# Main Loop
# ---------------------------
cv2.namedWindow("Driver Monitoring", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Driver Monitoring", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

print("Driver Monitoring System Started. Press ESC to exit.")

while True:
    start_time = time.time()
    with frame_lock:
        frame = current_frame.copy() if current_frame is not None else None
    if frame is None:
        continue

    with alert_lock:
        labels_copy = alert_labels.copy()
        boxes_copy = alert_boxes.copy()
    sleep_copy = SLEEP_ALERT

    frame_display = draw_alerts(frame, labels_copy, boxes_copy, sleep_copy)
    frame_display = cv2.resize(frame_display, (1280, 720))

    fps = 1.0 / (time.time() - start_time)
    cv2.putText(frame_display, f"FPS: {fps:.1f}", (1000, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    cv2.imshow("Driver Monitoring", frame_display)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC key
        running = False
        break

cv2.destroyAllWindows()
print("Driver Monitoring System Stopped.")
