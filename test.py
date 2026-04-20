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

# ---------------------------
# Mediapipe FaceMesh for EAR
# ---------------------------
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(static_image_mode=False, max_num_faces=1,
                             refine_landmarks=True, min_detection_confidence=0.5)

# Eye landmarks for EAR calculation
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [263, 387, 385, 362, 380, 373]
EAR_THRESHOLD = 0.23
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
    resized = cv2.resize(img_rgb, (640, 640))
    input_tensor = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))
    input_tensor = np.expand_dims(input_tensor, axis=0)  # NCHW

    preds = session.run([output_name], {input_name: input_tensor})[0][0]  # squeeze batch
    boxes, conf, class_probs = preds[:, :4], preds[:, 4], preds[:, 5:]
    
    class_ids = np.argmax(class_probs, axis=1)
    scores = conf * class_probs[np.arange(len(class_probs)), class_ids]
    
    alert_labels = [class_names[i] for i, s in zip(class_ids, scores) if s > 0.4]
    return frame, alert_labels

# ---------------------------
# EAR Calculation
# ---------------------------
def check_sleep(frame):
    global sleep_counter
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    sleep_alert = False

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        h, w = frame.shape[:2]

        left_pts = np.array([[int(landmarks[i].x*w), int(landmarks[i].y*h)] for i in LEFT_EYE])
        right_pts = np.array([[int(landmarks[i].x*w), int(landmarks[i].y*h)] for i in RIGHT_EYE])

        left_ear = (np.linalg.norm(left_pts[1]-left_pts[5]) + np.linalg.norm(left_pts[2]-left_pts[4])) / (2.0 * np.linalg.norm(left_pts[0]-left_pts[3]))
        right_ear = (np.linalg.norm(right_pts[1]-right_pts[5]) + np.linalg.norm(right_pts[2]-right_pts[4])) / (2.0 * np.linalg.norm(right_pts[0]-right_pts[3]))
        
        ear = (left_ear + right_ear) / 2.0

        if ear < EAR_THRESHOLD:
            sleep_counter += 1
            sleep_alert = sleep_counter >= EAR_CONSEC_FRAMES
        else:
            sleep_counter = 0

    return sleep_alert

# ---------------------------
# Draw Alerts Panel
# ---------------------------
def draw_alerts(frame, labels, sleep_alert):
    panel_width = 300
    states = ["YAWNING", "DRINKING", "SLEEPING", "SMOKING", "ON CALL"]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0,0), (panel_width, frame.shape[0]), (50,50,50), -1)

    total_boxes = len(states)
    margin_top = 40
    margin_bottom = 40
    available_height = frame.shape[0] - margin_top - margin_bottom
    box_height = int(available_height / total_boxes) - 10
    spacing = 10

    for i, state in enumerate(states):
        y = margin_top + i * (box_height + spacing)
        active = (state == "SLEEPING" and sleep_alert) or any(state.lower() in label.lower() for label in labels)
        color = (0,0,255) if active else (80,80,80)
        cv2.rectangle(overlay, (20, y), (panel_width-20, y+box_height), color, -1)
        cv2.putText(overlay, state, (30, y + int(box_height*0.65)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)

    alpha = 0.7
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    return frame

# ---------------------------
# Detection Threads (Parallel)
# ---------------------------
detected_labels = []
sleep_alert_flag = False

def yolo_detection_loop():
    global detected_labels
    while running:
        with frame_lock:
            if current_frame is None:
                continue
            frame_copy = current_frame.copy()
        _, detected_labels_temp = detect(frame_copy)
        detected_labels = detected_labels_temp
        time.sleep(0.01)  # prevent CPU overload

def ear_detection_loop():
    global sleep_alert_flag
    while running:
        with frame_lock:
            if current_frame is None:
                continue
            frame_copy = current_frame.copy()
        sleep_alert_flag = check_sleep(frame_copy)
        time.sleep(0.005)  # faster sleep detection

# Start threads
threading.Thread(target=yolo_detection_loop, daemon=True).start()
threading.Thread(target=ear_detection_loop, daemon=True).start()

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

        out_frame = draw_alerts(frame, detected_labels, sleep_alert_flag)

        fps = 1 / max(1e-3, (time.time() - start))
        cv2.putText(out_frame, f"FPS: {fps:.2f}", (320, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

        display_frame = cv2.resize(out_frame, (1280, 720))
        cv2.imshow("Driver Monitoring", display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    running = False
    cam_thread.join()
    cv2.destroyAllWindows()
