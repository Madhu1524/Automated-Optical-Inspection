import cv2
import numpy as np
import mediapipe as mp
import time
import os
import subprocess
import threading
from pygame import mixer

# =========================
# Audio setup
# =========================
mixer.init()

# Audio file paths
AUDIO_FILES = {
    "yawning": "/home/madhu/Desktop/I.mx FRDM code/sound/yawning alert.wav",
    "eye_closing": "/home/madhu/Desktop/I.mx FRDM code/sound/eye closing.wav", 
    "on_call": "/home/madhu/Desktop/I.mx FRDM code/sound/on a call.wav",
    "water_drinking": "/home/madhu/Desktop/I.mx FRDM code/sound/water drink.wav",
    "smoking": "/home/madhu/Desktop/I.mx FRDM code/sound/smoking.wav"
}

def play_voice_alert(alert_type):
    """Play voice alert in a separate thread to avoid blocking"""
    def play_audio():
        try:
            if alert_type in AUDIO_FILES and os.path.exists(AUDIO_FILES[alert_type]):
                mixer.music.load(AUDIO_FILES[alert_type])
                mixer.music.play()
            else:
                print(f"Audio file not found: {alert_type}")
        except Exception as e:
            print(f"Error playing audio {alert_type}: {e}")
    
    # Play in separate thread to avoid blocking
    audio_thread = threading.Thread(target=play_audio)
    audio_thread.daemon = True
    audio_thread.start()

# =========================
# Splash screen: Load logo + project name
# =========================
logo = cv2.imread("/home/madhu/Desktop/I.mx FRDM code/logo", cv2.IMREAD_UNCHANGED)
if logo is None:
    print("Error: Logo not found at /home/madhu/Desktop/I.mx FRDM code/logo.png")

cv2.namedWindow("Driver Monitoring", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Driver Monitoring", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

if logo is not None:
    screen_h, screen_w = 720, 1280
    scale = min(screen_w / logo.shape[1], screen_h / logo.shape[0], 1.0)
    logo_resized = cv2.resize(logo, (int(logo.shape[1] * scale), int(logo.shape[0] * scale)))
    splash = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
    y_offset = (screen_h - logo_resized.shape[0]) // 2 - 50
    x_offset = (screen_w - logo_resized.shape[1]) // 2
    if logo_resized.shape[2] == 4:
        alpha_channel = logo_resized[:, :, 3]
        splash_rgb = cv2.cvtColor(splash, cv2.COLOR_BGR2RGB)
        splash_rgb = cv2.bitwise_and(splash_rgb, splash_rgb, mask=cv2.bitwise_not(alpha_channel))
        splash_rgb[y_offset:y_offset + logo_resized.shape[0], x_offset:x_offset + logo_resized.shape[1]] = logo_resized[:, :, :3]
        splash = cv2.cvtColor(splash_rgb, cv2.COLOR_RGB2BGR)
    else:
        splash[y_offset:y_offset + logo_resized.shape[0], x_offset:x_offset + logo_resized.shape[1]] = logo_resized
    text = "Driver Monitoring System"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.5
    thickness = 3
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    text_x = (screen_w - text_size[0]) // 2
    text_y = y_offset + logo_resized.shape[0] + 60
    cv2.putText(splash, text, (text_x, text_y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    cv2.imshow("Driver Monitoring", splash)
    cv2.waitKey(1200)

# =========================
# Mediapipe setup
# =========================
mp_face_mesh = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=False,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5
)

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5,
    model_complexity=0
)

# =========================
# UI setup with blinking
# =========================
COLOR_INACTIVE = (50, 80, 80)
COLOR_ACTIVE = (0, 0, 255)
COLOR_BLINK = (255, 255, 0)  # Yellow for blinking
WHITE = (255, 255, 255)

buttons = {
    "Yawning": (50, 100, 180, 50),
    "Water Drinking": (250, 100, 200, 50),
    "Smoking": (470, 100, 150, 50),   # visible, disabled
    "Eyes Closing": (50, 170, 180, 50),
    "On a call": (250, 170, 150, 50),
}

# Blinking state tracking
blink_states = {name: {"active": False, "blink_start": 0, "last_blink": 0} for name in buttons.keys()}
BLINK_DURATION = 2.0  # Blink for 2 seconds
BLINK_INTERVAL = 0.3  # Blink every 0.3 seconds

def draw_button(img, text, rect, active=False, should_blink=False):
    x, y, w, h = rect
    current_time = time.time()
    
    if should_blink:
        # Calculate if button should be visible during blink cycle
        blink_cycle = int(current_time / BLINK_INTERVAL) % 2
        if blink_cycle == 0:
            color = COLOR_BLINK  # Yellow when blinking
        else:
            color = COLOR_ACTIVE if active else COLOR_INACTIVE
    else:
        color = COLOR_ACTIVE if active else COLOR_INACTIVE
    
    cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), WHITE, 3)
    cv2.putText(img, text, (x + 15, y + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2)

def update_blink_state(button_name, is_detected):
    """Update blinking state for a button"""
    current_time = time.time()
    blink_state = blink_states[button_name]
    
    if is_detected and not blink_state["active"]:
        # Start blinking
        blink_state["active"] = True
        blink_state["blink_start"] = current_time
    elif blink_state["active"] and (current_time - blink_state["blink_start"]) > BLINK_DURATION:
        # Stop blinking after duration
        blink_state["active"] = False
    
    return blink_state["active"]

# =========================
# Logo as app icon
# =========================
app_icon = None
if logo is not None:
    if logo.shape[2] == 3:
        bgr = logo[:, :, 0:3]
        white_pixels = np.all(bgr == [255, 255, 255], axis=-1)
        alpha = np.where(white_pixels, 0, 255).astype(np.uint8)
        logo_rgba = np.dstack((bgr, alpha))
        app_icon = cv2.resize(logo_rgba, (150, 68))
    else:
        app_icon = cv2.resize(logo, (150, 68))

def draw_app_icon(frame, icon):
    if icon is None:
        return frame
    if frame.shape[2] == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
    fh, fw, _ = frame.shape
    ih, iw, _ = icon.shape
    x1, y1 = fw - iw - 30, 50
    alpha_s = icon[:, :, 3] / 255.0
    alpha_l = 1.0 - alpha_s
    for c in range(0, 3):
        frame[y1:y1 + ih, x1:x1 + iw, c] = (
            alpha_s * icon[:, :, c] + alpha_l * frame[y1:y1 + ih, x1:x1 + iw, c]
        )
    return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

# =========================
# Utility functions
# =========================
def euclid(a, b): return np.linalg.norm(np.array(a) - np.array(b))
def lm_to_point(lm, idx, w, h): return (lm[idx].x * w, lm[idx].y * h)

def detect_phone_like_object(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = w / float(h)
            if 0.3 < aspect_ratio < 0.8 and w > 30 and h > 60:
                return True
    return False

# =========================
# EAR & MAR
# =========================
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def eye_aspect_ratio(lm, w, h):
    def EAR(pts):
        p1, p2, p3, p4, p5, p6 = [lm_to_point(lm, i, w, h) for i in pts]
        return (euclid(p2, p6) + euclid(p3, p5)) / (2.0 * max(euclid(p1, p4), 1e-6))
    return 0.5 * (EAR(LEFT_EYE) + EAR(RIGHT_EYE))

def mouth_aspect_ratio(lm, w, h):
    top, bottom = lm_to_point(lm, 13, w, h), lm_to_point(lm, 14, w, h)
    left, right = lm_to_point(lm, 61, w, h), lm_to_point(lm, 291, w, h)
    return euclid(top, bottom) / max(euclid(left, right), 1e-6)

# =========================
# Camera init
# =========================
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# =========================
# Detection thresholds
# =========================
EAR_THRESHOLD, MAR_THRESHOLD = 0.22, 0.55
CONFIRM_FRAMES, EAR_RADIUS = 10, 85
yawn_count = eye_count = phone_count = 0
HAND_PROCESS_EVERY, frame_idx = 3, 0
hands_cache = None

# Track last alert times to prevent spam
last_alert_times = {
    "yawning": 0,
    "eye_closing": 0, 
    "on_call": 0
}
ALERT_COOLDOWN = 3.0  # 3 seconds between same alerts

print("Driver Monitoring System Started. Press ESC to exit.")

# =========================
# Main loop
# =========================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    frame_resized = cv2.resize(frame, (1280, 720))
    h_orig, w_orig, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    frame_idx += 1
    face_results = face_mesh.process(rgb)
    if frame_idx % HAND_PROCESS_EVERY == 0:
        hands_cache = hands.process(rgb)
    hands_res = hands_cache

    det_yawn = det_drink = det_phone = det_close = False
    det_drink = False  # Water drinking detection disabled
    status_texts = []
    current_time = time.time()

    if face_results.multi_face_landmarks:
        face_lm = face_results.multi_face_landmarks[0].landmark
        
        # Eye closing detection
        EAR = eye_aspect_ratio(face_lm, w_orig, h_orig)
        if EAR < EAR_THRESHOLD:
            eye_count += 1
            if eye_count >= CONFIRM_FRAMES: 
                det_close = True
        else: 
            eye_count = 0
        
        # Yawning detection
        MAR = mouth_aspect_ratio(face_lm, w_orig, h_orig)
        if MAR > MAR_THRESHOLD:
            yawn_count += 1
            if yawn_count >= CONFIRM_FRAMES: 
                det_yawn = True
        else: 
            yawn_count = 0
            
        mp_drawing.draw_landmarks(frame_resized, face_results.multi_face_landmarks[0],
                                  mp_face_mesh.FACEMESH_TESSELATION, None,
                                  mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=1, circle_radius=1))
        
        # Phone call detection
        mouth_pt = np.array(lm_to_point(face_lm, 13, w_orig, h_orig))
        earL_pt, earR_pt = np.array(lm_to_point(face_lm, 234, w_orig, h_orig)), np.array(lm_to_point(face_lm, 454, w_orig, h_orig))
        
        if hands_res and hands_res.multi_hand_landmarks:
            near_ear_flag = False
            for hand_landmarks in hands_res.multi_hand_landmarks:
                hand_pts = np.array([[pt.x * w_orig, pt.y * h_orig] for pt in hand_landmarks.landmark])
                hand_center = hand_pts.mean(axis=0)
                for tip_id in [4, 8, 12, 16, 20]:
                    tip = np.array([hand_landmarks.landmark[tip_id].x * w_orig, hand_landmarks.landmark[tip_id].y * h_orig])
                    if euclid(tip, earL_pt) < EAR_RADIUS or euclid(tip, earR_pt) < EAR_RADIUS:
                        near_ear_flag = True
                        break
            if near_ear_flag and detect_phone_like_object(frame):
                phone_count += 1
                if phone_count >= CONFIRM_FRAMES: 
                    det_phone = True
            else:
                phone_count = 0

    # Play voice alerts with cooldown
    if det_phone and (current_time - last_alert_times["on_call"]) > ALERT_COOLDOWN:
        status_texts.append("On a call")
        play_voice_alert("on_call")
        last_alert_times["on_call"] = current_time
        
    if det_yawn and (current_time - last_alert_times["yawning"]) > ALERT_COOLDOWN:
        status_texts.append("Yawning")
        play_voice_alert("yawning")
        last_alert_times["yawning"] = current_time
        
    if det_close and (current_time - last_alert_times["eye_closing"]) > ALERT_COOLDOWN:
        status_texts.append("Eyes Closing")
        play_voice_alert("eye_closing")
        last_alert_times["eye_closing"] = current_time

    # Update blink states and draw buttons
    for name, rect in buttons.items():
        is_active = {
            "Yawning": det_yawn,
            "Water Drinking": False,   # Button visible but never active
            "Smoking": False,          # Disabled but button shown
            "Eyes Closing": det_close,
            "On a call": det_phone,
        }[name]
        
        # Update blinking state
        should_blink = update_blink_state(name, is_active)
        
        draw_button(frame_resized, name, rect, is_active, should_blink)

    # Draw status overlay
    overlay_x, overlay_y = 20, 40
    for txt in status_texts:
        color = (0, 0, 255) if txt == "On a call" else (80, 80, 40)
        cv2.rectangle(frame_resized, (overlay_x - 6, overlay_y - 28), (overlay_x + 260, overlay_y + 4), color, -1)
        cv2.putText(frame_resized, txt, (overlay_x, overlay_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        overlay_y += 36

    frame_resized = draw_app_icon(frame_resized, app_icon)
    cv2.imshow("Driver Monitoring", frame_resized)
    if cv2.waitKey(1) & 0xFF == 27: break

cap.release()
cv2.destroyAllWindows()
mixer.quit()
print("Driver Monitoring System Stopped.")