import cv2
import numpy as np
import mediapipe as mp
import time

# =========================
# Splash screen: Load logo + project name
# =========================
logo = cv2.imread("/home/madhu/Desktop/I.mx FRDM code/logo.png", cv2.IMREAD_UNCHANGED)
if logo is None:
    print("Error: Logo not found at /home/madhu/Desktop/I.mx FRDM code/logo.png")

# Fullscreen window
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
# UI setup
# =========================
COLOR_INACTIVE = (50, 80, 80)
COLOR_ACTIVE = (0, 0, 255)
WHITE = (255, 255, 255)

buttons = {
    "Yawning": (50, 100, 180, 50),
    "Water Drinking": (250, 100, 200, 50),
    "Smoking": (470, 100, 150, 50),   # visible, disabled
    "Eyes Closing": (50, 170, 180, 50),
    "On a call": (250, 170, 150, 50),
}

def draw_button(img, text, rect, active=False):
    x, y, w, h = rect
    color = COLOR_ACTIVE if active else COLOR_INACTIVE
    cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), WHITE, 3)
    cv2.putText(img, text, (x + 15, y + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2)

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
    status_texts = []

    if face_results.multi_face_landmarks:
        face_lm = face_results.multi_face_landmarks[0].landmark
        EAR = eye_aspect_ratio(face_lm, w_orig, h_orig)
        if EAR < EAR_THRESHOLD:
            eye_count += 1
            if eye_count >= CONFIRM_FRAMES: det_close = True
        else: eye_count = 0
        MAR = mouth_aspect_ratio(face_lm, w_orig, h_orig)
        if MAR > MAR_THRESHOLD:
            yawn_count += 1
            if yawn_count >= CONFIRM_FRAMES: det_yawn = True
        else: yawn_count = 0
        mp_drawing.draw_landmarks(frame_resized, face_results.multi_face_landmarks[0],
                                  mp_face_mesh.FACEMESH_TESSELATION, None,
                                  mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=1, circle_radius=1))
        mouth_pt = np.array(lm_to_point(face_lm, 13, w_orig, h_orig))
        earL_pt, earR_pt = np.array(lm_to_point(face_lm, 234, w_orig, h_orig)), np.array(lm_to_point(face_lm, 454, w_orig, h_orig))
        if hands_res and hands_res.multi_hand_landmarks:
            near_ear_flag, hand_near_mouth_flag = False, False
            for hand_landmarks in hands_res.multi_hand_landmarks:
                hand_pts = np.array([[pt.x * w_orig, pt.y * h_orig] for pt in hand_landmarks.landmark])
                hand_center = hand_pts.mean(axis=0)
                if euclid(hand_center, mouth_pt) < 60: hand_near_mouth_flag = True
                for tip_id in [4, 8, 12, 16, 20]:
                    tip = np.array([hand_landmarks.landmark[tip_id].x * w_orig, hand_landmarks.landmark[tip_id].y * h_orig])
                    if euclid(tip, earL_pt) < EAR_RADIUS or euclid(tip, earR_pt) < EAR_RADIUS:
                        near_ear_flag = True; break
            if hand_near_mouth_flag:
                if euclid(hand_center, mouth_pt) < 60 and hand_center[1] < mouth_pt[1] - 25:
                    det_drink = True
            else:
                if near_ear_flag and detect_phone_like_object(frame):
                    phone_count += 1
                    if phone_count >= CONFIRM_FRAMES: det_phone = True
                else: phone_count = 0

    # collect status
    if det_phone: status_texts.append("On a call")
    if det_yawn: status_texts.append("Yawning")
    if det_drink: status_texts.append("Water Drinking")
    if det_close: status_texts.append("Eyes Closing")

    for name, rect in buttons.items():
        is_active = {
            "Yawning": det_yawn,
            "Water Drinking": det_drink,
            "Smoking": False,   # Disabled but button shown
            "Eyes Closing": det_close,
            "On a call": det_phone,
        }[name]
        draw_button(frame_resized, name, rect, is_active)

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
print("Driver Monitoring System Stopped.")
