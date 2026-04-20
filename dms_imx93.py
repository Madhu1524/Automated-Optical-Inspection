import cv2
import numpy as np
import mediapipe as mp
import time

# Mediapipe
mp_face = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

face_mesh = mp_face.FaceMesh(refine_landmarks=True, max_num_faces=1)
hands = mp_hands.Hands(max_num_hands=2)

# Colors
COLOR_INACTIVE = (50, 80, 80)
COLOR_ACTIVE = (0, 0, 255)
WHITE = (255, 255, 255)

# Buttons layout
buttons = {
    "Yawning": (20, 80, 150, 40),
    "Water Drinking": (180, 80, 200, 40),
    "Smoking": (400, 80, 150, 40),
    "Eyes Closing": (20, 140, 180, 40),
    "On a call": (220, 140, 150, 40),
}

# Helper: draw button
def draw_button(img, text, rect, active=False):
    x, y, w, h = rect
    color = COLOR_ACTIVE if active else COLOR_INACTIVE
    cv2.rectangle(img, (x, y), (x + w, y + h), color, -1, cv2.LINE_AA)
    cv2.putText(img, text, (x + 10, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2, cv2.LINE_AA)

# Helper: Euclidean distance between two face landmarks
def dist(idx1, idx2, lm, w, h):
    p1 = np.array([lm[idx1].x * w, lm[idx1].y * h])
    p2 = np.array([lm[idx2].x * w, lm[idx2].y * h])
    return np.linalg.norm(p1 - p2)

# Head pose estimation setup (3D model points)
model_points = np.array([
    (0.0, 0.0, 0.0),            # Nose tip
    (0.0, -330.0, -65.0),       # Chin
    (-225.0, 170.0, -135.0),    # Left eye left corner
    (225.0, 170.0, -135.0),     # Right eye right corner
    (-150.0, -150.0, -125.0),   # Left mouth corner
    (150.0, -150.0, -125.0)     # Right mouth corner
], dtype="double")

# Dummy camera matrix (replace with calibrated values if possible)
def get_camera_matrix(w, h):
    f = w
    return np.array([[f, 0, w / 2],
                     [0, f, h / 2],
                     [0, 0, 1]], dtype="double")

# Detection flags
det_yawn = det_smoke = det_phone = det_close = det_drink = False

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face = face_mesh.process(rgb)
    hands_res = hands.process(rgb)

    yaw, pitch, roll = 0, 0, 0

    if face.multi_face_landmarks:
        for face_landmarks in face.multi_face_landmarks:

            # Draw mesh on face
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style())

            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style())

            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face.FACEMESH_IRISES,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_iris_connections_style())

            lm = face_landmarks.landmark

            # Eye Aspect Ratio (rough)
            ear_left = dist(159, 145, lm, w, h) / dist(33, 133, lm, w, h)
            ear_right = dist(386, 374, lm, w, h) / dist(362, 263, lm, w, h)
            EAR = (ear_left + ear_right) / 2
            det_close = EAR < 0.2

            # Mouth Aspect Ratio for yawning
            MAR = dist(13, 14, lm, w, h) / dist(61, 291, lm, w, h)
            det_yawn = MAR > 0.6

            # Pose estimation
            image_points = np.array([
                (lm[1].x * w, lm[1].y * h),     # Nose tip
                (lm[152].x * w, lm[152].y * h), # Chin
                (lm[33].x * w, lm[33].y * h),   # Left eye left corner
                (lm[263].x * w, lm[263].y * h), # Right eye right corner
                (lm[61].x * w, lm[61].y * h),   # Left mouth corner
                (lm[291].x * w, lm[291].y * h)  # Right mouth corner
            ], dtype="double")

            camera_matrix = get_camera_matrix(w, h)
            dist_coeffs = np.zeros((4, 1))

            success, rvec, tvec = cv2.solvePnP(model_points, image_points, camera_matrix, dist_coeffs)
            if success:
                rmat, _ = cv2.Rodrigues(rvec)
                proj, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(np.hstack((rmat, tvec)))
                yaw, pitch, roll = euler.flatten()[:3]

    # Hand-based detections
    det_smoke, det_phone, det_drink = False, False, False
    if hands_res.multi_hand_landmarks and face.multi_face_landmarks:
        lm = face.multi_face_landmarks[0].landmark
        mouth = (lm[13].x * w, lm[13].y * h)
        earL = (lm[234].x * w, lm[234].y * h)
        earR = (lm[454].x * w, lm[454].y * h)

        for hand in hands_res.multi_hand_landmarks:
            hand_pts = [(pt.x * w, pt.y * h) for pt in hand.landmark]
            hand_center = np.mean(hand_pts, axis=0)

            if np.linalg.norm(hand_center - mouth) < 50:
                det_smoke = True
            if np.linalg.norm(hand_center - earL) < 50 or np.linalg.norm(hand_center - earR) < 50:
                det_phone = True
            # Drinking detection = hand near mouth but vertical higher
            if det_smoke and hand_center[1] < mouth[1] - 30:
                det_drink = True

    # Draw buttons
    for name, rect in buttons.items():
        active = {
            "Yawning": det_yawn,
            "Water Drinking": det_drink,
            "Smoking": det_smoke,
            "Eyes Closing": det_close,
            "On a call": det_phone,
        }[name]
        draw_button(frame, name, rect, active)

    # Print headpose
    cv2.putText(frame, f"headpose | yaw:{yaw:.2f} pitch:{pitch:.2f} roll:{roll:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv2.imshow("Driver Monitoring", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
