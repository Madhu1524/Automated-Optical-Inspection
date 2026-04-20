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

# Buttons layout - adjusted for larger screen
buttons = {
    "Yawning": (50, 100, 180, 50),
    "Water Drinking": (250, 100, 200, 50),
    "Smoking": (470, 100, 150, 50),
    "Eyes Closing": (50, 170, 180, 50),
    "On a call": (250, 170, 150, 50),
}

# Helper: draw button - enhanced for fullscreen
def draw_button(img, text, rect, active=False):
    x, y, w, h = rect
    color = COLOR_ACTIVE if active else COLOR_INACTIVE
    cv2.rectangle(img, (x, y), (x + w, y + h), color, -1, cv2.LINE_AA)
    cv2.rectangle(img, (x, y), (x + w, y + h), WHITE, 3, cv2.LINE_AA)  # Border
    cv2.putText(img, text, (x + 15, y + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2, cv2.LINE_AA)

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

# V4L2 Camera initialization with multiple fallback options
def init_camera():
    # Try different camera indices and backends for Linux/embedded systems
    camera_configs = [
        # V4L2 backend with different device indices
        (0, cv2.CAP_V4L2),
        (1, cv2.CAP_V4L2),
        (2, cv2.CAP_V4L2),
        # Default backend fallbacks
        (0, cv2.CAP_ANY),
        (1, cv2.CAP_ANY),
        # Direct device paths (common on Linux)
        ('/dev/video0', cv2.CAP_V4L2),
        ('/dev/video1', cv2.CAP_V4L2),
        ('/dev/video2', cv2.CAP_V4L2),
    ]
    
    for device, backend in camera_configs:
        try:
            print(f"Trying camera: {device} with backend: {backend}")
            cap = cv2.VideoCapture(device, backend)
            
            if cap.isOpened():
                # Test if we can actually read a frame
                ret, test_frame = cap.read()
                if ret and test_frame is not None:
                    print(f"Successfully opened camera: {device}")
                    
                    # Set higher resolution for fullscreen display
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                    cap.set(cv2.CAP_PROP_FPS, 30)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce latency
                    
                    # For V4L2 specific optimizations
                    if backend == cv2.CAP_V4L2:
                        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
                    
                    return cap
                else:
                    cap.release()
                    
        except Exception as e:
            print(f"Failed to open camera {device}: {e}")
            continue
    
    raise Exception("No suitable camera found! Make sure camera is connected and accessible.")

# Detection flags
det_yawn = det_smoke = det_phone = det_close = det_drink = False

# Initialize camera with v4l2 support
try:
    cap = init_camera()
    print("Camera initialized successfully")
except Exception as e:
    print(f"Camera initialization failed: {e}")
    exit(1)

print("Driver Monitoring System Started. Press ESC to exit.")

# Create fullscreen window
cv2.namedWindow("Driver Monitoring", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Driver Monitoring", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break
        
    # Get screen resolution for fullscreen scaling
    screen_res = (1024, 768)  # Default fallback
    try:
        # Try to get actual screen resolution
        import tkinter as tk
        root = tk.Tk()
        screen_res = (root.winfo_screenwidth(), root.winfo_screenheight())
        root.destroy()
    except:
        pass  # Use default resolution
        
    # Resize frame to screen resolution while maintaining aspect ratio
    frame_h, frame_w = frame.shape[:2]
    screen_w, screen_h = screen_res
    
    # Calculate scaling to fit screen while maintaining aspect ratio
    scale = min(screen_w / frame_w, screen_h / frame_h)
    new_w = int(frame_w * scale)
    new_h = int(frame_h * scale)
    
    frame = cv2.resize(frame, (new_w, new_h))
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

    # Print headpose - adjusted font size for fullscreen
    cv2.putText(frame, f"headpose | yaw:{yaw:.2f} pitch:{pitch:.2f} roll:{roll:.2f}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    cv2.imshow("Driver Monitoring", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC key
        break

cap.release()
cv2.destroyAllWindows()
print("Driver Monitoring System Stopped.")
