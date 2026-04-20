import cv2
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

cap = cv2.VideoCapture(0)

SMILE_RATIO_THRESHOLD = 2.0
smile_frame_count = 0
yawn_frame_count = 0
CONFIRM_FRAMES = 10

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            top_lip = face_landmarks.landmark[13]
            bottom_lip = face_landmarks.landmark[14]
            left_mouth = face_landmarks.landmark[61]
            right_mouth = face_landmarks.landmark[291]
            h, w, _ = frame.shape

            lx, ly = int(left_mouth.x * w), int(left_mouth.y * h)
            rx, ry = int(right_mouth.x * w), int(right_mouth.y * h)
            tx, ty = int(top_lip.x * w), int(top_lip.y * h)
            bx, by = int(bottom_lip.x * w), int(bottom_lip.y * h)

            # Calculate mouth openness and width
            face_top = face_landmarks.landmark[10]
            face_bottom = face_landmarks.landmark[120]  # was 152 in some models
            face_height = abs((face_bottom.y - face_top.y) * h)

            vertical_dist = ((by - ty) ** 2 + (bx - tx) ** 2) ** 0.5
            horizontal_dist = ((rx - lx) ** 2 + (ry - ly) ** 2) ** 0.5

            mouth_openness = vertical_dist / face_height if face_height != 0 else 0

            # Compute smile ratio
            if horizontal_dist == 0 or vertical_dist == 0:
                smile_ratio = 0
            else:
                smile_ratio = horizontal_dist / vertical_dist

            # Check for smile / yawn
            if smile_ratio > SMILE_RATIO_THRESHOLD and mouth_openness < 0.2:
                smile_frame_count += 1
                yawn_frame_count = 0
            elif smile_ratio <= SMILE_RATIO_THRESHOLD and mouth_openness > 0.3:
                yawn_frame_count += 1
                smile_frame_count = 0
            else:
                smile_frame_count = 0
                yawn_frame_count = 0

            if smile_frame_count >= CONFIRM_FRAMES:
                cv2.putText(frame, 'Smiling...', (50, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            elif yawn_frame_count >= CONFIRM_FRAMES:
                cv2.putText(frame, '***Yawning***', (50, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

            # Optional: draw landmarks
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
            )

    cv2.imshow('Mediapipe Smile/Yawn Detection', frame)
    if cv2.waitKey(1) == 27:  # ESC key to exit
        break

cap.release()
cv2.destroyAllWindows()
