import os
import cv2
import numpy as np
import tflite_runtime.interpreter as tflite
from collections import defaultdict

# ===============================
# Load TFLite model
# ===============================
interpreter = tflite.Interpreter(model_path="best.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
input_shape = input_details[0]['shape'][1:3]  # [height, width]

# ===============================
# Load class labels
# ===============================
with open("labels.txt", "r") as f:
    class_names = [line.strip() for line in f]

print(f"Classes: {class_names}")
print(f"Model input size: {input_shape}")

# ===============================
# Create directories
# ===============================
os.makedirs("images", exist_ok=True)
os.makedirs("annotated", exist_ok=True)

# ===============================
# Open camera
# ===============================
cap = cv2.VideoCapture(0)  # Adjust 0 if using a different camera index
if not cap.isOpened():
    print("Error: Cannot open camera")
    exit()

snap_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # Show live camera feed
    cv2.imshow("Camera - Press 's' to snap, 'q' to quit", frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):  # Quit
        break
    elif key == ord('s'):  # Snap
        snap_count += 1
        img_name = f"images/snap_{snap_count}.jpg"
        cv2.imwrite(img_name, frame)
        print(f"Saved snapshot: {img_name}")

        # ===============================
        # Run TFLite inference on snap
        # ===============================
        orig = frame.copy()
        image_resized = cv2.resize(orig, tuple(input_shape))
        input_data = np.expand_dims(image_resized, axis=0).astype(np.float32) / 255.0

        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])

        # ===============================
        # Post-processing
        # ===============================
        predictions = np.squeeze(output_data).T  # (num_boxes, num_classes)
        boxes = predictions[:, :4]  # [x_center, y_center, width, height]
        class_scores = predictions[:, 4:]  # class probabilities
        confidences = np.max(class_scores, axis=1)
        class_ids = np.argmax(class_scores, axis=1)

        conf_threshold = 0.25
        valid_mask = confidences > conf_threshold

        if np.sum(valid_mask) == 0:
            print("No valid detections")
            cv2.imwrite(f"annotated/snap_{snap_count}.jpg", orig)
            continue

        valid_boxes = boxes[valid_mask]
        valid_confidences = confidences[valid_mask]
        valid_class_ids = class_ids[valid_mask]

        orig_h, orig_w = orig.shape[:2]
        model_h, model_w = input_shape

        # Group detections per class
        class_detections = defaultdict(list)
        for i in range(len(valid_boxes)):
            class_id = valid_class_ids[i]
            class_detections[class_id].append({
                'box': valid_boxes[i],
                'conf': valid_confidences[i],
                'index': i
            })

        # NMS function
        def calculate_iou(box1, box2, img_w, img_h):
            def to_corners(box):
                x_c, y_c, w, h = box
                x_c *= img_w
                y_c *= img_h
                w *= img_w
                h *= img_h
                return [x_c - w/2, y_c - h/2, x_c + w/2, y_c + h/2]
            box1_corners = to_corners(box1)
            box2_corners = to_corners(box2)
            x1 = max(box1_corners[0], box2_corners[0])
            y1 = max(box1_corners[1], box2_corners[1])
            x2 = min(box1_corners[2], box2_corners[2])
            y2 = min(box1_corners[3], box2_corners[3])
            if x2 <= x1 or y2 <= y1:
                return 0.0
            intersection = (x2 - x1) * (y2 - y1)
            area1 = (box1_corners[2] - box1_corners[0]) * (box1_corners[3] - box1_corners[1])
            area2 = (box2_corners[2] - box2_corners[0]) * (box2_corners[3] - box2_corners[1])
            union = area1 + area2 - intersection
            return intersection / union if union > 0 else 0.0

        # Apply NMS
        final_detections = []
        for class_id, detections in class_detections.items():
            detections.sort(key=lambda x: x['conf'], reverse=True)
            kept = []
            for det in detections:
                keep = True
                for kd in kept:
                    if calculate_iou(det['box'], kd['box'], orig_w, orig_h) > 0.4:
                        keep = False
                        break
                if keep:
                    kept.append(det)
            final_detections.extend(kept)

        # Draw detections
        for det in final_detections:
            box = det['box']
            conf = det['conf']
            class_id = valid_class_ids[det['index']]
            x_c, y_c, w, h = box
            x1 = int(max(0, (x_c - w/2) * orig_w))
            y1 = int(max(0, (y_c - h/2) * orig_h))
            x2 = int(min(orig_w, (x_c + w/2) * orig_w))
            y2 = int(min(orig_h, (y_c + h/2) * orig_h))
            label = class_names[class_id] if class_id < len(class_names) else f"Class_{class_id}"
            color = (0,255,0) if label in ["Capacitor","Diode","IC","MCU","Dot-Cut Mark","Resistor"] else (0,0,255)
            cv2.rectangle(orig, (x1,y1), (x2,y2), color, 2)
            cv2.putText(orig, label, (x1, y1-10), cv2.FONT_HERSHEY_PLAIN, 2, color, 2)

        # Save annotated image
        out_name = f"annotated/snap_{snap_count}.jpg"
        cv2.imwrite(out_name, orig)
        print(f"Saved annotated image: {out_name}")

cap.release()
cv2.destroyAllWindows()

