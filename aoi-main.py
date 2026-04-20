import os
import cv2
import numpy as np
import tflite_runtime.interpreter as tflite

interpreter = tflite.Interpreter(model_path="best.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
input_shape = input_details[0]['shape'][1:3]  # [640, 640]

# Load label map
with open("labels.txt", "r") as f:
    class_names = [line.strip() for line in f]

print(f"Classes: {class_names}")
print(f"Model input size: {input_shape}")

# Create output directory
os.makedirs("annotated", exist_ok=True)

# Run inference on all images in folder
image_dir = "images"
for filename in os.listdir(image_dir):
    if not filename.lower().endswith((".jpg", ".png", ".jpeg")):
        continue
    print(f"\n=== Processing {filename} ===")
    path = os.path.join("images", filename)
    image = cv2.imread(path)
    orig = image.copy()
    
    # Resize image to model input size
    image_resized = cv2.resize(image, tuple(input_shape))
    input_data = np.expand_dims(image_resized, axis=0).astype(np.float32) / 255.0
    
    # Inference
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])
    
    # Post-process predictions
    predictions = np.squeeze(output_data)  # Shape: (16, 8400)
    
    # Transpose to get (8400, 16) format
    predictions = predictions.T  # Now: (8400, 16)
    
    # Extract bbox coordinates and class scores
    boxes = predictions[:, :4]  # [x_center, y_center, width, height]
    class_scores = predictions[:, 4:]  # 12 class probabilities
    
    # Get confidence (max class score) and class ID for each detection
    confidences = np.max(class_scores, axis=1)
    class_ids = np.argmax(class_scores, axis=1)
    
    # Apply confidence threshold
    conf_threshold = 0.25  # Lower threshold to catch more detections
    valid_mask = confidences > conf_threshold
    
    print(f"Total detections: {len(predictions)}")
    print(f"Detections above {conf_threshold}: {np.sum(valid_mask)}")
    
    # Also check lower thresholds
    print(f"Detections above 0.1: {np.sum(confidences > 0.1)}")
    print(f"Detections above 0.05: {np.sum(confidences > 0.05)}")
    
    if np.sum(valid_mask) == 0:
        print("No valid detections found")
        cv2.imwrite(f"annotated/{filename}", orig)
        continue
    
    # Filter valid detections
    valid_boxes = boxes[valid_mask]
    valid_confidences = confidences[valid_mask]
    valid_class_ids = class_ids[valid_mask]
    
    # Get original image dimensions
    orig_h, orig_w = orig.shape[:2]
    model_h, model_w = input_shape
    
    print(f"Original image: {orig_w}x{orig_h}")
    print(f"Model input: {model_w}x{model_h}")
    
    # Apply Non-Maximum Suppression to remove overlapping boxes
    from collections import defaultdict
    
    # Group detections by class and apply NMS per class
    class_detections = defaultdict(list)
    for i in range(len(valid_boxes)):
        class_id = valid_class_ids[i]
        class_detections[class_id].append({
            'box': valid_boxes[i],
            'conf': valid_confidences[i],
            'index': i
        })
    
    # Simple NMS implementation
    def calculate_iou(box1, box2, img_w, img_h):
        # Convert normalized center format to corners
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
    
    # Apply NMS per class
    final_detections = []
    for class_id, detections in class_detections.items():
        # Sort by confidence
        detections.sort(key=lambda x: x['conf'], reverse=True)
        
        kept = []
        for detection in detections:
            keep = True
            for kept_detection in kept:
                iou = calculate_iou(detection['box'], kept_detection['box'], orig_w, orig_h)
                if iou > 0.4:  # NMS threshold
                    keep = False
                    break
            if keep:
                kept.append(detection)
        
        final_detections.extend(kept)
    
    print(f"After NMS: {len(final_detections)} detections")
    
    detected_count = 0
    
    for detection in final_detections:
        box = detection['box']
        conf = detection['conf']
        class_id = valid_class_ids[detection['index']]
        
        # Get bbox in normalized coordinates (0-1 range)
        x_center, y_center, width, height = box
        
        print(f"Detection {detected_count}: {class_names[class_id] if class_id < len(class_names) else class_id}")
        print(f"  Normalized coords: x_c={x_center:.3f}, y_c={y_center:.3f}, w={width:.3f}, h={height:.3f}")
        
        # Convert normalized coordinates to pixel coordinates
        # Multiply by original image dimensions (not model input size)
        x_center_pixel = x_center * orig_w
        y_center_pixel = y_center * orig_h  
        width_pixel = width * orig_w
        height_pixel = height * orig_h
        
        print(f"  Pixel coords: x_c={x_center_pixel:.1f}, y_c={y_center_pixel:.1f}, w={width_pixel:.1f}, h={height_pixel:.1f}")
        
        # Convert center format to corner format
        x1 = int(x_center_pixel - width_pixel/2)
        y1 = int(y_center_pixel - height_pixel/2)
        x2 = int(x_center_pixel + width_pixel/2)
        y2 = int(y_center_pixel + height_pixel/2)
        
        print(f"  Corner coords: ({x1}, {y1}) to ({x2}, {y2})")
        
        # Clamp to image bounds
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(orig_w, x2)
        y2 = min(orig_h, y2)
        
        print(f"  Final coords: ({x1}, {y1}) to ({x2}, {y2}), size: {x2-x1}x{y2-y1}")
        
        # Skip very small boxes (use smaller threshold since components can be small)
        if (x2 - x1) < 3 or (y2 - y1) < 3:
            print(f"  ❌ Skipped: box too small ({x2-x1}x{y2-y1})")
            continue
        
        # Get class name and set colors like in your reference code
        if class_id < len(class_names):
            label = class_names[class_id]
        else:
            label = f"Class_{class_id}"
        
        # Color coding based on your reference code
        if label in ["Capacitor", "Diode", "IC", "MCU", "Dot-Cut Mark", "Resistor"]:
            color = (0, 255, 0)  # Green for good components
        elif label in ["Excess-Solder", "Missing Com.", "Non-Good com.", "Short", "Soldering-Missing", "Tilt-com"]:
            color = (0, 0, 255)  # Red for defects
        else:
            color = (255, 255, 255)  # White for others
        
        # Convert image to uint8 (like in your reference)
        orig = orig.astype('uint8')
        
        # Draw rectangle (thicker line for visibility)
        cv2.rectangle(orig, (x1, y1), (x2, y2), color, 2)
        
        # Draw text (larger font like in your reference)
        cv2.putText(orig, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_PLAIN, 2, color, 2, cv2.LINE_AA)
        
        detected_count += 1
        print(f"  ✅ Drew: {label} {conf:.3f}")
        
        # Show all detections in debug mode
        if detected_count >= 20:
            print(f"  ... (showing first 20 detections only)")
            break
    
    print(f"Drew {detected_count} bounding boxes")
    
    # Save annotated image
    output_path = f"annotated/{filename}"
    cv2.imwrite(output_path, orig)
    print(f"Saved: {output_path}")

print("\n✅ Processing complete!")
