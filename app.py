import cv2
from ultralytics import YOLO
from tracker import CentroidTracker

# Load YOLO model
model = YOLO("yolov8n.pt")

# Tracker
tracker = CentroidTracker()

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

window_name = "Object Detection + Tracking"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

print("Running... Press Q / ESC or close window to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    detections = []

    # YOLO inference
    results = model.predict(frame, verbose=False)[0]

    if results.boxes is not None:
        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            if conf > 0.4:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                detections.append((x1, y1, x2, y2))

                label = f"{model.names[cls_id]} {conf:.2f}"

                # Draw box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Tracking
    objects = tracker.update(detections)

    for object_id, bbox in objects.items():
        x1, y1, x2, y2 = bbox
        cv2.putText(frame, f"ID {object_id}", (x1, y2 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    cv2.imshow(window_name, frame)

    # Exit handling
    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
        break

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break

cap.release()
cv2.destroyAllWindows()