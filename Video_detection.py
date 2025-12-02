import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# 1 Load YOLO model and video
model = YOLO("yolov8m.pt")
cap = cv2.VideoCapture(r"C:\Users\sruth\OneDrive\Documents\objectdection\objectdection\v3.mp4")

# 2 DeepSORT tracker
tracker = DeepSort(max_age=5, n_init=3)

# 3 Categories
EMERGENCY = ['ambulance', 'firetruck', 'rescue', 'emergency', 'truck']
NORMAL = ['car', 'van', 'motorcycle']

# 4 Confidence tracking
track_id_to_last_conf = {}
conf_running_sum, detections_seen = 0.0, 0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # 5 YOLO Inference
    results = model(frame, conf=0.3)[0]
    detections = []

    for box in results.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        label = model.names[cls].lower()

        if label not in EMERGENCY + NORMAL or conf < 0.5:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        if (x2 - x1) * (y2 - y1) < 1500:
            continue

        detections.append(([x1, y1, x2 - x1, y2 - y1], conf, label))
        conf_running_sum += conf
        detections_seen += 1

    # 6 DeepSORT tracking
    tracks = tracker.update_tracks(detections, frame=frame)

    for t in tracks:
        if not t.is_confirmed():
            continue

        # Skip drawing if this track wasn't updated in current frame
        if getattr(t, "det_conf", None) is None:
            continue

        x1, y1, x2, y2 = map(int, t.to_ltrb())
        det_label = (t.get_det_class() or "vehicle").lower()

        # Assign display label
        if any(em in det_label for em in EMERGENCY):
            label = "emergency vehicle"
            box_color = (0, 0, 255)  # Red
        else:
            label = det_label
            box_color = (0, 255, 0)  # Green

        conf = t.det_conf
        track_id_to_last_conf[t.track_id] = conf

        # Draw box and label
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
        cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)

    # 7 Global average confidence
    if detections_seen:
        avg_conf = conf_running_sum / detections_seen
        cv2.putText(frame, f"Avg conf: {avg_conf:.3f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    # 8 Display the frame
    cv2.imshow("Emergency Vehicle Detection & Tracking", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

