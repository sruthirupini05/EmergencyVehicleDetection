import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# Load a more accurate YOLOv10 model
model = YOLO("yolov10s.pt")  # You can also use yolov8m.pt if needed

# Load your test video
video_path = r"C:\Users\DELL\OneDrive\Documents\objectdection\v1.mp4"
cap = cv2.VideoCapture(video_path)

# Initialize Deep SORT Tracker
tracker = DeepSort(max_age=30, n_init=3)

# Define emergency vehicle keywords and labels
emergency_keywords = ['ambulance', 'fire', 'rescue', 'emergency','truck']
normal_vehicles = ['car', 'motorcycle',  'van']

# Detection loop
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO detection on the current frame
    results = model(frame, conf=0.3)
    detections = []

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls].lower()

            if label not in emergency_keywords + normal_vehicles:
                continue

            if conf < 0.5:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            box_area = (x2 - x1) * (y2 - y1)
            if box_area < 1500:
                continue  # Filter small boxes

            detections.append(([x1, y1, x2 - x1, y2 - y1], conf, label))

    # Track objects with Deep SORT
    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        ltrb = track.to_ltrb()
        label = track.get_det_class().lower()

        x1, y1, x2, y2 = map(int, ltrb)
        is_emergency = any(keyword in label for keyword in emergency_keywords)

        # Draw the tracked box and label
        color = (0, 0, 255) if is_emergency else (0, 255, 0)
        label_text = f"EV-{track_id}" if is_emergency else f"{label}-{track_id}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label_text, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Show frame
    cv2.imshow("Emergency Vehicle Detection & Tracking", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
