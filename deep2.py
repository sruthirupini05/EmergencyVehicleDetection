import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# Load YOLO model
model = YOLO("yolov8m.pt")  # You can also try yolov8m.pt for better accuracy

# Load video
video_path = r"C:\Users\DELL\OneDrive\Documents\objectdection\v4.mp4"
cap = cv2.VideoCapture(video_path)

# Initialize Deep SORT tracker
tracker = DeepSort(max_age=30, n_init=3)

# Define vehicle label categories
emergency_keywords = ['ambulance', 'fire', 'rescue', 'emergency', 'truck']
normal_vehicles = ['car', 'van','motorcycle']

# Mapping for custom labels
ev_id_counter = 1
nv_id_counter = 1
track_id_to_label = {}  # For both emergency and normal vehicles

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run detection
    results = model(frame, conf=0.3)
    detections = []

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls].lower()

            if label not in emergency_keywords + normal_vehicles or conf < 0.5:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            box_area = (x2 - x1) * (y2 - y1)
            if box_area < 1500:
                continue  # Skip small objects

            detections.append(([x1, y1, x2 - x1, y2 - y1], conf, label))

    # Track using Deep SORT
    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        ltrb = track.to_ltrb()
        label = track.get_det_class().lower()

        x1, y1, x2, y2 = map(int, ltrb)
        is_emergency = any(keyword in label for keyword in emergency_keywords)

        # Assign custom label for each unique track
        if track_id not in track_id_to_label:
            if is_emergency:
                track_id_to_label[track_id] = f"EV-{ev_id_counter}"
                ev_id_counter += 1
            else:
                track_id_to_label[track_id] = f"{label.upper()}-{nv_id_counter}"
                nv_id_counter += 1

        label_text = track_id_to_label[track_id]
        box_color = (0, 0, 255) if is_emergency else (0, 255, 0)

        # Draw box and label
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
        cv2.putText(frame, label_text, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)

    # Display result
    cv2.imshow("Emergency Vehicle Detection & Tracking", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()