import cv2
from ultralytics import YOLO
import matplotlib.pyplot as plt

# Load trained YOLOv8 model (replace with your trained weights path)
model = YOLO("yolov8n.pt")  # <-- use your trained model instead of yolov8m.pt

# Path to test image
image_path = r"C:\Users\DELL\OneDrive\Documents\objectdection\ss2.jpg"

# Read image
image = cv2.imread(image_path)
if image is None:
    print("❌ Cannot open image file")
    print(f"Please check the path: {image_path}")
    exit()

# Define object classes for detection
safety_objects = ['OxygenTank', 'NitrogenTank', 'FirstAidBox',
                  'FireAlarm', 'SafetySwitchPanel',
                  'EmergencyPhone', 'FireExtinguisher']

conf_threshold = 0.3

# Initialize detection counters
total_detections = 0
detections_per_class = {obj: 0 for obj in safety_objects}

# Get image dimensions and set adaptive drawing scale
height, width = image.shape[:2]
scale = max(height, width) / 1000
box_thickness = max(2, int(scale * 2))
font_scale = scale * 0.8
text_thickness = max(1, int(scale * 1.5))

try:
    # Run detection
    results = model(image, conf=conf_threshold)

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls]

            # Only consider safety objects
            if label in safety_objects:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                color = (0, 0, 255)  # Red for all safety objects
                label_text = f"{label} {conf:.2f}"

                # Draw bounding box
                cv2.rectangle(image, (x1, y1), (x2, y2), color, box_thickness)

                # Draw text background
                (text_w, text_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness)
                cv2.rectangle(image, (x1, y1 - text_h - 10), (x1 + text_w, y1), color, -1)

                # Draw label text
                cv2.putText(image, label_text, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), text_thickness)

                # Update counts
                total_detections += 1
                detections_per_class[label] += 1

    # Resize image for display if too large
    max_width, max_height = 1280, 720
    if width > max_width or height > max_height:
        scale_w = max_width / width
        scale_h = max_height / height
        final_scale = min(scale_w, scale_h)
        image = cv2.resize(image, (int(width * final_scale), int(height * final_scale)))

    # Print stats
    print(f"✅ Total Detections: {total_detections}")
    for obj, count in detections_per_class.items():
        print(f"🔹 {obj}: {count}")

    # Display image
    cv2.imshow("Safety Object Detection", image)
    cv2.waitKey(0)

except Exception as e:
    print(f"⚠️ Error occurred: {str(e)}")

finally:
    cv2.destroyAllWindows()

# Prepare data for bar chart
labels_list = []
confidences_list = []
colors_list = []

for r in results:
    for box in r.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        label = model.names[cls]

        if label in safety_objects:
            labels_list.append(label)
            confidences_list.append(conf)
            colors_list.append('red')  # Red for all safety objects

# Plot
if labels_list:
    plt.figure(figsize=(12, 6))
    bars = plt.bar(range(len(confidences_list)), confidences_list, tick_label=labels_list, color=colors_list)

    # Annotate confidence scores on bars
    for bar, score in zip(bars, confidences_list):
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.01, f'{score:.2f}', ha='center', va='bottom', fontsize=9)

    plt.xlabel('Safety Object Type')
    plt.ylabel('Confidence Score')
    plt.title('Confidence Scores of Detected Safety Objects')
    plt.ylim([0, 1])
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.show()
else:
    print("No safety objects detected.")
