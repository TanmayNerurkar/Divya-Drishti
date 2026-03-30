import sys
from ultralytics import YOLO
import cv2
import os

# -----------------------------
# CONFIG
# -----------------------------
if len(sys.argv) < 3:
    print("Usage: python peoplecount.py <input_video> <output_video>")
    exit()

video_path = sys.argv[1]
output_path = sys.argv[2]
model_path = r"C:\Users\Tanmay\.ultralytics\models\yolov8n.pt"  # Make sure the model file is in the same folder

# -----------------------------
# LOAD YOLO MODEL
# -----------------------------
if not os.path.exists(model_path):
    print(f"Error: YOLO model not found at {model_path}")
    exit()

model = YOLO(model_path)

# -----------------------------
# OPEN VIDEO
# -----------------------------
if not os.path.exists(video_path):
    print(f"Error: Video file not found at {video_path}")
    exit()

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("Error: Cannot open video file!")
    exit()

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

print("Processing video... Press 'q' to stop early.")

# -----------------------------
# PROCESS VIDEO FRAMES
# -----------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("Video processing completed.")
        break

    results = model(frame)[0]

    # Count persons and draw boxes
    person_count = 0
    for box, cls, conf in zip(results.boxes.xyxy, results.boxes.cls, results.boxes.conf):
        if int(cls) == 0:  # class 0 is 'person'
            person_count += 1
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Display count on frame
    cv2.putText(frame, f"People: {person_count}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Show frame
    cv2.imshow("People Counting", frame)

    # Write frame to output
    out.write(frame)

    # Stop if 'q' pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Stopped by user.")
        break

# -----------------------------
# CLEANUP
# -----------------------------
cap.release()
out.release()
cv2.destroyAllWindows()
print(f"Output saved to {output_path}")
