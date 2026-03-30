from ultralytics import YOLO
import cv2
import os

# -----------------------------
# CONFIG
# -----------------------------
video_path = r"D:\Desktop\drishti\my_flask_app\input\input_video.mp4"
output_path = r"D:\Desktop\drishti\DrishtiPrototype\drishti-crowd-management\public\output_video.mp4"
model_path = r"C:\Users\Tanmay\.ultralytics\models\yolov8n.pt"  # just string!

# -----------------------------
# LOAD YOLO MODEL
# -----------------------------
if not os.path.exists(model_path):
    print(f"Error: YOLO model not found at {model_path}")
    exit()

model = YOLO(model_path)  # now create YOLO object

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

# -----------------------------
# OUTPUT VIDEO WRITER
# -----------------------------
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

    cv2.putText(frame, f"People: {person_count}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    out.write(frame)
    cv2.imshow("People Counting", frame)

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
