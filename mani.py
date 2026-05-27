from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")

# Known fruits
FRUITS = ["apple", "banana", "orange"]

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)[0]

    found_fruit = False  # flag to check if fruit detected

    for box in results.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]

        if label in FRUITS:
            found_fruit = True

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])

            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(frame, f"{label} {conf:.2f}",
                        (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0,255,0), 2)

    # 👉 If no known fruit detected
    if not found_fruit:
        cv2.putText(frame, "Unknown Fruit / Not Detected",
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0,0,255), 2)

    cv2.imshow("Fruit Detection", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()