from ultralytics import YOLO
import cv2
import cvzone
import math
import numpy as np
from sort import *

cap = cv2.VideoCapture("../Videos/cars.mp4")

if not cap.isOpened():
    print("Video not found")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
delay = int(1000 / fps) if fps > 0 else 30

model = YOLO("yolov8n.pt")

window_name = "Video"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
              "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
              "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
              "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
              "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
              "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
              "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
              "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
              "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush"]

mask = cv2.imread("mask.png")

tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

totalCount = []
limits = [420,297,673,297]

while True:
    success, img = cap.read()
    imgRegion = cv2.bitwise_and(img,mask)
    if not success:
        print("Video finished. Press any key to exit.")
        cv2.waitKey(0)
        break

    results = model(imgRegion, stream=True)

    detections = np.empty((0, 5))

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w, h = x2 - x1, y2 - y1

            conf = round(float(box.conf[0]), 2)
            cls = int(box.cls[0])

            currentClass = classNames[cls]
            if currentClass == "car" and conf > 0.3:
                currentArray = np.array([x1, y1, x2, y2, conf])
                detections = np.vstack((detections, currentArray))

    resultsTracker = tracker.update(detections)
    cv2.line(img, (limits[0], limits[1]), (limits[2], limits[3]), (0, 0, 255), 5)

    for result in resultsTracker:

        x1, y1, x2, y2, track_id = result
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        track_id = int(track_id)
        print(result)
        w = x2 - x1
        h = y2 - y1

        cvzone.cornerRect(img,(x1, y1, w, h),l=10,rt=5,colorR=(255, 0, 255))

        cvzone.putTextRect(img,f'ID {track_id}',(x1, y1 - 10),
            scale=2,thickness=3,offset=10)

        cx,cy = x1+w//2,y1+h//2
        cv2.circle(img,(cx,cy),5,(255,0,255),cv2.FILLED)

        if limits[0] < cx < limits[2] and limits[1]-15 < cy < limits[1]+15:
            if totalCount.count(track_id) == 0:
                totalCount.append(track_id)
                cv2.line(img, (limits[0], limits[1]), (limits[2], limits[3]), (0, 255, 0), 5)

        cvzone.putTextRect(img, f' Count: {len(totalCount)}', (50, 50))

    cv2.imshow(window_name, img)
    cv2.imshow("imgRegion", imgRegion)
    cv2.waitKey(1)

    key = cv2.waitKey(delay) & 0xFF
    if key == ord('q') or key == 27:
        break

    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()
