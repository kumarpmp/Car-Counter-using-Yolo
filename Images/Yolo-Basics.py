# # from ultralytics import YOLO
# #
# # model = YOLO('yolov8n.pt')
# # results = model("Images/1.png", show=True)
#
# from ultralytics import YOLO
# import cv2
#
# print("Loading model...")
# model = YOLO("yolov8n.pt")
#
# print("Running inference...")
# results = model("1.png")
#
# print("Rendering results...")
# img = results[0].plot()
#
# cv2.imshow("YOLO Detection", img)
# cv2.waitKey(0)
# cv2.destroyAllWindows()

from ultralytics import YOLO
import cv2

model = YOLO("yolov8l.pt")

results = model("3.png")  # remove show=True

# Get the plotted image (with bounding boxes)
img = results[0].plot()
r_img = cv2.resize(img, (1000, 700))


cv2.imshow("YOLO Detection", r_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
