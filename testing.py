from ultralytics import YOLO
import cv2

# Load model
model = YOLO("/home/hamza/3D_Torso_Project/models/yolo/yolov8m.pt")

# Load image
image = cv2.imread("/home/hamza/3D_Torso_Project/3dgs_dataset/raw_images/IMG_3498.jpg")

# Run detection
results = model(image)

# Draw detections
annotated = results[0].plot()

# Save result
cv2.imwrite("yolo_detection.jpg", annotated)

print(results[0].boxes)
