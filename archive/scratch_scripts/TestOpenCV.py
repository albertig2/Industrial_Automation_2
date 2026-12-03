import cv2

# 0 = default webcam; try 1, 2... if you have multiple cameras
cap = cv2.VideoCapture(1)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

# Let the camera warm up (auto-exposure needs a few frames)
for _ in range(1):
    cap.read()

ret, frame = cap.read()
cap.release()

if not ret:
    raise RuntimeError("Failed to capture image")

cv2.imwrite("capture.jpg", frame)
print("Saved capture.jpg")

# Optional: show the image (press any key to close)
cv2.imshow("Captured image", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()