# test_camera.py
import cv2

print("Testing cameras on MacBook...")

for i in range(3):
    # Use AVFoundation backend for Mac
    cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
    if cap.isOpened():
        ret, frame = cap.read()
        print(f"Camera index {i}: {'✅ Works!' if ret else '❌ Opens but cant read'}")
        if ret:
            cv2.imshow(f'Camera {i}', frame)
            cv2.waitKey(2000)
            cv2.destroyAllWindows()
        cap.release()
    else:
        print(f"Camera index {i}: ❌ Cannot open")