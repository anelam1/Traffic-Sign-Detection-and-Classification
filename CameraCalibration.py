import cv2
import numpy as np
KNOWN_HEIGHT = 0.7
focal_lengths = []

def click_event(event, x, y, flags, param):
    global point1, point2
    if event == cv2.EVENT_LBUTTONDOWN:
        if point1 is None:
            point1 = (x, y)
        else:
            point2 = (x, y)
            cv2.rectangle(frame, point1, point2, (0, 255, 0), 2)
            cv2.imshow("Calibration", frame)

            pixel_height = abs(point2[1] - point1[1])

            try:
                real_distance = float(input("Unesi izmjerenu udaljenost do znaka (m): "))
                focal_length = (pixel_height * real_distance) / KNOWN_HEIGHT
                focal_lengths.append(focal_length)
                print(f"Dodan focal_length: {focal_length:.2f}")
            except:
                print("Unos udaljenosti nije validan.")
            point1, point2 = None, None
cap = cv2.VideoCapture("C:/Users/Anela/Documents/UDOS/seminarski/VID.mp4")
point1, point2 = None, None
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_resized = cv2.resize(frame, (480, 640))
    cv2.imshow("Calibration", frame_resized)
    cv2.setMouseCallback("Calibration", click_event)

    key = cv2.waitKey(30) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

if focal_lengths:
    avg_focal = np.mean(focal_lengths)
    print(f"\n Prosječan FOCAL_LENGTH = {avg_focal:.2f}")
else:
    print(" Nije napravljena nijedna kalibracija.")
