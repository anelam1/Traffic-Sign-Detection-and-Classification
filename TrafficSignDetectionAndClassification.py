import time
import cv2
import numpy as np
from collections import deque, Counter
import tensorflow as tf
from tensorflow.keras.models import load_model
import h5py

CAM_ID = r'C:/Users/Anela/Documents/UDOS/seminarski/VID.mp4'
FRAME_WIDTH = 480
FRAME_HEIGHT = 640
BRIGHTNESS = 180
THRESHOLD = 0.7
STABLE_FRAMES = 2
FONT = cv2.FONT_HERSHEY_SIMPLEX
pred_buffer = deque(maxlen=STABLE_FRAMES)

LABEL_MAP = {
    0: "20 km/h", 1: "30 km/h", 2: "50 km/h",
    3: "60 km/h", 4: "70 km/h", 5: "80 km/h",
    6: "Prestanak ogr. 80 km/h", 7: "100 km/h", 8: "120 km/h",
    9: "Zabrana preticanja", 10: "Zabrana preticanja za teretna",
    11: "Ukrstanje", 12: "Put sa prvenstvom", 13: "Nailazak na put sa prvenstvom",
    14: "STOP", 15: "Zabrana saobracaja oba smjera",
    16: "Zabrana teretnih vozila", 17: "Jednosmjerni put", 18: "Opasnost",
    19: "Krivina lijevo", 20: "Krivina desno", 21: "Vise krivina",
    22: "Ulegnuce", 23: "Klizav kolovoz", 24: "Suzenje desno",
    25: "Radovi", 26: "Semafor", 27: "Pjesacki prelaz",
    28: "Djeca", 29: "Biciklisti", 30: "Poledica", 31: "Divljac",
    32: "Kraj svih zabrana", 33: "Obavezan smjer desno", 34: "Obavezan smjer lijevo",
    35: "Pravo", 36: "Dozvoljeno pravo i desno", 37: "Dozvoljeno pravo i lijevo",
    38: "Obilazak desno", 39: "Obilazak lijevo", 40: "Kruzni tok",
    41: "Kraj zabrane preticanja", 42: "Kraj zabrane preticanja teretnih"
}

def load_models():
    model_rgb = load_model('C:/Users/Anela/Documents/UDOS/seminarski/rgb_model.h5')
    with h5py.File('C:/Users/Anela/Documents/UDOS/seminarski/mean_std_rgb.h5', 'r') as hf:
        mean_image_rgb = np.array(hf.get('mean_image_rgb'))
        std_deviation_rgb = np.array(hf.get('std_deviation_rgb'))

    model_gray = load_model('C:/Users/Anela/Documents/UDOS/seminarski/gray_model.h5')
    with h5py.File('C:/Users/Anela/Documents/UDOS/seminarski/mean_std_gray.h5', 'r') as hf:
        mean_image_gray = np.array(hf.get('mean_image_gray'))
        std_deviation_gray = np.array(hf.get('std_deviation_gray'))

    return model_rgb, mean_image_rgb, std_deviation_rgb, model_gray, mean_image_gray, std_deviation_gray

def preprocess_rgb_image(image, mean_image, std_deviation, target_size=(64, 64)):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, target_size)
    image = image / 255.0
    image = (image - mean_image) / std_deviation
    return np.expand_dims(image, axis=0)

def preprocess_gray_image(image, mean_image, std_deviation, target_size=(64, 64)):
    image = cv2.resize(image, target_size)
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    image = np.expand_dims(image, axis=-1)
    image = image / 255.0
    image = (image - mean_image) / std_deviation
    return np.expand_dims(image, axis=0)

def classify_rgb_image(cropped, model_rgb, mean_image_rgb, std_deviation_rgb):
    cropped = cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR)
    preprocessed_rgb = preprocess_rgb_image(cropped, mean_image_rgb, std_deviation_rgb)
    return model_rgb.predict(preprocessed_rgb, verbose=0)

def classify_gray_image(cropped, model_gray, mean_image_gray, std_deviation_gray):
    cropped = cv2.cvtColor(cropped, cv2.COLOR_RGB2GRAY)
    preprocessed_gray = preprocess_gray_image(cropped, mean_image_gray, std_deviation_gray)
    return model_gray.predict(preprocessed_gray, verbose=0)

def returnRedness(img):
    yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
    _, _, v = cv2.split(yuv)
    return v

def get_blue_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_blue = np.array([110, 150, 80])
    upper_blue = np.array([130, 255, 200])
    return cv2.inRange(hsv, lower_blue, upper_blue)

def get_yellow_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_yellow = np.array([15, 100, 100])
    upper_yellow = np.array([35, 255, 255])
    return cv2.inRange(hsv, lower_yellow, upper_yellow)

def threshold(img, T=150):
    _, img = cv2.threshold(img, T, 255, cv2.THRESH_BINARY)
    return img

def findContours(img):
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours

def is_valid_shape(cnt):
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
    vertices = len(approx)
    x, y, w, h = cv2.boundingRect(approx)
    aspect_ratio = float(w) / h

    if vertices >= 6 and 0.7 < aspect_ratio < 1.3: return True
    if 3 <= vertices <= 4 and 0.5 < aspect_ratio < 2.0: return True
    if 7 <= vertices <= 9 and 0.8 < aspect_ratio < 1.2: return True
    if 4 <= vertices <= 6 and 0.7 < aspect_ratio < 1.3: return True
    return False

FOCAL_LENGTH = 44.86
SIGN_REAL_HEIGHT = 0.6
def estimate_distance(bbox_height):
    if bbox_height > 0:
        return (SIGN_REAL_HEIGHT * FOCAL_LENGTH) / bbox_height
    return None

model_rgb, mean_image_rgb, std_deviation_rgb, model_gray, mean_image_gray, std_deviation_gray = load_models()
cap = cv2.VideoCapture(CAM_ID)
if not cap.isOpened():
    raise SystemExit("Ne mogu otvoriti video.")

fps = int(cap.get(cv2.CAP_PROP_FPS))//2
if fps <= 0 or np.isnan(fps):
    fps = 1.0

frame_width = 480
frame_height = 640
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter("output5.mp4", fourcc, fps, (frame_width, frame_height))
if not out.isOpened():
    raise SystemExit("VideoWriter nije otvoren.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_resized = cv2.resize(frame, (frame_width, frame_height))

    redness = returnRedness(frame_resized)
    red_thresh = threshold(redness)
    blue_thresh = threshold(get_blue_mask(frame_resized))
    yellow_thresh = threshold(get_yellow_mask(frame_resized))

    combined_thresh = cv2.bitwise_or(red_thresh, blue_thresh)
    combined_thresh = cv2.bitwise_or(combined_thresh, yellow_thresh)

    contours = findContours(combined_thresh)

    for cnt in contours:
        if cv2.contourArea(cnt) > 700:
            if not is_valid_shape(cnt):
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            sign = frame_resized[y:y+h, x:x+w]

            scores_rgb = classify_rgb_image(sign, model_rgb, mean_image_rgb, std_deviation_rgb)
            scores_gray = classify_gray_image(sign, model_gray, mean_image_gray, std_deviation_gray)

            pred_rgb, conf_rgb = np.argmax(scores_rgb), np.max(scores_rgb)
            pred_gray, conf_gray = np.argmax(scores_gray), np.max(scores_gray)

            if conf_rgb > conf_gray:
                final_pred, final_conf = pred_rgb, conf_rgb
            else:
                final_pred, final_conf = pred_gray, conf_gray
            if final_conf >= THRESHOLD:
                pred_buffer.append(final_pred)
                if len(pred_buffer) == STABLE_FRAMES and all(p == pred_buffer[0] for p in pred_buffer):
                    acc_text = f"{final_conf * 100:.1f}%"
                    cv2.putText(frame_resized, acc_text, (x, y - 30), FONT, 0.7, (0, 255, 255), 2)
                    label = f"{LABEL_MAP.get(final_pred, 'Class?')}"
                    cv2.rectangle(frame_resized, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(frame_resized, label, (x, y - 10), FONT, 0.7, (0, 255, 0), 2)
                    distance = estimate_distance(h)
                    if distance is not None:
                        cv2.putText(frame_resized, f"{distance:.1f} m", (x, y + h + 25), FONT, 0.7, (255, 0, 0), 2)
            else:
                pred_buffer.clear()

    out.write(frame_resized)
    cv2.imshow("Traffic Sign Detection", frame_resized)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print(" Video spremljen kao output.mp4")
