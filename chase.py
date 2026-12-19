import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from collections import deque

# === Video stream ===
cap = cv2.VideoCapture(r"C:\Users\abhir\OneDrive\Desktop\chasing\3f6cd4c941f932d2_e3a0f2b892f643b394930e2a84f39a62.mp4")

# Force resolution to 1280x720
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

cv2.namedWindow("JDE-Style Tracker + Kalman", cv2.WINDOW_NORMAL)

# === Globals ===
drawing = False
start_pt, end_pt = None, None
tracking = False
roi_box = None
tracker = None
embedding_ref = None
trail = deque(maxlen=30)
reid_buffer = []
reid_index = 0
max_reid_steps = 1000   # larger for 720p

# === Kalman Filter ===
kalman = cv2.KalmanFilter(4, 2)
kalman.measurementMatrix = np.array([[1,0,0,0], [0,1,0,0]], np.float32)
kalman.transitionMatrix = np.array([[1,0,1,0], [0,1,0,1], [0,0,1,0], [0,0,0,1]], np.float32)
kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03

# === Lightweight embedding model ===
class JDEEmbeddingNet(nn.Module):
    def __init__(self):
        super().__init__()
        base = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
        self.backbone = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1280, 256),
            nn.ReLU(),
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.pool(x)
        x = self.head(x)
        return x

jde_model = JDEEmbeddingNet().eval().to("cpu")
transform = T.Compose([
    T.ToPILImage(),
    T.Resize((128, 128)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def extract_embedding(image):
    with torch.no_grad():
        tensor = transform(image).unsqueeze(0).to("cpu")
        emb = jde_model(tensor).squeeze().cpu().numpy()
        return emb / (np.linalg.norm(emb) + 1e-6)

def cosine_similarity(a, b):
    return float(np.dot(a, b))

def draw_box(event, x, y, flags, param):
    global drawing, start_pt, end_pt, roi_box
    global tracking, tracker, embedding_ref, reid_buffer, reid_index

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_pt = (x, y)

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        end_pt = (x, y)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        end_pt = (x, y)
        x1, y1 = start_pt
        x2, y2 = end_pt
        x, y = min(x1, x2), min(y1, y2)
        w, h = abs(x2 - x1), abs(y2 - y1)
        roi_box = (x, y, w, h)

        ret, frame = cap.read()
        roi = frame[y:y+h, x:x+w]
        embedding_ref = extract_embedding(roi)

        # ✅ Use CSRT instead of MOSSE
        tracker = cv2.legacy.TrackerCSRT_create()
        tracker.init(frame, roi_box)
        tracking = True
        kalman.statePre = np.array([[x + w/2], [y + h/2], [0], [0]], np.float32)

        # Build re-ID buffer
        reid_buffer.clear()
        for yy in range(0, frame.shape[0] - h, 32):
            for xx in range(0, frame.shape[1] - w, 32):
                reid_buffer.append((xx, yy, w, h))
        reid_index = 0

cv2.setMouseCallback("JDE-Style Tracker + Kalman", draw_box)

while True:
    ret, frame = cap.read()
    if not ret:
        print("🎬 End of video or can't read frame.")
        break

    display = frame.copy()
    prediction = kalman.predict()
    pred_x, pred_y = int(prediction[0]), int(prediction[1])

    if drawing and start_pt and end_pt:
        cv2.rectangle(display, start_pt, end_pt, (255, 0, 0), 2)

    if tracking and tracker is not None:
        success, box = tracker.update(frame)
        if success:
            x, y, w, h = [int(v) for v in box]
            center = (x + w // 2, y + h // 2)
            kalman.correct(np.array([[np.float32(center[0])], [np.float32(center[1])]]))
            trail.append(center)
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(display, center, 4, (0, 255, 255), -1)
            for i in range(1, len(trail)):
                cv2.line(display, trail[i - 1], trail[i], (200, 200, 255), 2)
        else:
            tracking = False
            print("🔁 Tracker lost. Re-ID starting...")

    if not tracking and reid_index < min(len(reid_buffer), max_reid_steps):
        for _ in range(20):  # Try 20 patches per frame
            if reid_index >= len(reid_buffer):
                break
            x, y, w, h = reid_buffer[reid_index]
            reid_index += 1
            patch = frame[y:y+h, x:x+w]
            try:
                emb = extract_embedding(patch)
                score = cosine_similarity(embedding_ref, emb)
                if score > 0.7:
                    print(f"✅ Re-identified at ({x},{y}), sim={score:.2f}")
                    tracker = cv2.legacy.TrackerCSRT_create()  # ✅ CSRT for re-lock
                    tracker.init(frame, (x, y, w, h))
                    tracking = True
                    trail.clear()
                    kalman.statePre = np.array([[x + w/2], [y + h/2], [0], [0]], np.float32)
                    break
            except:
                continue

    if not tracking:
        cv2.putText(display, "Predicting...", (pred_x - 20, pred_y - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        cv2.rectangle(display, (pred_x - 30, pred_y - 30),
                      (pred_x + 30, pred_y + 30), (0, 0, 255), 2)

    cv2.imshow("JDE-Style Tracker + Kalman", display)
    if cv2.waitKey(20) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
