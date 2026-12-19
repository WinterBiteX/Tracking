import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from collections import deque
import time

# -------------------------
# Config
# -------------------------
VIDEO_PATH = r"C:\Users\abhir\OneDrive\Desktop\chasing\3f6cd4c941f932d2_e3a0f2b892f643b394930e2a84f39a62.mp4"
TARGET_W, TARGET_H = 1280, 720   # desired display resolution (frame will be resized to this)
PATCH_STEP = 32                  # step when building reid grid
PATCHS_PER_FRAME = 20            # how many patches to score per frame during re-id
MAX_REID_STEPS = 1000            # stop reid after checking this many patches total
EMBED_SIZE = 256
REID_THRESHOLD = 0.72            # cosine threshold for re-identification (tune this)
TRAIL_LEN = 30
WINDOW_NAME = "JDE-Style Tracker + Kalman"

# -------------------------
# Video
# -------------------------
cap = cv2.VideoCapture(VIDEO_PATH)
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

# -------------------------
# Globals used in mouse callback
# -------------------------
drawing = False
start_pt, end_pt = None, None
tracking = False
roi_box = None
tracker = None
embedding_ref = None
trail = deque(maxlen=TRAIL_LEN)
reid_buffer = []
reid_index = 0
last_frame = None

# -------------------------
# Kalman (4 state: x,y,vx,vy) -> (2 measure: x,y)
# -------------------------
kalman = cv2.KalmanFilter(4, 2)
kalman.measurementMatrix = np.array([[1,0,0,0], [0,1,0,0]], np.float32)
kalman.transitionMatrix = np.array([[1,0,1,0], [0,1,0,1], [0,0,1,0], [0,0,0,1]], np.float32)
kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.5

# -------------------------
# Embedding network (lightweight)
# -------------------------
class JDEEmbeddingNet(nn.Module):
    def __init__(self):
        super().__init__()
        base = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
        self.backbone = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1280, EMBED_SIZE),
            nn.ReLU(),
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.pool(x)
        x = self.head(x)
        return x

device = torch.device("cpu")   # change to "cuda" if you have a GPU and appropriate drivers
jde_model = JDEEmbeddingNet().to(device).eval()

transform = T.Compose([
    T.ToPILImage(),
    T.Resize((128, 128)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def extract_embedding(image):
    """Return L2-normalized numpy embedding for a BGR image (cv2 format)."""
    if image is None or image.size == 0:
        raise ValueError("Empty image passed to extract_embedding")
    # Convert BGR to RGB for torchvision
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    with torch.no_grad():
        tensor = transform(img_rgb).unsqueeze(0).to(device)
        emb = jde_model(tensor).squeeze().cpu().numpy()
    norm = np.linalg.norm(emb) + 1e-6
    return emb / norm

def cosine_similarity(a, b):
    """Assumes a and b are L2-normalized vectors -> fast dot product equals cosine."""
    if a is None or b is None:
        return -1.0
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    return float(np.dot(a, b))

# -------------------------
# Mouse callback: draw ROI
# -------------------------
def create_tracker(prefer='csrt'):
    """
    Try CSRT first, then fall back to KCF, MIL, MOSSE, Boosting, TLD if available.
    Returns a tracker instance.
    """
    order = ['csrt', 'kcf', 'mil', 'mosse', 'boosting', 'tld']
    if prefer in order:
        order.remove(prefer)
        order.insert(0, prefer)

    ctor_map = {
        'csrt': ['TrackerCSRT_create'],
        'kcf':  ['TrackerKCF_create'],
        'mil':  ['TrackerMIL_create'],
        'mosse':['TrackerMOSSE_create'],
        'boosting': ['TrackerBoosting_create'],
        'tld': ['TrackerTLD_create'],
    }

    def try_ctor(ctor_name):
        # try legacy namespace then top-level
        for mod in (getattr(cv2, 'legacy', None), cv2):
            if mod is None: 
                continue
            if hasattr(mod, ctor_name):
                try:
                    return getattr(mod, ctor_name)()
                except Exception:
                    pass
        return None

    for t in order:
        for ctor in ctor_map.get(t, []):
            inst = try_ctor(ctor)
            if inst is not None:
                print(f"Using tracker: {t} ({ctor})")
                return inst

    # final fallback: MOSSE via cv2.legacy if present
    raise RuntimeError("No tracker constructors available in this OpenCV build. "
                       "Install opencv-contrib-python if you want CSRT.")

def build_reid_grid(frame, w, h):
    """Build grid of candidate windows (x,y,w,h). Avoid OOB patches."""
    buf = []
    fh, fw = frame.shape[:2]
    for yy in range(0, max(1, fh - h), PATCH_STEP):
        for xx in range(0, max(1, fw - w), PATCH_STEP):
            if xx + w <= fw and yy + h <= fh:
                buf.append((xx, yy, w, h))
    return buf

def draw_box(event, x, y, flags, param):
    global drawing, start_pt, end_pt, roi_box
    global tracking, tracker, embedding_ref, reid_buffer, reid_index, last_frame

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_pt = (x, y)
        end_pt = (x, y)

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        end_pt = (x, y)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        end_pt = (x, y)
        x1, y1 = start_pt
        x2, y2 = end_pt
        x_min, y_min = min(x1, x2), min(y1, y2)
        w, h = abs(x2 - x1), abs(y2 - y1)
        roi_box = (x_min, y_min, w, h)

        if last_frame is None:
            print("No frame available to init ROI")
            return

        fh, fw = last_frame.shape[:2]
        x_min = max(0, min(x_min, fw - 1))
        y_min = max(0, min(y_min, fh - 1))
        w = max(8, min(w, fw - x_min))
        h = max(8, min(h, fh - y_min))
        roi_box = (x_min, y_min, w, h)

        roi = last_frame[y_min:y_min+h, x_min:x_min+w]
        try:
            embedding_ref = extract_embedding(roi)
        except Exception as e:
            print("Error extracting embedding for ROI:", e)
            return

        try:
            tracker = create_tracker()
            tracker.init(last_frame, roi_box)
        except Exception as e:
            print("Tracker init failed:", e)
            return

        cx = x_min + w / 2
        cy = y_min + h / 2
        kalman.statePre = np.array([[cx], [cy], [0.], [0.]], np.float32)
        kalman.statePost = kalman.statePre.copy()

        reid_buffer.clear()
        reid_buffer.extend(build_reid_grid(last_frame, w, h))
        reid_index = 0

        tracking = True
        trail.clear()
        print(f"Initialized tracker at {roi_box}, reid_buffer={len(reid_buffer)} patches")


cv2.setMouseCallback(WINDOW_NAME, draw_box)

# -------------------------
# Main loop
# -------------------------
frame_count = 0
start_t = time.time()
while True:
    ret, frame = cap.read()
    if not ret:
        print("End of video or cannot read frame.")
        break

    # Resize frame to target resolution (useful for consistent processing)
    frame = cv2.resize(frame, (TARGET_W, TARGET_H))
    last_frame = frame.copy()
    frame_count += 1

    display = frame.copy()
    # Kalman predict
    prediction = kalman.predict()
    pred_x, pred_y = int(prediction[0][0]), int(prediction[1][0])

    # show drawing rectangle
    if drawing and start_pt and end_pt:
        cv2.rectangle(display, start_pt, end_pt, (255, 0, 0), 2)

    status_text = "Idle"

    # tracker update
    if tracking and 'tracker' in globals() and globals()['tracker'] is not None:
        try:
            success, box = globals()['tracker'].update(frame)
        except Exception as e:
            success = False
            print("Tracker update exception:", e)

        if success:
            x, y, w, h = [int(v) for v in box]
            center = (x + w // 2, y + h // 2)
            # Kalman correct with measurement
            meas = np.array([[np.float32(center[0])], [np.float32(center[1])]], np.float32)
            kalman.correct(meas)
            trail.append(center)
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(display, center, 4, (0, 255, 255), -1)
            for i in range(1, len(trail)):
                cv2.line(display, trail[i - 1], trail[i], (200, 200, 255), 2)
            status_text = f"Tracking (frame {frame_count})"
        else:
            tracking = False
            status_text = "Tracker lost - re-ID starting"
            print("Tracker lost. Starting re-ID...")

    # Re-identification scanning
    if not tracking and 'embedding_ref' in globals() and globals()['embedding_ref'] is not None:
        total_patches = min(len(reid_buffer), MAX_REID_STEPS)
        patches_checked = 0
        # try up to PATCHS_PER_FRAME patches this frame
        while patches_checked < PATCHS_PER_FRAME and globals().get('reid_index', 0) < total_patches:
            idx = globals()['reid_index']
            if idx >= len(reid_buffer):
                break
            x, y, w, h = reid_buffer[idx]
            globals()['reid_index'] = idx + 1
            patches_checked += 1
            patch = frame[y:y+h, x:x+w]
            # small sanity check
            if patch is None or patch.size == 0 or patch.shape[0] < 8 or patch.shape[1] < 8:
                continue
            try:
                emb = extract_embedding(patch)
                score = cosine_similarity(globals()['embedding_ref'], emb)
                # print(score)  # debug if needed
                if score >= REID_THRESHOLD:
                    print(f"✅ Re-identified at ({x},{y}) sim={score:.3f}")
                    # re-init tracker at this patch
                    try:
                        new_tracker = create_tracker()
                        new_tracker.init(frame, (x, y, w, h))
                        globals()['tracker'] = new_tracker
                        tracking = True
                        trail.clear()
                        kalman.statePre = np.array([[x + w/2], [y + h/2], [0.], [0.]], np.float32)
                        kalman.statePost = kalman.statePre.copy()
                        status_text = f"Re-locked (sim={score:.2f})"
                        break
                    except Exception as e:
                        print("Failed to init tracker on re-ID:", e)
                        continue
            except Exception as e:
                # bad patch -> skip
                # print("extract_embedding error:", e)
                continue

        # If we exhausted reid buffer, we can optionally rebuild with multi-scale windows
        if globals().get('reid_index', 0) >= total_patches:
            status_text = "Re-ID scanning finished: no match"
            # optionally reset reid_index to 0 to repeat scanning, or expand grid at different scales
            # globals()['reid_index'] = 0

    # If not tracking: show Kalman predicted box and status
    if not tracking:
        cv2.putText(display, "Predicting...", (pred_x - 40, pred_y - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.rectangle(display, (pred_x - 30, pred_y - 30),
                      (pred_x + 30, pred_y + 30), (0, 0, 255), 2)

    # Status text
    cv2.putText(display, status_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    cv2.imshow(WINDOW_NAME, display)
    key = cv2.waitKey(20) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r'):
        # reset everything
        tracking = False
        globals()['tracker'] = None
        globals()['embedding_ref'] = None
        reid_buffer.clear()
        globals()['reid_index'] = 0
        trail.clear()
        print("Reset tracker and re-ID buffer.")

# cleanup
cap.release()
cv2.destroyAllWindows()
