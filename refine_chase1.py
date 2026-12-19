import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from collections import deque
import time

# -------------------------
# Config (tune these)
# -------------------------
VIDEO_PATH = r"C:\Users\abhir\OneDrive\Desktop\chasing\3f6cd4c941f932d2_e3a0f2b892f643b394930e2a84f39a62.mp4"
TARGET_W, TARGET_H = 1280, 720
PATCH_STEP = 32
PATCHS_PER_FRAME = 20
MAX_REID_STEPS = 1000
EMBED_SIZE = 256
REID_THRESHOLD = 0.72      # appearance-only threshold
COMBINED_THRESHOLD = 0.60  # combined (appearance + motion) threshold for acceptance
TRAIL_LEN = 30
WINDOW_NAME = "JDE-Style Tracker + Kalman (Retrack+)"

# Recovery tuning
SEARCH_RADIUS = 220        # how far (px) around Kalman pred to search for relock
TEMPLATE_SCALES = [0.9, 1.0, 1.15]
FLOW_MAX_ATTEMPTS = 6
FLOW_MIN_GOOD = 6

# EMA for adapting embedding reference after re-lock (0=no adapt, up to 0.4)
EMBED_MOMENTUM = 0.18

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
tracker_name = None
embedding_ref = None
trail = deque(maxlen=TRAIL_LEN)
reid_buffer = []
reid_index = 0
last_frame = None
last_box = None

# Recovery globals
relock_template = None
flow_prev_gray = None
flow_prev_pts = None
flow_attempts_left = 0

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

device = torch.device("cpu")
jde_model = JDEEmbeddingNet().to(device).eval()

transform = T.Compose([
    T.ToPILImage(),
    T.Resize((128, 128)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406],[0.229,0.224,0.225])
])

def extract_embedding(image):
    if image is None or image.size == 0:
        raise ValueError("Empty image passed to extract_embedding")
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    with torch.no_grad():
        tensor = transform(img_rgb).unsqueeze(0).to(device)
        emb = jde_model(tensor).squeeze().cpu().numpy()
    norm = np.linalg.norm(emb) + 1e-6
    return emb / norm

def extract_embedding_batch(patches):
    """Batch version (returns NxD numpy array)."""
    if len(patches) == 0:
        return np.zeros((0, EMBED_SIZE), dtype=np.float32)
    tensors = []
    for p in patches:
        p_rgb = cv2.cvtColor(p, cv2.COLOR_BGR2RGB)
        tensors.append(transform(p_rgb))
    batch = torch.stack(tensors).to(device)
    with torch.no_grad():
        embs = jde_model(batch).cpu().numpy()
    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-6
    embs = embs / norms
    return embs.astype(np.float32)

def cosine_similarity(a, b):
    if a is None or b is None:
        return -1.0
    return float(np.dot(a.astype(np.float32), b.astype(np.float32)))

# -------------------------
# Tracker factory (adaptive)
# -------------------------
def create_tracker(prefer=None):
    candidates = [
        ('mil', ['TrackerMIL_create']),
        ('nano', ['TrackerNano_create']),
        ('vit', ['TrackerVit_create']),
        ('daSiamRPN', ['TrackerDaSiamRPN_create']),
        ('goturn', ['TrackerGOTURN_create']),
    ]
    if prefer:
        candidates = sorted(candidates, key=lambda x: 0 if x[0]==prefer else 1)
    mods = []
    if hasattr(cv2, 'legacy'):
        mods.append(cv2.legacy)
    mods.append(cv2)
    for name, ctors in candidates:
        for ctor in ctors:
            for mod in mods:
                if mod is None:
                    continue
                if hasattr(mod, ctor):
                    try:
                        inst = getattr(mod, ctor)()
                        return inst, name
                    except Exception:
                        pass
    raise RuntimeError("No suitable tracker constructors found. Consider installing opencv-contrib-python if you want CSRT.")

# -------------------------
# Build grid (existing)
# -------------------------
def build_reid_grid(frame, w, h):
    buf = []
    fh, fw = frame.shape[:2]
    for yy in range(0, max(1, fh - h), PATCH_STEP):
        for xx in range(0, max(1, fw - w), PATCH_STEP):
            if xx + w <= fw and yy + h <= fh:
                buf.append((xx, yy, w, h))
    return buf

# -------------------------
# Recovery helpers: optical flow, template matching
# -------------------------
def init_flow_points(frame, box, max_points=80):
    x,y,w,h = box
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    x0 = int(max(0, x)); y0 = int(max(0, y))
    x1 = int(min(frame.shape[1], x + w)); y1 = int(min(frame.shape[0], y + h))
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    pts = cv2.goodFeaturesToTrack(roi, maxCorners=max_points, qualityLevel=0.01, minDistance=4)
    if pts is None:
        return None
    pts[:,0,0] += x0
    pts[:,0,1] += y0
    return pts.reshape(-1,1,2).astype(np.float32)

def track_flow_points(prev_gray, cur_gray, prev_pts):
    if prev_pts is None or len(prev_pts) == 0:
        return None, None, None
    lk_params = dict(winSize=(21,21), maxLevel=3,
                     criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    next_pts, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, cur_gray, prev_pts, None, **lk_params)
    return next_pts, st, err

def template_relock(frame, template, pred_x, pred_y, search_radius=SEARCH_RADIUS, scales=TEMPLATE_SCALES, method=cv2.TM_CCOEFF_NORMED):
    if template is None or template.size == 0:
        return None
    fh, fw = frame.shape[:2]
    th, tw = template.shape[:2]
    x0 = max(0, int(pred_x - search_radius))
    y0 = max(0, int(pred_y - search_radius))
    x1 = min(fw, int(pred_x + search_radius))
    y1 = min(fh, int(pred_y + search_radius))
    search_img = frame[y0:y1, x0:x1]
    if search_img.size == 0:
        return None
    best = None
    for s in scales:
        sw = max(8, int(tw * s)); sh = max(8, int(th * s))
        tpl = cv2.resize(template, (sw, sh))
        if tpl.shape[0] >= search_img.shape[0] or tpl.shape[1] >= search_img.shape[1]:
            continue
        try:
            res = cv2.matchTemplate(search_img, tpl, method)
        except Exception:
            continue
        minv, maxv, minloc, maxloc = cv2.minMaxLoc(res)
        score = maxv
        gx = x0 + maxloc[0]; gy = y0 + maxloc[1]
        if best is None or score > best[4]:
            best = (gx, gy, sw, sh, score, s)
    return best

def center_of_box(box):
    x,y,w,h = box
    return (x + w/2.0, y + h/2.0)

# -------------------------
# Mouse callback: create tracker + recovery initializations
# -------------------------
def draw_box(event, x, y, flags, param):
    global drawing, start_pt, end_pt, roi_box
    global tracking, tracker, tracker_name, embedding_ref, reid_buffer, reid_index, last_frame
    global relock_template, flow_prev_gray, flow_prev_pts, flow_attempts_left, last_box

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_pt = (x, y); end_pt = (x, y)
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        end_pt = (x, y)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        end_pt = (x, y)
        x1,y1 = start_pt; x2,y2 = end_pt
        x_min, y_min = min(x1,x2), min(y1,y2)
        w, h = abs(x2-x1), abs(y2-y1)
        roi_box = (x_min, y_min, w, h)
        if last_frame is None:
            print("No frame available to init ROI")
            return
        fh, fw = last_frame.shape[:2]
        x_min = max(0, min(int(x_min), fw-1)); y_min = max(0, min(int(y_min), fh-1))
        w = max(8, min(int(w), fw - x_min)); h = max(8, min(int(h), fh - y_min))
        roi_box = (x_min, y_min, w, h)
        roi = last_frame[y_min:y_min+h, x_min:x_min+w].copy()
        try:
            embedding_ref_local = extract_embedding(roi)
        except Exception as e:
            print("Error extracting embedding for ROI:", e)
            return
        try:
            tr, name = create_tracker()
            tr.init(last_frame, roi_box)
        except Exception as e:
            print("Tracker init failed:", e)
            return
        # assign
        tracker = tr; tracker_name = name
        embedding_ref = embedding_ref_local
        last_box = roi_box
        cx = x_min + w/2; cy = y_min + h/2
        kalman.statePre = np.array([[cx],[cy],[0.],[0.]], np.float32)
        kalman.statePost = kalman.statePre.copy()
        reid_buffer.clear(); reid_buffer.extend(build_reid_grid(last_frame, w, h)); reid_index = 0
        # create relock template and init optical flow
        pad = 6
        tx0 = max(0, x_min - pad); ty0 = max(0, y_min - pad)
        tx1 = min(last_frame.shape[1], x_min + w + pad); ty1 = min(last_frame.shape[0], y_min + h + pad)
        relock_template = last_frame[ty0:ty1, tx0:tx1].copy()
        flow_prev_gray = cv2.cvtColor(last_frame, cv2.COLOR_BGR2GRAY)
        flow_prev_pts = init_flow_points(last_frame, (x_min, y_min, w, h), max_points=80)
        flow_attempts_left = FLOW_MAX_ATTEMPTS
        tracking = True
        trail.clear()
        print(f"Initialized tracker at {roi_box}, tracker={tracker_name}, reid_buffer={len(reid_buffer)} patches")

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
    frame = cv2.resize(frame, (TARGET_W, TARGET_H))
    last_frame = frame.copy()
    fh, fw = frame.shape[:2]
    frame_count += 1
    display = frame.copy()

    pred = kalman.predict()
    pred_x, pred_y = float(pred[0][0]), float(pred[1][0])
    pred_x_i, pred_y_i = int(pred_x), int(pred_y)

    if drawing and start_pt and end_pt:
        cv2.rectangle(display, start_pt, end_pt, (255,0,0), 2)

    status_text = "Idle"

    # tracker update
    if tracking and tracker is not None:
        try:
            ok, box = tracker.update(frame)
        except Exception as e:
            ok = False
            print("Tracker update exception:", e)
        if ok:
            x,y,w,h = [int(v) for v in box]
            last_box = (x,y,w,h)
            center = (x + w//2, y + h//2)
            meas = np.array([[np.float32(center[0])],[np.float32(center[1])]], np.float32)
            kalman.correct(meas)
            trail.append(center)
            cv2.rectangle(display, (x,y), (x+w, y+h), (0,255,0), 2)
            cv2.circle(display, center, 4, (0,255,255), -1)
            for i in range(1, len(trail)):
                cv2.line(display, trail[i-1], trail[i], (200,200,255), 2)
            status_text = f"Tracking ({tracker_name})"
        else:
            # lost -> attempt recovery steps
            tracking = False
            status_text = "Tracker lost - recovery..."
            print("Tracker lost. Attempting recovery...")

            recovered = False

            # --- 1) Optical-flow bridging (short-term) ---
            if flow_prev_pts is not None and flow_attempts_left > 0 and flow_prev_gray is not None:
                cur_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                next_pts, st, err = track_flow_points(flow_prev_gray, cur_gray, flow_prev_pts)
                flow_attempts_left -= 1
                if next_pts is not None and st is not None:
                    good_mask = (st.reshape(-1) == 1)
                    good_count = int(good_mask.sum())
                    if good_count >= FLOW_MIN_GOOD:
                        prev_good = flow_prev_pts.reshape(-1,2)[good_mask]
                        next_good = next_pts.reshape(-1,2)[good_mask]
                        dx = float(np.median(next_good[:,0] - prev_good[:,0]))
                        dy = float(np.median(next_good[:,1] - prev_good[:,1]))
                        if last_box is not None:
                            lx,ly,lw,lh = last_box
                            nx = int(max(0, min(frame.shape[1]-lw, lx + dx)))
                            ny = int(max(0, min(frame.shape[0]-lh, ly + dy)))
                            try:
                                tr, name = create_tracker()
                                tr.init(frame, (nx, ny, lw, lh))
                                tracker = tr; tracker_name = name; tracking = True; recovered = True
                                last_box = (nx, ny, lw, lh)
                                # refresh template + flow
                                pad = 6
                                tx0 = max(0, nx - pad); ty0 = max(0, ny - pad)
                                tx1 = min(frame.shape[1], nx + lw + pad); ty1 = min(frame.shape[0], ny + lh + pad)
                                relock_template = frame[ty0:ty1, tx0:tx1].copy()
                                flow_prev_gray = cur_gray.copy()
                                flow_prev_pts = init_flow_points(frame, (nx, ny, lw, lh), max_points=80)
                                flow_attempts_left = FLOW_MAX_ATTEMPTS
                                kalman.statePre = np.array([[nx+lw/2],[ny+lh/2],[0.],[0.]], np.float32)
                                kalman.statePost = kalman.statePre.copy()
                                print("Recovered via optical-flow bridging.")
                            except Exception as e:
                                print("Flow-based relock failed:", e)

            # --- 2) Template-matching quick relock ---
            if (not recovered) and relock_template is not None:
                tpl_res = template_relock(frame, relock_template, pred_x, pred_y, search_radius=SEARCH_RADIUS, scales=TEMPLATE_SCALES)
                if tpl_res is not None:
                    gx, gy, gw, gh, score, scale = tpl_res
                    # tune this score acceptance threshold depending on video; try 0.55..0.8
                    if score >= 0.55:
                        try:
                            tr, name = create_tracker()
                            tr.init(frame, (int(gx), int(gy), int(gw), int(gh)))
                            tracker = tr; tracker_name = name; tracking = True; recovered = True
                            last_box = (int(gx), int(gy), int(gw), int(gh))
                            # update embedding_ref (adapt)
                            try:
                                emb_new = extract_embedding(frame[int(gy):int(gy+gh), int(gx):int(gx+gw)])
                                embedding_ref = (1.0 - EMBED_MOMENTUM) * embedding_ref + EMBED_MOMENTUM * emb_new
                                embedding_ref = embedding_ref / (np.linalg.norm(embedding_ref) + 1e-6)
                            except Exception:
                                pass
                            # reset kalman
                            kalman.statePre = np.array([[gx+gw/2],[gy+gh/2],[0.],[0.]], np.float32)
                            kalman.statePost = kalman.statePre.copy()
                            # refresh template and flow
                            pad = 6
                            tx0 = max(0, int(gx) - pad); ty0 = max(0, int(gy) - pad)
                            tx1 = min(frame.shape[1], int(gx) + int(gw) + pad); ty1 = min(frame.shape[0], int(gy) + int(gh) + pad)
                            relock_template = frame[ty0:ty1, tx0:tx1].copy()
                            flow_prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                            flow_prev_pts = init_flow_points(frame, (int(gx), int(gy), int(gw), int(gh)), max_points=80)
                            flow_attempts_left = FLOW_MAX_ATTEMPTS
                            print(f"Recovered via template matching (score={score:.3f}).")
                        except Exception as e:
                            print("Template relock failed:", e)

            # --- 3) Local appearance re-ID (your original approach, limited area & multi-scale) ---
            if (not recovered) and embedding_ref is not None:
                # build local grid near Kalman pred to limit false positives and CPU
                # create candidates centered in a SEARCH_RADIUS square, stepping by PATCH_STEP
                base_w = last_box[2] if last_box is not None else 80
                base_h = last_box[3] if last_box is not None else 80
                candidates = []
                x0 = max(0, int(pred_x - SEARCH_RADIUS)); y0 = max(0, int(pred_y - SEARCH_RADIUS))
                x1 = min(fw - 1, int(pred_x + SEARCH_RADIUS)); y1 = min(fh - 1, int(pred_y + SEARCH_RADIUS))
                for yy in range(y0, y1, PATCH_STEP):
                    for xx in range(x0, x1, PATCH_STEP):
                        for scale in (0.9, 1.0, 1.2):
                            w = int(base_w * scale); h = int(base_h * scale)
                            if xx + w <= fw and yy + h <= fh and w >= 8 and h >= 8:
                                candidates.append((xx, yy, w, h, scale))
                # sort by distance to prediction
                cand_centers = [(x+w/2, y+h/2, x, y, w, h, s) for (x,y,w,h,s) in candidates]
                cand_centers.sort(key=lambda c: (c[0]-pred_x)**2 + (c[1]-pred_y)**2)
                checked = 0; best = None; best_score = -999
                i = 0
                while checked < MAX_REID_STEPS and i < len(cand_centers):
                    batch = []; meta = []
                    while len(batch) < 8 and i < len(cand_centers) and checked < MAX_REID_STEPS:
                        cx, cy, x, y, w, h, s = cand_centers[i]
                        patch = frame[int(y):int(y+h), int(x):int(x+w)]
                        if patch is not None and patch.size != 0:
                            batch.append(patch); meta.append((x,y,w,h,float(cx),float(cy)))
                        i += 1; checked += 1
                    if len(batch) == 0:
                        break
                    try:
                        embs = extract_embedding_batch(batch)
                    except Exception:
                        continue
                    for j, emb in enumerate(embs):
                        x,y,w,h,cx,cy = meta[j]
                        sim = cosine_similarity(embedding_ref, emb)
                        # motion weighting: normalized distance
                        dist = np.hypot(cx - pred_x, cy - pred_y)
                        dist_norm = min(dist / (SEARCH_RADIUS + 1e-6), 1.0)
                        motion_score = 1.0 - dist_norm
                        combined = 0.78 * sim + 0.22 * motion_score
                        if combined > best_score:
                            best_score = combined
                            best = (x,y,w,h,sim,combined,emb)
                    # early break if very confident
                    if best_score >= max(COMBINED_THRESHOLD, REID_THRESHOLD + 0.05):
                        break
                if best is not None and best[5] >= COMBINED_THRESHOLD:
                    x,y,w,h,sim,combined,emb = best
                    try:
                        tr, name = create_tracker()
                        tr.init(frame, (int(x), int(y), int(w), int(h)))
                        tracker = tr; tracker_name = name; tracking = True; recovered = True
                        last_box = (int(x), int(y), int(w), int(h))
                        # adapt embedding reference
                        embedding_ref = (1.0 - EMBED_MOMENTUM) * embedding_ref + EMBED_MOMENTUM * emb
                        embedding_ref = embedding_ref / (np.linalg.norm(embedding_ref) + 1e-6)
                        kalman.statePre = np.array([[x + w/2],[y + h/2],[0.],[0.]], np.float32)
                        kalman.statePost = kalman.statePre.copy()
                        # refresh template + flow
                        pad = 6
                        tx0 = max(0, int(x)-pad); ty0 = max(0, int(y)-pad)
                        tx1 = min(frame.shape[1], int(x)+int(w)+pad); ty1 = min(frame.shape[0], int(y)+int(h)+pad)
                        relock_template = frame[ty0:ty1, tx0:tx1].copy()
                        flow_prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        flow_prev_pts = init_flow_points(frame, last_box, max_points=80)
                        flow_attempts_left = FLOW_MAX_ATTEMPTS
                        print(f"Re-locked via local re-ID (sim={sim:.3f}, combined={combined:.3f}).")
                    except Exception as e:
                        print("Re-ID relock failed:", e)

            if not recovered:
                print("Recovery attempts finished: no confident re-lock.")
                status_text = "Lost (recovery failed)"

    # If not tracking: show predicted box and status
    if not tracking:
        cv2.putText(display, "Predicting...", (pred_x_i - 40, pred_y_i - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
        cv2.rectangle(display, (pred_x_i - 30, pred_y_i - 30),
                      (pred_x_i + 30, pred_y_i + 30), (0,0,255), 2)

    # status + fps
    elapsed = time.time() - start_t if frame_count > 0 else 1.0
    fps = frame_count / elapsed if elapsed > 0 else 0.0
    cv2.putText(display, f"{status_text}  FPS:{fps:.1f}", (10,25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    cv2.imshow(WINDOW_NAME, display)
    key = cv2.waitKey(20) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r'):
        tracking = False
        tracker = None; tracker_name = None
        embedding_ref = None
        reid_buffer.clear(); reid_index = 0
        trail.clear(); last_box = None
        relock_template = None
        flow_prev_gray = None; flow_prev_pts = None; flow_attempts_left = 0
        print("Reset tracker and re-ID buffer.")

cap.release()
cv2.destroyAllWindows()
