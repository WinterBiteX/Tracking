# refine_chase_gpu_final_v3.py
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from collections import deque
import time
import queue
import threading
import math
import os

# -------------------------
# Config (tune these)
# -------------------------
VIDEO_PATH = 1
TARGET_W, TARGET_H = 1280, 720

PATCH_STEP = 28
MAX_REID_STEPS = 1500
EMBED_SIZE = 256
REID_BATCH_SIZE = 64        # try 64 on GTX 1650
REID_BATCH_SLEEP = 0.002
REID_QUEUE_SIZE = 2

# thresholds
REID_THRESHOLD = 0.70
COMBINED_THRESHOLD = 0.58
TEMPLATE_ACCEPT_STRONG = 0.72
HIST_ACCEPT = 0.25
MOTION_WEIGHT = 0.22
APPEARANCE_WEIGHT = 0.78

TRAIL_LEN = 30
SEARCH_RADIUS = 320
TEMPLATE_SCALES = [0.95, 1.0, 1.12]

FLOW_MAX_ATTEMPTS = 6
FLOW_MIN_GOOD = 6

EMBED_MOMENTUM = 0.10
LOSS_CONSEC_FRAMES = 3
APPEARANCE_CONF_THRESH = 0.50
IOU_CONF_THRESH = 0.30
CONF_COMBINED_WEIGHT = 0.75

WINDOW_NAME = "JDE-Style Tracker + Kalman (v3 GPU GlobalSearch)"
WINDOW_SIZE = (960, 540)
SPEED_MS_DEFAULT = 20

# lower number of PyTorch threads to reduce CPU thrash
torch.set_num_threads(1)

# -------------------------
# Setup video & window
# -------------------------
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise SystemExit("Cannot open video: " + VIDEO_PATH)

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, WINDOW_SIZE[0], WINDOW_SIZE[1])

# -------------------------
# Globals
# -------------------------
drawing = False
start_pt = end_pt = None
tracking = False
tracker = None
tracker_name = None
embedding_ref = None
trail = deque(maxlen=TRAIL_LEN)
reid_buffer = []
reid_index = 0
last_frame = None
last_box = None

relock_template = None
flow_prev_gray = None
flow_prev_pts = None
flow_attempts_left = 0

low_conf_count = 0
frame_count = 0
pause = False
SPEED_MS = SPEED_MS_DEFAULT

# -------------------------
# Kalman (keep as smoothing fallback)
# -------------------------
kalman = cv2.KalmanFilter(4, 2)
kalman.measurementMatrix = np.array([[1,0,0,0],[0,1,0,0]], np.float32)
kalman.transitionMatrix = np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]], np.float32)
kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 0.02
kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.25

# -------------------------
# Optical-flow velocity predictor (augment Kalman)
# -------------------------
prev_gray_global = None
prev_pts_global = None
velocity = np.array([0.0, 0.0], dtype=np.float32)
VEL_SMOOTH = 0.7  # smoothing factor for velocity update

def update_motion_prediction(frame, last_box):
    """Update velocity estimate using optical flow on global features"""
    global prev_gray_global, prev_pts_global, velocity
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if prev_gray_global is not None and prev_pts_global is not None and prev_pts_global.size != 0:
        next_pts, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray_global, gray, prev_pts_global, None)
        if next_pts is not None and st is not None:
            good = (st.reshape(-1) == 1)
            if good.sum() >= 4:
                prev_good = prev_pts_global.reshape(-1,2)[good]
                next_good = next_pts.reshape(-1,2)[good]
                flow = next_good - prev_good
                median_flow = np.median(flow, axis=0)
                velocity = VEL_SMOOTH * velocity + (1.0 - VEL_SMOOTH) * median_flow
    # re-sample good points across the frame (not only ROI) for robustness
    # use fewer points to keep CPU low
    try:
        prev_pts_global = cv2.goodFeaturesToTrack(gray, maxCorners=120, qualityLevel=0.01, minDistance=8)
    except Exception:
        prev_pts_global = None
    prev_gray_global = gray
    if last_box is not None:
        return np.array([velocity[0], velocity[1]], dtype=np.float32)
    return np.array([0.0, 0.0], dtype=np.float32)

def apply_motion_to_prediction(pred_center):
    """Adjust predicted center using velocity"""
    if pred_center is None:
        return None
    return (pred_center[0] + velocity[0], pred_center[1] + velocity[1])

# -------------------------
# Device & model (GPU-friendly)
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device, "CUDA available:", torch.cuda.is_available())

class JDEEmbeddingNet(nn.Module):
    def __init__(self):
        super().__init__()
        base = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
        self.backbone = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(1280, EMBED_SIZE), nn.ReLU())
    def forward(self, x):
        x = self.backbone(x)
        x = self.pool(x)
        x = self.head(x)
        return x

jde_model = JDEEmbeddingNet().to(device).eval()

transform = T.Compose([
    T.ToPILImage(),
    T.Resize((128,128)),
    T.ToTensor(),
    T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

# helper for amp if GPU
_autocast = torch.cuda.amp.autocast if device.type == 'cuda' else (lambda *a, **k: (lambda x: x))

def extract_embedding_batch(patches):
    """Batch on device; return normalized numpy embs."""
    if len(patches) == 0:
        return np.zeros((0, EMBED_SIZE), dtype=np.float32)
    tensors = []
    for p in patches:
        p_rgb = cv2.cvtColor(p, cv2.COLOR_BGR2RGB)
        tensors.append(transform(p_rgb))
    batch = torch.stack(tensors).to(device)
    with torch.no_grad():
        if device.type == 'cuda':
            with torch.cuda.amp.autocast():
                embs = jde_model(batch).cpu().numpy()
        else:
            embs = jde_model(batch).cpu().numpy()
    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-6
    return (embs / norms).astype(np.float32)

def extract_embedding_single(patch):
    return extract_embedding_batch([patch])[0]

def cosine_similarity(a,b):
    if a is None or b is None:
        return -1.0
    return float(np.dot(a.astype(np.float32), b.astype(np.float32)))

# -------------------------
# Tracker factory (prefer CSRT if present)
# -------------------------
def create_tracker(prefer='csrt'):
    candidates = [('csrt','TrackerCSRT_create'), ('kcf','TrackerKCF_create'),
                  ('mil','TrackerMIL_create'), ('mosse','TrackerMOSSE_create')]
    mods = []
    if hasattr(cv2, 'legacy'):
        mods.append(cv2.legacy)
    mods.append(cv2)
    for name, ctor in candidates:
        for mod in mods:
            if mod is None: continue
            if hasattr(mod, ctor):
                try:
                    return getattr(mod, ctor)(), name
                except Exception:
                    pass
    raise RuntimeError("No tracker constructors found. Install opencv-contrib-python.")

# -------------------------
# Util: grid, flow, template, hist, iou
# -------------------------
def build_reid_grid(frame, w, h, radius=None, center=None):
    buf = []
    fh, fw = frame.shape[:2]
    if radius is None or center is None:
        for yy in range(0, max(1, fh - h), PATCH_STEP):
            for xx in range(0, max(1, fw - w), PATCH_STEP):
                if xx + w <= fw and yy + h <= fh:
                    buf.append((xx, yy, w, h))
        return buf
    cx, cy = center
    x0 = max(0, int(cx - radius)); y0 = max(0, int(cy - radius))
    x1 = min(fw - 1, int(cx + radius)); y1 = min(fh - 1, int(cy + radius))
    for yy in range(y0, y1, PATCH_STEP):
        for xx in range(x0, x1, PATCH_STEP):
            if xx + w <= fw and yy + h <= fh:
                buf.append((xx, yy, w, h))
    return buf

def init_flow_points(frame, box, max_points=80):
    x,y,w,h = box
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    x0 = int(max(0,x)); y0 = int(max(0,y))
    x1 = int(min(frame.shape[1], x + w)); y1 = int(min(frame.shape[0], y + h))
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0: return None
    pts = cv2.goodFeaturesToTrack(roi, maxCorners=max_points, qualityLevel=0.01, minDistance=4)
    if pts is None: return None
    pts[:,0,0] += x0; pts[:,0,1] += y0
    return pts.reshape(-1,1,2).astype(np.float32)

def track_flow_points(prev_gray, cur_gray, prev_pts):
    if prev_pts is None or len(prev_pts) == 0: return None, None, None
    lk_params = dict(winSize=(21,21), maxLevel=3,
                     criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    next_pts, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, cur_gray, prev_pts, None, **lk_params)
    return next_pts, st, err

def template_relock(frame, template, pred_x, pred_y, search_radius=SEARCH_RADIUS, scales=TEMPLATE_SCALES):
    if template is None or template.size == 0: return None
    fh, fw = frame.shape[:2]
    th, tw = template.shape[:2]
    x0 = max(0, int(pred_x - search_radius)); y0 = max(0, int(pred_y - search_radius))
    x1 = min(fw, int(pred_x + search_radius)); y1 = min(fh, int(pred_y + search_radius))
    search_img = frame[y0:y1, x0:x1]
    if search_img.size == 0: return None
    best = None
    search_g = cv2.cvtColor(search_img, cv2.COLOR_BGR2GRAY)
    tpl_g_orig = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    for s in scales:
        sw = max(8, int(tw * s)); sh = max(8, int(th * s))
        tpl_g = cv2.resize(tpl_g_orig, (sw, sh))
        if tpl_g.shape[0] >= search_g.shape[0] or tpl_g.shape[1] >= search_g.shape[1]:
            continue
        try:
            res = cv2.matchTemplate(search_g, tpl_g, cv2.TM_CCOEFF_NORMED)
        except Exception:
            continue
        minv, maxv, minloc, maxloc = cv2.minMaxLoc(res)
        score = float(maxv)
        gx = x0 + maxloc[0]; gy = y0 + maxloc[1]
        if best is None or score > best[4]:
            best = (gx, gy, sw, sh, score, s)
    return best

def compute_iou(boxA, boxB):
    if boxA is None or boxB is None: return 0.0
    xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
    xB = min(boxA[0]+boxA[2], boxB[0]+boxB[2]); yB = min(boxA[1]+boxA[3], boxB[1]+boxB[3])
    interW = max(0, xB-xA); interH = max(0, yB-yA)
    inter = interW * interH
    areaA = boxA[2]*boxA[3]; areaB = boxB[2]*boxB[3]
    union = areaA + areaB - inter + 1e-6
    return inter / union

def hist_similarity(a_patch, b_patch, bins=16):
    try:
        ha = cv2.calcHist([a_patch],[0,1,2],None,[bins]*3,[0,256]*3)
        hb = cv2.calcHist([b_patch],[0,1,2],None,[bins]*3,[0,256]*3)
        cv2.normalize(ha,ha); cv2.normalize(hb,hb)
        return float(cv2.compareHist(ha,hb,cv2.HISTCMP_CORREL))
    except Exception:
        return 0.0

# -------------------------
# Background re-ID worker (async, GPU-batched)
# -------------------------
job_queue = queue.Queue(maxsize=REID_QUEUE_SIZE)
result_queue = queue.Queue(maxsize=4)
_worker_stop = threading.Event()

def reid_worker():
    while not _worker_stop.is_set():
        try:
            job = job_queue.get(timeout=0.1)
        except queue.Empty:
            continue
        if job is None:
            job_queue.task_done(); continue
        frame_job = job['frame']
        pred_x, pred_y = job['pred']
        base_w, base_h = job['base']
        emb_ref = job['emb']
        radius = job.get('radius', SEARCH_RADIUS)
        max_steps = job.get('max_steps', MAX_REID_STEPS)

        # if radius is extremely large -> global scan
        if radius >= max(frame_job.shape[:2])//2:
            candidates = build_reid_grid(frame_job, base_w, base_h, radius=None, center=None)
        else:
            candidates = build_reid_grid(frame_job, base_w, base_h, radius=radius, center=(pred_x,pred_y))

        candidates.sort(key=lambda c: (c[0]+c[2]/2 - pred_x)**2 + (c[1]+c[3]/2 - pred_y)**2)

        checked = 0; i = 0
        best_candidate = None; best_score = -999
        while checked < max_steps and i < len(candidates) and not _worker_stop.is_set():
            batch = []; metas = []
            while len(batch) < REID_BATCH_SIZE and i < len(candidates) and checked < max_steps:
                x,y,w,h = candidates[i]
                patch = frame_job[y:y+h, x:x+w]
                if patch is not None and patch.size != 0:
                    batch.append(patch); metas.append((x,y,w,h))
                i += 1; checked += 1
            if len(batch) == 0:
                continue
            try:
                embs = extract_embedding_batch(batch)
            except Exception:
                embs = np.array([extract_embedding_single(p) for p in batch], dtype=np.float32)
            for j, emb in enumerate(embs):
                x,y,w,h = metas[j]
                sim = float(np.dot(emb_ref.astype(np.float32), emb.astype(np.float32))) if emb_ref is not None else -1.0
                cx = x + w/2; cy = y + h/2
                dist = math.hypot(cx - pred_x, cy - pred_y)
                motion = 1.0 - min(dist / (radius + 1e-6), 1.0)
                combined = APPEARANCE_WEIGHT * sim + MOTION_WEIGHT * motion
                if combined > best_score:
                    best_score = combined
                    best_candidate = (x,y,w,h,sim,combined,emb)
                if combined >= max(COMBINED_THRESHOLD, REID_THRESHOLD + 0.06):
                    try:
                        result_queue.put_nowait({'type':'reid','candidate':(x,y,w,h),'sim':sim,'combined':combined,'emb':emb})
                    except queue.Full:
                        pass
                    batch = None
                    break
            time.sleep(REID_BATCH_SLEEP)
        if best_candidate is not None and best_candidate[5] >= COMBINED_THRESHOLD:
            x,y,w,h,sim,combined,emb = best_candidate
            try:
                result_queue.put_nowait({'type':'reid','candidate':(x,y,w,h),'sim':sim,'combined':combined,'emb':emb})
            except queue.Full:
                pass
        else:
            try:
                result_queue.put_nowait({'type':'reid_none'})
            except queue.Full:
                pass
        job_queue.task_done()

_worker_thread = threading.Thread(target=reid_worker, daemon=True)
_worker_thread.start()

# -------------------------
# Async init worker: multi-crop averaged embedding for robust reference
# -------------------------
_init_job_q = queue.Queue(maxsize=2)
_init_result_q = queue.Queue(maxsize=2)
_init_stop = threading.Event()

def _init_worker():
    while not _init_stop.is_set():
        try:
            job = _init_job_q.get(timeout=0.1)
        except queue.Empty:
            continue
        if job is None:
            _init_job_q.task_done(); continue
        frame_job = job['frame']; roi = job['roi']; x,y,w,h = roi
        try:
            patch = frame_job[y:y+h, x:x+w].copy()
            # create small shifted crops for robustness
            sub_patches = []
            H,W = patch.shape[:2]
            shifts = [-8, 0, 8]
            for dx in shifts:
                for dy in shifts:
                    sx0 = max(0, dx); sy0 = max(0, dy)
                    sx1 = min(W, W + dx); sy1 = min(H, H + dy)
                    sub = patch[0:sy1, 0:sx1] if (sx1>0 and sy1>0) else patch
                    if sub.size != 0:
                        sub_patches.append(sub)
            if len(sub_patches) > 0:
                embs = extract_embedding_batch(sub_patches)
                emb = np.mean(embs, axis=0)
                emb = emb / (np.linalg.norm(emb) + 1e-6)
            else:
                emb = extract_embedding_batch([patch])[0]
            _init_result_q.put_nowait({'ok':True,'roi':roi,'emb':emb})
        except Exception as e:
            try:
                _init_result_q.put_nowait({'ok':False,'error':str(e)})
            except queue.Full:
                pass
        _init_job_q.task_done()

_init_thread = threading.Thread(target=_init_worker, daemon=True)
_init_thread.start()

# -------------------------
# Mouse callback (non-blocking)
# -------------------------
def draw_box(event, x, y, flags, param):
    global drawing, start_pt, end_pt, last_frame
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True; start_pt = (x,y); end_pt = (x,y)
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        end_pt = (x,y)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False; end_pt = (x,y)
        if last_frame is None:
            print("Wait one frame then draw again")
            return
        x1,y1 = start_pt; x2,y2 = end_pt
        x_min, y_min = min(x1,x2), min(y1,y2)
        w, h = abs(x2-x1), abs(y2-y1)
        fh, fw = last_frame.shape[:2]
        x_min = max(0, min(int(x_min), fw-1)); y_min = max(0, min(int(y_min), fh-1))
        w = max(8, min(int(w), fw-x_min)); h = max(8, min(int(h), fh-y_min))
        roi = (x_min, y_min, w, h)
        try:
            _init_job_q.put_nowait({'frame': last_frame.copy(), 'roi': roi})
            print("Queued async ROI init.")
        except queue.Full:
            print("Init busy - try again shortly")

cv2.setMouseCallback(WINDOW_NAME, draw_box)

# -------------------------
# Main loop
# -------------------------
start_t = time.time()
try:
    while True:
        if not pause:
            ret, frame = cap.read()
            if not ret:
                print("End of video or cannot read frame."); break
            frame = cv2.resize(frame, (TARGET_W, TARGET_H))
            last_frame = frame.copy()
        else:
            if last_frame is None:
                ret, frame = cap.read()
                if not ret: break
                frame = cv2.resize(frame, (TARGET_W, TARGET_H)); last_frame = frame.copy()
            frame = last_frame.copy()

        fh, fw = frame.shape[:2]
        frame_count += 1
        display = frame.copy()

        # handle async init results
        try:
            init_res = _init_result_q.get_nowait()
            if init_res.get('ok'):
                x,y,w,h = init_res['roi']; emb = init_res['emb']
                try:
                    tr, name = create_tracker()
                    tr.init(last_frame, (int(x),int(y),int(w),int(h)))
                    tracker = tr; tracker_name = name; tracking = True
                    embedding_ref = emb
                    last_box = (x,y,w,h)
                    cx = x + w/2; cy = y + h/2
                    kalman.statePre = np.array([[cx],[cy],[0.],[0.]], np.float32)
                    kalman.statePost = kalman.statePre.copy()
                    pad = 8
                    tx0 = max(0, x - pad); ty0 = max(0, y - pad)
                    tx1 = min(last_frame.shape[1], x + w + pad); ty1 = min(last_frame.shape[0], y + h + pad)
                    relock_template = last_frame[ty0:ty1, tx0:tx1].copy()
                    flow_prev_gray = cv2.cvtColor(last_frame, cv2.COLOR_BGR2GRAY)
                    flow_prev_pts = init_flow_points(last_frame, (x,y,w,h), max_points=120)
                    flow_attempts_left = FLOW_MAX_ATTEMPTS
                    trail.clear()
                    print("Applied async init -> tracker started.")
                except Exception as e:
                    print("Failed to apply async init:", e)
            else:
                print("Async init failed:", init_res.get('error'))
            _init_result_q.task_done()
        except queue.Empty:
            pass

        # update motion prediction (velocity)
        update_motion_prediction(frame, last_box)

        # use Kalman to get base predicted center, but augment with velocity
        pred = kalman.predict()
        pred_x, pred_y = float(pred[0][0]), float(pred[1][0])
        # apply velocity to the prediction
        pred_x += velocity[0]
        pred_y += velocity[1]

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
                kalman.correct(np.array([[np.float32(center[0])],[np.float32(center[1])]], np.float32))
                trail.append(center)
                cv2.rectangle(display,(x,y),(x+w,y+h),(0,200,0),2)
                cv2.circle(display, center, 4, (0,255,255), -1)
                for i in range(1,len(trail)):
                    cv2.line(display, trail[i-1], trail[i], (200,200,255), 2)
                status_text = f"Tracking ({tracker_name})"

                # cheaper freq checks (avoid embedding each frame)
                if frame_count % 6 == 0 and embedding_ref is not None and not drawing:
                    try:
                        tracked_patch = frame[y:y+h, x:x+w]
                        emb_tr = extract_embedding_batch([tracked_patch])[0]
                        sim = cosine_similarity(embedding_ref, emb_tr)
                    except Exception:
                        sim = -1.0
                    kbox = (int(pred_x - w/2), int(pred_y - h/2), w, h)
                    iou = compute_iou((x,y,w,h), kbox)
                    conf = CONF_COMBINED_WEIGHT * max(0.0, sim) + (1.0 - CONF_COMBINED_WEIGHT) * iou
                    if sim < APPEARANCE_CONF_THRESH or iou < IOU_CONF_THRESH or conf < 0.40:
                        low_conf_count += 1
                    else:
                        low_conf_count = 0

                    # slow adaptation when confident
                    if conf > 0.75:
                        try:
                            embedding_ref = (1.0-EMBED_MOMENTUM) * embedding_ref + EMBED_MOMENTUM * emb_tr
                            embedding_ref = embedding_ref / (np.linalg.norm(embedding_ref)+1e-6)
                            pad = max(4, int(min(w,h)*0.08))
                            tx0 = max(0, x - pad); ty0 = max(0, y - pad)
                            tx1 = min(frame.shape[1], x + w + pad); ty1 = min(frame.shape[0], y + h + pad)
                            relock_template = frame[ty0:ty1, tx0:tx1].copy()
                        except Exception:
                            pass

                    if low_conf_count >= LOSS_CONSEC_FRAMES:
                        low_conf_count = 0
                        base_w, base_h = w, h
                        try:
                            job_queue.put_nowait({'frame': frame.copy(), 'pred': (pred_x,pred_y),
                                                 'base': (base_w, base_h), 'emb': embedding_ref.copy(),
                                                 'radius': SEARCH_RADIUS, 'max_steps': MAX_REID_STEPS})
                            print("Enqueued async re-ID (low confidence).")
                        except queue.Full:
                            pass

            else:
                # lost -> attempt quick recovery and aggressive global worker
                tracking = False
                status_text = "Lost - recovery"
                print("Lost -> recovery pipeline")
                recovered = False

                # 1) optical flow localized shift
                if flow_prev_pts is not None and flow_prev_gray is not None and flow_attempts_left > 0:
                    cur_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    next_pts, st, err = track_flow_points(flow_prev_gray, cur_gray, flow_prev_pts)
                    flow_attempts_left -= 1
                    if next_pts is not None and st is not None:
                        good = (st.reshape(-1) == 1)
                        good_count = int(good.sum())
                        if good_count >= FLOW_MIN_GOOD:
                            prev_good = flow_prev_pts.reshape(-1,2)[good]
                            next_good = next_pts.reshape(-1,2)[good]
                            dx = float(np.median(next_good[:,0] - prev_good[:,0]))
                            dy = float(np.median(next_good[:,1] - prev_good[:,1]))
                            if last_box is not None:
                                lx,ly,lw,lh = last_box
                                nx = int(max(0, min(frame.shape[1]-lw, lx + dx)))
                                ny = int(max(0, min(frame.shape[0]-lh, ly + dy)))
                                cand = frame[ny:ny+lh, nx:nx+lw]
                                if cand.size != 0:
                                    try:
                                        emb_c = extract_embedding_batch([cand])[0]
                                        simc = cosine_similarity(embedding_ref, emb_c) if embedding_ref is not None else -1.0
                                    except Exception:
                                        simc = -1.0
                                    if simc >= (REID_THRESHOLD - 0.03):
                                        try:
                                            tr,name = create_tracker()
                                            tr.init(frame, (nx,ny,lw,lh))
                                            tracker = tr; tracker_name = name; tracking = True; recovered = True
                                            last_box = (nx,ny,lw,lh)
                                            flow_prev_gray = cur_gray.copy()
                                            flow_prev_pts = init_flow_points(frame, last_box, max_points=120)
                                            flow_attempts_left = FLOW_MAX_ATTEMPTS
                                            kalman.statePre = np.array([[nx+lw/2],[ny+lh/2],[0.],[0.]], np.float32)
                                            kalman.statePost = kalman.statePre.copy()
                                            print("Recovered via flow shift (sim {:.3f})".format(simc))
                                        except Exception as e:
                                            print("Flow relock failed:", e)

                # 2) template strong match
                if (not recovered) and relock_template is not None:
                    tpl = template_relock(frame, relock_template, pred_x, pred_y, search_radius=SEARCH_RADIUS, scales=TEMPLATE_SCALES)
                    if tpl is not None:
                        gx,gy,gw,gh,score,scale = tpl
                        if score >= TEMPLATE_ACCEPT_STRONG - 0.06:
                            cand = frame[gy:gy+gh, gx:gx+gw]
                            hist_sim = hist_similarity(relock_template, cand)
                            if hist_sim >= HIST_ACCEPT:
                                try:
                                    tr,name = create_tracker()
                                    tr.init(frame, (int(gx),int(gy),int(gw),int(gh)))
                                    tracker = tr; tracker_name = name; tracking = True; recovered = True
                                    last_box = (int(gx),int(gy),int(gw),int(gh))
                                    try:
                                        emb_new = extract_embedding_batch([cand])[0]
                                        embedding_ref = (1.0-EMBED_MOMENTUM)*embedding_ref + EMBED_MOMENTUM*emb_new
                                        embedding_ref = embedding_ref / (np.linalg.norm(embedding_ref)+1e-6)
                                    except Exception:
                                        pass
                                    kalman.statePre = np.array([[gx+gw/2],[gy+gh/2],[0.],[0.]], np.float32)
                                    kalman.statePost = kalman.statePre.copy()
                                    flow_prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                                    flow_prev_pts = init_flow_points(frame, last_box, max_points=120)
                                    flow_attempts_left = FLOW_MAX_ATTEMPTS
                                    print("Recovered via strong template (score {:.3f}, hist {:.3f})".format(score, hist_sim))
                                except Exception as e:
                                    print("Template relock failed:", e)

                # 3) enqueue aggressive async worker - full-frame if quick methods fail
                if (not recovered) and embedding_ref is not None:
                    base_w = last_box[2] if last_box is not None else max(48, int(TARGET_W//12))
                    base_h = last_box[3] if last_box is not None else max(48, int(TARGET_H//12))
                    # request a global search by setting radius to a large value
                    try:
                        job_queue.put_nowait({'frame': frame.copy(), 'pred': (pred_x,pred_y),
                                             'base': (base_w, base_h), 'emb': embedding_ref.copy(),
                                             'radius': max(frame.shape[0], frame.shape[1]), 'max_steps': MAX_REID_STEPS})
                        print("Enqueued async GLOBAL re-ID (lost).")
                    except queue.Full:
                        pass

        # process worker results (non-blocking)
        try:
            res = result_queue.get_nowait()
            if res.get('type') == 'reid' and not tracking:
                x,y,w,h = res['candidate']; sim = res['sim']; combined = res['combined']
                cand_patch = frame[y:y+h, x:x+w]
                hist_sim = hist_similarity(relock_template, cand_patch) if relock_template is not None else 1.0
                # slightly relaxed requirements for global find
                if combined >= (COMBINED_THRESHOLD - 0.03) and hist_sim >= 0.10:
                    try:
                        tr,name = create_tracker()
                        tr.init(frame, (int(x),int(y),int(w),int(h)))
                        tracker = tr; tracker_name = name; tracking = True
                        last_box = (int(x),int(y),int(w),int(h))
                        emb_new = res.get('emb', None)
                        if emb_new is not None and embedding_ref is not None:
                            embedding_ref = (1.0-EMBED_MOMENTUM)*embedding_ref + EMBED_MOMENTUM*emb_new
                            embedding_ref = embedding_ref / (np.linalg.norm(embedding_ref)+1e-6)
                        pad = 8
                        tx0 = max(0, int(x)-pad); ty0 = max(0, int(y)-pad)
                        tx1 = min(frame.shape[1], int(x)+int(w)+pad); ty1 = min(frame.shape[0], int(y)+int(h)+pad)
                        relock_template = frame[ty0:ty1, tx0:tx1].copy()
                        flow_prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        flow_prev_pts = init_flow_points(frame, last_box, max_points=120)
                        flow_attempts_left = FLOW_MAX_ATTEMPTS
                        kalman.statePre = np.array([[x+w/2],[y+h/2],[0.],[0.]], np.float32)
                        kalman.statePost = kalman.statePre.copy()
                        reid_buffer.clear(); reid_index = 0
                        print(f"Applied worker relock (sim={sim:.3f}, combined={combined:.3f}, hist={hist_sim:.3f})")
                    except Exception as e:
                        print("Failed to init tracker from worker candidate:", e)
            result_queue.task_done()
        except queue.Empty:
            pass

        # draw predicted box when not tracking
        if not tracking:
            cv2.putText(display, "Predicting...", (pred_x_i-40, pred_y_i-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255),2)
            cv2.rectangle(display, (pred_x_i-30, pred_y_i-30), (pred_x_i+30, pred_y_i+30), (0,0,255), 2)

        fps = frame_count / max(1e-6, (time.time() - start_t))
        cv2.putText(display, f"FPS:{fps:.1f} {('PAUSED' if pause else '')}", (10,25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.imshow(WINDOW_NAME, display)

        key = cv2.waitKey(0 if pause else SPEED_MS) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            tracking=False; tracker=None; tracker_name=None
            embedding_ref=None; reid_buffer.clear(); reid_index=0
            trail.clear(); last_box=None
            relock_template=None; flow_prev_gray=None; flow_prev_pts=None; flow_attempts_left=0
            low_conf_count = 0
            print("Reset")
        elif key == ord(' '):
            pause = not pause; print("Pause:", pause)
        elif key in (ord('+'), ord('=')):
            SPEED_MS = min(500, SPEED_MS + 5); print("SPEED_MS ->", SPEED_MS)
        elif key in (ord('-'), ord('_')):
            SPEED_MS = max(1, SPEED_MS - 5); print("SPEED_MS ->", SPEED_MS)
        elif key == ord('p'):
            print("DEBUG: tracking", tracking, "tracker", tracker_name, "device", device)
        # Note: drawing is non-blocking now and does not freeze main loop

finally:
    _worker_stop.set(); _worker_thread.join(timeout=1.0)
    _init_stop.set(); _init_thread.join(timeout=1.0)
    cap.release()
    cv2.destroyAllWindows()

