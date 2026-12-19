import cv2
import numpy as np
import os

VIDEO_PATH = r"C:\Users\abhir\OneDrive\Desktop\chasing2\FPV2.mp4"
DEBUG = True

def open_with_backends(path):
    # try multiple backends (order: FFMPEG, MSMF, DSHOW, default)
    backends = [
        ("FFMPEG", cv2.CAP_FFMPEG),
        ("MSMF", cv2.CAP_MSMF) if hasattr(cv2, "CAP_MSMF") else None,
        ("DSHOW", cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else None,
        ("DEFAULT", None)
    ]
    for item in backends:
        if item is None: 
            continue
        name, flag = item
        try:
            cap = cv2.VideoCapture(path, flag) if flag is not None else cv2.VideoCapture(path)
            if cap.isOpened():
                if DEBUG: print(f"[OPEN] Opened with backend: {name}")
                return cap, name
            else:
                if DEBUG: print(f"[OPEN] Failed backend: {name}")
                cap.release()
        except Exception as e:
            if DEBUG: print(f"[OPEN] Exception with {name}: {e}")
    return None, None

def main(path):
    if not os.path.exists(path):
        print("File not found:", path); return

    cap, backend = open_with_backends(path)
    if cap is None:
        print("❌ Cannot open video with any backend.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    if fps <= 0 or not np.isfinite(fps):
        if DEBUG: print("[WARN] fps read as 0, using fallback 25")
        fps = 25.0
    delay_ms = max(1, int(round(1000.0 / fps)))

    # read first frame (use read once for ROI selection)
    ok, first = cap.read()
    if not ok or first is None:
        print("❌ Can't read first frame (try re-encoding the file).")
        cap.release(); return

    # draw ROI on first frame
    bbox = cv2.selectROI("Frame", first, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow("Frame")
    if bbox == (0,0,0,0):
        print("Empty bbox selected"); cap.release(); return

    # init tracker on first full-res frame
    try:
        tracker = cv2.TrackerCSRT_create()
    except Exception:
        tracker = cv2.legacy.TrackerCSRT_create()
    tracker.init(first, bbox)

    prev_frame = first.copy()
    frame_idx = 1
    stuck_count = 0

    # switch to grab/retrieve loop (more backend-friendly)
    while True:
        # try grab()
        ok_grab = cap.grab()
        if not ok_grab:
            if DEBUG: print("[INFO] grab() failed or end of file")
            break

        # retrieve() into frame
        ok_ret, frame = cap.retrieve()
        if not ok_ret or frame is None:
            if DEBUG: print("[WARN] retrieve() failed, trying read() as fallback")
            ok, frame = cap.read()
            if not ok or frame is None:
                break

        frame_idx += 1

        # detect identical frames (pixel-wise) — if too many identicals, force seek
        if np.array_equal(prev_frame, frame):
            stuck_count += 1
            if DEBUG: print(f"[WARN] Frame {frame_idx} identical to previous (stuck_count={stuck_count})")
        else:
            stuck_count = 0
        prev_frame = frame.copy()

        # if stuck for a few frames, try forcing position forward
        if stuck_count >= 3:
            # force advance one frame
            next_pos = cap.get(cv2.CAP_PROP_POS_FRAMES) + 1
            cap.set(cv2.CAP_PROP_POS_FRAMES, next_pos)
            if DEBUG: print(f"[ACTION] Forcing seek to frame {next_pos}")
            stuck_count = 0
            # continue to next loop to grab this new position
            continue

        # tracker update and display (same as yours)
        ok_trk, cur_bbox = tracker.update(frame)
        display = frame.copy()
        if ok_trk:
            x,y,w,h = [int(v) for v in cur_bbox]
            cx, cy = x + w//2, y + h//2
            cv2.rectangle(display, (x,y), (x+w,y+h), (0,255,0), 2)
            cv2.circle(display, (cx,cy), 4, (0,0,255), -1)
            cv2.putText(display, f"Tracked ({cx},{cy}) f={frame_idx}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
        else:
            cv2.putText(display, f"Lost f={frame_idx}", (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 2)

        cv2.imshow("Tracking (grab/retrieve)", display)
        key = cv2.waitKey(delay_ms) & 0xFF
        if key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main(VIDEO_PATH)
