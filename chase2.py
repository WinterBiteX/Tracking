import cv2
import numpy as np

# === Video stream ===
cap = cv2.VideoCapture(r"C:\Users\abhir\OneDrive\Desktop\chasing\3f6cd4c941f932d2_e3a0f2b892f643b394930e2a84f39a62.mp4")

# Force resolution to 1280x720
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cv2.namedWindow("Segment & Track")

roi_template = None
initBB = None
tracker = None
tracking = False

drawing = False
start_point = None
end_point = None
selection_rect = None

def segment_grabcut(frame, rect):
    # Initialize mask and models
    mask = np.zeros(frame.shape[:2], np.uint8)
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)

    # Apply GrabCut
    cv2.grabCut(frame, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
    mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
    segmented = frame * mask2[:, :, np.newaxis]
    return segmented, mask2

def mouse_callback(event, x, y, flags, param):
    global drawing, start_point, end_point, selection_rect, tracker, tracking, initBB, roi_template

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_point = (x, y)
        end_point = (x, y)

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        end_point = (x, y)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        end_point = (x, y)

        x1, y1 = start_point
        x2, y2 = end_point
        x_min, y_min = min(x1, x2), min(y1, y2)
        w, h = abs(x2 - x1), abs(y2 - y1)
        selection_rect = (x_min, y_min, w, h)

        print("📌 Segmenting selected region...")
        segmented, mask = segment_grabcut(frame, selection_rect)

        # Show segmented object
        roi_template = segmented[y_min:y_min + h, x_min:x_min + w]
        cv2.imshow("🎯 Segmented Object", roi_template)

        # Bounding box from mask
        mask_roi = mask[y_min:y_min + h, x_min:x_min + w]
        ys, xs = np.where(mask_roi == 1)
        if len(xs) > 0 and len(ys) > 0:
            x2 = x_min + min(xs)
            y2 = y_min + min(ys)
            w = max(xs) - min(xs)
            h = max(ys) - min(ys)
            initBB = (x2, y2, w, h)

            tracker = cv2.TrackerKCF_create()  # Use CSRT for more accuracy
            tracker.init(frame, initBB)
            tracking = True
            print(f"✅ Tracking initialized at {initBB}")
        else:
            print("❌ Couldn't find object region.")

cv2.setMouseCallback("Segment & Track", mouse_callback)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    display = frame.copy()

    # Draw selection box while dragging
    if drawing and start_point and end_point:
        cv2.rectangle(display, start_point, end_point, (255, 0, 0), 2)

    if tracking and tracker is not None:
        success, box = tracker.update(frame)
        if success:
            x, y, w, h = [int(v) for v in box]
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(display, "Tracking", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.putText(display, "Lost", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv2.imshow("Segment & Track", display)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
