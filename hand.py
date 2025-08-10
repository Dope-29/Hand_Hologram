import cv2
import mediapipe as mp
import numpy as np
import math
import time


CAM_ID = 0
MAX_HANDS = 1
MIN_DET = 0.6
MIN_TRACK = 0.6

RING_COUNT = 3
RING_BASE_RADIUS = 50
ORBIT_NODES = 8

GLOW_BLUR = (31, 31)
GLOW_STRENGTH = 0.7
LINE_THICK = 2


HOLO_COLOR = (200, 255, 255)  # cyan-ish
ACCENT_COLOR = (80, 180, 255) # more intense cyan/orange-ish depending on monitor



mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def to_screen(coord, w, h):
    return int(coord.x * w), int(coord.y * h)

def rotated_point_2d(cx, cy, radius, angle_rad):
    return int(cx + radius * math.cos(angle_rad)), int(cy + radius * math.sin(angle_rad))

def draw_glowing_overlay(frame, overlay):
    # blur overlay and blend for glow
    blur = cv2.GaussianBlur(overlay, GLOW_BLUR, 0)
    combined = cv2.addWeighted(frame, 1.0, blur, GLOW_STRENGTH, 0)
    combined = cv2.addWeighted(combined, 1.0, overlay, 1.0, 0)
    return combined

def rotate_3d(points, ax, ay, az):
    # simple rotation matrices
    Rx = np.array([
        [1, 0, 0],
        [0, math.cos(ax), -math.sin(ax)],
        [0, math.sin(ax), math.cos(ax)]
    ])
    Ry = np.array([
        [math.cos(ay), 0, math.sin(ay)],
        [0, 1, 0],
        [-math.sin(ay), 0, math.cos(ay)]
    ])
    Rz = np.array([
        [math.cos(az), -math.sin(az), 0],
        [math.sin(az), math.cos(az), 0],
        [0, 0, 1]
    ])
    R = Rz @ Ry @ Rx
    return (R @ points.T).T

def project_points(points3d, scale, cx, cy):
    # simple orthographic-ish projection with slight perspective
    projected = []
    for p in points3d:
        # p is (x,y,z)
        zfactor = 1 / (1 + p[2] * 0.003)  # small perspective
        x = int(cx + p[0] * scale * zfactor)
        y = int(cy - p[1] * scale * zfactor)
        projected.append((x, y))
    return projected

def draw_hologram(frame, landmarks):
    h, w, _ = frame.shape
    # Choose center as midpoint between wrist (0) and middle_mcp (9)
    lm_wrist = landmarks[0]
    lm_mid = landmarks[9]
    cx = int((lm_wrist.x + lm_mid.x) / 2 * w)
    cy = int((lm_wrist.y + lm_mid.y) / 2 * h)

    # Palm size estimate -> distance between wrist and middle_finger_tip
    lm_mid_tip = landmarks[12]  # middle fingertip index 12
    palm_dist = int(math.hypot((lm_mid_tip.x - lm_wrist.x) * w, (lm_mid_tip.y - lm_wrist.y) * h))
    base_radius = max(RING_BASE_RADIUS, palm_dist // 2)

    t = time.time()
    angle_base = t * 1.2  # rotation speed

    # create overlay for drawing bright lines (we'll blur this for glow)
    overlay = np.zeros_like(frame)

    # 1) concentric rotating rings + segmented arcs
    for i in range(RING_COUNT):
        radius = int(base_radius * (0.6 + i * 0.5))
        rotation = angle_base * (1 + i * 0.3)
        # draw segmented arc
        segments = 12 + i*4
        for s in range(segments):
            a1 = (s / segments) * 2 * math.pi + rotation
            a2 = a1 + (math.pi * 0.15)  # arc length
            p1 = rotated_point_2d(cx, cy, radius, a1)
            p2 = rotated_point_2d(cx, cy, radius, a2)
            cv2.line(overlay, p1, p2, HOLO_COLOR, 2)

        # inner detail circles
        for k in range(6):
            ang = rotation + (k / 6.0) * 2 * math.pi
            px, py = rotated_point_2d(cx, cy, int(radius * 0.75), ang)
            cv2.circle(overlay, (px, py), 4 + i, HOLO_COLOR, -1)

    # 2) radial lines to fingertips and small endpoint rings
    fingertip_idxs = [4, 8, 12, 16, 20]  # thumb to pinky tips
    for idx in fingertip_idxs:
        lm = landmarks[idx]
        fx, fy = int(lm.x * w), int(lm.y * h)
        # draw dotted radial line
        dist = int(math.hypot(fx - cx, fy - cy))
        steps = max(6, dist // 12)
        for s in range(steps):
            tpos = s / steps
            x = int(cx + (fx - cx) * tpos)
            y = int(cy + (fy - cy) * tpos)
            if s % 2 == 0:
                cv2.circle(overlay, (x, y), 2, HOLO_COLOR, -1)
        # fingertip marker
        cv2.circle(overlay, (fx, fy), 6, ACCENT_COLOR, 1)
        cv2.circle(overlay, (fx, fy), 3, HOLO_COLOR, -1)

    # 3) Orbiting nodes around a mid ring
    orbit_radius = int(base_radius * 1.1)
    for n in range(ORBIT_NODES):
        ang = angle_base * 2 + (n / ORBIT_NODES) * 2 * math.pi
        px, py = rotated_point_2d(cx, cy, orbit_radius, ang)
        cv2.circle(overlay, (px, py), 5, ACCENT_COLOR, -1)
        # small trailing arc
        arc_end = rotated_point_2d(cx, cy, orbit_radius + 18, ang + 0.4)
        cv2.line(overlay, (px, py), arc_end, HOLO_COLOR, 1)

    # 4) central circular "mechanism" with spokes
    center_rad = int(base_radius * 0.45)
    cv2.circle(overlay, (cx, cy), center_rad, ACCENT_COLOR, 2)
    for s in range(6):
        ang = angle_base * -1.5 + s * (2 * math.pi / 6)
        x2, y2 = rotated_point_2d(cx, cy, center_rad + 12, ang)
        cv2.line(overlay, (cx, cy), (x2, y2), HOLO_COLOR, 2)

    # 5) rotating cube / grid projected onto palm
    # define cube points (centered at origin)
    cube_size = base_radius * 0.6
    pts = np.array([
        [-1, -1, -1],
        [ 1, -1, -1],
        [ 1,  1, -1],
        [-1,  1, -1],
        [-1, -1,  1],
        [ 1, -1,  1],
        [ 1,  1,  1],
        [-1,  1,  1]
    ], dtype=float) * (cube_size / 2.0)

    # rotate cube
    ax = math.sin(t * 0.9) * 0.6
    ay = t * 0.7 % (2*math.pi)
    az = math.cos(t * 0.4) * 0.4
    rotated = rotate_3d(pts, ax, ay, az)

    # slight tilt to align with palm normal estimated from landmarks
    # rough normal from vector wrist->middle_mcp and wrist->index_mcp cross product
    v1 = np.array([landmarks[9].x - landmarks[0].x, landmarks[9].y - landmarks[0].y, landmarks[9].z - landmarks[0].z])
    v2 = np.array([landmarks[5].x - landmarks[0].x, landmarks[5].y - landmarks[0].y, landmarks[5].z - landmarks[0].z])
    normal = np.cross(v1, v2)
    # map normal z component into cube tilt
    tilt = normal[2] * 5.0
    rotated = rotate_3d(rotated, tilt * 0.2, 0, 0)

    proj = project_points(rotated, scale=1.0, cx=cx, cy=cy + int(base_radius * 0.1))

    # cube edges
    edges = [
        (0,1),(1,2),(2,3),(3,0),
        (4,5),(5,6),(6,7),(7,4),
        (0,4),(1,5),(2,6),(3,7)
    ]
    for (a,b) in edges:
        cv2.line(overlay, proj[a], proj[b], HOLO_COLOR, 1)

    # small grid below cube (floor)
    grid_w = int(base_radius * 1.2)
    grid_h = grid_w
    rows = 6
    cols = 6
    for r in range(rows + 1):
        t = r / rows
        start = (cx - grid_w//2, cy + int(base_radius*0.9) - int(t*grid_h))
        end = (cx + grid_w//2, cy + int(base_radius*0.9) - int(t*grid_h))
        # dashed lines
        for seg in range(0, 20, 2):
            x1 = int(start[0] + (end[0]-start[0]) * (seg/20))
            x2 = int(start[0] + (end[0]-start[0]) * ((seg+1)/20))
            y1 = y2 = start[1]
            cv2.line(overlay, (x1,y1), (x2,y2), HOLO_COLOR, 1)
    for c in range(cols + 1):
        t = c / cols
        start = (cx - grid_w//2 + int(t*grid_w), cy + int(base_radius*0.9))
        end = (cx - grid_w//2 + int(t*grid_w), cy + int(base_radius*0.9) - grid_h)
        for seg in range(0, 20, 2):
            y1 = int(start[1] - (start[1]-end[1]) * (seg/20))
            y2 = int(start[1] - (start[1]-end[1]) * ((seg+1)/20))
            x1 = x2 = start[0]
            cv2.line(overlay, (x1,y1), (x2,y2), HOLO_COLOR, 1)

    # 6) small textual readout (rotating number)
    rot_deg = int((angle_base * 40) % 360)
    text = f"Rotation {rot_deg}"
    cv2.putText(overlay, text, (cx - base_radius, cy + base_radius + 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, ACCENT_COLOR, 1, cv2.LINE_AA)

    # Blend overlay onto frame with glow
    combined = draw_glowing_overlay(frame, overlay)

    # Finally draw crisp lines on top so details remain sharp
    # choose a reduced overlay for sharp top details
    sharp = np.zeros_like(frame)
    cv2.circle(sharp, (cx, cy), int(base_radius*0.12), HOLO_COLOR, -1)
    for (a,b) in edges:
        cv2.line(sharp, proj[a], proj[b], ACCENT_COLOR, 1)
    # draw center outline crisply
    cv2.circle(sharp, (cx, cy), int(center_rad*1.0), HOLO_COLOR, 1)
    combined = cv2.addWeighted(combined, 1.0, sharp, 0.9, 0)
    return combined

def main():
    cap = cv2.VideoCapture(CAM_ID)
    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=MAX_HANDS,
        min_detection_confidence=MIN_DET,
        min_tracking_confidence=MIN_TRACK
    ) as hands:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                # use first hand
                hand_landmarks = results.multi_hand_landmarks[0]
                frame = draw_hologram(frame, hand_landmarks.landmark)

            # show
            cv2.imshow("Hologram Hand", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            if key == ord('s'):  # save snapshot
                cv2.imwrite("holo_snapshot.png", frame)
                print("Saved holo_snapshot.png")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
