from __future__ import annotations

import time
import math
import queue
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

try:
    import sounddevice as sd
except Exception:
    sd = None

MODEL_PATH = "models/hand_landmarker.task"
WINDOW_NAME = "Right Hand Rectangle + Latched Click + Snap Reset"

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
RunningMode = vision.RunningMode

# MediaPipe landmark indices
WRIST = 0
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_TIP = 12
RING_MCP = 13
RING_TIP = 16
PINKY_MCP = 17
PINKY_TIP = 20

# Keep this as whatever works on your mirrored webcam.
TARGET_HANDEDNESS = "Left"

# Rectangle sizing relative to calibrated hand scale
RECT_WIDTH_SCALE = 8.0
RECT_HEIGHT_SCALE = 4.5

# Smoothing
CENTER_ALPHA = 0.80
SCALE_ALPHA = 0.75
POINTER_ALPHA = 0.95

# Deadzone for relative rectangle display
DEADZONE_RATIO_X = 0.08
DEADZONE_RATIO_Y = 0.1

# Pinch hysteresis
PINCH_ON_RATIO = 0.28
PINCH_OFF_RATIO = 0.45

# Require a few consistent frames before toggling state
PINCH_ON_FRAMES = 1
PINCH_OFF_FRAMES = 4

# Snap timing
DOUBLE_SNAP_MIN_GAP = 0.10
DOUBLE_SNAP_MAX_GAP = 0.30
CAMERA_WARMUP_SEC = 0.45

class SnapDetector:
    """
    Fast audio-only snap detector.
    Emits timestamps for snap-like transients.
    Main loop decides whether those become single-snap or double-snap actions.
    """

    def __init__(
        self,
        samplerate: int = 16000,
        blocksize: int = 512,
        cooldown_sec: float = 0.08,
        peak_threshold: float = 0.20,
        crest_threshold: float = 4.8,
        highfreq_ratio_threshold: float = 0.28,
        min_rms_threshold: float = 0.015,
        rearm_rms_threshold: float = 0.008,
        attack_ratio_threshold: float = 2.4,
    ):

        self.min_rms_threshold = min_rms_threshold
        self.rearm_rms_threshold = rearm_rms_threshold
        self.attack_ratio_threshold = attack_ratio_threshold
        self._in_event = False
        self._prev_rms_slow = 1e-6

        self.samplerate = samplerate
        self.blocksize = blocksize
        self.cooldown_sec = cooldown_sec
        self.peak_threshold = peak_threshold
        self.crest_threshold = crest_threshold
        self.highfreq_ratio_threshold = highfreq_ratio_threshold

        self._stream = None
        self._last_trigger_time = 0.0
        self._events = queue.SimpleQueue()
        self.available = sd is not None

    def start(self):
        if not self.available:
            return
        self._stream = sd.InputStream(
            channels=1,
            samplerate=self.samplerate,
            blocksize=self.blocksize,
            dtype="float32",
            latency="low",
            callback=self._callback,
        )
        self._stream.start()

    def stop(self):
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def consume_all_snaps(self) -> list[float]:
        out = []
        while True:
            try:
                out.append(self._events.get_nowait())
            except Exception:
                break
        return out

    def _callback(self, indata, frames, time_info, status):
        if status:
            return

        audio = np.asarray(indata[:, 0], dtype=np.float32)
        if audio.size == 0:
            return

        peak = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(audio * audio)) + 1e-8)
        crest = peak / rms

        windowed = audio * np.hanning(len(audio))
        spec = np.fft.rfft(windowed)
        mag2 = np.abs(spec) ** 2
        freqs = np.fft.rfftfreq(len(windowed), d=1.0 / self.samplerate)

        total_energy = float(np.sum(mag2) + 1e-8)
        high_energy = float(np.sum(mag2[freqs >= 2000.0]))
        high_ratio = high_energy / total_energy

        rms_slow = 0.92 * self._prev_rms_slow + 0.08 * rms
        attack_ratio = rms / max(rms_slow, 1e-6)

        is_candidate = (
            peak >= self.peak_threshold
            and rms >= self.min_rms_threshold
            and crest >= self.crest_threshold
            and high_ratio >= self.highfreq_ratio_threshold
            and attack_ratio >= self.attack_ratio_threshold
        )

        now = time.time()

        # One event per transient
        if (not self._in_event) and is_candidate and (now - self._last_trigger_time) >= self.cooldown_sec:
            self._last_trigger_time = now
            self._in_event = True
            self._events.put(now)

        # Rearm once the transient has actually died down
        rearm_ok = (
            peak < (self.peak_threshold * 0.45)
            and rms < max(self.rearm_rms_threshold, rms_slow * 1.20)
        )

        if self._in_event and rearm_ok:
            self._in_event = False

        self._prev_rms_slow = rms_slow





def smooth_point(prev: tuple[int, int] | None, current: tuple[int, int], alpha: float):
    if prev is None:
        return current
    x = int(prev[0] * (1.0 - alpha) + current[0] * alpha)
    y = int(prev[1] * (1.0 - alpha) + current[1] * alpha)
    return (x, y)


def smooth_value(prev: float | None, current: float, alpha: float):
    if prev is None:
        return current
    return prev * (1.0 - alpha) + current * alpha


def clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def apply_deadzone(norm_value: float, deadzone_ratio: float) -> float:
    centered = (norm_value - 0.5) * 2.0
    abs_val = abs(centered)

    if abs_val < deadzone_ratio:
        centered = 0.0
    else:
        sign = 1.0 if centered >= 0 else -1.0
        centered = sign * ((abs_val - deadzone_ratio) / max(1e-6, (1.0 - deadzone_ratio)))
        centered = max(-1.0, min(1.0, centered))

    return centered * 0.5 + 0.5


def lm_to_px(lm, width, height):
    return int(lm.x * width), int(lm.y * height)


def distance_pts(a: tuple[int, int], b: tuple[int, int]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def distance_px(a, b, width, height):
    ax, ay = lm_to_px(a, width, height)
    bx, by = lm_to_px(b, width, height)
    return math.hypot(ax - bx, ay - by)


def compute_hand_scale(hand_landmarks, width, height):
    wrist = hand_landmarks[WRIST]
    index_mcp = hand_landmarks[INDEX_MCP]
    middle_mcp = hand_landmarks[MIDDLE_MCP]
    pinky_mcp = hand_landmarks[PINKY_MCP]

    palm_width = distance_px(index_mcp, pinky_mcp, width, height)
    palm_height = distance_px(wrist, middle_mcp, width, height)

    return (palm_width + palm_height) / 2.0


def compute_hand_center(hand_landmarks, width, height):
    indices = [WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP]
    xs, ys = [], []

    for idx in indices:
        x, y = lm_to_px(hand_landmarks[idx], width, height)
        xs.append(x)
        ys.append(y)

    return int(sum(xs) / len(xs)), int(sum(ys) / len(ys))


def make_rect_from_center_scale(center_x, center_y, hand_scale):
    rect_w = int(hand_scale * RECT_WIDTH_SCALE)
    rect_h = int(hand_scale * RECT_HEIGHT_SCALE)

    x1 = int(center_x - rect_w / 2)
    y1 = int(center_y - rect_h / 2)
    x2 = int(center_x + rect_w / 2)
    y2 = int(center_y + rect_h / 2)

    return (x1, y1, x2, y2), rect_w, rect_h


def draw_hand_connections(frame, hand_landmarks):
    h, w, _ = frame.shape
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17),
    ]
    for a, b in connections:
        x1, y1 = lm_to_px(hand_landmarks[a], w, h)
        x2, y2 = lm_to_px(hand_landmarks[b], w, h)
        cv2.line(frame, (x1, y1), (x2, y2), (80, 80, 120), 1)


def draw_finger_markers(frame, hand_landmarks):
    h, w, _ = frame.shape

    points = {
        "THUMB": THUMB_TIP,
        "INDEX": INDEX_TIP,
        "MIDDLE": MIDDLE_TIP,
    }

    colors = {
        "THUMB": (0, 200, 255),
        "INDEX": (0, 255, 0),
        "MIDDLE": (255, 200, 0),
    }

    px_points = {}

    for name, idx in points.items():
        x, y = lm_to_px(hand_landmarks[idx], w, h)
        px_points[name] = (x, y)
        cv2.circle(frame, (x, y), 5, colors[name], 1)

    if all(k in px_points for k in ("THUMB", "INDEX", "MIDDLE")):
        cv2.line(frame, px_points["THUMB"], px_points["INDEX"], (180, 180, 180), 2)
        cv2.line(frame, px_points["INDEX"], px_points["MIDDLE"], (180, 180, 180), 2)
        cv2.line(frame, px_points["MIDDLE"], px_points["THUMB"], (180, 180, 180), 2)

    return px_points


def draw_rect(frame, rect, color, label, thickness=2):
    x1, y1, x2, y2 = rect
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    cv2.putText(
        frame,
        label,
        (x1, max(20, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
    )


def draw_pointer(frame, point, color, label, offset=(10, 6)):
    x, y = point
    cv2.circle(frame, (x, y), 8, color, -1)
    cv2.putText(
        frame,
        label,
        (x + offset[0], y + offset[1]),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
    )


def put_hud(frame, text, y, color=(255, 255, 255), scale=0.7, thickness=2):
    cv2.putText(
        frame,
        text,
        (20, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
    )


def open_camera():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if cap is None or not cap.isOpened():
        return None

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 800)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 450)
    cap.set(cv2.CAP_PROP_FPS, 60)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    return cap



def close_camera(cap):
    if cap is not None:
        try:
            cap.release()
        except Exception:
            pass
    return None


def make_idle_frame(width=1280, height=720):
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    put_hud(frame, "IDLE", 80, (180, 180, 180), 1.2, 3)
    put_hud(frame, "Camera is off", 140, (180, 180, 180), 0.9, 2)
    put_hud(frame, "Double snap to wake", 190, (220, 220, 220), 0.9, 2)
    return frame


def main():
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )

    cap = None
    idle_base_frame = make_idle_frame()

    snap_detector = SnapDetector()
    snap_detector.start()

    calibrated = None
    smooth_center = None
    smooth_scale = None
    smooth_index_tip = None
    smooth_middle_tip = None
    smooth_thumb_tip = None

    click_hold_latched = False
    hold_lost_tracking = False

    pinch_on_counter = 0
    pinch_off_counter = 0

    system_awake = False
    wake_pending_init = False
    camera_warmup_until = 0.0

    pending_snap_time = None

    last_status = "Idle mode. Double snap to wake."
    status_until = 0.0

    with HandLandmarker.create_from_options(options) as landmarker:
        try:
            while True:
                now = time.time()

                # -------------------------
                # IDLE MODE: CAMERA OFF
                # -------------------------
                if not system_awake:
                    cap = close_camera(cap)

                    for snap_t in snap_detector.consume_all_snaps():
                        if pending_snap_time is None:
                            pending_snap_time = snap_t
                            last_status = "First snap heard. Snap again quickly to wake."
                            status_until = time.time() + 0.8
                        else:
                            dt = snap_t - pending_snap_time
                            if DOUBLE_SNAP_MIN_GAP <= dt <= DOUBLE_SNAP_MAX_GAP:
                                pending_snap_time = None
                                cap = open_camera()
                                if cap is not None:
                                    system_awake = True
                                    wake_pending_init = True
                                    camera_warmup_until = time.time() + CAMERA_WARMUP_SEC
                                    last_status = "Double snap detected. Camera waking up..."
                                    status_until = time.time() + 1.5
                                else:
                                    last_status = "Double snap detected, but camera could not be opened."
                                    status_until = time.time() + 2.0
                            else:
                                pending_snap_time = snap_t
                                last_status = "First snap heard. Snap again quickly to wake."
                                status_until = time.time() + 0.8

                    if pending_snap_time is not None and (now - pending_snap_time) > DOUBLE_SNAP_MAX_GAP:
                        pending_snap_time = None

                    frame = idle_base_frame.copy()

                    if now < status_until:
                        status_text = last_status
                    else:
                        if sd is None:
                            status_text = "IDLE. Install sounddevice for double-snap wake."
                        else:
                            status_text = "IDLE. Double snap wakes camera and system."

                    put_hud(frame, status_text, frame.shape[0] - 18, (220, 220, 220), 0.56)
                    put_hud(frame, "Q = quit", frame.shape[0] - 45, (255, 255, 255), 0.60)

                    cv2.imshow(WINDOW_NAME, frame)
                    key = cv2.waitKey(1) & 0xFF

                    if key == ord("q"):
                        break

                    continue

                # -------------------------
                # AWAKE MODE: CAMERA ON
                # -------------------------
                if cap is None:
                    cap = open_camera()
                    if cap is None:
                        system_awake = False
                        wake_pending_init = False
                        pending_snap_time = None
                        last_status = "Camera lost. Returned to idle mode."
                        status_until = time.time() + 2.0
                        continue

                ok, frame = cap.read()
                if not ok:
                    if time.time() < camera_warmup_until:
                        frame = idle_base_frame.copy()
                        put_hud(frame, "Waking camera...", 240, (0, 255, 255), 0.9, 2)
                        put_hud(frame, "Please wait", frame.shape[0] - 18, (220, 220, 220), 0.56)
                        cv2.imshow(WINDOW_NAME, frame)
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord("q"):
                            break
                        continue

                    system_awake = False
                    wake_pending_init = False
                    pending_snap_time = None
                    cap = close_camera(cap)
                    last_status = "Camera read failed. Returned to idle mode."
                    status_until = time.time() + 2.0
                    continue

                frame = cv2.flip(frame, 1)
                h, w, _ = frame.shape

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                timestamp_ms = int(time.time() * 1000)
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                target_hand_found = False
                detected_label = None
                gesture_label = "ACTIVE"
                gesture_color = (0, 200, 255)

                if result.hand_landmarks and len(result.hand_landmarks) > 0:
                    hand_landmarks = result.hand_landmarks[0]

                    if result.handedness and len(result.handedness) > 0 and len(result.handedness[0]) > 0:
                        handed = result.handedness[0][0]
                        label = handed.category_name
                        score = handed.score
                    else:
                        label = "Unknown"
                        score = 0.0

                    detected_label = f"{label} ({score:.2f})"

                    if label == TARGET_HANDEDNESS:
                        target_hand_found = True
                        hold_lost_tracking = False

                        draw_hand_connections(frame, hand_landmarks)
                        raw_points = draw_finger_markers(frame, hand_landmarks)

                        raw_center = compute_hand_center(hand_landmarks, w, h)
                        raw_scale = compute_hand_scale(hand_landmarks, w, h)

                        smooth_center = smooth_point(smooth_center, raw_center, CENTER_ALPHA)
                        smooth_scale = smooth_value(smooth_scale, raw_scale, SCALE_ALPHA)

                        smooth_thumb_tip = smooth_point(smooth_thumb_tip, raw_points["THUMB"], POINTER_ALPHA)
                        smooth_index_tip = smooth_point(smooth_index_tip, raw_points["INDEX"], POINTER_ALPHA)
                        smooth_middle_tip = smooth_point(smooth_middle_tip, raw_points["MIDDLE"], POINTER_ALPHA)

                        # Wake auto-init
                        if wake_pending_init and smooth_scale is not None and smooth_center is not None:
                            rect, rect_w, rect_h = make_rect_from_center_scale(
                                smooth_center[0], smooth_center[1], smooth_scale
                            )
                            calibrated = {
                                "hand_scale": smooth_scale,
                                "anchor_center": smooth_center,
                                "rect": rect,
                                "rect_w": rect_w,
                                "rect_h": rect_h,
                                "timestamp": time.time(),
                            }
                            wake_pending_init = False
                            click_hold_latched = False
                            hold_lost_tracking = False
                            pinch_on_counter = 0
                            pinch_off_counter = 0
                            last_status = "Wake initialization complete. Rectangle set."
                            status_until = time.time() + 1.5

                        live_rect, _, _ = make_rect_from_center_scale(
                            smooth_center[0], smooth_center[1], smooth_scale
                        )
                        draw_rect(frame, live_rect, (0, 255, 255), "LIVE RECT", 2)
                        cv2.circle(frame, smooth_center, 6, (0, 255, 255), -1)

                        # Raw fingertip distance for low-latency click state
                        raw_index_thumb_dist = distance_pts(raw_points["INDEX"], raw_points["THUMB"])
                        pinch_on_threshold = raw_scale * PINCH_ON_RATIO
                        pinch_off_threshold = raw_scale * PINCH_OFF_RATIO

                        # Smoothed distance only for drawing/label visuals
                        smoothed_index_thumb_dist = distance_pts(smooth_index_tip, smooth_thumb_tip)

                        if smoothed_index_thumb_dist < (smooth_scale * PINCH_OFF_RATIO):
                            draw_pointer(frame, smooth_thumb_tip, (0, 200, 255), "PINCH", offset=(12, -12))
                            cv2.circle(frame, smooth_index_tip, 8, (255, 0, 255), -1)
                        else:
                            draw_pointer(frame, smooth_thumb_tip, (0, 200, 255), "THUMB", offset=(-70, -10))
                            draw_pointer(frame, smooth_index_tip, (255, 0, 255), "INDEX", offset=(12, 18))

                        draw_pointer(frame, smooth_middle_tip, (255, 255, 0), "MIDDLE", offset=(12, -12))

                        # Fast click-state logic from RAW points
                        if raw_index_thumb_dist <= pinch_on_threshold:
                            pinch_on_counter += 1
                            pinch_off_counter = 0
                        elif raw_index_thumb_dist >= pinch_off_threshold:
                            pinch_off_counter += 1
                            pinch_on_counter = 0
                        else:
                            pinch_on_counter = 0
                            pinch_off_counter = 0

                        if (not click_hold_latched) and pinch_on_counter >= PINCH_ON_FRAMES:
                            click_hold_latched = True

                        if click_hold_latched and pinch_off_counter >= PINCH_OFF_FRAMES:
                            click_hold_latched = False

                        if click_hold_latched:
                            gesture_label = "LEFT CLICK HOLD INDICATOR"
                            gesture_color = (0, 255, 0)
                        else:
                            gesture_label = "ACTIVE"
                            gesture_color = (0, 200, 255)

                        put_hud(frame, f"Hand: {detected_label}", 35, (255, 255, 255))
                        put_hud(frame, f"Hand scale: {smooth_scale:.1f}px", 65, (0, 255, 255))
                        put_hud(frame, f"Index-Thumb: {raw_index_thumb_dist:.1f}px", 95, (180, 255, 180), 0.65)
                        put_hud(frame, f"Pinch ON: {pinch_on_threshold:.1f}px", 120, (160, 255, 160), 0.62)
                        put_hud(frame, f"Pinch OFF: {pinch_off_threshold:.1f}px", 143, (160, 255, 160), 0.62)



                        if calibrated is not None:
                            rect = calibrated["rect"]
                            draw_rect(frame, rect, (255, 255, 0), "CALIBRATED RECT", 2)

                            ax, ay = calibrated["anchor_center"]
                            cv2.circle(frame, (ax, ay), 6, (255, 255, 0), -1)

                            if smooth_index_tip is not None:
                                x1, y1, x2, y2 = rect
                                ix, iy = smooth_index_tip

                                rel_x = clamp01((ix - x1) / max(1, (x2 - x1)))
                                rel_y = clamp01((iy - y1) / max(1, (y2 - y1)))

                                rel_x = apply_deadzone(rel_x, DEADZONE_RATIO_X)
                                rel_y = apply_deadzone(rel_y, DEADZONE_RATIO_Y)

                                put_hud(
                                    frame,
                                    f"Index in rect: x={rel_x:.2f} y={rel_y:.2f}",
                                    168,
                                    (255, 255, 0),
                                    0.62,
                                )

                                px = int(x1 + rel_x * (x2 - x1))
                                py = int(y1 + rel_y * (y2 - y1))
                                cv2.circle(frame, (px, py), 8, (0, 0, 255), -1)
                                cv2.putText(
                                    frame,
                                    "REL",
                                    (px + 10, py + 6),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.55,
                                    (0, 0, 255),
                                    2,
                                )

                    else:
                        put_hud(frame, f"Show {TARGET_HANDEDNESS} hand only", 35, (0, 180, 255))

                        if click_hold_latched:
                            hold_lost_tracking = True
                            gesture_label = "LEFT CLICK HOLD INDICATOR (TRACK LOSS HOLD)"
                            gesture_color = (0, 255, 255)

                else:
                    if click_hold_latched:
                        hold_lost_tracking = True
                        gesture_label = "LEFT CLICK HOLD INDICATOR (TRACK LOSS HOLD)"
                        gesture_color = (0, 255, 255)

                # -------------------------
                # Snap event handling while awake
                # single snap = reset
                # double snap = go idle
                # -------------------------
                double_snap_to_idle = False

                for snap_t in snap_detector.consume_all_snaps():
                    if pending_snap_time is None:
                        pending_snap_time = snap_t
                        last_status = "First snap heard. Snap again quickly to idle, or wait for reset."
                        status_until = time.time() + 0.7
                    else:
                        dt = snap_t - pending_snap_time
                        if DOUBLE_SNAP_MIN_GAP <= dt <= DOUBLE_SNAP_MAX_GAP:
                            pending_snap_time = None
                            double_snap_to_idle = True
                        else:
                            pending_snap_time = snap_t
                            last_status = "First snap heard. Snap again quickly to idle, or wait for reset."
                            status_until = time.time() + 0.7

                if not double_snap_to_idle and pending_snap_time is not None and (now - pending_snap_time) > DOUBLE_SNAP_MAX_GAP:
                    pending_snap_time = None
                    if target_hand_found and smooth_scale is not None and smooth_center is not None:
                        rect, rect_w, rect_h = make_rect_from_center_scale(
                            smooth_center[0], smooth_center[1], smooth_scale
                        )
                        calibrated = {
                            "hand_scale": smooth_scale,
                            "anchor_center": smooth_center,
                            "rect": rect,
                            "rect_w": rect_w,
                            "rect_h": rect_h,
                            "timestamp": time.time(),
                        }
                        last_status = "Single snap detected. Rectangle reset from current smoothed hand state."
                        status_until = time.time() + 1.5
                    else:
                        last_status = "Single snap detected, but no target hand was available for reset."
                        status_until = time.time() + 1.5

                if double_snap_to_idle:
                    system_awake = False
                    wake_pending_init = False
                    calibrated = None
                    click_hold_latched = False
                    hold_lost_tracking = False
                    pinch_on_counter = 0
                    pinch_off_counter = 0
                    pending_snap_time = None
                    cap = close_camera(cap)
                    last_status = "Double snap detected. Camera off. Returned to idle mode."
                    status_until = time.time() + 1.5

                if click_hold_latched and not target_hand_found:
                    put_hud(frame, "Tracking lost, hold is intentionally latched.", 192, (0, 255, 255), 0.60)

                cv2.rectangle(frame, (20, h - 120), (720, h - 70), gesture_color, 2)
                cv2.putText(
                    frame,
                    gesture_label,
                    (35, h - 87),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    gesture_color,
                    2,
                )

                put_hud(frame, "Single snap = reset | Double snap = idle/wake | C = clear | Q = quit", h - 45, (255, 255, 255), 0.58)

                now = time.time()
                if now < status_until:
                    status_text = last_status
                else:
                    if sd is None:
                        status_text = "ACTIVE. Install sounddevice for snap controls."
                    else:
                        status_text = "ACTIVE. Single snap resets rectangle. Double snap returns to idle."

                put_hud(frame, status_text, h - 18, (220, 220, 220), 0.56)

                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                elif key == ord("c"):
                    calibrated = None
                    click_hold_latched = False
                    hold_lost_tracking = False
                    pinch_on_counter = 0
                    pinch_off_counter = 0
                    pending_snap_time = None
                    last_status = "Calibration cleared."
                    status_until = time.time() + 1.5

        finally:
            cap = close_camera(cap)
            snap_detector.stop()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
